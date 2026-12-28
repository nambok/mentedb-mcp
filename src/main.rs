mod claude_code;
mod clients;
mod cloud_client;
mod cloud_server;
mod config;
#[cfg(feature = "local")]
mod daemon;
#[cfg(feature = "local")]
mod daemon_client;
mod hook;
mod install;
#[cfg(feature = "local")]
mod local;
#[cfg(feature = "local")]
mod model;
mod program;
#[cfg(feature = "local")]
mod relay;
mod remind;
#[cfg(feature = "local")]
mod resources;
mod state;
#[cfg(feature = "local")]
mod tools;
mod version;

use std::path::Path;

use clap::{Parser, Subcommand};
use tracing_appender::non_blocking;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::fmt;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

use config::resolve_data_dir;
#[cfg(feature = "local")]
use config::{LlmConfig, ServerConfig};

fn home_dir() -> Option<String> {
    ["HOME", "USERPROFILE"]
        .iter()
        .filter_map(|k| std::env::var(k).ok())
        .find(|v| !v.is_empty())
}

/// Every Claude Code settings directory on this machine. Users running
/// separate configs (work vs personal) set CLAUDE_CONFIG_DIR or keep
/// multiple ~/.claude-* directories; writing hooks to only ~/.claude then
/// configures an instance they never run. Order: CLAUDE_CONFIG_DIR first,
/// then ~/.claude, then any ~/.claude-* directory that already has a
/// settings.json.
fn claude_config_dirs(home: &Path) -> Vec<std::path::PathBuf> {
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("CLAUDE_CONFIG_DIR")
        && !v.trim().is_empty()
    {
        dirs.push(std::path::PathBuf::from(v));
    }

    // Whoever named another folder may not use this one: it is not created.
    let default = home.join(".claude");
    if !dirs.contains(&default) && (dirs.is_empty() || default.is_dir()) {
        dirs.push(default);
    }

    if let Ok(entries) = std::fs::read_dir(home) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with(".claude-")
                && entry.path().is_dir()
                && entry.path().join("settings.json").exists()
                && !dirs.contains(&entry.path())
            {
                dirs.push(entry.path());
            }
        }
    }
    dirs
}

#[derive(Parser)]
#[command(name = "mentedb-mcp", version, about = "MCP server for MenteDB")]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Path to the data directory
    #[arg(long, default_value = "~/.mentedb", global = true)]
    data_dir: String,

    /// Embedding dimension (local mode only)
    #[cfg(feature = "local")]
    #[arg(long, default_value = "128")]
    embedding_dim: usize,

    /// LLM provider: openai, anthropic, ollama, or mock (local mode only)
    #[cfg(feature = "local")]
    #[arg(long, default_value = "mock", env = "MENTEDB_LLM_PROVIDER")]
    llm_provider: String,

    /// API key for the LLM provider (local mode only)
    #[cfg(feature = "local")]
    #[arg(long, env = "MENTEDB_LLM_API_KEY")]
    llm_api_key: Option<String>,

    /// Model name override for the LLM provider (local mode only)
    #[cfg(feature = "local")]
    #[arg(long, env = "MENTEDB_LLM_MODEL")]
    llm_model: Option<String>,

    /// Expose all tools (local mode only)
    #[cfg(feature = "local")]
    #[arg(long)]
    full_tools: bool,

    /// The client's hooks already store every turn, so do not offer the tool
    /// for it
    #[arg(long)]
    with_hooks: bool,

    /// Force local mode (use embedded database even when cloud credentials exist)
    #[arg(long, global = true)]
    local: bool,

    /// Tell the assistant when stored turns wait to be turned into facts
    /// (local mode only)
    #[arg(
        long,
        global = true,
        env = "MENTEDB_CLAUDE_FACTS",
        action = clap::ArgAction::SetTrue,
        value_parser = clap::builder::FalseyValueParser::new()
    )]
    claude_facts: bool,
}

#[derive(Subcommand)]
enum Commands {
    /// Set up MenteDB in a client. With --local, memories stay on this machine
    Setup {
        /// Target client. Without one, looks which are on this computer
        #[arg(value_enum)]
        client: Option<clients::ClientId>,
    },
    /// Bring the entries setup wrote up to date
    Update {
        /// Target client. Without one, all that are set up
        #[arg(value_enum)]
        client: Option<clients::ClientId>,
    },
    /// Use this memory and only this one, when local and cloud are both on
    Use {
        /// Where memories are kept
        #[arg(value_enum)]
        memory: clients::Memory,
        /// Target client
        #[arg(value_enum, default_value = "claude-code")]
        client: clients::ClientId,
    },
    /// Take MenteDB out of a client. Memories are kept
    Uninstall {
        /// Target client
        #[arg(value_enum, default_value = "claude-code")]
        client: clients::ClientId,
        /// Also delete the memories on this machine
        #[arg(long)]
        delete_data: bool,
    },
    /// Fetch the model, check that local memory works and start it
    #[cfg(feature = "local")]
    Prepare,
    /// Stop the local background process
    #[cfg(feature = "local")]
    Stop,
    /// Authenticate with MenteDB Cloud
    Login,
    /// Remove cloud credentials
    Logout,
    /// Manage named MenteDB accounts (add, list, use, remove)
    Accounts {
        #[command(subcommand)]
        command: AccountsCommand,
    },
    /// Print a compact health block from local state (exit 1 when unhealthy)
    Status,
    /// Check how MenteDB is installed and whether it works (exit 1 when
    /// something needs you)
    Doctor {
        /// Repair what needs no decision of yours
        #[arg(long)]
        fix: bool,
    },
    /// Push memories from the local database up to MenteDB Cloud
    #[cfg(feature = "local")]
    Sync {
        /// Needed once local memory is set up: this sends every memory out
        #[arg(long)]
        to_cloud: bool,
    },
    /// Process a client lifecycle hook (reads JSON payload from stdin)
    Hook {
        /// Hook event to process
        #[arg(value_enum)]
        event: hook::HookEvent,
        /// The client running the hook
        #[arg(long, value_enum, default_value = "claude-code")]
        client: hook::HookClient,
    },
    /// Keep this version of the program for the hooks (runs in the background)
    #[command(hide = true)]
    KeepProgram,
    /// Run the local hook daemon (owns the embedded database)
    #[cfg(feature = "local")]
    Daemon,
}

#[derive(Subcommand)]
enum AccountsCommand {
    /// Register a named account with an mdb_ API key (prompts if --key omitted)
    Add {
        /// Account name, e.g. "work" or "personal"
        name: String,
        /// The mdb_ API key. If omitted, you are prompted (key is not echoed).
        #[arg(long)]
        key: Option<String>,
        /// Optional per-account cloud API URL override
        #[arg(long)]
        cloud_url: Option<String>,
    },
    /// List accounts, showing which is active (keys are masked)
    List,
    /// Set the active account (all cloud operations use its key)
    Use {
        /// Account name to activate
        name: String,
    },
    /// Remove a named account
    Remove {
        /// Account name to remove
        name: String,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    #[cfg(windows)]
    daemon_client::keep_std_handles_private();
    let cli = Cli::parse();

    let data_dir = resolve_data_dir(&cli.data_dir);
    config::keep_private(&data_dir);

    match cli.command {
        Some(Commands::Setup { client }) => {
            return install::setup(client, false, cli.local, &data_dir, cli.claude_facts).await;
        }
        Some(Commands::Update { client }) => {
            return install::setup(client, true, cli.local, &data_dir, cli.claude_facts).await;
        }
        Some(Commands::Use { memory, client }) => {
            return install::use_memory(memory, client, &data_dir, cli.claude_facts).await;
        }
        Some(Commands::Uninstall {
            client,
            delete_data,
        }) => return install::uninstall(client, &data_dir, delete_data).await,
        #[cfg(feature = "local")]
        Some(Commands::Prepare) => return local::prepare(&data_dir).await,
        #[cfg(feature = "local")]
        Some(Commands::Stop) => return local::stop(&data_dir).await,
        Some(Commands::Login) => return run_login().await,
        Some(Commands::Logout) => return run_logout().await,
        Some(Commands::Accounts { command }) => return run_accounts(command).await,
        Some(Commands::Status) => {
            #[cfg(feature = "local")]
            if local::is_local(cli.local, &data_dir) {
                return local::status(&data_dir).await;
            }
            return run_status(&data_dir).await;
        }
        Some(Commands::Doctor { fix }) => {
            return install::doctor(&data_dir, cli.local, fix).await;
        }
        #[cfg(feature = "local")]
        Some(Commands::Sync { to_cloud }) => {
            let is_local = cli.local || !state::Install::load(&data_dir).clients.is_empty();
            if is_local && !to_cloud && !agreed_to_send()? {
                println!("Nothing was sent.");
                return Ok(());
            }
            return run_sync(&data_dir).await;
        }
        Some(Commands::Hook { event, client }) => {
            // Hooks print only their payload on stdout; logging goes to the
            // data directory so a noisy logger can never corrupt the output
            // the client parses.
            let _guard = log_to_file(&data_dir, "mentedb-hook.log");
            let options = hook::Options {
                local: cli.local,
                claude_facts: cli.claude_facts,
                client,
            };
            return hook::run(event, data_dir, options).await;
        }
        Some(Commands::KeepProgram) => return program::keep_newest().map(|_| ()),
        #[cfg(feature = "local")]
        Some(Commands::Daemon) => {
            let guard = log_to_file(&data_dir, "mentedb-daemon.log");
            let result = daemon::run(ServerConfig {
                data_dir,
                embedding_dim: cli.embedding_dim,
                llm: LlmConfig::new(&cli.llm_provider, cli.llm_api_key, cli.llm_model),
            })
            .await;
            drop(guard);
            // The database is closed. Background work still running would only
            // write into a folder that may already belong to another daemon.
            std::process::exit(i32::from(result.is_err()));
        }
        None => {}
    }

    // Ensure data directory exists for log file
    std::fs::create_dir_all(&data_dir).ok();

    // File logger (persistent, all levels)
    let log_path = data_dir.join("mentedb-mcp.log");
    let file_appender = tracing_appender::rolling::daily(&data_dir, "mentedb-mcp.log");
    let (file_writer, _guard) = non_blocking(file_appender);

    // Stderr logger (for MCP clients that capture stderr)
    let (stderr_writer, _stderr_guard) = non_blocking(std::io::stderr());

    tracing_subscriber::registry()
        .with(EnvFilter::from_default_env().add_directive(tracing::Level::INFO.into()))
        .with(
            fmt::layer()
                .with_writer(file_writer)
                .with_ansi(false)
                .with_target(true)
                .with_thread_ids(true),
        )
        .with(
            fmt::layer()
                .with_writer(stderr_writer)
                .with_ansi(false)
                .with_target(false),
        )
        .init();

    tracing::info!(
        version = env!("CARGO_PKG_VERSION"),
        data_dir = %data_dir.display(),
        log_file = %log_path.display(),
        "mentedb-mcp starting"
    );

    // Auto-update agent instructions on startup (silent, best-effort)
    clients::refresh_instructions();

    // If stdin is a TTY, the user ran this directly — show help instead of hanging.
    if std::io::IsTerminal::is_terminal(&std::io::stdin()) {
        eprintln!("mentedb-mcp v{}", env!("CARGO_PKG_VERSION"));
        eprintln!();
        eprintln!("This is an MCP (Model Context Protocol) server that communicates over stdio.");
        eprintln!("It's designed to be launched by an MCP client, not run directly.");
        eprintln!();
        eprintln!("Quick start:");
        eprintln!("  mentedb-mcp setup     Set up MenteDB in your editor");
        eprintln!("  mentedb-mcp login     Authenticate with MenteDB Cloud");
        eprintln!("  mentedb-mcp status    Check connection and configuration");
        eprintln!();
        eprintln!("For more info: https://mentedb.com/docs");
        std::process::exit(0);
    }

    // Check for cloud credentials — if present, use cloud mode (HTTP proxy, no local DB).
    // This allows multiple MCP server instances to run concurrently.
    // The cloud plugin asks for the account by name: before anybody has signed
    // in it must not start a memory of its own on this computer.
    let account_only = std::env::var_os("MENTEDB_ACCOUNT_ONLY").is_some_and(|v| v == "1");
    if !cli.local && (account_only || load_cloud_credentials().is_some()) {
        tracing::info!("Starting in cloud mode (no local database)");
        return cloud_server::run(cli.with_hooks, account_only).await;
    }

    // No cloud credentials or --local flag: use the local database, through
    // the daemon that owns it.
    #[cfg(feature = "local")]
    {
        tracing::info!("Starting in local mode");
        let options = daemon::SessionOptions {
            full_tools: cli.full_tools,
            with_hooks: cli.with_hooks,
            llm: LlmConfig::new(&cli.llm_provider, cli.llm_api_key, cli.llm_model),
        };
        relay::run(&data_dir, options).await
    }

    #[cfg(not(feature = "local"))]
    {
        tracing::error!(
            "No cloud credentials found. Run `mentedb-mcp login` to connect to MenteDB Cloud, or rebuild with --features local for embedded mode."
        );
        anyhow::bail!(
            "No cloud credentials found. Run `mentedb-mcp login` to connect to MenteDB Cloud."
        )
    }
}

/// Log to a daily file in the data directory, for as long as the guard lives.
fn log_to_file(data_dir: &Path, name: &str) -> non_blocking::WorkerGuard {
    std::fs::create_dir_all(data_dir).ok();
    let (writer, guard) = non_blocking(tracing_appender::rolling::daily(data_dir, name));
    tracing_subscriber::registry()
        .with(EnvFilter::from_default_env().add_directive(tracing::Level::INFO.into()))
        .with(fmt::layer().with_writer(writer).with_ansi(false))
        .init();
    guard
}

/// Server instructions for a client whose hooks store the turns: everything
/// but the part about calling process_turn.
fn instructions_with_hooks(text: &str) -> String {
    let mut kept: Vec<&str> = text
        .lines()
        .filter(|l| !l.contains("process_turn") && !l.starts_with("If pain_warnings"))
        .collect();
    kept.push(
        "Hooks recall memories before each reply and store each finished turn. Use these tools \
         only for memory work beyond that.",
    );
    kept.join("\n")
}

const AGENT_INSTRUCTIONS: &str = r#"# Memory

You have persistent memory via MenteDB. Use these tools.

## process_turn, CALL EVERY TURN

Call `process_turn` on EVERY turn. Pass `user_message` and `assistant_response`.
- It returns relevant context from past conversations, stores the current turn, and reports contradictions.
- Without this call, nothing is remembered.
- Increment `turn_id` each turn (start at 0).
- `assistant_response` can be brief or empty if you have not yet drafted a response.

## USE the returned context

When `process_turn` returns:
- **context**: Summaries with IDs from past conversations. Reference them in your response.
- **pain_warnings**: If non-empty, WARN the user, a similar situation caused problems before.
- **contradictions**: If > 0, flag the inconsistency.

## store_memory, Save important facts

When you notice important information, call `store_memory`:
- **Preferences**: "User prefers Rust" -> type: semantic, tags: [preference]
- **Decisions**: "Using PostgreSQL" -> type: semantic, tags: [decision]
- **Corrections**: "Deadline is April, not March" -> type: correction
- **Procedures**: "Deploy with: cargo build --release" -> type: procedural
- **Mistakes**: "Never retag releases" -> type: anti_pattern

When the user explicitly says "remember this", "always remember", "don't forget", or similar, call `store_memory` immediately in that same turn. Do not rely on process_turn extraction for explicit requests.

Don't store chitchat. Store facts, preferences, decisions, corrections.

## search_memories, Look things up

Pass a text query to search by similarity, or a memory UUID to get full content.
Use proactively, if the user mentions a project, search for what you know about it.

## Reminders

"When the release is out, remind me to rotate the key": save it with `store_memory` and `remind` if you were not told that reminders are saved for you. It comes back with the context, marked `reminder`, once its time or moment has come. If it has, bring it up. When the thing itself is done, not wanted any more or for another time, call `update_reminder`. `list_reminders` shows what is open.

## forget_memory, Delete memories

When the user says "forget" or "don't remember that", delete the memory by ID.

## Scope

Set `scope: 'always'` for critical rules that must be surfaced every turn regardless of topic. Default is `scope: 'contextual'` (retrieved by semantic similarity). Use `'always'` when the user says "always remember this" or states a hard rule.

## Writing good memories

- One fact per memory, self-contained with project context
- Keep under 200 words. Summarize if needed.
- If a fact changes, store it as a `correction` that states the new fact in full. The closest older memory is replaced.
- Do NOT store: greetings, temporary info, large code blocks, one-off details

## Resilience

Even if `process_turn` fails or errors on a turn, ALWAYS call it again on the next turn. Never skip because of a prior failure.
"#;

/// The secret of one sign in, and its hash for the link (PKCE, S256).
fn sign_in_proof() -> (String, String) {
    use base64::Engine;
    use sha2::Digest;
    let part = || uuid::Uuid::new_v4().simple().to_string();
    let verifier = part() + &part();
    let hash = sha2::Sha256::digest(verifier.as_bytes());
    let challenge = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(hash);
    (verifier, challenge)
}

/// The key for what the browser handed over: a code that works once, and only
/// together with the secret this program kept.
async fn key_for(api_url: &str, given: String, verifier: &str) -> anyhow::Result<String> {
    // A key itself, from a key page or a server that has no codes yet.
    if given.starts_with("mdb_") {
        return Ok(given);
    }
    let resp = reqwest::Client::new()
        .post(format!("{api_url}/auth/device/redeem"))
        .json(&serde_json::json!({ "code": given, "code_verifier": verifier }))
        .timeout(std::time::Duration::from_secs(30))
        .send()
        .await
        .map_err(|_| anyhow::anyhow!("MenteDB could not be reached. Run login again."))?;
    if !resp.status().is_success() {
        anyhow::bail!(
            "The code was not accepted. It works once and for 10 minutes. Run login again."
        );
    }
    let body: serde_json::Value = resp.json().await?;
    match body["api_key"].as_str() {
        Some(key) if !key.is_empty() => Ok(key.to_string()),
        _ => anyhow::bail!("The sign in returned no key. Run login again."),
    }
}

/// A key must not travel in the clear. This computer itself is fine.
fn travels_safely(url: &str) -> bool {
    match reqwest::Url::parse(url) {
        Ok(u) if u.scheme() == "https" => true,
        Ok(u) => matches!(u.host_str(), Some("localhost" | "127.0.0.1" | "[::1]")),
        Err(_) => false,
    }
}

pub(crate) async fn run_login() -> anyhow::Result<()> {
    use std::net::TcpListener;
    use tokio::sync::oneshot;

    let api_url =
        std::env::var("MENTEDB_API_URL").unwrap_or_else(|_| "https://api.mentedb.com".to_string());
    if !travels_safely(&api_url) {
        anyhow::bail!(
            "MENTEDB_API_URL must start with https://, so that nobody can read your key."
        );
    }

    println!("\nAuthenticating with MenteDB Cloud...\n");

    // Find available port
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    drop(listener);

    // Channel to receive the token
    let (tx, rx) = oneshot::channel::<String>();
    let tx = std::sync::Arc::new(tokio::sync::Mutex::new(Some(tx)));

    // One-time nonce: the callback only accepts a token from the browser tab
    // this login opened, so another local process or a malicious page cannot
    // plant its own credentials.
    let state_nonce = uuid::Uuid::new_v4().to_string();
    let expected_state = state_nonce.clone();
    let (verifier, challenge) = sign_in_proof();

    let cloud_url = std::env::var("MENTEDB_CLOUD_URL")
        .unwrap_or_else(|_| "https://app.mentedb.com".to_string());

    // Build CORS headers with the cloud dashboard as allowed origin
    let origin_value = axum::http::HeaderValue::from_str(&cloud_url)
        .unwrap_or_else(|_| axum::http::HeaderValue::from_static("https://app.mentedb.com"));
    let origin_for_post = origin_value.clone();

    // Start local HTTP server
    let tx_clone = tx.clone();
    let server = axum::Router::new()
        .route(
            "/callback",
            axum::routing::post(move |body: axum::Json<serde_json::Value>| {
                let tx = tx_clone.clone();
                let origin = origin_for_post.clone();
                let expected_state = expected_state.clone();
                async move {
                    let given = body
                        .get("code")
                        .or_else(|| body.get("api_key"))
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_string();
                    let state = body.get("state").and_then(|v| v.as_str()).unwrap_or("");

                    if state == expected_state {
                        if let Some(sender) = tx.lock().await.take() {
                            let _ = sender.send(given);
                        }
                    } else {
                        eprintln!("  [warn] callback with wrong state nonce rejected");
                    }

                    let headers = [
                        (axum::http::header::ACCESS_CONTROL_ALLOW_ORIGIN, origin),
                        (
                            axum::http::header::ACCESS_CONTROL_ALLOW_HEADERS,
                            axum::http::HeaderValue::from_static("content-type"),
                        ),
                        (
                            axum::http::header::ACCESS_CONTROL_ALLOW_METHODS,
                            axum::http::HeaderValue::from_static("POST, OPTIONS"),
                        ),
                    ];
                    (
                        axum::http::StatusCode::OK,
                        headers,
                        axum::Json(serde_json::json!({"ok": true})),
                    )
                }
            }),
        )
        .route(
            "/callback",
            axum::routing::options(move || {
                let origin = origin_value.clone();
                async move {
                    let headers = [
                        (axum::http::header::ACCESS_CONTROL_ALLOW_ORIGIN, origin),
                        (
                            axum::http::header::ACCESS_CONTROL_ALLOW_HEADERS,
                            axum::http::HeaderValue::from_static("content-type"),
                        ),
                        (
                            axum::http::header::ACCESS_CONTROL_ALLOW_METHODS,
                            axum::http::HeaderValue::from_static("POST, OPTIONS"),
                        ),
                    ];
                    (axum::http::StatusCode::OK, headers, "")
                }
            }),
        );

    let listener = tokio::net::TcpListener::bind(format!("127.0.0.1:{port}")).await?;
    let server_handle = tokio::spawn(async move {
        axum::serve(listener, server).await.ok();
    });

    // Open browser
    let url = format!(
        "{cloud_url}/auth/device?callback_port={port}&state={state_nonce}&code_challenge={challenge}"
    );
    println!("  Opening browser: {url}");

    let no_browser = std::env::var_os("MENTEDB_NO_BROWSER").is_some_and(|v| v == "1");
    if no_browser || open::that(&url).is_err() {
        println!("  Could not open browser automatically.");
        println!("  Please visit: {url}");
    }

    println!("\n  Waiting for authorization...");
    println!("  Approve in the browser and this finishes on its own.");
    println!();
    println!("  Only on SSH or a remote machine, where the browser cannot reach this");
    println!("  terminal, the page shows a code after you approve; paste it here:");
    println!();

    // Whichever arrives first wins: the browser callback (same machine) or a
    // manually pasted connection code (SSH and remote sessions).
    // On a thread of its own: tokio waits for a read of its stdin to end, so the
    // command would hang after the browser is done, until somebody hits Enter.
    let (typed, pasted) = oneshot::channel::<Option<String>>();
    std::thread::spawn(move || {
        let person = std::io::IsTerminal::is_terminal(&std::io::stdin());
        let code = std::io::stdin()
            .lines()
            .map_while(Result::ok)
            .map(|line| line.trim().to_string())
            .find(|line| !line.is_empty());
        if code.is_none() && !person {
            // Started by a program, nobody can type here: the browser it is.
            loop {
                std::thread::park();
            }
        }
        let _ = typed.send(code);
    });

    let token = tokio::select! {
        cb = rx => {
            let t = cb.map_err(|_| anyhow::anyhow!("Login cancelled"))?;
            if t.is_empty() {
                anyhow::bail!("Received empty token");
            }
            key_for(&api_url, t, &verifier).await?
        }
        pasted = pasted => {
            let Some(code) = pasted.ok().flatten() else {
                anyhow::bail!("Login cancelled");
            };
            // A pasted code is typed by hand; verify it against the API
            // before persisting so typos fail loudly here.
            print!("  Verifying code... ");
            let code = key_for(&api_url, code, &verifier).await?;
            let client = reqwest::Client::new();
            let ok = client
                .get(format!("{api_url}/api/usage"))
                .bearer_auth(&code)
                .send()
                .await
                .map(|r| r.status().is_success())
                .unwrap_or(false);
            if !ok {
                anyhow::bail!("The pasted code was rejected by the API. Run login again.");
            }
            println!("ok");
            code
        }
        _ = tokio::time::sleep(std::time::Duration::from_secs(300)) => {
            anyhow::bail!("Login timed out after 5 minutes");
        }
    };

    // Save to ~/.mentedb/cloud.json, merging into the multi-account config.
    // `login` targets the active account (or "default" when none is set), so
    // it keeps behaving like a single-account login while `accounts add`
    // manages the rest.
    let dir = mentedb_dir().unwrap_or_else(|| std::path::PathBuf::from("~/.mentedb"));
    std::fs::create_dir_all(&dir)?;

    let target = {
        let config = config::load_accounts(&dir)?;
        config
            .active_name()
            .unwrap_or_else(|| config::DEFAULT_ACCOUNT.to_string())
    };
    let cloud_url = std::env::var("MENTEDB_API_URL").ok();
    let config_path = upsert_account(&dir, &target, &token, cloud_url, true)?;

    server_handle.abort();

    println!("  Authenticated successfully!");
    println!("  Account: {target}");
    println!("  Credentials saved to: {}", config_path.display());
    println!("\n  Memory works from your next message on.");

    Ok(())
}

/// Insert or update a named account in `<dir>/cloud.json`, writing the file
/// with 0600 permissions. When `make_active` is set (or no account is active
/// yet) the account is also made active. Returns the credentials file path.
fn upsert_account(
    dir: &std::path::Path,
    name: &str,
    api_key: &str,
    cloud_url: Option<String>,
    make_active: bool,
) -> anyhow::Result<std::path::PathBuf> {
    let mut config = config::load_accounts(dir)?;
    let entry = config.accounts.entry(name.to_string()).or_default();
    entry.api_key = api_key.to_string();
    // Only overwrite the stored URL when a new one was supplied, so re-running
    // login does not clobber an account's pinned cloud_url.
    if cloud_url.is_some() {
        entry.cloud_url = cloud_url;
    }
    if make_active || config.active_account.is_none() {
        config.active_account = Some(name.to_string());
    }

    let config_path = config::credentials_path(dir);
    write_secret_file(&config_path, &config.to_json_string()?)?;
    Ok(config_path)
}

/// Dispatch `mentedb-mcp accounts <subcommand>`.
async fn run_accounts(cmd: AccountsCommand) -> anyhow::Result<()> {
    let dir = mentedb_dir().unwrap_or_else(|| std::path::PathBuf::from("~/.mentedb"));
    match cmd {
        AccountsCommand::Add {
            name,
            key,
            cloud_url,
        } => run_accounts_add(&dir, &name, key, cloud_url).await,
        AccountsCommand::List => run_accounts_list(&dir),
        AccountsCommand::Use { name } => run_accounts_use(&dir, &name),
        AccountsCommand::Remove { name } => run_accounts_remove(&dir, &name).await,
    }
}

/// Register (or update) a named account with an `mdb_` API key.
async fn run_accounts_add(
    dir: &std::path::Path,
    name: &str,
    key: Option<String>,
    cloud_url: Option<String>,
) -> anyhow::Result<()> {
    if name.trim().is_empty() {
        anyhow::bail!("Account name cannot be empty.");
    }

    // Take the key from the flag, else prompt. Never echo it back.
    let key = match key {
        Some(k) => k.trim().to_string(),
        None => {
            print!("  Paste the mdb_ API key for account '{name}': ");
            use std::io::Write;
            std::io::stdout().flush().ok();
            let mut line = String::new();
            std::io::stdin().read_line(&mut line)?;
            line.trim().to_string()
        }
    };

    if key.is_empty() {
        anyhow::bail!("No API key provided.");
    }
    if !key.starts_with("mdb_") {
        // A warning, not an error: keys are opaque and the prefix may change.
        eprintln!("  [warn] key does not start with 'mdb_'; storing it anyway.");
    }

    std::fs::create_dir_all(dir)?;
    let existed = config::load_accounts(dir)?.accounts.contains_key(name);
    let config_path = upsert_account(dir, name, &key, cloud_url, false)?;

    let verb = if existed { "Updated" } else { "Added" };
    println!("  {verb} account '{name}' ({}).", config::mask_secret(&key));
    // Report whether this became the active account.
    let active = config::load_accounts(dir)?.active_name();
    if active.as_deref() == Some(name) {
        println!("  Active account is now '{name}'.");
    } else if let Some(active) = active {
        println!(
            "  Active account remains '{active}'. Switch with `mentedb-mcp accounts use {name}`."
        );
    }
    println!("  Saved to: {}", config_path.display());
    Ok(())
}

/// List every account, marking the active one and masking keys.
fn run_accounts_list(dir: &std::path::Path) -> anyhow::Result<()> {
    let config = config::load_accounts(dir)?;
    if config.accounts.is_empty() {
        println!("  No accounts configured.");
        println!("  Add one with `mentedb-mcp accounts add <name>` or `mentedb-mcp login`.");
        return Ok(());
    }

    let active = config.active_name();
    println!("  Accounts:");
    for (name, account) in &config.accounts {
        let marker = if active.as_deref() == Some(name.as_str()) {
            "*"
        } else {
            " "
        };
        let email = account.email.as_deref().unwrap_or("-");
        let url = account
            .cloud_url
            .as_deref()
            .unwrap_or(config::DEFAULT_CLOUD_URL);
        println!(
            "  {marker} {name}  key={}  email={email}  url={url}",
            config::mask_secret(&account.api_key)
        );
    }
    println!("\n  (* = active)");
    Ok(())
}

/// Set the active account.
fn run_accounts_use(dir: &std::path::Path, name: &str) -> anyhow::Result<()> {
    let mut config = config::load_accounts(dir)?;
    if !config.accounts.contains_key(name) {
        anyhow::bail!(
            "No account named '{name}'. Run `mentedb-mcp accounts list` to see configured accounts."
        );
    }
    config.active_account = Some(name.to_string());
    std::fs::create_dir_all(dir)?;
    write_secret_file(&config::credentials_path(dir), &config.to_json_string()?)?;
    println!("  Active account is now '{name}'.");
    Ok(())
}

/// Remove an account. Clears the active pointer if it named the removed one.
async fn run_accounts_remove(dir: &std::path::Path, name: &str) -> anyhow::Result<()> {
    let mut config = config::load_accounts(dir)?;
    let Some(account) = config.accounts.remove(name) else {
        anyhow::bail!(
            "No account named '{name}'. Run `mentedb-mcp accounts list` to see configured accounts."
        );
    };
    let was_active = config.active_account.as_deref() == Some(name);
    if was_active {
        config.active_account = None;
    }
    std::fs::create_dir_all(dir)?;
    write_secret_file(&config::credentials_path(dir), &config.to_json_string()?)?;

    println!("  Removed account '{name}'.");
    if !config
        .accounts
        .values()
        .any(|a| a.api_key == account.api_key)
    {
        say_key_end(end_key(&account).await);
    }
    if was_active {
        if let Some(next) = config.active_name() {
            // A single remaining account is resolved implicitly; make that
            // explicit so later commands are unambiguous.
            config.active_account = Some(next.clone());
            write_secret_file(&config::credentials_path(dir), &config.to_json_string()?)?;
            println!("  Active account is now '{next}'.");
        } else if !config.accounts.is_empty() {
            println!("  No active account set. Choose one with `mentedb-mcp accounts use <name>`.");
        }
    }
    Ok(())
}

/// What became of a key at the service when this computer let go of it.
enum KeyEnd {
    Ended,
    /// Somebody made it by hand, so other programs may use it.
    Kept,
    Unknown,
}

/// End a key at the service, so that a copy of it is worth nothing.
async fn end_key(account: &config::Account) -> KeyEnd {
    let api_url = std::env::var("MENTEDB_API_URL")
        .ok()
        .or_else(|| account.cloud_url.clone())
        .unwrap_or_else(|| "https://api.mentedb.com".to_string());
    let answer = reqwest::Client::new()
        .post(format!("{api_url}/auth/device/end"))
        .bearer_auth(&account.api_key)
        .timeout(std::time::Duration::from_secs(10))
        .send()
        .await;
    match answer {
        // Not known there any more: revoked or ended before.
        Ok(r) if r.status() == reqwest::StatusCode::UNAUTHORIZED => KeyEnd::Ended,
        Ok(r) if r.status().is_success() => match r.json::<serde_json::Value>().await {
            Ok(v) if v["ended"] == true => KeyEnd::Ended,
            Ok(v) if v["ended"] == false => KeyEnd::Kept,
            _ => KeyEnd::Unknown,
        },
        _ => KeyEnd::Unknown,
    }
}

const KEYS_PAGE: &str = "https://app.mentedb.com/sessions";

fn say_key_end(end: KeyEnd) {
    match end {
        KeyEnd::Ended => println!("  Its key no longer works."),
        KeyEnd::Kept => println!("  You made its key yourself, so it still works: {KEYS_PAGE}"),
        KeyEnd::Unknown => println!("  MenteDB did not answer. Revoke the key at {KEYS_PAGE}"),
    }
}

async fn run_logout() -> anyhow::Result<()> {
    let dir = mentedb_dir().unwrap_or_else(|| std::path::PathBuf::from("~/.mentedb"));
    let config_path = dir.join("cloud.json");
    if !config_path.exists() {
        println!("  Not logged in (no credentials found).");
        return Ok(());
    }
    let accounts = config::load_accounts(&dir).unwrap_or_default().accounts;
    std::fs::remove_file(&config_path)?;
    println!("  Logged out. Cloud credentials removed.");
    for (name, account) in &accounts {
        if accounts.len() > 1 {
            println!("  {name}:");
        }
        say_key_end(end_key(account).await);
    }
    Ok(())
}

/// Compact health block built from local state only: files under the data
/// directory plus two cheap liveness probes (daemon TCP port, cloud /health).
/// No authenticated calls, no new server endpoints. Exits 1 when unhealthy
/// (spool backlog or auth error) so scripts can gate on it.
async fn run_status(data_dir: &std::path::Path) -> anyhow::Result<()> {
    // A liveness probe, not a real API call; anything slower than this is
    // effectively down for interactive use.
    const CLOUD_HEALTH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3);
    // The daemon is on loopback, so a live one accepts a TCP connection
    // near-instantly; a longer wait only slows down the "not running" answer.
    const DAEMON_CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(500);

    println!("\nMenteDB status v{}\n", env!("CARGO_PKG_VERSION"));
    println!("  Data dir:   {}", data_dir.display());

    let depth = hook::spool::depth(data_dir);
    if depth == 0 {
        println!("  Spool:      empty");
    } else {
        println!("  Spool:      {depth} queued");
    }

    // The hook writes this marker on authentication failure and clears it on
    // the next successful call (see record_auth_state in src/hook/mod.rs).
    let auth_ok = !data_dir.join("auth_error").exists();
    if auth_ok {
        println!("  Auth:       ok");
    } else {
        println!("  Auth:       session invalid, run `mentedb-mcp login`");
    }

    // Daemon liveness from daemon.json, parsed directly (not via the daemon
    // module) so this also works in cloud-only builds without local mode.
    let daemon_port = std::fs::read_to_string(data_dir.join("daemon.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|info| info.get("port").and_then(|p| p.as_u64()))
        .and_then(|p| u16::try_from(p).ok());
    match daemon_port {
        Some(port) => {
            let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
            if std::net::TcpStream::connect_timeout(&addr, DAEMON_CONNECT_TIMEOUT).is_ok() {
                println!("  Daemon:     running (port {port})");
            } else {
                println!("  Daemon:     not running (stale daemon.json, port {port})");
            }
        }
        None => println!("  Daemon:     not started"),
    }

    // Cloud reachability: unauthenticated GET /health on the configured base
    // URL. Answers "is the service up", not "is the token valid"; the auth
    // line above covers token validity from local state.
    if config::credentials_path(data_dir).exists() {
        let api_url = std::env::var("MENTEDB_API_URL")
            .ok()
            .or_else(|| {
                config::load_accounts(data_dir)
                    .ok()
                    .and_then(|c| c.active_account().and_then(|(_, a)| a.cloud_url.clone()))
            })
            .unwrap_or_else(|| config::DEFAULT_CLOUD_URL.to_string());
        let reachable = reqwest::Client::new()
            .get(format!("{api_url}/health"))
            .timeout(CLOUD_HEALTH_TIMEOUT)
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false);
        if reachable {
            println!("  Cloud:      reachable ({api_url})");
        } else {
            println!("  Cloud:      unreachable ({api_url})");
        }
    } else {
        println!("  Cloud:      not configured (local mode)");
    }

    match sync_report(data_dir) {
        SyncReport::LastSuccess(ts) => println!("  Sync:       last successful sync {ts}"),
        SyncReport::FailingSince(ts) => println!("  Sync:       failing since {ts}"),
        SyncReport::NoEvents => println!("  Sync:       no sync events logged yet"),
    }

    println!();
    let healthy = depth < hook::SPOOL_WARN_THRESHOLD && auth_ok;
    if healthy {
        println!("  Health:     ok");
        Ok(())
    } else {
        let mut reasons: Vec<String> = Vec::new();
        if depth >= hook::SPOOL_WARN_THRESHOLD {
            reasons.push(format!("spool backlog {depth}"));
        }
        if !auth_ok {
            reasons.push("auth error".to_string());
        }
        println!("  Health:     degraded ({})", reasons.join(", "));
        std::process::exit(1);
    }
}

/// Sync recency derived from the newest daily hook log file.
#[derive(Debug, PartialEq)]
enum SyncReport {
    /// Newest sync event is a full spool flush at this timestamp.
    LastSuccess(String),
    /// Newest sync event is a store failure at this timestamp.
    FailingSince(String),
    /// No hook log or no sync events in it yet.
    NoEvents,
}

/// Marker lines written by the hook logger (see flush_spool and the
/// PostToolUse handler in src/hook/mod.rs). Matched by substring so the
/// structured fields around them do not matter.
const SYNC_OK_MARKER: &str = "offline spool fully flushed";
const SYNC_FAIL_MARKER: &str = "store_note failed";

fn sync_report(data_dir: &std::path::Path) -> SyncReport {
    // tracing_appender writes daily files named mentedb-hook.log.YYYY-MM-DD;
    // the date suffix sorts lexically, so max by path is the newest file.
    let newest_log = std::fs::read_dir(data_dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("mentedb-hook.log."))
        })
        .max();
    let Some(path) = newest_log else {
        return SyncReport::NoEvents;
    };
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return SyncReport::NoEvents;
    };
    // Lines are appended chronologically, so the last hit of each marker is
    // the newest, and its leading token is the tracing timestamp.
    let newest_ts = |marker: &str| -> Option<String> {
        raw.lines()
            .rev()
            .find(|l| l.contains(marker))
            .and_then(|l| l.split_whitespace().next())
            .map(str::to_string)
    };
    match (newest_ts(SYNC_OK_MARKER), newest_ts(SYNC_FAIL_MARKER)) {
        // ISO-8601 timestamps compare chronologically as strings.
        (Some(ok), Some(fail)) if fail > ok => SyncReport::FailingSince(fail),
        (Some(ok), _) => SyncReport::LastSuccess(ok),
        (None, Some(fail)) => SyncReport::FailingSince(fail),
        (None, None) => SyncReport::NoEvents,
    }
}

/// Directory holding MenteDB credentials and state (`~/.mentedb`).
fn mentedb_dir() -> Option<std::path::PathBuf> {
    Some(std::path::PathBuf::from(home_dir()?).join(".mentedb"))
}

/// Load cloud credentials: MENTEDB_API_KEY env var first, then the ACTIVE
/// account from ~/.mentedb/cloud.json. Returns (api_url, token).
///
/// The env var must win because plugin installs (the Claude marketplace
/// plugin) carry the key as environment only and never run `login`; hooks
/// and the stdio server have to authenticate exactly like the plugin's
/// bundled .mcp.json server does, or they silently fail open while the MCP
/// tools work.
///
/// The legacy single-key file shape is migrated on read (see
/// `config::AccountsConfig`), so pre-existing single-key installs keep working.
/// Also checks the MENTEDB_API_URL env var as an override for the API URL.
fn load_cloud_credentials() -> Option<(String, String)> {
    let env_url = || {
        std::env::var("MENTEDB_API_URL")
            .ok()
            .filter(|s| !s.is_empty())
    };

    if let Ok(key) = std::env::var("MENTEDB_API_KEY")
        && !key.is_empty()
    {
        let api_url = env_url().unwrap_or_else(|| config::DEFAULT_CLOUD_URL.to_string());
        return Some((api_url, key));
    }

    let dir = mentedb_dir()?;
    let config = config::load_accounts(&dir).ok()?;
    let (_, account) = config.active_account()?;
    if account.api_key.is_empty() {
        return None;
    }

    // MENTEDB_API_URL env var takes precedence over the account's cloud_url.
    let api_url = env_url()
        .or_else(|| account.cloud_url.clone())
        .unwrap_or_else(|| config::DEFAULT_CLOUD_URL.to_string());

    Some((api_url, account.api_key.clone()))
}

/// Write a credentials file created with 0600 from the first byte, instead
/// of writing world-readable and tightening afterwards.
fn write_secret_file(path: &std::path::Path, contents: &str) -> anyhow::Result<()> {
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        f.write_all(contents.as_bytes())?;
        // mode() only applies on create; correct pre-existing files too.
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, contents)?;
    }
    Ok(())
}

/// End-to-end pipeline diagnosis for an account: answers "is memory actually
/// working?" in one command. Exits 1 when it is not.
async fn check_account(report: &mut install::Report, data_dir: &Path) {
    let npx = claude_code::NPX;
    match load_cloud_credentials() {
        Some((api_url, token)) => {
            let me = reqwest::Client::new()
                .get(format!("{api_url}/api/me"))
                .header("Authorization", format!("Bearer {token}"))
                .timeout(std::time::Duration::from_secs(10))
                .send()
                .await;
            match me {
                Ok(resp) if resp.status().is_success() => {
                    let me: serde_json::Value = resp.json().await.unwrap_or_default();
                    let email = me.get("email").and_then(|v| v.as_str()).unwrap_or("?");
                    let plan = me.get("plan").and_then(|v| v.as_str()).unwrap_or("?");
                    report.ok(&format!("Signed in as {email} (plan: {plan})"));
                }
                Ok(resp) if matches!(resp.status().as_u16(), 401 | 403) => {
                    report.fail(&format!(
                        "Your sign in is no longer valid. To sign in again: {npx} login"
                    ));
                }
                Ok(resp) => report.fail(&format!(
                    "MenteDB Cloud answered with an error (HTTP {}). Try again in a while",
                    resp.status().as_u16()
                )),
                Err(_) => report.fail(&format!(
                    "MenteDB Cloud cannot be reached ({api_url}). Check your connection. What you \
                     say is kept and sent later"
                )),
            }
        }
        None => report.fail(&format!(
            "Nobody is signed in, so your account is not used. To sign in: {npx} login"
        )),
    }
    match last_hook_activity(data_dir) {
        Some(secs) => report.ok(&format!("Last hook activity: {}m ago", secs / 60)),
        None => report.info("No hook activity yet. Hooks run in sessions started after setup."),
    }
    match hook::spool::depth(data_dir) {
        0 => report.ok("Queue: 0 waiting"),
        n => report.info(&format!("Queue: {n} waiting, sent with the next message")),
    }

    let log_path = data_dir.join(format!("mentedb-hook.log.{}", chrono_free_today()));
    let warns: Vec<String> = std::fs::read_to_string(&log_path)
        .map(|raw| {
            raw.lines()
                .filter(|l| l.contains("WARN") || l.contains("ERROR"))
                .rev()
                .take(3)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    if !warns.is_empty() {
        report.info(&format!(
            "Recent hook errors ({}):",
            clients::tilde(&log_path)
        ));
        for w in warns.iter().rev() {
            let trimmed: String = w.chars().take(160).collect();
            println!("           {trimmed}");
        }
    }
}

/// Seconds since a hook last ran.
fn last_hook_activity(state_dir: &Path) -> Option<u64> {
    std::fs::read_dir(state_dir.join("hook_sessions"))
        .ok()?
        .flatten()
        .filter_map(|e| e.metadata().ok()?.modified().ok())
        .max()
        .map(|t| t.elapsed().map_or(0, |d| d.as_secs()))
}

/// Today's UTC date: the tracing_appender daily logs use this suffix.
fn chrono_free_today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    utc_date(secs)
}

/// Seconds since the epoch as YYYY-MM-DD, without pulling in a date crate.
fn utc_date(secs: u64) -> String {
    let days = secs / 86_400;
    // Civil-from-days (Howard Hinnant's algorithm), valid for the era we run in.
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

/// Store one memory in the cloud. A reminder that is closed here is closed
/// there too, or it would come up again.
#[cfg(feature = "local")]
async fn push_memory(
    client: &cloud_client::CloudClient,
    args: serde_json::Value,
    reminder_state: Option<&str>,
) -> Result<(), String> {
    let call = async |name: &str, args| {
        let answer = client.call_tool(name, args).await?;
        let text = answer.content.into_iter().next().map(|c| c.text);
        let text = text.unwrap_or_default();
        if answer.is_error {
            return Err(text);
        }
        Ok(text)
    };
    let stored = call("store_memory", args).await?;
    let Some(state @ ("done" | "cancelled")) = reminder_state else {
        return Ok(());
    };
    let stored: serde_json::Value = serde_json::from_str(&stored).unwrap_or_default();
    let id = stored["memory_id"]
        .as_str()
        .ok_or("the cloud did not name the reminder it stored")?;
    call(
        "update_reminder",
        serde_json::json!({ "id": id, "state": state }),
    )
    .await?;
    Ok(())
}

/// Push every memory in the local database up to MenteDB Cloud, so a user
/// who started local and later logs in keeps their history. Idempotent via
/// a ledger of already-pushed memory IDs.
#[cfg(feature = "local")]
async fn run_sync(data_dir: &std::path::Path) -> anyhow::Result<()> {
    let Some((api_url, token)) = load_cloud_credentials() else {
        anyhow::bail!("Not logged in. Run `mentedb-mcp login` first, then `mentedb-mcp sync`.");
    };

    println!("\nSyncing local memories to MenteDB Cloud...\n");

    let wait = daemon_client::Wait::command();
    let daemon = daemon_client::LocalDaemonClient::connect_or_spawn(data_dir, wait).await?;
    let export = daemon.post("/v1/export", serde_json::json!({})).await?;
    let memories = export
        .get("memories")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    if memories.is_empty() {
        println!("  Local database has no memories to sync.");
        return Ok(());
    }

    let ledger_path = data_dir.join("sync_state.json");
    let mut pushed: std::collections::HashSet<String> = std::fs::read_to_string(&ledger_path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default();

    let client = cloud_client::CloudClient::new(api_url, token);
    let total = memories.len();
    let mut sent = 0usize;
    let mut skipped = 0usize;
    let mut failed = 0usize;

    for m in &memories {
        let id = m
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
        if id.is_empty() || content.is_empty() || pushed.contains(&id) {
            skipped += 1;
            continue;
        }
        let mut tags: Vec<String> = m
            .get("tags")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|t| t.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        tags.push("synced-from-local".to_string());

        let mut args = serde_json::json!({
            "content": content,
            "memory_type": m.get("memory_type").and_then(|v| v.as_str()).unwrap_or("episodic"),
            "tags": tags,
        });
        for field in ["date", "situations", "said_by", "status", "remind"] {
            if let Some(value) = m.get(field).filter(|v| !v.is_null()) {
                args[field] = value.clone();
            }
        }
        match push_memory(&client, args, m["reminder_state"].as_str()).await {
            Ok(()) => {
                pushed.insert(id);
                sent += 1;
                if sent.is_multiple_of(25) {
                    println!("  {sent}/{total} pushed...");
                    std::fs::write(&ledger_path, serde_json::to_string(&pushed)?).ok();
                }
            }
            Err(e) => {
                failed += 1;
                if failed <= 3 {
                    eprintln!("  [warn] failed to push {id}: {e}");
                }
            }
        }
    }
    std::fs::write(&ledger_path, serde_json::to_string(&pushed)?)?;

    println!("\n  Done: {sent} pushed, {skipped} already synced or empty, {failed} failed.");
    if failed > 0 {
        println!("  Re-run `mentedb-mcp sync` to retry failures.");
    }
    Ok(())
}

/// Memory is set up to stay here, so sending it out has to be said out loud:
/// at the question, or without a terminal with the flag.
#[cfg(feature = "local")]
fn agreed_to_send() -> anyhow::Result<bool> {
    use std::io::{IsTerminal, Write};
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        anyhow::bail!(
            "Memory is set up to stay on this computer, so nothing was sent. To send every memory \
             to your account: {} sync --to-cloud",
            claude_code::NPX
        );
    }
    print!(
        "Memory is set up to stay on this computer. This sends a copy of every memory to your \
         account. Continue? [y/N] "
    );
    std::io::stdout().flush()?;
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    Ok(["y", "yes"].contains(&line.trim().to_lowercase().as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_report_no_events_without_logs() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(sync_report(dir.path()), SyncReport::NoEvents);
        // A log with neither marker also reports no events.
        std::fs::write(
            dir.path().join("mentedb-hook.log.2026-07-22"),
            "2026-07-22T09:00:00.000000Z  INFO hook started\n",
        )
        .unwrap();
        assert_eq!(sync_report(dir.path()), SyncReport::NoEvents);
    }

    #[test]
    fn sync_report_success_when_flush_is_newest() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("mentedb-hook.log.2026-07-22"),
            concat!(
                "2026-07-22T09:00:00.000000Z  WARN store_note failed, spooling for retry\n",
                "2026-07-22T11:00:00.000000Z  INFO offline spool fully flushed\n",
            ),
        )
        .unwrap();
        assert_eq!(
            sync_report(dir.path()),
            SyncReport::LastSuccess("2026-07-22T11:00:00.000000Z".to_string())
        );
    }

    #[test]
    fn sync_report_reads_newest_log_and_reports_failure() {
        let dir = tempfile::tempdir().unwrap();
        // An older file reports success; only the newest file may be read.
        std::fs::write(
            dir.path().join("mentedb-hook.log.2026-07-20"),
            "2026-07-20T10:00:00.000000Z  INFO offline spool fully flushed\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("mentedb-hook.log.2026-07-22"),
            concat!(
                "2026-07-22T09:00:00.000000Z  INFO offline spool fully flushed\n",
                "2026-07-22T11:00:00.000000Z  WARN store_note failed, spooling for retry\n",
            ),
        )
        .unwrap();
        assert_eq!(
            sync_report(dir.path()),
            SyncReport::FailingSince("2026-07-22T11:00:00.000000Z".to_string())
        );
    }
}

#[cfg(test)]
mod sign_in_tests {
    use super::*;

    #[test]
    fn the_link_carries_the_hash_of_a_fresh_secret() {
        use sha2::Digest;
        let (verifier, challenge) = sign_in_proof();
        assert_eq!((verifier.len(), challenge.len()), (64, 43));
        assert_ne!(verifier, sign_in_proof().0);
        use base64::Engine;
        let back = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .decode(challenge)
            .unwrap();
        assert_eq!(back, sha2::Sha256::digest(verifier).to_vec());
    }

    #[test]
    fn a_key_never_travels_in_the_clear() {
        for ok in [
            "https://api.mentedb.com",
            "http://127.0.0.1:80",
            "http://localhost:9",
        ] {
            assert!(travels_safely(ok), "{ok}");
        }
        for no in [
            "http://api.mentedb.com",
            "http://127.0.0.1.example.com",
            "nonsense",
        ] {
            assert!(!travels_safely(no), "{no}");
        }
    }
}
