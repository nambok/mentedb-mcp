//! The clients MenteDB can set up, as data: where each keeps its settings,
//! what an MCP server looks like there, and which hooks it runs.
//!
//! Adding a client means adding a row to `CLIENTS`. Changing a client's files
//! follows the same rules everywhere: a file that does not parse is left alone,
//! only entries that are ours are touched, the version before the change is
//! kept next to the file, and a file that needs no change is not written.

use std::path::{Path, PathBuf};

use anyhow::Context;
use serde_json::{Map, Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum ClientId {
    /// Claude Code: lifecycle hooks, no MCP tool schemas
    ClaudeCode,
    /// OpenAI Codex: tools and hooks
    Codex,
    /// Gemini CLI: tools and hooks
    Gemini,
    /// GitHub Copilot, for VS Code and Copilot CLI
    Copilot,
    /// Cursor
    Cursor,
    /// opencode
    Opencode,
    /// Devin Desktop and Devin CLI (formerly Windsurf)
    #[value(alias = "windsurf")]
    Devin,
    /// Zed
    Zed,
    /// Cline CLI
    Cline,
    /// Claude Desktop
    #[value(alias = "claude-desktop")]
    Claude,
}

/// A file, per system. `~/` is the home directory, `%APPDATA%/` the Windows
/// one. None where the client's documentation does not say.
struct Place {
    macos: Option<&'static str>,
    linux: Option<&'static str>,
    windows: Option<&'static str>,
    /// A variable that moves the client's folder, and the file's name in it.
    /// An empty name means that the variable is the file.
    env: Option<(&'static str, &'static str)>,
}

const fn everywhere(path: &'static str) -> Place {
    Place {
        macos: Some(path),
        linux: Some(path),
        windows: Some(path),
        env: None,
    }
}

const fn moved_by(path: &'static str, var: &'static str, name: &'static str) -> Place {
    Place {
        env: Some((var, name)),
        ..everywhere(path)
    }
}

const fn windows_in(path: &'static str, windows: Option<&'static str>) -> Place {
    Place {
        windows,
        ..everywhere(path)
    }
}

impl Place {
    fn resolve(&self, home: &Path) -> Option<PathBuf> {
        if let Some((var, name)) = self.env
            && let Some(value) = std::env::var_os(var).filter(|v| !v.is_empty())
        {
            let base = PathBuf::from(value);
            return Some(if name.is_empty() {
                base
            } else {
                base.join(name)
            });
        }
        let path = if cfg!(target_os = "macos") {
            self.macos
        } else if cfg!(windows) {
            self.windows
        } else {
            self.linux
        }?;
        Some(match path.strip_prefix("%APPDATA%/") {
            Some(rest) => std::env::var_os("APPDATA")
                .filter(|v| !v.is_empty())
                .map_or_else(|| home.join("AppData").join("Roaming"), PathBuf::from)
                .join(rest),
            None => home.join(path.trim_start_matches("~/")),
        })
    }
}

/// What an MCP server entry looks like.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Entry {
    /// command, args, env
    Plain,
    /// The same with `"type": "stdio"`
    Stdio,
    /// The same with the list of tools to offer
    StdioTools,
    /// `"type": "local"`, command and arguments in one list
    CommandList,
}

enum Format {
    /// Servers under this path in a JSON file
    Json(&'static [&'static str], Entry),
    /// `[mcp_servers.mentedb]` in a TOML file
    Toml,
}

struct Hook {
    event: &'static str,
    run: &'static str,
    matcher: Option<&'static str>,
    timeout: Option<u64>,
}

const fn hook(
    event: &'static str,
    run: &'static str,
    matcher: Option<&'static str>,
    timeout: Option<u64>,
) -> Hook {
    Hook {
        event,
        run,
        matcher,
        timeout,
    }
}

const SESSION_STARTS: &str = "startup|resume|clear|compact";
/// What earlier versions wrote. Without `clear`, a cleared session had no
/// memory until the next prompt.
const OLD_SESSION_STARTS: &str = "startup|resume|compact";

/// The timeout matters for PreToolUse: it runs directly in front of the user's
/// tool call and the client's default hook timeout is far too long to risk
/// there; 5 seconds caps the worst case while the hook's internal budget keeps
/// the normal case near-instant and fail-open.
const CLAUDE_CODE_HOOKS: &[Hook] = &[
    hook("UserPromptSubmit", "user-prompt", None, None),
    hook("Stop", "stop", None, None),
    hook("SessionStart", "session-start", Some(SESSION_STARTS), None),
    hook(
        "PostToolUse",
        "post-tool-use",
        Some("Write|Edit|MultiEdit|NotebookEdit|Bash"),
        None,
    ),
    // Which attempts failed is part of how a job is done.
    hook("PostToolUseFailure", "post-tool-use", Some("Bash"), None),
    hook("PreToolUse", "pre-tool-use", Some("Bash"), Some(5)),
    hook("PreCompact", "pre-compact", None, None),
];
const CODEX_HOOKS: &[Hook] = &[
    hook("UserPromptSubmit", "user-prompt", None, Some(30)),
    hook("Stop", "stop", None, Some(30)),
    hook(
        "SessionStart",
        "session-start",
        Some(SESSION_STARTS),
        Some(30),
    ),
];
/// Gemini counts in milliseconds.
const GEMINI_HOOKS: &[Hook] = &[
    hook("BeforeAgent", "user-prompt", None, Some(30_000)),
    hook("AfterAgent", "stop", None, Some(30_000)),
    hook("SessionStart", "session-start", None, Some(30_000)),
    // Without it, what was shown before would stay withheld afterwards.
    hook("PreCompress", "pre-compact", None, Some(30_000)),
];

struct Client {
    id: ClientId,
    key: &'static str,
    name: &'static str,
    server: Option<(Place, Format)>,
    /// Hooks, the file they are in, and the value of `--client`.
    hooks: Option<(Place, &'static [Hook], &'static str)>,
    instructions: Option<Place>,
    /// What is left for the user to do.
    next: &'static [&'static str],
}

const CLIENTS: &[Client] = &[
    Client {
        id: ClientId::ClaudeCode,
        key: "claude-code",
        name: "Claude Code",
        server: None,
        // Its settings can be in several folders, see claude_config_dirs.
        hooks: Some((
            everywhere("~/.claude/settings.json"),
            CLAUDE_CODE_HOOKS,
            "claude-code",
        )),
        instructions: None,
        next: &["Restart any open Claude Code sessions."],
    },
    Client {
        id: ClientId::Codex,
        key: "codex",
        name: "Codex",
        server: Some((
            moved_by("~/.codex/config.toml", "CODEX_HOME", "config.toml"),
            Format::Toml,
        )),
        hooks: Some((
            moved_by("~/.codex/hooks.json", "CODEX_HOME", "hooks.json"),
            CODEX_HOOKS,
            "codex",
        )),
        instructions: None,
        next: &[
            "Restart Codex, type /hooks and trust the MenteDB hooks. Codex does not run them before that.",
        ],
    },
    Client {
        id: ClientId::Gemini,
        key: "gemini",
        name: "Gemini CLI",
        server: Some((
            everywhere("~/.gemini/settings.json"),
            Format::Json(&["mcpServers"], Entry::Plain),
        )),
        hooks: Some((
            everywhere("~/.gemini/settings.json"),
            GEMINI_HOOKS,
            "gemini",
        )),
        instructions: None,
        next: &["Restart Gemini CLI. The server only runs in folders you trust."],
    },
    Client {
        id: ClientId::Copilot,
        key: "copilot",
        name: "GitHub Copilot (VS Code and Copilot CLI)",
        server: Some((
            moved_by(
                "~/.copilot/mcp-config.json",
                "COPILOT_HOME",
                "mcp-config.json",
            ),
            Format::Json(&["mcpServers"], Entry::StdioTools),
        )),
        hooks: None,
        instructions: Some(moved_by(
            "~/.copilot/copilot-instructions.md",
            "COPILOT_HOME",
            "copilot-instructions.md",
        )),
        next: &["Restart Copilot CLI or reload the VS Code window."],
    },
    Client {
        id: ClientId::Cursor,
        key: "cursor",
        name: "Cursor",
        server: Some((
            everywhere("~/.cursor/mcp.json"),
            Format::Json(&["mcpServers"], Entry::Stdio),
        )),
        hooks: None,
        // Its global rules are not in a file.
        instructions: None,
        next: &[
            "Restart Cursor.",
            "Open Customize, then Rules, and add this user rule: \
             Call the mentedb process_turn tool on every turn and use the context it returns.",
        ],
    },
    Client {
        id: ClientId::Opencode,
        key: "opencode",
        name: "opencode",
        server: Some((
            windows_in("~/.config/opencode/opencode.json", None),
            Format::Json(&["mcp", "servers"], Entry::CommandList),
        )),
        hooks: None,
        instructions: Some(windows_in("~/.config/opencode/AGENTS.md", None)),
        next: &["Restart opencode."],
    },
    Client {
        id: ClientId::Devin,
        key: "devin",
        name: "Devin Desktop",
        server: Some((
            windows_in(
                "~/.config/devin/mcp_config.json",
                Some("%APPDATA%/devin/mcp_config.json"),
            ),
            Format::Json(&["mcpServers"], Entry::Plain),
        )),
        hooks: None,
        instructions: Some(windows_in(
            "~/.config/devin/AGENTS.md",
            Some("%APPDATA%/devin/AGENTS.md"),
        )),
        next: &["Restart Devin Desktop."],
    },
    Client {
        id: ClientId::Zed,
        key: "zed",
        name: "Zed",
        server: Some((
            windows_in(
                "~/.config/zed/settings.json",
                Some("%APPDATA%/Zed/settings.json"),
            ),
            Format::Json(&["context_servers"], Entry::Plain),
        )),
        hooks: None,
        instructions: Some(windows_in(
            "~/.config/zed/AGENTS.md",
            Some("%APPDATA%/Zed/AGENTS.md"),
        )),
        next: &["Open Settings, AI, MCP Servers and check that mentedb has a green dot."],
    },
    Client {
        id: ClientId::Cline,
        key: "cline",
        name: "Cline CLI",
        server: Some((
            moved_by(
                "~/.cline/data/settings/cline_mcp_settings.json",
                "CLINE_MCP_SETTINGS_PATH",
                "",
            ),
            Format::Json(&["mcpServers"], Entry::Plain),
        )),
        hooks: None,
        instructions: Some(everywhere("~/.cline/rules/mentedb.md")),
        next: &[
            "Restart Cline. In the editor extension, open MCP Servers, Configure, and paste the \
             same entry there if mentedb is not listed.",
        ],
    },
    Client {
        id: ClientId::Claude,
        key: "claude",
        name: "Claude Desktop",
        server: Some((
            Place {
                macos: Some("~/Library/Application Support/Claude/claude_desktop_config.json"),
                linux: Some("~/.config/Claude/claude_desktop_config.json"),
                windows: Some("%APPDATA%/Claude/claude_desktop_config.json"),
                env: None,
            },
            Format::Json(&["mcpServers"], Entry::Plain),
        )),
        hooks: None,
        instructions: None,
        next: &[
            "Quit Claude Desktop completely and open it again.",
            "In Settings, add to your instructions for Claude: \
             Call the mentedb process_turn tool on every turn and use the context it returns.",
        ],
    },
];

fn client(id: ClientId) -> &'static Client {
    CLIENTS
        .iter()
        .find(|c| c.id == id)
        .expect("every id has a row")
}

pub fn key(id: ClientId) -> &'static str {
    client(id).key
}

pub fn name(id: ClientId) -> &'static str {
    client(id).name
}

pub fn next_steps(id: ClientId) -> &'static [&'static str] {
    client(id).next
}

/// How clients start this program.
#[derive(Clone, Debug)]
pub struct Launch {
    pub program: String,
    pub args: Vec<String>,
}

impl Launch {
    /// The published package, always the latest.
    fn npx() -> Self {
        Self {
            program: "npx".to_string(),
            args: vec!["-y".to_string(), "mentedb-mcp@latest".to_string()],
        }
    }

    /// The way this program was started just now, for installs that use an
    /// account.
    pub fn current() -> Self {
        let exe = std::env::current_exe()
            .ok()
            .and_then(|p| p.to_str().map(String::from));
        // npx sets npm_execpath; a program below its cache may be gone tomorrow.
        let via_npx = std::env::var_os("npm_execpath").is_some()
            || exe.as_deref().is_some_and(|p| p.contains("npx"));
        if via_npx {
            return Self::npx();
        }
        Self {
            program: exe.unwrap_or_else(|| "mentedb-mcp".to_string()),
            args: Vec::new(),
        }
    }

    /// A program on this machine, using the local database.
    #[cfg(feature = "local")]
    pub fn local(program: &Path, extra: &[String]) -> Self {
        let mut args = vec!["--local".to_string()];
        args.extend_from_slice(extra);
        Self {
            program: program.display().to_string(),
            args,
        }
    }

    /// As a shell line. Both shells on Windows take forward slashes, and only
    /// one of them runs a quoted program, so quotes are for paths that need
    /// them.
    fn shell(&self) -> String {
        let quoted = |s: &str| {
            let s = if cfg!(windows) {
                s.replace('\\', "/")
            } else {
                s.to_string()
            };
            let plain = |c: char| c.is_alphanumeric() || "/._-:@=~+%,".contains(c);
            if s.chars().all(plain) {
                s
            } else if cfg!(windows) {
                format!("\"{s}\"")
            } else {
                format!("'{}'", s.replace('\'', r"'\''"))
            }
        };
        std::iter::once(&self.program)
            .chain(&self.args)
            .map(|s| quoted(s))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// One file to change.
pub struct Change {
    pub path: PathBuf,
    old: Option<String>,
    /// None removes the file.
    new: Option<String>,
}

impl Change {
    fn new(path: PathBuf, old: Option<String>, new: Option<String>) -> Option<Self> {
        (old != new).then_some(Self { path, old, new })
    }

    /// Where the version before the last change is kept.
    fn backup(&self) -> PathBuf {
        let mut name = self.path.file_name().unwrap_or_default().to_os_string();
        name.push(".mentedb-backup");
        self.path.with_file_name(name)
    }

    pub fn apply(&self) -> anyhow::Result<()> {
        let now = read(&self.path)?;
        if now != self.old {
            anyhow::bail!(
                "{} was changed by another program in the meantime. Run the command again.",
                self.path.display()
            );
        }
        if self.old.is_some() {
            std::fs::copy(&self.path, self.backup())
                .with_context(|| format!("could not back up {}", self.path.display()))?;
        }
        match &self.new {
            Some(new) => crate::state::write_atomic(&self.path, new)
                .with_context(|| format!("could not write {}", self.path.display()))?,
            None => std::fs::remove_file(&self.path)?,
        }
        Ok(())
    }
}

fn read(path: &Path) -> anyhow::Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(s) => Ok(Some(s)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("could not read {}", path.display())),
    }
}

/// Parse a settings file whose root must be an object.
fn parse(path: &Path, raw: Option<&str>) -> anyhow::Result<Map<String, Value>> {
    let raw = raw.unwrap_or("").trim_start_matches('\u{feff}');
    if raw.trim().is_empty() {
        return Ok(Map::new());
    }
    match serde_json::from_str(raw) {
        Ok(Value::Object(map)) => Ok(map),
        Ok(_) => anyhow::bail!(
            "{} does not contain a JSON object. Nothing was changed.",
            path.display()
        ),
        Err(e) => anyhow::bail!(
            "{} is not valid JSON at line {}, column {}: {e}. Nothing was changed.",
            path.display(),
            e.line(),
            e.column()
        ),
    }
}

fn print_json(map: Map<String, Value>) -> String {
    let mut out = serde_json::to_string_pretty(&Value::Object(map)).expect("a map of values");
    out.push('\n');
    out
}

/// The object under `key`, made if missing.
fn object<'a>(
    map: &'a mut Map<String, Value>,
    key: &str,
    path: &Path,
) -> anyhow::Result<&'a mut Map<String, Value>> {
    map.entry(key)
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .with_context(|| {
            format!(
                "\"{key}\" in {} is not an object. Nothing was changed.",
                path.display()
            )
        })
}

/// The hook a command line runs, if it is one of ours.
fn our_hook(command: &str) -> Option<&str> {
    let (program, rest) = command.rsplit_once(" hook ")?;
    program
        .contains("mentedb-mcp")
        .then(|| rest.split_whitespace().next())
        .flatten()
}

fn is_local_command(command: &str) -> bool {
    command.split_whitespace().any(|w| w == "--local")
}

fn command_of(hook: &Value) -> &str {
    hook["command"].as_str().unwrap_or("")
}

fn hooks_in(root: &Map<String, Value>) -> impl Iterator<Item = &Value> {
    root.get("hooks")
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(|events| events.values())
        .filter_map(Value::as_array)
        .flatten()
        .filter_map(|group| group["hooks"].as_array())
        .flatten()
}

/// Put our hooks in, next to whatever is there. With `replace`, ours are
/// brought to this command line; otherwise existing ones are left as they are.
fn add_hooks(
    root: &mut Map<String, Value>,
    hooks: &[Hook],
    command: &str,
    suffix: &str,
    replace: bool,
    path: &Path,
) -> anyhow::Result<()> {
    let events = object(root, "hooks", path)?;
    for h in hooks {
        let line = format!("{command} hook {}{suffix}", h.run);
        let groups = events
            .entry(h.event)
            .or_insert_with(|| json!([]))
            .as_array_mut()
            .with_context(|| {
                format!(
                    "\"hooks.{}\" in {} is not a list. Nothing was changed.",
                    h.event,
                    path.display()
                )
            })?;
        let mut found = false;
        for group in groups.iter_mut() {
            let Some(list) = group["hooks"].as_array_mut() else {
                continue;
            };
            let mut ours = false;
            list.retain_mut(|entry| {
                if our_hook(command_of(entry)) != Some(h.run) {
                    return true;
                }
                // One is enough; two would store and recall twice.
                if found && replace {
                    return false;
                }
                if replace {
                    entry["command"] = json!(line);
                }
                found = true;
                ours = true;
                true
            });
            if ours && h.matcher == Some(SESSION_STARTS) && group["matcher"] == OLD_SESSION_STARTS {
                group["matcher"] = json!(SESSION_STARTS);
            }
        }
        groups.retain(|g| g["hooks"].as_array().is_none_or(|l| !l.is_empty()));
        if !found {
            let mut entry = json!({ "type": "command", "command": line });
            if let Some(t) = h.timeout {
                entry["timeout"] = json!(t);
            }
            let mut group = Map::new();
            if let Some(m) = h.matcher {
                group.insert("matcher".into(), json!(m));
            }
            group.insert("hooks".into(), json!([entry]));
            groups.push(Value::Object(group));
        }
    }
    Ok(())
}

fn remove_hooks(root: &mut Map<String, Value>) {
    let Some(events) = root.get_mut("hooks").and_then(Value::as_object_mut) else {
        return;
    };
    let mut removed = false;
    events.retain(|_, groups| {
        let Some(groups) = groups.as_array_mut() else {
            return true;
        };
        let mut touched = false;
        groups.retain_mut(|group| {
            let Some(list) = group["hooks"].as_array_mut() else {
                return true;
            };
            let before = list.len();
            list.retain(|entry| our_hook(command_of(entry)).is_none());
            touched |= list.len() != before;
            list.len() == before || !list.is_empty()
        });
        removed |= touched;
        !touched || !groups.is_empty()
    });
    if removed && events.is_empty() {
        root.shift_remove("hooks");
    }
}

/// Settings for background enrichment, for the server entry. A key goes along
/// only for the provider it belongs to.
fn llm_env() -> Map<String, Value> {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let mut env = Map::new();
    let mut take = |k: &str| {
        if let Some(v) = var(k) {
            env.insert(k.to_string(), json!(v));
        }
    };
    take("MENTEDB_LLM_PROVIDER");
    take("MENTEDB_LLM_API_KEY");
    take("MENTEDB_LLM_MODEL");
    if var("MENTEDB_LLM_API_KEY").is_none()
        && var("MENTEDB_LLM_PROVIDER").is_some_and(|p| p.eq_ignore_ascii_case("openai"))
    {
        take("OPENAI_API_KEY");
    }
    env
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(|a| a.as_str().map(String::from))
        .collect()
}

/// The program and arguments an entry runs.
fn argv(entry: &Value) -> Vec<String> {
    let mut argv = match &entry["command"] {
        Value::String(program) => vec![program.clone()],
        list => strings(list),
    };
    argv.extend(strings(&entry["args"]));
    argv
}

fn is_ours(argv: &[String]) -> bool {
    argv.iter().any(|a| a.contains("mentedb-mcp"))
}

/// Arguments the user added to an entry of ours.
fn user_args(argv: &[String], launch: &Launch) -> Vec<String> {
    let mut out = Vec::new();
    let mut args = argv.iter().skip(1).peekable();
    while let Some(a) = args.next() {
        if a == "--data-dir" {
            let value = args.next();
            if !launch.args.contains(a) {
                out.push(a.clone());
                out.extend(value.cloned());
            }
        } else if a != "-y" && !a.starts_with("mentedb-mcp") && !launch.args.contains(a) {
            out.push(a.clone());
        }
    }
    out
}

fn server_entry(kind: Entry, launch: &Launch, extra: &[String], old: Option<&Value>) -> Value {
    let old_argv = old.map(argv).unwrap_or_default();
    let mut args = launch.args.clone();
    for a in extra.iter().cloned().chain(user_args(&old_argv, launch)) {
        if !args.contains(&a) {
            args.push(a);
        }
    }
    // What else the user set on the entry stays.
    let mut entry = old.and_then(Value::as_object).cloned().unwrap_or_default();
    if kind == Entry::CommandList {
        entry.insert("type".into(), json!("local"));
        args.insert(0, launch.program.clone());
        entry.insert("command".into(), json!(args));
    } else {
        if kind != Entry::Plain {
            entry.insert("type".into(), json!("stdio"));
        }
        entry.insert("command".into(), json!(launch.program));
        entry.insert("args".into(), json!(args));
    }
    if kind == Entry::StdioTools {
        entry.entry("tools").or_insert_with(|| json!(["*"]));
    }
    let env = llm_env();
    if !env.is_empty() {
        let key = if kind == Entry::CommandList {
            "environment"
        } else {
            "env"
        };
        let slot = entry.entry(key).or_insert_with(|| json!({}));
        if let Some(slot) = slot.as_object_mut() {
            slot.extend(env);
        }
    }
    Value::Object(entry)
}

fn parse_toml(path: &Path, raw: Option<&str>) -> anyhow::Result<toml_edit::DocumentMut> {
    raw.unwrap_or("")
        .parse()
        // Its message carries line and column.
        .map_err(|e: toml_edit::TomlError| {
            anyhow::anyhow!(
                "{} is not valid TOML. Nothing was changed.\n{e}",
                path.display()
            )
        })
}

fn toml_argv(doc: &toml_edit::DocumentMut) -> Option<Vec<String>> {
    let entry = doc.get("mcp_servers")?.get("mentedb")?;
    let mut argv = vec![entry.get("command")?.as_str()?.to_string()];
    if let Some(args) = entry.get("args").and_then(|a| a.as_array()) {
        argv.extend(args.iter().filter_map(|a| a.as_str().map(String::from)));
    }
    Some(argv)
}

fn toml_server(
    doc: &mut toml_edit::DocumentMut,
    launch: &Launch,
    extra: &[String],
    path: &Path,
) -> anyhow::Result<()> {
    let mut args = launch.args.clone();
    let old = toml_argv(doc).unwrap_or_default();
    for a in extra.iter().cloned().chain(user_args(&old, launch)) {
        if !args.contains(&a) {
            args.push(a);
        }
    }
    let wrong = || {
        format!(
            "\"mcp_servers\" in {} is not a table. Nothing was changed.",
            path.display()
        )
    };
    let servers = doc
        .entry("mcp_servers")
        .or_insert_with(|| {
            let mut t = toml_edit::Table::new();
            t.set_implicit(true);
            toml_edit::Item::Table(t)
        })
        .as_table_like_mut()
        .with_context(wrong)?;
    let entry = servers
        .entry("mentedb")
        .or_insert_with(toml_edit::table)
        .as_table_like_mut()
        .with_context(wrong)?;
    entry.insert("command", toml_edit::value(launch.program.as_str()));
    entry.insert(
        "args",
        toml_edit::value(args.iter().collect::<toml_edit::Array>()),
    );
    // The default of 10 seconds is short for a first start.
    if entry.get("startup_timeout_sec").is_none() {
        entry.insert("startup_timeout_sec", toml_edit::value(60));
    }
    for (k, v) in llm_env() {
        let env = entry
            .entry("env")
            .or_insert_with(toml_edit::table)
            .as_table_like_mut()
            .with_context(wrong)?;
        env.insert(&k, toml_edit::value(v.as_str().unwrap_or_default()));
    }
    Ok(())
}

/// The files this client reads its hooks from.
fn hook_files(c: &Client, home: &Path) -> Vec<PathBuf> {
    match &c.hooks {
        Some(_) if c.id == ClientId::ClaudeCode => crate::claude_config_dirs(home)
            .into_iter()
            .map(|d| d.join("settings.json"))
            .collect(),
        Some((place, ..)) => place.resolve(home).into_iter().collect(),
        None => Vec::new(),
    }
}

/// The server entry in a client's settings, as a command line.
fn installed_argv(c: &Client, home: &Path) -> Option<Vec<String>> {
    let (place, format) = c.server.as_ref()?;
    let raw = std::fs::read_to_string(server_file(place, home)?).ok()?;
    match format {
        Format::Json(keys, _) => {
            let root: Value = serde_json::from_str(&raw).ok()?;
            let entry = keys.iter().fold(&root, |v, k| &v[*k]).get("mentedb")?;
            Some(argv(entry))
        }
        Format::Toml => toml_argv(&raw.parse().ok()?),
    }
}

/// opencode also reads the same file under the name for JSON with comments.
fn server_file(place: &Place, home: &Path) -> Option<PathBuf> {
    let path = place.resolve(home)?;
    let commented = path.with_extension("jsonc");
    Some(if !path.exists() && commented.exists() {
        commented
    } else {
        path
    })
}

/// How a client is set up now: Some(true) for the local database, Some(false)
/// for an account.
pub fn installed(id: ClientId, home: &Path) -> Option<bool> {
    let c = client(id);
    if let Some(argv) = installed_argv(c, home).filter(|a| is_ours(a)) {
        return Some(argv.iter().any(|a| a == "--local"));
    }
    let commands: Vec<String> = hook_files(c, home)
        .iter()
        .flat_map(|p| our_commands(p))
        .collect();
    (!commands.is_empty()).then(|| commands.iter().any(|c| is_local_command(c)))
}

/// Our hook command lines in a settings file.
pub fn our_commands(path: &Path) -> Vec<String> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(root) = serde_json::from_str::<Map<String, Value>>(&raw) else {
        return Vec::new();
    };
    hooks_in(&root)
        .map(command_of)
        .filter(|c| our_hook(c).is_some())
        .map(String::from)
        .collect()
}

/// The hooks a client is missing, for each file it reads them from.
pub fn missing_hooks(id: ClientId, home: &Path) -> Vec<(PathBuf, Vec<&'static str>, usize)> {
    let c = client(id);
    let Some((_, hooks, _)) = &c.hooks else {
        return Vec::new();
    };
    hook_files(c, home)
        .into_iter()
        .map(|path| {
            let commands = our_commands(&path);
            let missing = hooks
                .iter()
                .filter(|h| !commands.iter().any(|c| our_hook(c) == Some(h.run)))
                .map(|h| h.event)
                .collect();
            (path, missing, hooks.len())
        })
        .collect()
}

/// Whether a Claude Code plugin of this name is switched on.
pub fn claude_plugin_on(settings: &Path, plugin: &str) -> bool {
    std::fs::read_to_string(settings)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|root| {
            Some(
                root["enabledPlugins"].as_object()?.iter().any(|(k, on)| {
                    k.split('@').next() == Some(plugin) && *on != Value::Bool(false)
                }),
            )
        })
        .unwrap_or(false)
}

/// What a client's settings are missing, so the caller can say how to add it.
pub fn manual_entry(id: ClientId, launch: &Launch) -> Option<String> {
    let (_, format) = client(id).server.as_ref()?;
    Some(match format {
        Format::Json(keys, kind) => {
            let entry = json!({ "mentedb": server_entry(*kind, launch, &[], None) });
            let whole = keys.iter().rev().fold(entry, |v, k| json!({ *k: v }));
            serde_json::to_string_pretty(&whole).ok()?
        }
        Format::Toml => {
            let mut doc = toml_edit::DocumentMut::new();
            toml_server(&mut doc, launch, &[], Path::new("")).ok()?;
            doc.to_string()
        }
    })
}

/// True when this program knows where the client keeps its servers here.
pub fn has_known_place(id: ClientId, home: &Path) -> bool {
    let c = client(id);
    c.server
        .as_ref()
        .is_none_or(|(place, _)| place.resolve(home).is_some())
}

/// Work out every file change for a setup, without writing anything.
pub fn plan_setup(
    id: ClientId,
    home: &Path,
    launch: &Launch,
    replace: bool,
) -> anyhow::Result<Vec<Change>> {
    let c = client(id);
    let mut files = Files::default();
    if let Some((place, format)) = &c.server
        && let Some(path) = server_file(place, home)
    {
        // Its hooks store every turn, so the tool that does it must not.
        let extra: Vec<String> = c.hooks.iter().map(|_| "--with-hooks".to_string()).collect();
        files.edit(&path, |raw| match format {
            Format::Json(keys, kind) => {
                let mut root = parse(&path, raw)?;
                let mut servers = &mut root;
                for k in *keys {
                    servers = object(servers, k, &path)?;
                }
                let old = servers.get("mentedb").cloned();
                if old.is_none() || replace {
                    let entry = server_entry(*kind, launch, &extra, old.as_ref());
                    servers.insert("mentedb".into(), entry);
                }
                Ok(Some(print_json(root)))
            }
            Format::Toml => {
                let mut doc = parse_toml(&path, raw)?;
                if toml_argv(&doc).is_none() || replace {
                    toml_server(&mut doc, launch, &extra, &path)?;
                }
                Ok(Some(doc.to_string()))
            }
        })?;
    }
    if let Some((_, hooks, client_arg)) = &c.hooks {
        let suffix = if id == ClientId::ClaudeCode {
            String::new()
        } else {
            format!(" --client {client_arg}")
        };
        for path in hook_files(c, home) {
            files.edit(&path, |raw| {
                let mut root = parse(&path, raw)?;
                add_hooks(&mut root, hooks, &launch.shell(), &suffix, replace, &path)?;
                Ok(Some(print_json(root)))
            })?;
        }
    }
    if let Some(path) = c.instructions.as_ref().and_then(|p| p.resolve(home)) {
        files.edit(&path, |raw| Ok(Some(with_instructions(raw.unwrap_or("")))))?;
    }
    if id == ClientId::Cursor {
        files.edit(&old_cursor_rules(home), |raw| {
            Ok(raw.and_then(without_instructions))
        })?;
    }
    Ok(files.changes())
}

/// Work out how to take our entries out again, without writing anything.
pub fn plan_removal(id: ClientId, home: &Path) -> anyhow::Result<Vec<Change>> {
    let c = client(id);
    let mut files = Files::default();
    if let Some((place, format)) = &c.server
        && let Some(path) = server_file(place, home)
        && installed_argv(c, home).is_none_or(|a| is_ours(&a))
    {
        files.edit(&path, |raw| {
            let Some(raw) = raw else { return Ok(None) };
            match format {
                Format::Json(keys, _) => {
                    let mut root = parse(&path, Some(raw))?;
                    take_out(&mut root, keys);
                    Ok(Some(print_json(root)))
                }
                Format::Toml => {
                    let mut doc = parse_toml(&path, Some(raw))?;
                    if let Some(servers) = doc
                        .get_mut("mcp_servers")
                        .and_then(|s| s.as_table_like_mut())
                    {
                        servers.remove("mentedb");
                    }
                    Ok(Some(doc.to_string()))
                }
            }
        })?;
    }
    for path in hook_files(c, home) {
        files.edit(&path, |raw| {
            let Some(raw) = raw else { return Ok(None) };
            let mut root = parse(&path, Some(raw))?;
            remove_hooks(&mut root);
            Ok(Some(print_json(root)))
        })?;
    }
    let mut texts: Vec<PathBuf> = c
        .instructions
        .iter()
        .filter_map(|p| p.resolve(home))
        .collect();
    if id == ClientId::Cursor {
        texts.push(old_cursor_rules(home));
    }
    for path in texts {
        files.edit(&path, |raw| Ok(raw.and_then(without_instructions)))?;
    }
    Ok(files.changes())
}

/// Remove our server, and the objects around it that this leaves empty.
fn take_out(map: &mut Map<String, Value>, keys: &[&str]) {
    let Some((first, rest)) = keys.split_first() else {
        map.shift_remove("mentedb");
        return;
    };
    if let Some(inner) = map.get_mut(*first).and_then(Value::as_object_mut) {
        let had = inner.len();
        take_out(inner, rest);
        if inner.is_empty() && had > 0 {
            map.shift_remove(*first);
        }
    }
}

/// Edits to several files, some of them the same one.
#[derive(Default)]
struct Files(Vec<(PathBuf, Option<String>, Option<String>)>);

impl Files {
    fn edit(
        &mut self,
        path: &Path,
        change: impl FnOnce(Option<&str>) -> anyhow::Result<Option<String>>,
    ) -> anyhow::Result<()> {
        let index = match self.0.iter().position(|(p, ..)| p == path) {
            Some(i) => i,
            None => {
                let old = read(path)?;
                self.0.push((path.to_path_buf(), old.clone(), old));
                self.0.len() - 1
            }
        };
        let current = &mut self.0[index].2;
        let new = change(current.as_deref())?;
        // A change of layout alone is no reason to write.
        let same = match (current.as_deref(), new.as_deref()) {
            (Some(a), Some(b)) => {
                a == b
                    || matches!(
                        (serde_json::from_str::<Value>(a), serde_json::from_str::<Value>(b)),
                        (Ok(x), Ok(y)) if x == y
                    )
            }
            (a, b) => a == b,
        };
        if !same {
            *current = new;
        }
        Ok(())
    }

    fn changes(self) -> Vec<Change> {
        self.0
            .into_iter()
            .filter_map(|(path, old, new)| Change::new(path, old, new))
            .collect()
    }
}

/// Earlier versions wrote Cursor's rules here, where Cursor does not look.
fn old_cursor_rules(home: &Path) -> PathBuf {
    home.join(".cursor").join("rules").join("mentedb.md")
}

const MARKER: &str = "<!-- mentedb-instructions-v";
const END_MARKER: &str = "<!-- /mentedb-instructions -->";
const BLOCK_START: &str = "# Memory\n\nYou have persistent memory via MenteDB";

/// Where our block is in an instructions file.
fn block(text: &str) -> Option<(usize, usize)> {
    let start = text.find(MARKER).or_else(|| text.find(BLOCK_START))?;
    let rest = &text[start..];
    let end = match rest.find(END_MARKER) {
        Some(i) => start + i + END_MARKER.len(),
        // Written before there was an end marker: up to the next title.
        None => {
            let title = rest.find(BLOCK_START).unwrap_or(0) + 1;
            rest[title..]
                .find("\n# ")
                .map_or(text.len(), |i| start + title + i)
        }
    };
    Some((start, end))
}

fn with_instructions(text: &str) -> String {
    let version = crate::version::current();
    let ours = format!(
        "{MARKER}{version} -->\n{}\n{END_MARKER}",
        crate::AGENT_INSTRUCTIONS.trim_end()
    );
    match block(text) {
        Some((start, end)) => format!("{}{ours}{}", &text[..start], &text[end..]),
        None if text.trim().is_empty() => format!("{ours}\n"),
        None => format!("{}\n\n{ours}\n", text.trim_end()),
    }
}

/// None when nothing but our block was in the file.
fn without_instructions(text: &str) -> Option<String> {
    let Some((start, end)) = block(text) else {
        return Some(text.to_string());
    };
    let (before, after) = (text[..start].trim_end(), text[end..].trim_start());
    match (before.is_empty(), after.is_empty()) {
        (true, true) => None,
        (true, false) => Some(after.to_string()),
        (false, true) => Some(format!("{before}\n")),
        (false, false) => Some(format!("{before}\n\n{after}")),
    }
}

/// Bring instructions that an earlier version wrote up to date. Only files
/// that already have our block.
pub fn refresh_instructions() {
    let Some(home) = crate::home_dir().map(PathBuf::from) else {
        return;
    };
    let places = CLIENTS.iter().filter_map(|c| c.instructions.as_ref());
    for path in places.filter_map(|p| p.resolve(&home)) {
        let Ok(Some(old)) = read(&path) else { continue };
        if !old.contains(MARKER) {
            continue;
        }
        let new = with_instructions(&old);
        if let Some(change) = Change::new(path, Some(old), Some(new)) {
            match change.apply() {
                Ok(()) => tracing::info!(path = %change.path.display(), "instructions updated"),
                Err(e) => tracing::warn!(error = %e, "updating instructions failed"),
            }
        }
    }
}

/// Bring installed Claude Code hooks up to this version: add events that an
/// older version did not know, and the session starts it left out.
///
/// The npx launcher updates the program on every hook invocation, but the
/// registrations in settings.json only change when something rewrites them.
/// This runs from the SessionStart hook, once per version (marker file), only
/// in settings that already carry our hooks (running setup was the consent),
/// and only adds. Returns the files it changed; every failure is skipped
/// because this runs inside a hook that must never break the session.
pub fn ensure_hooks_current(state_dir: &Path) -> Vec<String> {
    let mut updated = Vec::new();
    let marker = state_dir.join("hooks_version");
    let current = crate::version::current();
    if std::fs::read_to_string(&marker).is_ok_and(|v| v.trim() == current) {
        return updated;
    }
    let Some(home) = crate::home_dir().map(PathBuf::from) else {
        return updated;
    };
    for path in hook_files(client(ClientId::ClaudeCode), &home) {
        let commands = our_commands(&path);
        // With the command line already there, so that this never moves an
        // install from an account to the local database or back.
        let Some(command) = commands
            .first()
            .and_then(|c| c.rsplit_once(" hook "))
            .map(|(program, _)| program.to_string())
        else {
            continue;
        };
        let mut files = Files::default();
        let planned = files.edit(&path, |raw| {
            let mut root = parse(&path, raw)?;
            add_hooks(&mut root, CLAUDE_CODE_HOOKS, &command, "", false, &path)?;
            Ok(Some(print_json(root)))
        });
        if planned.is_err() {
            continue;
        }
        for change in files.changes() {
            if change.apply().is_ok() {
                updated.push(path.display().to_string());
            }
        }
    }
    crate::state::write_atomic(&marker, &current).ok();
    updated
}

/// Another client that runs the hooks from Claude Code's settings.
///
/// Cursor and Devin load `~/.claude/settings.json` unless told not to. Where
/// MenteDB is set up in them as a server, the hook must stay silent, or every
/// turn would be stored and recalled twice.
pub fn borrowed_by(payload: &Value) -> Option<ClientId> {
    let env = |k: &str| std::env::var_os(k).is_some();
    if payload["cursor_version"].is_string() || env("GROK_HOOK_EVENT") {
        Some(ClientId::Cursor)
    } else if env("DEVIN_PROJECT_DIR") {
        Some(ClientId::Devin)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn npx() -> Launch {
        Launch::npx()
    }

    fn local() -> Launch {
        Launch {
            program: "/h/.mentedb/bin/mcp-x/package/bin/mentedb-mcp".into(),
            args: vec!["--local".into()],
        }
    }

    fn setup(raw: &str, launch: &Launch, replace: bool) -> Map<String, Value> {
        let path = Path::new("settings.json");
        let mut root = parse(path, Some(raw)).unwrap();
        add_hooks(
            &mut root,
            CLAUDE_CODE_HOOKS,
            &launch.shell(),
            "",
            replace,
            path,
        )
        .unwrap();
        root
    }

    #[test]
    fn every_id_has_a_row() {
        use clap::ValueEnum;
        for id in ClientId::value_variants() {
            assert_eq!(id.to_possible_value().unwrap().get_name(), key(*id));
        }
    }

    #[test]
    fn broken_json_is_refused_with_its_position() {
        let err = parse(Path::new("a.json"), Some("{\n  \"a\": 1,\n  oops\n}")).unwrap_err();
        assert!(err.to_string().contains("line 3, column 3"), "{err}");
        assert!(parse(Path::new("a.json"), Some("[]")).is_err());
    }

    #[test]
    fn hooks_keep_their_neighbours() {
        // The other tool's hook shares a group with ours.
        let raw = r#"{"model":"x","hooks":{"Stop":[{"hooks":[
            {"type":"command","command":"npx -y mentedb-mcp@latest hook stop"},
            {"type":"command","command":"other hook stop"}]}],"Notification":[]},"z":1}"#;
        let root = setup(raw, &local(), true);
        let stop = &root["hooks"]["Stop"][0]["hooks"];
        assert_eq!(stop[1]["command"], "other hook stop");
        assert!(command_of(&stop[0]).ends_with("mentedb-mcp --local hook stop"));
        assert_eq!(root["hooks"].as_object().unwrap().len(), 8);
        let mut root = root;
        remove_hooks(&mut root);
        assert_eq!(
            Value::Object(root),
            json!({"model":"x","hooks":{"Stop":[{"hooks":[
                {"type":"command","command":"other hook stop"}]}],"Notification":[]},"z":1})
        );
    }

    #[test]
    fn setup_is_idempotent_and_leaves_one_of_each() {
        let once = setup("{}", &local(), true);
        let raw = serde_json::to_string(&once).unwrap();
        assert_eq!(setup(&raw, &local(), true), once);
        let mut doubled = once.clone();
        let stop = doubled["hooks"]["Stop"].as_array_mut().unwrap();
        stop.push(stop[0].clone());
        let raw = serde_json::to_string(&doubled).unwrap();
        assert_eq!(setup(&raw, &local(), true), once);
    }

    #[test]
    fn only_the_old_session_matcher_is_upgraded() {
        let with = |matcher: &str| {
            format!(
                r#"{{"hooks":{{"SessionStart":[{{"matcher":"{matcher}","hooks":[
                {{"type":"command","command":"npx -y mentedb-mcp@latest hook session-start"}}]}}]}}}}"#
            )
        };
        let after =
            |raw: &str| setup(raw, &npx(), false)["hooks"]["SessionStart"][0]["matcher"].clone();
        assert_eq!(after(&with(OLD_SESSION_STARTS)), SESSION_STARTS);
        assert_eq!(after(&with("startup")), "startup");
    }

    #[test]
    fn a_server_entry_keeps_what_the_user_added() {
        let old = json!({
            "command": "npx",
            "args": ["-y", "mentedb-mcp@latest", "--data-dir", "/d", "--full-tools"],
            "env": { "A": "b" },
            "disabled": true,
        });
        let new = server_entry(Entry::Plain, &local(), &[], Some(&old));
        assert_eq!(new["command"], local().program);
        assert_eq!(
            new["args"],
            json!(["--local", "--data-dir", "/d", "--full-tools"])
        );
        assert_eq!(new["env"]["A"], "b");
        assert_eq!(new["disabled"], true);
        assert_eq!(server_entry(Entry::Plain, &local(), &[], Some(&new)), new);

        let list = server_entry(Entry::CommandList, &local(), &[], None);
        assert_eq!(list["command"], json!([local().program, "--local"]));
        assert_eq!(
            server_entry(Entry::CommandList, &local(), &[], Some(&list)),
            list
        );
    }

    #[test]
    fn toml_keeps_comments_and_other_servers() {
        let raw = "# mine\nmodel = \"x\"\n\n[mcp_servers.other]\ncommand = \"o\" # keep\n";
        let path = Path::new("config.toml");
        let mut doc = parse_toml(path, Some(raw)).unwrap();
        toml_server(&mut doc, &local(), &[], path).unwrap();
        let out = doc.to_string();
        assert!(out.starts_with(raw), "{out}");
        assert!(out.contains("[mcp_servers.mentedb]"), "{out}");
        assert!(out.contains("startup_timeout_sec = 60"), "{out}");
        let mut again = parse_toml(path, Some(&out)).unwrap();
        toml_server(&mut again, &local(), &[], path).unwrap();
        assert_eq!(again.to_string(), out);
        let err = parse_toml(path, Some("a = 1\nb = = 2\n")).unwrap_err();
        assert!(err.to_string().contains("line 2, column 5"), "{err}");
    }

    #[test]
    fn instructions_go_in_and_out_without_a_trace() {
        assert_eq!(without_instructions(&with_instructions("")), None);
        let mine = "# Mine\n\nBe kind.\n";
        let with = with_instructions(mine);
        assert_eq!(with_instructions(&with), with);
        assert_eq!(without_instructions(&with).as_deref(), Some(mine));
        // Written by an earlier version, with a title of the user's after it.
        let old = format!("# A\n\n{MARKER}0.5.1 -->\n{BLOCK_START}. Old.\n\n## x\ny\n\n# B\nz\n");
        assert_eq!(
            without_instructions(&with_instructions(&old)).as_deref(),
            Some("# A\n\n# B\nz\n")
        );
    }

    #[test]
    fn plugins_are_told_apart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        std::fs::write(
            &path,
            r#"{"enabledPlugins":{"mentedb@mentedb":false,"mentedb-local@mentedb":true}}"#,
        )
        .unwrap();
        assert!(!claude_plugin_on(&path, "mentedb"));
        assert!(claude_plugin_on(&path, "mentedb-local"));
    }
}
