//! Commands for a local install: put the program in place, prove that memory
//! works, set clients up, look after it and take it out again.
//!
//! None of these contact the cloud. The network is used for one thing, the
//! embedding model, and only while it is not installed.

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context;
use serde_json::json;

use crate::claude_code::{self, Did, Folder, NPX};
use crate::clients::{self, ClientId, Launch, Memory, tilde};
use crate::daemon_client::{self, LocalDaemonClient, Wait};
use crate::hook::spool;
use crate::install::{self, Report};
use crate::state::{self, Install};

fn home() -> anyhow::Result<PathBuf> {
    crate::home_dir()
        .map(PathBuf::from)
        .context("no home directory: HOME is not set")
}

/// Where the program of this version lives. The Claude Code plugin uses the
/// same place, so the two share one copy.
pub fn installed_program() -> anyhow::Result<PathBuf> {
    let platform = match std::env::consts::OS {
        "macos" => "darwin",
        "windows" => "win32",
        other => other,
    };
    let arch = match std::env::consts::ARCH {
        "aarch64" => "arm64",
        "x86_64" => "x64",
        other => other,
    };
    let version = crate::version::current();
    Ok(crate::mentedb_dir()
        .context("no home directory: HOME is not set")?
        .join("bin")
        .join(format!("mcp-{platform}-{arch}-{version}"))
        .join("package")
        .join("bin")
        .join(format!("mentedb-mcp{}", std::env::consts::EXE_SUFFIX)))
}

/// Copy the running program to its place, unless it is there already. npm
/// checked it against the registry's hash when it fetched it; the copy is
/// checked against the original here. Returns whether it was copied.
fn install_program(target: &Path) -> anyhow::Result<bool> {
    let running = std::env::current_exe()?;
    let hash = crate::model::sha256_file(&running)?;
    if crate::model::sha256_file(target).is_ok_and(|h| h == hash) {
        return Ok(false);
    }
    let dir = target.parent().context("no folder to install into")?;
    std::fs::create_dir_all(dir)?;
    let part = dir.join(format!(".mentedb-mcp.{}", std::process::id()));
    let placed = (|| {
        std::fs::copy(&running, &part)?;
        if crate::model::sha256_file(&part)? != hash {
            anyhow::bail!("the copy does not match the original");
        }
        if cfg!(windows) && target.exists() {
            // A running program can be renamed there but not replaced.
            let old = dir.join(format!("old-{}.exe", uuid::Uuid::new_v4().simple()));
            std::fs::rename(target, old)?;
        }
        std::fs::rename(&part, target)?;
        Ok(())
    })();
    std::fs::remove_file(&part).ok();
    placed.with_context(|| format!("could not install {}", target.display()))?;
    Ok(true)
}

/// Arguments every client passes on, from the ones setup was given.
fn passed_on(data_dir: &Path, claude_facts: bool) -> anyhow::Result<Vec<String>> {
    let mut args = Vec::new();
    if Some(data_dir) != crate::mentedb_dir().as_deref() {
        args.push("--data-dir".to_string());
        args.push(std::path::absolute(data_dir)?.display().to_string());
    }
    if claude_facts {
        args.push("--claude-facts".to_string());
    }
    Ok(args)
}

/// Put the program in its place and say how to start it.
pub fn launch_installed(data_dir: &Path, claude_facts: bool) -> anyhow::Result<Launch> {
    let program = installed_program()?;
    install_program(&program)?;
    Ok(Launch::local(&program, &passed_on(data_dir, claude_facts)?))
}

/// Put the program back if it is gone or damaged. Returns whether it was.
pub fn repair_program(data_dir: &Path) -> anyhow::Result<bool> {
    let install = Install::load(data_dir);
    let Some(program) = install.binary.filter(|_| !install.clients.is_empty()) else {
        return Ok(false);
    };
    if crate::model::sha256_file(&program).is_ok_and(|h| Some(h) == install.sha256) {
        return Ok(false);
    }
    remember(data_dir, None)?;
    Ok(true)
}

/// Install the program of this version and note it, with a client that uses it.
fn remember(data_dir: &Path, id: Option<ClientId>) -> anyhow::Result<()> {
    let program = installed_program()?;
    install_program(&program)?;
    let sha256 = crate::model::sha256_file(&program)?;
    Install::update(data_dir, |i| {
        i.binary = Some(program);
        i.sha256 = Some(sha256);
        if let Some(key) = id.map(|id| clients::key(id).to_string())
            && !i.clients.contains(&key)
        {
            i.clients.push(key);
        }
    })?;
    Ok(())
}

/// Set a client up for memory on this computer. With `only`, in these of
/// Claude Code's folders, and there nothing but local memory is left on.
pub async fn setup(
    id: ClientId,
    data_dir: &Path,
    claude_facts: bool,
    only: Option<Vec<Folder>>,
) -> anyhow::Result<()> {
    let home = home()?;
    let name = clients::name(id);
    println!("\nMenteDB for {name}, with memory on this computer\n");
    let switch = only.is_some();
    let mut folders = Vec::new();
    if id == ClientId::ClaudeCode {
        folders = only.unwrap_or_else(|| claude_code::folders(&home));
    }

    // An earlier setup can have named a folder. Leaving it out now would look
    // like all memories were gone.
    let earlier = folders.iter().find_map(Folder::other_data);
    let earlier = earlier
        .filter(|_| Some(data_dir) == crate::mentedb_dir().as_deref())
        .map(Path::to_path_buf);
    if let Some(dir) = &earlier {
        println!("  [ok] Memories stay in {}, as before", tilde(dir));
    }
    let data_dir = earlier.as_deref().unwrap_or(data_dir);
    let claude_facts = claude_facts || folders.iter().any(|f| f.found.claude_facts);

    let program = installed_program()?;
    let launch = Launch::local(&program, &passed_on(data_dir, claude_facts)?);
    let plugin_does_it = !folders.is_empty() && folders.iter().all(|f| f.has_plugin(Memory::Local));
    if plugin_does_it {
        let _alone = clients::alone()?;
        let steps = claude_code::plan(Memory::Local, &launch, true, switch, folders)?;
        install::apply(steps, Memory::Local, switch)?;
        forget_waiting();
        println!("\nNothing else to do.");
        return Ok(());
    }

    let by_hand = || {
        clients::manual_entry(id, &launch)
            .map(|entry| {
                format!("\n\nTo add it yourself, put this in {name}'s settings:\n\n{entry}")
            })
            .unwrap_or_default()
    };
    // Before anything is installed: a settings file that cannot be changed is
    // better known now than after a download.
    if id == ClientId::ClaudeCode {
        let looked_at = folders.iter().map(Folder::again).collect();
        claude_code::plan(Memory::Local, &launch, true, switch, looked_at).map(|_| ())
    } else {
        clients::plan_setup(id, &home, &launch, true).map(|_| ())
    }
    .map_err(|e| match e.downcast_ref::<clients::Taken>() {
        Some(_) => e,
        None => anyhow::anyhow!("{e}{}", by_hand()),
    })?;

    let copied = install_program(&program)?;
    // From here on the installed program does the work, so what is proven is
    // what the clients run, and the daemon does not run from npm's cache.
    let prepared = std::process::Command::new(&program)
        .arg("--local")
        .arg("--data-dir")
        .arg(data_dir)
        .arg("prepare")
        .status()
        .with_context(|| format!("could not run {}", program.display()));
    if !prepared.as_ref().is_ok_and(|s| s.success()) {
        if copied {
            std::fs::remove_file(&program).ok();
        }
        prepared?;
        anyhow::bail!("Setup stopped. No settings of {name} were changed.");
    }

    let mut changed = false;
    {
        let _alone = clients::alone()?;
        if id == ClientId::ClaudeCode {
            let now = folders.iter().map(Folder::again).collect();
            let steps = claude_code::plan(Memory::Local, &launch, true, switch, now)?;
            changed = steps
                .iter()
                .any(|s| s.change.is_some() && !matches!(s.did, Did::Plugin(_)));
            install::apply(steps, Memory::Local, switch)?;
        } else {
            for change in clients::plan_setup(id, &home, &launch, true)? {
                change.apply()?;
                println!("  [ok] Added to {}", tilde(&change.path));
                changed = true;
            }
            if !changed && clients::has_known_place(id, &home) {
                println!("  [ok] Already set up");
            }
        }
    }
    remember(data_dir, Some(id))?;
    forget_waiting();

    println!("\nReady. Memories stay in {}.\n", tilde(data_dir));
    if !clients::has_known_place(id, &home) {
        println!(
            "Where {name} keeps its settings on this system is not documented.{}\n",
            by_hand()
        );
        changed = true;
    }
    if changed {
        install::next_steps(id, "Next: ");
    } else {
        println!("Nothing else to do.");
    }
    println!("To check it any time: {NPX} doctor");
    Ok(())
}

/// What was said while nobody was signed in waits for an account. Who now
/// chooses this computer, and still has none, gets it here.
fn forget_waiting() {
    if crate::load_cloud_credentials().is_none()
        && let Some(dir) = crate::mentedb_dir()
    {
        std::fs::remove_file(dir.join(crate::hook::WAITING)).ok();
    }
}

/// A client uses an account from now on. Memories here are kept.
pub async fn forget_client(id: ClientId, home: &Path, data_dir: &Path) -> anyhow::Result<()> {
    if state::local_dir(data_dir).exists() {
        let key = clients::key(id);
        Install::update(data_dir, |i| i.clients.retain(|c| c != key))?;
    }
    let local_left = claude_code::folders(home)
        .iter()
        .any(|f| f.uses(Memory::Local))
        || !Install::load(data_dir).clients.is_empty();
    if !local_left && let Some((info, _)) = daemon_client::running(data_dir).await {
        daemon_client::stop(data_dir, &info).await?;
    }
    Ok(())
}

/// Fetch the model, prove that memory works and start the daemon. Changes no
/// client's settings. Several at once wait for each other.
pub async fn prepare(data_dir: &Path) -> anyhow::Result<()> {
    let dir = state::local_dir(data_dir);
    let lock = dir.join("prepare.lock");
    let _lock = tokio::task::spawn_blocking(move || state::lock_file(&lock))
        .await?
        .with_context(|| format!("could not write to {}", dir.display()))?;

    if !crate::tools::hash_embeddings_forced() && !crate::model::installed() {
        println!("  Downloading the embedding model (91 MB, once)");
        let mut progress = Progress::default();
        let fetched = crate::model::ensure(|done, total| progress.show(done, total)).await;
        progress.end();
        fetched?;
    }
    println!("  [ok] Embedding model");

    let version = crate::version::current();
    if Install::load(data_dir).proven.as_deref() != Some(version.as_str()) {
        prove().await?;
    }
    println!("  [ok] Stored and recalled a test memory");
    LocalDaemonClient::connect_or_spawn(data_dir, Wait::command()).await?;
    println!("  [ok] Background process running");
    Install::update(data_dir, |i| i.proven = Some(version))?;
    Ok(())
}

#[derive(Default)]
struct Progress {
    shown: u64,
}

impl Progress {
    fn show(&mut self, done: u64, total: u64) {
        use std::io::{IsTerminal, Write};
        let percent = done * 100 / total.max(1);
        let terminal = std::io::stdout().is_terminal();
        if percent < self.shown + if terminal { 1 } else { 10 } {
            return;
        }
        self.shown = percent;
        if terminal {
            print!("\r  {percent}% of {} MB", total / 1_000_000);
            std::io::stdout().flush().ok();
        } else {
            println!("  {percent}%");
        }
    }

    fn end(&self) {
        use std::io::IsTerminal;
        if self.shown > 0 && std::io::stdout().is_terminal() {
            println!();
        }
    }
}

/// Store a memory and recall it the way the hooks do, through a daemon of its
/// own on a temporary database.
async fn prove() -> anyhow::Result<()> {
    let temp = std::env::temp_dir().join(format!("mentedb-check-{}", uuid::Uuid::new_v4()));
    let result = async {
        let client = LocalDaemonClient::connect_or_spawn(&temp, Wait::check()).await?;
        client
            .post(
                "/v1/turn",
                json!({
                    "user_message": "The check phrase for this machine is copper lantern.",
                    "assistant_response": "Noted.",
                    "turn_id": 1,
                }),
            )
            .await
            .context("could not store a test memory")?;
        let found = client
            .post(
                "/v1/injection-context",
                json!({ "query": "What is the check phrase for this machine?" }),
            )
            .await
            .context("could not recall the test memory")?;
        if !found.to_string().contains("copper lantern") {
            anyhow::bail!("a test memory was stored but not recalled");
        }
        Ok(())
    }
    .await;
    if let Some((info, _)) = daemon_client::running(&temp).await {
        daemon_client::stop(&temp, &info).await.ok();
    }
    // It closes its files last.
    for _ in 0..40 {
        if !temp.exists() || std::fs::remove_dir_all(&temp).is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    result
}

pub async fn stop(data_dir: &Path) -> anyhow::Result<()> {
    match daemon_client::running(data_dir).await {
        Some((info, _)) => {
            daemon_client::stop(data_dir, &info).await?;
            println!("Stopped. It starts again when a client needs it.");
        }
        None => println!("Not running."),
    }
    Ok(())
}

/// The database's own files. Deleting goes by this list, never by folder: the
/// data directory also holds account credentials, and could be any folder the
/// user named.
const DATABASE_FILES: &[&str] = &[
    "LOCK",
    "claude-code.json",
    "claude-code.lock",
    "cognitive",
    "consolidated_at",
    "consolidated_at.tmp",
    "daemon.json",
    "data.bin",
    "enrichment_watermark",
    "enrichment_watermark.tmp",
    "graph",
    "hook_dedup",
    "hook_dedup.lock",
    "hook_sessions",
    "hook_sessions.lock",
    "hooks_version",
    "indexes",
    "local",
    "memory_map.bin",
    "memory_map.bin.tmp",
    "mode_probes.bin",
    "pages.db",
    "records.db",
    "records.db.tmp",
    "records.wal",
    "records_map.bin",
    "salience_bounds.bin",
    "scope_counts.json",
    "settings.lock",
    "spool.jsonl",
    "spool.lock",
    "sync_state.json",
    "told_by_both",
    "wal.log",
    "wal.log.tmp",
];

pub async fn uninstall(id: ClientId, data_dir: &Path, delete_data: bool) -> anyhow::Result<()> {
    let home = home()?;
    let name = clients::name(id);
    let key = clients::key(id);
    let others: Vec<String> = Install::load(data_dir)
        .clients
        .into_iter()
        .filter(|c| c != key)
        .collect();
    if delete_data && !others.is_empty() {
        anyhow::bail!(
            "These clients still use the memories: {}. Uninstall them first. Nothing was changed.",
            others.join(", ")
        );
    }

    let alone = clients::alone()?;
    let changes = clients::plan_removal(id, &home)?;
    if changes.is_empty() {
        println!("{name} has no MenteDB entries.");
    }
    for change in &changes {
        change.apply()?;
        println!("  [removed] MenteDB from {}", change.path.display());
    }
    drop(alone);
    if state::local_dir(data_dir).exists() {
        Install::update(data_dir, |i| i.clients.retain(|c| c != key))?;
    }
    if others.is_empty()
        && let Some((info, _)) = daemon_client::running(data_dir).await
    {
        daemon_client::stop(data_dir, &info).await?;
        println!("  [stopped] background process");
    }
    if delete_data {
        delete_database(data_dir).await?;
    } else {
        println!("\nYour memories are still in {}.", data_dir.display());
        println!("To delete them too, run the same command with --delete-data.");
    }
    println!("Restart {name}.");
    Ok(())
}

async fn delete_database(data_dir: &Path) -> anyhow::Result<()> {
    // Twice: the daemon's last breath can put a file back.
    delete_files(data_dir).await?;
    tokio::time::sleep(Duration::from_millis(200)).await;
    delete_files(data_dir).await?;
    println!("  [deleted] memories in {}", data_dir.display());
    let left: Vec<String> = std::fs::read_dir(data_dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    if !left.is_empty() {
        println!("  Left there: {}", left.join(", "));
    }
    Ok(())
}

async fn delete_files(data_dir: &Path) -> anyhow::Result<()> {
    for entry in std::fs::read_dir(data_dir).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        // The engine keeps files of its old format under this suffix.
        let ours = DATABASE_FILES.contains(&name.strip_suffix(".v1").unwrap_or(&name))
            || [
                ".embedder_calibration_",
                "mentedb-daemon.log.",
                "mentedb-hook.log.",
                "mentedb-mcp.log.",
            ]
            .iter()
            .any(|start| name.starts_with(start));
        if !ours {
            continue;
        }
        let path = entry.path();
        let mut result = Ok(());
        // Windows refuses while the daemon is still letting go.
        for _ in 0..40 {
            result = if path.is_dir() {
                std::fs::remove_dir_all(&path)
            } else {
                std::fs::remove_file(&path)
            };
            if result.is_ok() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        result.with_context(|| format!("could not delete {}", path.display()))?;
    }
    Ok(())
}

/// Whether `status` and `doctor` are about the local database.
pub fn is_local(flag: bool, data_dir: &Path) -> bool {
    flag || crate::load_cloud_credentials().is_none() || !Install::load(data_dir).clients.is_empty()
}

fn ago(secs: u64) -> String {
    match secs {
        0..120 => format!("{secs}s ago"),
        120..7_200 => format!("{}m ago", secs / 60),
        _ => format!("{}h ago", secs / 3_600),
    }
}

/// What the files say, without starting anything.
fn check_files(report: &mut Report, data_dir: &Path) {
    let dir = state::local_dir(data_dir);
    let install = Install::load(data_dir);
    let version = crate::version::current();
    match &install.binary {
        Some(program) => match crate::model::sha256_file(program) {
            Ok(h) if Some(&h) == install.sha256.as_ref() => {
                report.ok(&format!("Program: {}", program.display()));
                if installed_program().ok().as_ref() != Some(program) {
                    report.info(&format!(
                        "This is version {version}, the clients run the program above"
                    ));
                }
            }
            Ok(_) => report.fail(&format!(
                "Program: {} is damaged. To put it back: {NPX} doctor --fix",
                program.display()
            )),
            Err(e) => report.fail(&format!(
                "Program: {} cannot be read ({e}). To put it back: {NPX} doctor --fix",
                program.display()
            )),
        },
        None => report.info("Program: not installed by setup"),
    }
    if crate::tools::hash_embeddings_forced() {
        report.info("Model: test embeddings");
    } else {
        match crate::model::verify() {
            Ok(()) => report.ok("Model: installed, hashes match"),
            Err(e) => report.fail(&format!(
                "Model: {e}. With a connection, run: {NPX} prepare --local"
            )),
        }
    }

    let queued = spool::depth(&dir);
    if queued >= crate::hook::SPOOL_WARN_THRESHOLD {
        report.fail(&format!("Queue: {queued} turns wait to be stored"));
    } else {
        report.ok(&format!("Queue: {queued} waiting"));
    }
    let failed = spool::failed(&dir);
    if failed > 0 {
        report.fail(&format!(
            "Queue: {failed} could not be stored, kept in {}",
            dir.join("spool.failed.jsonl").display()
        ));
    }
    match state::problem(&dir, state::RECALL) {
        Some(p) => report.fail(&format!(
            "Recall: the last prompt got no memories, {}: {}",
            ago(p.age_secs()),
            p.reason
        )),
        None => report.ok("Recall: no missed prompts"),
    }
    match crate::last_hook_activity(&dir) {
        Some(secs) => report.ok(&format!("Last hook activity: {}", ago(secs))),
        None => report.info("No hook activity yet. Hooks run in sessions started after setup."),
    }
}

pub async fn status(data_dir: &Path) -> anyhow::Result<()> {
    println!("\nMenteDB status v{} (local)\n", crate::version::current());
    println!("  Data: {}", data_dir.display());
    let mut report = Report::default();
    match daemon_client::running(data_dir).await {
        Some((info, h)) => report.ok(&format!(
            "Background process: version {}, {} (port {})",
            h.version, h.state, info.port
        )),
        None => match state::problem(&state::local_dir(data_dir), state::START) {
            Some(p) => report.fail(&format!("Background process: {}", p.reason)),
            None => report.info("Background process: not running, starts when needed"),
        },
    }
    install::check_installs(&mut report, &home()?);
    check_files(&mut report, data_dir);
    report.end()
}

/// Local memory itself, for `doctor`.
pub async fn check(report: &mut Report, data_dir: &Path) -> anyhow::Result<()> {
    println!("  Data: {}", data_dir.display());
    check_files(report, data_dir);

    if !crate::tools::hash_embeddings_forced() && !crate::model::installed() {
        // Starting it would only download the model behind the user's back.
        report.fail("Background process: cannot run without the model");
        return Ok(());
    }
    match LocalDaemonClient::connect_or_spawn(data_dir, Wait::command()).await {
        Ok(_) => match daemon_client::running(data_dir).await {
            Some((_, h)) if h.version == crate::version::current() => {
                report.ok(&format!(
                    "Background process: running, version {}",
                    h.version
                ));
            }
            Some((_, h)) => report.info(&format!(
                "Background process: version {}, newer than this program ({})",
                h.version,
                crate::version::current()
            )),
            None => report.fail("Background process: stopped right after it started"),
        },
        Err(e) => report.fail(&format!("Background process: {e}")),
    }
    match prove().await {
        Ok(()) => report.ok("Round trip: stored and recalled a test memory"),
        Err(e) => report.fail(&format!("Round trip: {e:#}")),
    }
    Ok(())
}
