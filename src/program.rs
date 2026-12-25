//! The program on this computer, for installs that use an account. Hooks run
//! it directly: `npx mentedb-mcp@latest` asks the registry first, and without a
//! network that takes longer than a hook may, so the turn would be lost. The
//! newest version is fetched in the background instead.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// How often a newer version is looked for.
const EVERY: Duration = Duration::from_secs(24 * 60 * 60);
/// And when the last look brought nothing, for want of a network for example.
const AGAIN: Duration = Duration::from_secs(60 * 60);

const LOOKED: &str = "mentedb-mcp.looked";
const LOCK: &str = "mentedb-mcp.lock";
const PART: &str = ".mentedb-mcp-new";
const OLD: &str = "old-";

fn folder() -> Option<PathBuf> {
    Some(crate::mentedb_dir()?.join("bin"))
}

/// The same path for every version, so an update changes no settings.
pub fn place() -> Option<PathBuf> {
    Some(folder()?.join(format!("mentedb-mcp{}", std::env::consts::EXE_SUFFIX)))
}

fn numbers(version: &str) -> Vec<u64> {
    version
        .split(['.', '-', '+'])
        .map_while(|n| n.trim().parse().ok())
        .collect()
}

/// How long a program gets to show that it works. Far more than it needs.
const TRY: Duration = Duration::from_secs(20);

/// Run a program and return what it printed, if it ends well and in time.
fn try_out(command: &mut Command) -> Option<String> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let began = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if began.elapsed() < TRY => std::thread::sleep(Duration::from_millis(5)),
            _ => {
                child.kill().ok();
                child.wait().ok();
                return None;
            }
        }
    };
    let mut out = String::new();
    child.stdout.take()?.read_to_string(&mut out).ok()?;
    status.success().then_some(out)
}

/// The version of a program whose hooks run, tried in an empty home. None for
/// one that is missing, damaged, not executable, or broken in itself.
fn working_version(program: &Path) -> Option<String> {
    // An empty file would run as an empty script, and end well.
    if std::fs::metadata(program).ok()?.len() == 0 {
        return None;
    }
    let version = try_out(Command::new(program).arg("--version"))?;
    let version = version.split_whitespace().last()?.to_string();
    let home = std::env::temp_dir().join(format!("mentedb-try-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&home).ok()?;
    let mut hook = Command::new(program);
    for (name, _) in std::env::vars_os() {
        let name_ = name.to_string_lossy();
        if name_.starts_with("MENTEDB_") || name_.starts_with("CLAUDE") {
            hook.env_remove(&name);
        }
    }
    hook.args(["hook", "session-start"])
        .env("HOME", &home)
        .env("USERPROFILE", &home)
        .env("MENTEDB_HOOK_NO_SELF_UPDATE", "1")
        .current_dir(&home);
    let ran = try_out(&mut hook);
    std::fs::remove_dir_all(&home).ok();
    ran.map(|_| version)
}

/// Keep the running program for the hooks, unless that version or a newer one
/// is there and works. Returns where it is.
pub fn keep() -> anyhow::Result<PathBuf> {
    let program = place().ok_or_else(|| anyhow::anyhow!("no home directory: HOME is not set"))?;
    let dir = program.parent().unwrap_or(Path::new("."));
    // Several sessions can start at the same moment.
    let _alone = crate::state::lock_file(&dir.join(LOCK))
        .map_err(|e| anyhow::anyhow!("cannot write in {}: {e}", dir.display()))?;
    // Hooks that run a program nobody can replace would never get an update.
    let part = dir.join(PART);
    std::fs::write(&part, "")
        .and_then(|()| std::fs::remove_file(&part))
        .map_err(|e| anyhow::anyhow!("cannot write in {}: {e}", dir.display()))?;
    put(
        &std::env::current_exe()?,
        &crate::version::current(),
        &program,
    )?;
    Ok(program)
}

/// The program that is there is replaced in one step, by one that has shown
/// that it works. Until then, and if anything fails, it stays as it is.
fn put(running: &Path, current: &str, program: &Path) -> anyhow::Result<()> {
    let there = working_version(program);
    if there.is_some_and(|v| numbers(&v) >= numbers(current)) {
        return Ok(());
    }
    // Nobody else writes here now, so what is left of earlier tries can go.
    let dir = program.parent().unwrap_or(Path::new("."));
    remove_leftovers(dir);
    // The name decides on Windows whether it can be started.
    let part = dir.join(format!("{PART}{}", std::env::consts::EXE_SUFFIX));
    let placed = (|| {
        let copied = std::fs::copy(running, &part)?;
        if copied != std::fs::metadata(running)?.len() {
            anyhow::bail!("the copy is not complete");
        }
        // On the disk before it takes its place, also if the power goes now.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&part)?
            .sync_all()?;
        if working_version(&part).is_none() {
            anyhow::bail!("version {current} does not run here");
        }
        if cfg!(windows) && program.exists() {
            // A running program can be renamed there but not replaced.
            let old = dir.join(format!("{OLD}{}.exe", uuid::Uuid::new_v4().simple()));
            std::fs::rename(program, &old)?;
            if let Err(e) = std::fs::rename(&part, program) {
                std::fs::rename(&old, program).ok();
                return Err(e.into());
            }
        } else {
            std::fs::rename(&part, program)?;
        }
        Ok(())
    })();
    std::fs::remove_file(&part).ok();
    placed.map_err(|e: anyhow::Error| {
        anyhow::anyhow!("could not put the program in {}: {e}", program.display())
    })
}

/// The same for a program that npx has just fetched: it is the newest, so the
/// next look is tomorrow.
pub fn keep_newest() -> anyhow::Result<PathBuf> {
    let program = keep()?;
    std::fs::write(program.with_file_name(LOOKED), "done").ok();
    Ok(program)
}

/// Look for a newer version in the background, once a day. It puts itself in
/// place of this one. Nobody waits for it, and without a network or npx this
/// version stays.
pub fn look_for_newer() {
    let Some(program) = place().filter(|p| p.exists()) else {
        return;
    };
    let looked = program.with_file_name(LOOKED);
    let done = std::fs::read_to_string(&looked).is_ok_and(|s| s == "done");
    let every = if done { EVERY } else { AGAIN };
    let recently = std::fs::metadata(&looked)
        .and_then(|m| m.modified())
        .is_ok_and(|t| t.elapsed().is_ok_and(|e| e < every));
    if recently || std::fs::write(&looked, "").is_err() {
        return;
    }
    let mut npx = Command::new(if cfg!(windows) { "npx.cmd" } else { "npx" });
    npx.args(["-y", "mentedb-mcp@latest", "keep-program"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        // Its own group: the client may stop everything the hook started.
        use std::os::unix::process::CommandExt;
        npx.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        npx.creation_flags(CREATE_NO_WINDOW);
    }
    npx.spawn().ok();
}

/// Take away what this module put on the computer.
pub fn remove() {
    let Some(program) = place() else { return };
    let dir = program.parent().unwrap_or(Path::new("."));
    for file in [
        program.with_file_name(LOOKED),
        program.with_file_name(LOCK),
        program.clone(),
    ] {
        std::fs::remove_file(file).ok();
    }
    remove_leftovers(dir);
    std::fs::remove_dir(dir).ok();
}

fn remove_leftovers(dir: &Path) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with(OLD) || name.starts_with(PART) {
            std::fs::remove_file(entry.path()).ok();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_are_compared_as_numbers() {
        assert!(numbers("0.5.100") > numbers("0.5.99"));
        assert!(numbers("0.6.0") > numbers("0.5.99"));
        assert!(numbers("0.5.55") >= numbers("0.5.55"));
        assert!(numbers("") < numbers("0.0.1"));
    }

    #[cfg(unix)]
    fn script(path: &Path, does: &str) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(path, format!("#!/bin/sh\n{does}\n")).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_program_takes_its_place_only_if_its_hooks_run() {
        let dir = tempfile::tempdir().unwrap();
        let (new, program) = (dir.path().join("new"), dir.path().join("mentedb-mcp"));
        let old = "echo mentedb-mcp 0.0.1";
        script(&program, old);
        for broken in [
            "exit 1",
            "[ \"$1\" = --version ] && echo mentedb-mcp 0.0.2 && exit; exit 101",
            "[ \"$1\" = --version ] && echo mentedb-mcp 0.0.2 && exit; kill -9 $$",
        ] {
            script(&new, broken);
            assert!(put(&new, "0.0.2", &program).is_err(), "{broken}");
            assert_eq!(working_version(&program).as_deref(), Some("0.0.1"));
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
        }
        script(&new, "echo mentedb-mcp 0.0.2");
        put(&new, "0.0.2", &program).unwrap();
        assert_eq!(working_version(&program).as_deref(), Some("0.0.2"));
        // An older one leaves it, unless what is there is of no use.
        script(&new, old);
        put(&new, "0.0.1", &program).unwrap();
        assert_eq!(working_version(&program).as_deref(), Some("0.0.2"));
        std::fs::write(&program, "").unwrap();
        put(&new, "0.0.1", &program).unwrap();
        assert_eq!(working_version(&program).as_deref(), Some("0.0.1"));
    }
}
