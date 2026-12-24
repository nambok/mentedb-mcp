//! The program on this computer, for installs that use an account. Hooks run
//! it directly: `npx mentedb-mcp@latest` asks the registry first, and without a
//! network that takes longer than a hook may, so the turn would be lost. The
//! newest version is fetched in the background instead.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

/// How often a newer version is looked for.
const EVERY: Duration = Duration::from_secs(24 * 60 * 60);

fn folder() -> Option<PathBuf> {
    Some(crate::mentedb_dir()?.join("bin"))
}

/// The same path for every version, so an update changes no settings.
pub fn place() -> Option<PathBuf> {
    Some(folder()?.join(format!("mentedb-mcp{}", std::env::consts::EXE_SUFFIX)))
}

fn version_file(program: &Path) -> PathBuf {
    program.with_file_name("mentedb-mcp.version")
}

fn numbers(version: &str) -> Vec<u64> {
    version
        .split(['.', '-', '+'])
        .map_while(|n| n.trim().parse().ok())
        .collect()
}

/// Copy the running program to its place, unless that version or a newer one
/// is there. Returns the place.
pub fn keep() -> anyhow::Result<PathBuf> {
    let program = place().ok_or_else(|| anyhow::anyhow!("no home directory: HOME is not set"))?;
    let there = std::fs::read_to_string(version_file(&program)).unwrap_or_default();
    let current = crate::version::current();
    if program.exists() && numbers(&there) >= numbers(&current) {
        return Ok(program);
    }
    let running = std::env::current_exe()?;
    let dir = program.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    let part = dir.join(format!(".mentedb-mcp.{}", std::process::id()));
    let placed = (|| {
        let copied = std::fs::copy(&running, &part)?;
        if copied != std::fs::metadata(&running)?.len() {
            anyhow::bail!("the copy is not complete");
        }
        if cfg!(windows) && program.exists() {
            // A running program can be renamed there but not replaced.
            let old = dir.join(format!("old-{}.exe", uuid::Uuid::new_v4().simple()));
            std::fs::rename(&program, old)?;
        }
        std::fs::rename(&part, &program)?;
        crate::state::write_atomic(&version_file(&program), &current)?;
        Ok(())
    })();
    std::fs::remove_file(&part).ok();
    placed.map_err(|e: anyhow::Error| {
        anyhow::anyhow!("could not put the program in {}: {e}", program.display())
    })?;
    Ok(program)
}

/// Look for a newer version in the background, once a day. It puts itself in
/// place of this one. Nobody waits for it, and without a network or npx this
/// version stays.
pub fn look_for_newer() {
    let Some(program) = place().filter(|p| p.exists()) else {
        return;
    };
    let looked = program.with_file_name("mentedb-mcp.looked");
    let recently = std::fs::metadata(&looked)
        .and_then(|m| m.modified())
        .is_ok_and(|t| t.elapsed().is_ok_and(|e| e < EVERY));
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
        version_file(&program),
        program.with_file_name("mentedb-mcp.looked"),
        program.clone(),
    ] {
        std::fs::remove_file(file).ok();
    }
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = entry.file_name();
        if name.to_string_lossy().starts_with("old-") {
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
}
