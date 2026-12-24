//! Small on-disk state shared by hooks, the daemon and the commands.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Everything a local install keeps besides the database itself. Separate from
/// the cloud hooks' files, so a turn queued for the local database can never be
/// picked up by a cloud hook on the same machine and sent out.
pub fn local_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("local")
}

/// Take an exclusive lock, waiting for it. Released when the file is dropped,
/// or when the process dies.
pub fn lock_file(path: &Path) -> std::io::Result<std::fs::File> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)?;
    file.lock()?;
    Ok(file)
}

/// Replace a file in one step, so a reader or a crash never sees half of it.
/// Follows a symlink to the real file and keeps its permissions.
pub fn write_atomic(path: &Path, contents: &str) -> std::io::Result<()> {
    write_checked(path, contents, || Ok(()))
}

/// The same, and `check` has the last word before the old file is replaced.
pub fn write_checked(
    path: &Path,
    contents: &str,
    check: impl FnOnce() -> std::io::Result<()>,
) -> std::io::Result<()> {
    use std::io::Write;

    let target = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let parent = target.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let tmp = parent.join(format!(".{name}.{}.tmp", uuid::Uuid::new_v4().simple()));
    let result = (|| {
        let mut f = std::fs::File::create(&tmp)?;
        // Before the content goes in: the file may hold keys.
        if let Ok(meta) = std::fs::metadata(&target) {
            std::fs::set_permissions(&tmp, meta.permissions())?;
        }
        f.write_all(contents.as_bytes())?;
        f.sync_all()?;
        drop(f);
        check()?;
        std::fs::rename(&tmp, &target)
    })();
    if result.is_err() {
        std::fs::remove_file(&tmp).ok();
    }
    result
}

pub fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// A problem worth showing the user until it stops being true.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Problem {
    pub reason: String,
    pub at: u64,
}

impl Problem {
    #[cfg(feature = "local")]
    pub fn age_secs(&self) -> u64 {
        now_secs().saturating_sub(self.at)
    }
}

#[cfg(feature = "local")]
/// Why the background process last failed to start.
pub const START: &str = "start_error.json";
/// Why the last recall did not reach the prompt.
pub const RECALL: &str = "recall_error.json";

pub fn set_problem(dir: &Path, name: &str, reason: &str) {
    let problem = Problem {
        reason: reason.to_string(),
        at: now_secs(),
    };
    if let Ok(raw) = serde_json::to_string(&problem) {
        write_atomic(&dir.join(name), &raw).ok();
    }
}

#[cfg(feature = "local")]
pub fn problem(dir: &Path, name: &str) -> Option<Problem> {
    serde_json::from_str(&std::fs::read_to_string(dir.join(name)).ok()?).ok()
}

pub fn clear_problem(dir: &Path, name: &str) {
    std::fs::remove_file(dir.join(name)).ok();
}

#[cfg(feature = "local")]
/// What local setup did on this machine.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Install {
    /// The program the clients run.
    #[serde(default)]
    pub binary: Option<PathBuf>,
    /// Its hash when it was installed.
    #[serde(default)]
    pub sha256: Option<String>,
    /// The version that last passed the store and recall proof.
    #[serde(default)]
    pub proven: Option<String>,
    /// Clients set up to use the local database.
    #[serde(default)]
    pub clients: Vec<String>,
}

#[cfg(feature = "local")]
impl Install {
    fn path(data_dir: &Path) -> PathBuf {
        local_dir(data_dir).join("install.json")
    }

    pub fn load(data_dir: &Path) -> Self {
        std::fs::read_to_string(Self::path(data_dir))
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default()
    }

    /// Change the record under a lock, so two commands never undo each other.
    pub fn update(data_dir: &Path, change: impl FnOnce(&mut Self)) -> anyhow::Result<Self> {
        let _lock = lock_file(&local_dir(data_dir).join("install.lock"))?;
        let mut install = Self::load(data_dir);
        change(&mut install);
        write_atomic(
            &Self::path(data_dir),
            &serde_json::to_string_pretty(&install)?,
        )?;
        Ok(install)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_write_leaves_no_temporary_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.json");
        write_atomic(&path, "one").unwrap();
        write_atomic(&path, "two").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "two");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_keeps_links_and_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("dotfiles.json");
        let link = dir.path().join("settings.json");
        std::fs::write(&real, "old").unwrap();
        std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();
        write_atomic(&link, "new").unwrap();
        assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(std::fs::read_to_string(&real).unwrap(), "new");
        let mode = std::fs::metadata(&real).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
}
