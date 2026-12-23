//! Offline spool: turns and notes that failed to reach the backend are
//! appended here and retried on later hook invocations, so a network outage
//! or sleeping daemon never silently drops memory.

use std::path::{Path, PathBuf};

const SPOOL_FILE: &str = "spool.jsonl";
/// Entries the daemon is storing right now. Separate from the spool, so hooks
/// can go on queueing, and on disk, so a killed daemon loses none of them.
#[cfg(feature = "local")]
const INFLIGHT_FILE: &str = "spool.inflight.jsonl";
/// Entries that failed again and again, kept for a person to look at.
#[cfg(feature = "local")]
const FAILED_FILE: &str = "spool.failed.jsonl";
const LOCK_FILE: &str = "spool.lock";
const MAX_ENTRIES: usize = 1_000;
/// Remembers how many notes the last flush could send in one call.
const BATCH_FILE: &str = "spool_batch";

pub fn spool_path(data_dir: &Path) -> PathBuf {
    data_dir.join(SPOOL_FILE)
}

/// Several hooks and the daemon use the spool at once. Without the lock two of
/// them reading and writing it back would drop an entry.
fn lock(data_dir: &Path) -> Option<std::fs::File> {
    crate::state::lock_file(&data_dir.join(LOCK_FILE)).ok()
}

fn count(path: &Path) -> usize {
    std::fs::read_to_string(path)
        .map(|raw| raw.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0)
}

fn parse(raw: &str) -> Vec<serde_json::Value> {
    raw.lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

/// Number of entries currently waiting for delivery.
pub fn depth(data_dir: &Path) -> usize {
    let spooled = count(&spool_path(data_dir));
    #[cfg(feature = "local")]
    let spooled = spooled + count(&data_dir.join(INFLIGHT_FILE));
    spooled
}

/// Number of entries that were given up on.
#[cfg(feature = "local")]
pub fn failed(data_dir: &Path) -> usize {
    count(&data_dir.join(FAILED_FILE))
}

/// Take what is queued for storing. Entries stay on disk until `keep` drops
/// them; those a killed daemon left behind come first.
#[cfg(feature = "local")]
pub fn claim(data_dir: &Path) -> Vec<serde_json::Value> {
    let inflight = data_dir.join(INFLIGHT_FILE);
    let _lock = lock(data_dir);
    let left = parse(&std::fs::read_to_string(&inflight).unwrap_or_default());
    if !left.is_empty() {
        return left;
    }
    if std::fs::rename(spool_path(data_dir), &inflight).is_err() {
        return Vec::new();
    }
    parse(&std::fs::read_to_string(&inflight).unwrap_or_default())
}

/// The claimed entries that are not stored yet.
#[cfg(feature = "local")]
pub fn keep(data_dir: &Path, entries: &[serde_json::Value]) {
    let inflight = data_dir.join(INFLIGHT_FILE);
    if entries.is_empty() {
        std::fs::remove_file(&inflight).ok();
        return;
    }
    let body: String = entries.iter().map(|e| format!("{e}\n")).collect();
    crate::state::write_atomic(&inflight, &body).ok();
}

#[cfg(feature = "local")]
pub fn set_aside(data_dir: &Path, entry: &serde_json::Value) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(data_dir.join(FAILED_FILE))
    {
        writeln!(f, "{entry}").ok();
    }
}

/// Move a queue from an earlier version's place to `to`, once.
#[cfg(feature = "local")]
pub fn adopt(from: &Path, to: &Path) {
    if spool_path(from).exists() {
        for entry in take_all(from) {
            push(to, &entry);
        }
    }
}

/// Append an entry, dropping the oldest entries past the cap so a long
/// outage cannot grow the spool without bound.
pub fn push(data_dir: &Path, entry: &serde_json::Value) {
    let path = spool_path(data_dir);
    let _lock = lock(data_dir);
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    let line = entry.to_string();
    let mut lines: Vec<&str> = existing.lines().filter(|l| !l.trim().is_empty()).collect();
    lines.push(&line);
    let start = lines.len().saturating_sub(MAX_ENTRIES);
    let mut body = lines[start..].join("\n");
    body.push('\n');
    crate::state::write_atomic(&path, &body).ok();
}

/// Drain the spool, returning all pending entries. Failed entries must be
/// handed back via `restore` or they are lost.
pub fn take_all(data_dir: &Path) -> Vec<serde_json::Value> {
    let path = spool_path(data_dir);
    if !path.exists() {
        return Vec::new();
    }
    let _lock = lock(data_dir);
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    std::fs::remove_file(&path).ok();
    parse(&raw)
}

/// Notes to send per call, as learned by earlier flushes. `default` until a
/// flush has recorded one; never below 1 or above `max`.
pub fn batch_size(data_dir: &Path, default: usize, max: usize) -> usize {
    std::fs::read_to_string(data_dir.join(BATCH_FILE))
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
        .clamp(1, max.max(1))
}

pub fn set_batch_size(data_dir: &Path, size: usize) {
    std::fs::write(data_dir.join(BATCH_FILE), size.max(1).to_string()).ok();
}

pub fn restore(data_dir: &Path, entries: &[serde_json::Value]) {
    for e in entries {
        push(data_dir, e);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn push_take_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(depth(dir.path()), 0);
        push(dir.path(), &json!({"kind": "turn", "user_message": "a"}));
        push(dir.path(), &json!({"kind": "note", "content": "b"}));
        assert_eq!(depth(dir.path()), 2);

        let entries = take_all(dir.path());
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0]["kind"], "turn");
        assert_eq!(depth(dir.path()), 0);
        assert!(take_all(dir.path()).is_empty());
    }

    #[test]
    fn parallel_pushes_lose_nothing() {
        let dir = tempfile::tempdir().unwrap();
        std::thread::scope(|s| {
            for t in 0..8 {
                let dir = dir.path();
                s.spawn(move || {
                    for i in 0..25 {
                        push(dir, &json!({"kind": "note", "content": format!("{t}-{i}")}));
                    }
                });
            }
        });
        assert_eq!(depth(dir.path()), 200);
    }

    #[cfg(feature = "local")]
    #[test]
    fn claimed_entries_survive_until_stored() {
        let dir = tempfile::tempdir().unwrap();
        push(dir.path(), &json!({"n": 1}));
        push(dir.path(), &json!({"n": 2}));
        let first = claim(dir.path());
        assert_eq!(first.len(), 2);
        // One stored, then the daemon dies while a hook queues another.
        keep(dir.path(), &first[1..]);
        push(dir.path(), &json!({"n": 3}));
        assert_eq!(depth(dir.path()), 2);
        assert_eq!(claim(dir.path()), [json!({"n": 2})]);
        keep(dir.path(), &[]);
        assert_eq!(claim(dir.path()), [json!({"n": 3})]);
        keep(dir.path(), &[]);
        assert_eq!(depth(dir.path()), 0);
    }

    #[test]
    fn restore_preserves_failed_entries() {
        let dir = tempfile::tempdir().unwrap();
        push(dir.path(), &json!({"kind": "turn", "user_message": "a"}));
        let entries = take_all(dir.path());
        restore(dir.path(), &entries);
        assert_eq!(depth(dir.path()), 1);
    }

    #[test]
    fn batch_size_is_remembered_and_clamped() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            batch_size(dir.path(), 50, 50),
            50,
            "default before any flush"
        );
        set_batch_size(dir.path(), 12);
        assert_eq!(batch_size(dir.path(), 50, 50), 12);
        set_batch_size(dir.path(), 0);
        assert_eq!(batch_size(dir.path(), 50, 50), 1, "never below one");
        set_batch_size(dir.path(), 500);
        assert_eq!(batch_size(dir.path(), 50, 50), 50, "never above the cap");
    }

    #[test]
    fn caps_spool_size() {
        let dir = tempfile::tempdir().unwrap();
        for i in 0..(MAX_ENTRIES + 50) {
            push(dir.path(), &json!({"kind": "note", "content": i}));
        }
        let entries = take_all(dir.path());
        assert_eq!(entries.len(), MAX_ENTRIES);
        // Oldest dropped, newest kept.
        assert_eq!(entries.last().unwrap()["content"], MAX_ENTRIES + 49);
    }
}
