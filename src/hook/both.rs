//! Local memory and an account can both be on in one session. Both store and
//! recall, and what both of them know is told to the assistant once. This is
//! the list they share: what was told, and by which of them.

use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use serde_json::Value;

/// In the data folder, next to what each of them keeps for itself.
pub const DIR: &str = "told_by_both";
/// Most entries kept per session. Very old ones may be told again.
const MOST_KEPT: usize = 600;

/// The list of one session, for one of the memories.
pub struct Both {
    file: PathBuf,
    side: u64,
}

fn number(of: impl Hash) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    of.hash(&mut hasher);
    hasher.finish()
}

impl Both {
    /// `store` is the folder this memory keeps its own files in.
    pub fn new(shared: &Path, context: &str, store: &Path) -> Self {
        Self {
            file: shared
                .join(DIR)
                .join(format!("{:016x}.json", number(context))),
            side: number(store),
        }
    }

    /// Nobody else reads or writes the list until this is dropped.
    pub fn open(&self) -> Told {
        let alone = crate::state::lock_file(&self.file.with_extension("lock")).ok();
        let list = std::fs::read_to_string(&self.file)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default();
        Told {
            file: self.file.clone(),
            side: self.side,
            list,
            _alone: alone,
        }
    }

    /// The assistant's context is gone, and what was told with it.
    pub fn forget(&self) {
        let mut told = self.open();
        told.list.clear();
        told.save();
    }
}

pub struct Told {
    file: PathBuf,
    side: u64,
    list: Vec<(u64, u64)>,
    _alone: Option<std::fs::File>,
}

impl Told {
    /// Whether the other memory has told this already.
    pub fn by_other(&self, text: &str) -> bool {
        let text = number(text.trim());
        self.list.iter().any(|(s, t)| *s != self.side && *t == text)
    }

    /// Take out of a list of memories what the other one has told. Returns
    /// those: the assistant has them in front of it.
    pub fn take_out(&self, from: &mut Value) -> Vec<Value> {
        let Some(list) = from.as_array_mut() else {
            return Vec::new();
        };
        let (told, left) = std::mem::take(list).into_iter().partition(|m| {
            !super::view::is_reminder(m) && m["content"].as_str().is_some_and(|c| self.by_other(c))
        });
        *list = left;
        told
    }

    pub fn note(&mut self, text: &str) {
        let entry = (self.side, number(text.trim()));
        if !self.list.contains(&entry) {
            self.list.push(entry);
        }
    }

    pub fn save(mut self) {
        let excess = self.list.len().saturating_sub(MOST_KEPT);
        self.list.drain(..excess);
        if let Ok(raw) = serde_json::to_string(&self.list) {
            crate::state::write_atomic(&self.file, &raw).ok();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn what_both_know_is_told_once_until_it_is_forgotten() {
        let dir = tempfile::tempdir().unwrap();
        let local = Both::new(dir.path(), "s", Path::new("/here/local"));
        let cloud = Both::new(dir.path(), "s", Path::new("/here"));
        let mut told = local.open();
        told.note("Tea at four");
        told.save();

        let mut found = json!([{ "id": "1", "content": "Tea at four\n" }, { "id": "2", "content": "Coffee at nine" }]);
        let mut own = found.clone();
        let out = cloud.open().take_out(&mut found);
        assert_eq!(out[0]["id"], "1");
        assert_eq!(found, json!([{ "id": "2", "content": "Coffee at nine" }]));
        assert!(
            local.open().take_out(&mut own).is_empty(),
            "its own list says that"
        );
        assert!(
            !Both::new(dir.path(), "other", Path::new("/here"))
                .open()
                .by_other("Tea at four")
        );
        cloud.forget();
        assert!(!cloud.open().by_other("Tea at four"));
    }
}
