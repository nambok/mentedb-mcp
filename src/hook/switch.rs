//! Memory switched off for one session, by the person in it.
//!
//! `/mentedb:off`, or `mentedb off` as the whole message, is answered here and
//! never reaches the model. From then on nothing is recalled and nothing is
//! kept in that session, by neither of the two plugins, until it is switched on
//! again. Other sessions, a new one included, are not touched.

use std::path::{Path, PathBuf};
use std::time::Duration;

/// A session nobody came back to for this long is forgotten.
const KEPT: Duration = Duration::from_secs(90 * 24 * 3600);

pub const OFF: &str = "MenteDB is off in this session: nothing is recalled and nothing new is \
     saved. Type /mentedb:on to turn it back on.";
const ON: &str = "MenteDB is on in this session.";

/// What a message that is one of the two commands asks for.
pub fn asked(prompt: &str) -> Option<bool> {
    let words: Vec<String> = prompt.split_whitespace().map(str::to_lowercase).collect();
    match words.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["/mentedb:off" | "/mentedb-local:off"] | ["mentedb", "off"] => Some(false),
        ["/mentedb:on" | "/mentedb-local:on"] | ["mentedb", "on"] => Some(true),
        _ => None,
    }
}

/// The sessions that are off, one file each. Both plugins look here.
pub struct Switch(PathBuf);

impl Switch {
    /// None for a session without a name: it could be any.
    pub fn of(home: &Path, session_id: &str) -> Option<Self> {
        let named = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
        let ok = !session_id.is_empty() && session_id.len() <= 128;
        (ok && session_id.chars().all(named))
            .then(|| Self(home.join("sessions_off").join(session_id)))
    }

    pub fn is_off(&self) -> bool {
        self.0.exists()
    }

    /// Switch it, and say how it is now.
    pub fn turn(&self, on: bool) -> std::io::Result<&'static str> {
        if on {
            match std::fs::remove_file(&self.0) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
                _ => return Ok(ON),
            }
        }
        if let Some(dir) = self.0.parent() {
            std::fs::create_dir_all(dir)?;
            for old in std::fs::read_dir(dir)?.flatten() {
                let age = old.metadata().and_then(|m| m.modified());
                if age.is_ok_and(|at| at.elapsed().is_ok_and(|a| a > KEPT)) {
                    std::fs::remove_file(old.path()).ok();
                }
            }
        }
        std::fs::write(&self.0, "")?;
        Ok(OFF)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_whole_message_is_a_command() {
        assert_eq!(asked("/mentedb:off"), Some(false));
        assert_eq!(asked("  MenteDB  off\n"), Some(false));
        assert_eq!(asked("/mentedb-local:on"), Some(true));
        assert_eq!(asked("mentedb on"), Some(true));
        assert_eq!(asked("turn mentedb off in the tests"), None);
        assert_eq!(asked("mentedb off the shelf"), None);
        assert_eq!(asked(""), None);
    }

    #[test]
    fn one_session_is_switched_and_no_other() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = ("a-1", "b-2");
        let of = |id: &str| Switch::of(dir.path(), id).unwrap();
        assert!(!of(a).is_off());
        assert_eq!(of(a).turn(false).unwrap(), OFF);
        assert!(of(a).is_off() && !of(b).is_off());
        of(a).turn(false).unwrap();
        of(a).turn(true).unwrap();
        assert!(!of(a).is_off());
        of(b).turn(true).unwrap();
        assert!(!of(b).is_off());
        assert!(Switch::of(dir.path(), "").is_none());
        assert!(Switch::of(dir.path(), "../cloud.json").is_none());
    }
}
