//! What the assistant has in front of it.
//!
//! Every hook that prints memories notes them in the state of its session,
//! each with the version it was printed with. Nothing on the list is printed
//! again, and when one of them changes, the assistant is told what holds now.
//! The list ends with the context it mirrors: at /clear and at a compaction.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Most memories remembered per session. Very old ones may come up again.
const MOST_KEPT: usize = 300;
/// How much of a memory is kept, to say which one a correction is about.
const EXCERPT_CHARS: usize = 160;
/// How much of what holds now a correction tells.
const CORRECTION_CHARS: usize = 800;

/// A memory that was printed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "Stored")]
pub struct Shown {
    pub id: String,
    /// Its version then. None when the backend gave none: such a memory is not
    /// sent again, but its changes go unnoticed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// How it began.
    pub text: String,
}

/// Earlier versions kept nothing but the id.
#[derive(Deserialize)]
#[serde(untagged)]
enum Stored {
    Id(String),
    Full {
        id: String,
        #[serde(default)]
        version: Option<String>,
        #[serde(default)]
        text: String,
    },
}

impl From<Stored> for Shown {
    fn from(stored: Stored) -> Self {
        match stored {
            Stored::Id(id) => Self {
                id,
                version: None,
                text: String::new(),
            },
            Stored::Full { id, version, text } => Self { id, version, text },
        }
    }
}

pub fn string(v: &Value, field: &str) -> Option<String> {
    v.get(field)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from)
}

fn cut(text: &str, chars: usize) -> String {
    match text.char_indices().nth(chars) {
        Some((at, _)) => format!("{}...", text[..at].trim_end()),
        None => text.to_string(),
    }
}

impl Shown {
    /// A memory as a backend returns it. None without an id.
    pub fn of(m: &Value) -> Option<Self> {
        Some(Self {
            id: string(m, "id")?,
            version: string(m, "version"),
            text: cut(&string(m, "content").unwrap_or_default(), EXCERPT_CHARS),
        })
    }
}

/// Note what was printed, in place of what was known of the same memories.
pub fn note(list: &mut Vec<Shown>, new: Vec<Shown>) {
    for shown in new {
        list.retain(|s| s.id != shown.id);
        list.push(shown);
    }
    let excess = list.len().saturating_sub(MOST_KEPT);
    list.drain(..excess);
}

/// Whether a memory came up because its time or its moment has come.
pub fn is_reminder(m: &Value) -> bool {
    matches!(m["reason"].as_str(), Some("due" | "moment"))
}

/// What is to be done, and when: "Rotate the key (when the release is out, due
/// 2026-01-31 09:00)".
fn reminder_text(m: &Value) -> String {
    let content = string(m, "content").unwrap_or_default();
    let r = &m["reminder"];
    let mut at = Vec::new();
    if let Some(when) = string(r, "when") {
        at.push(format!("when {}", when.trim_start_matches("when ")));
    }
    if let Some(due) = string(r, "due") {
        let due = crate::remind::on_the_users_clock(&due).unwrap_or(due);
        at.push(format!("due {due}"));
    }
    if at.is_empty() {
        content
    } else {
        format!("{content} ({})", at.join(", "))
    }
}

pub const REMINDERS: &str = "## Reminders\nThe user asked to be reminded of these, and they are \
    not done yet. If the moment has come, bring it up in your reply; if this is something else, \
    leave it out. One with another project's name in brackets belongs to that work: say so if \
    you pass it on, and do not take it up here. Once one is done or not wanted any more, say so \
    with update_reminder.\n";

pub fn reminder_line(m: &Value) -> String {
    let id = string(m, "id").unwrap_or_default();
    // The same moment can come in another project.
    let project = m["project"].as_str().filter(|p| !p.is_empty());
    let project = project.map(|p| format!(" [{p}]")).unwrap_or_default();
    super::item(&format!("[{id}] {}{project}", reminder_text(m)))
}

/// The line that tells of one change, and what is in front of the assistant
/// once it was printed.
pub fn correction(c: &Value, list: &[Shown]) -> Option<(String, Vec<Shown>)> {
    let id = string(c, "id")?;
    let before = list.iter().find(|s| s.id == id)?;
    let now = c.get("now").filter(|n| n.is_object());
    let told = if before.text.is_empty() {
        format!("An earlier memory [{id}] has changed.")
    } else {
        format!("You were told: \"{}\"", before.text)
    };
    let state = now
        .and_then(|n| n["reminder"]["state"].as_str())
        .filter(|s| matches!(*s, "done" | "cancelled" | "expired"));
    let line = match (now, state) {
        (Some(_), Some(state)) => {
            format!("The reminder \"{}\" is {state}.", before.text)
        }
        (Some(n), None) => {
            let text = if n["reminder"].is_object() {
                reminder_text(n)
            } else {
                format!(
                    "{}{}",
                    string(n, "content").unwrap_or_default(),
                    super::note_suffix(n)
                )
            };
            format!(
                "{told} That has changed. Now: \"{}\"",
                cut(&text, CORRECTION_CHARS)
            )
        }
        // Deleted is not the same as no longer true.
        (None, _) if c["change"] == "removed" => format!("{told} That memory was deleted."),
        (None, _) => format!("{told} That no longer holds."),
    };
    let line = super::item(&line);
    let mut shown = vec![Shown {
        id: id.clone(),
        version: string(c, "version"),
        text: now
            .filter(|n| string(n, "id").as_ref() == Some(&id))
            .and_then(Shown::of)
            .map_or_else(|| before.text.clone(), |s| s.text),
    }];
    shown.extend(now.and_then(Shown::of).filter(|s| s.id != id));
    Some((line, shown))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn shown(id: &str, version: &str, text: &str) -> Shown {
        Shown {
            id: id.into(),
            version: Some(version.into()),
            text: text.into(),
        }
    }

    #[test]
    fn a_list_from_an_earlier_version_still_loads() {
        let list: Vec<Shown> = serde_json::from_value(json!([
            "a",
            { "id": "b", "version": "1", "text": "tea" }
        ]))
        .unwrap();
        assert_eq!(list[0].id, "a");
        assert_eq!(list[0].version, None);
        assert_eq!(list[1], shown("b", "1", "tea"));
    }

    #[test]
    fn the_newest_version_of_a_memory_is_kept_and_the_list_is_bounded() {
        let mut list = vec![shown("a", "1", "tea"), shown("b", "1", "milk")];
        note(&mut list, vec![shown("a", "2", "coffee")]);
        assert_eq!(list, [shown("b", "1", "milk"), shown("a", "2", "coffee")]);
        let many = (0..400).map(|i| shown(&i.to_string(), "1", "")).collect();
        note(&mut list, many);
        assert_eq!(list.len(), MOST_KEPT);
        assert_eq!(list.last().unwrap().id, "399");
    }

    #[test]
    fn corrections_say_what_was_told_and_what_holds() {
        let list = [shown("a", "1", "Deploys go out on Friday")];
        let replaced = json!({
            "id": "a", "change": "replaced", "version": "1-ended",
            "now": { "id": "b", "version": "7", "content": "Deploys go out on Monday" }
        });
        let (line, now) = correction(&replaced, &list).unwrap();
        assert_eq!(
            line,
            "- You were told: \"Deploys go out on Friday\" That has changed. Now: \"Deploys go out on Monday\"\n"
        );
        assert_eq!(
            now,
            [
                shown("a", "1-ended", "Deploys go out on Friday"),
                shown("b", "7", "Deploys go out on Monday")
            ]
        );
        let edited = json!({
            "id": "a", "change": "edited", "version": "2",
            "now": { "id": "a", "version": "2", "content": "Deploys go out daily" }
        });
        let (_, now) = correction(&edited, &list).unwrap();
        assert_eq!(now, [shown("a", "2", "Deploys go out daily")]);
        let gone = json!({ "id": "a", "change": "removed", "version": "removed", "now": null });
        let (line, _) = correction(&gone, &list).unwrap();
        assert!(line.ends_with("That memory was deleted.\n"), "{line}");
        let ended = json!({ "id": "a", "change": "ended", "version": "1-ended", "now": null });
        let (line, _) = correction(&ended, &list).unwrap();
        assert!(line.ends_with("That no longer holds.\n"), "{line}");
        // Nothing the assistant was told: nothing to correct.
        assert!(correction(&gone, &[]).is_none());
    }

    #[test]
    fn a_closed_reminder_is_told_as_closed() {
        let list = [shown("a", "1", "Rotate the key")];
        let done = json!({
            "id": "a", "change": "edited", "version": "2",
            "now": { "id": "a", "version": "2", "content": "Rotate the key",
                     "reminder": { "state": "done", "when": "the release is out", "due": null } }
        });
        let (line, _) = correction(&done, &list).unwrap();
        assert_eq!(line, "- The reminder \"Rotate the key\" is done.\n");
        let mut moved = done;
        moved["now"]["reminder"]["state"] = json!("moved");
        let (line, _) = correction(&moved, &list).unwrap();
        assert!(line.contains("Now: \"Rotate the key (when the release is out)\""));
    }
}
