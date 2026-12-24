//! Earlier conversations to compare a new one with. What several of them have
//! in common, and where one went the other way, is worth one lesson. It is
//! always drawn from the conversations, never from other lessons.

use std::collections::{BTreeMap, HashSet};

use mentedb::prelude::MemoryNode;
use serde_json::{Value, json};

use super::MenteDbServer;
use super::facts::{commands, now_us, place, project_tag, started};

/// The tag of a memory that tells what several cases have in common.
pub(crate) const LESSON: &str = "lesson";
/// Most earlier conversations handed out with a batch of turns.
const MAX_CASES: usize = 4;
const MAX_CASE_CHARS: usize = 8_000;
const MAX_SAID_CHARS: usize = 1_500;
const MAX_KNOWN_LESSONS: usize = 3;

/// Whether half of this memory would be worse than none: its end says when the
/// job or the lesson does not apply.
pub(crate) fn shown_whole(tags: &[String]) -> bool {
    tags.iter().any(|t| t == super::SKILL || t == LESSON)
}

/// What was said and run in these turns. Too long, and the beginning is left
/// out: how it ended matters most.
fn told(turns: &[&MemoryNode]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut chars = 0;
    for turn in turns.iter().rev() {
        let said: String = turn.content.chars().take(MAX_SAID_CHARS).collect();
        let part = match commands(turn) {
            Some(ran) => format!("{said}\n{ran}"),
            None => said,
        };
        chars += part.chars().count();
        if chars > MAX_CASE_CHARS && !parts.is_empty() {
            break;
        }
        parts.push(part);
    }
    parts.reverse();
    parts.join("\n\n")
}

impl MenteDbServer {
    /// The earlier conversations of the same project most like those in `batch`,
    /// by the commands that were run, the oldest first. A command that is run in
    /// every conversation says little, a rare one much.
    pub(super) fn earlier_cases(&self, batch: &[MemoryNode]) -> Vec<Value> {
        let here: HashSet<&str> = batch.iter().filter_map(|m| Some(place(m)?.0)).collect();
        let projects: HashSet<Option<&String>> = batch
            .iter()
            .filter(|m| commands(m).is_some())
            .map(project_tag)
            .collect();
        let ran: HashSet<&str> = batch
            .iter()
            .filter_map(commands)
            .flat_map(str::lines)
            .filter_map(started)
            .collect();
        if ran.is_empty() {
            return Vec::new();
        }
        let all = self
            .db
            .list_memories_page(Some("turn"), None, true, now_us(), 0, usize::MAX)
            .memories;
        let mut talks: BTreeMap<&str, Vec<&MemoryNode>> = BTreeMap::new();
        for turn in all.iter().filter(|m| projects.contains(&project_tag(m))) {
            if let Some((session, _)) = place(turn).filter(|(s, _)| !here.contains(s)) {
                talks.entry(session).or_default().push(turn);
            }
        }
        let shared: Vec<(&str, HashSet<&str>)> = talks
            .iter()
            .map(|(session, turns)| {
                let theirs = turns
                    .iter()
                    .filter_map(|m| commands(m))
                    .flat_map(str::lines)
                    .filter_map(started)
                    .filter(|c| ran.contains(c));
                (*session, theirs.collect())
            })
            .filter(|(_, theirs): &(&str, HashSet<&str>)| !theirs.is_empty())
            .collect();
        let weight = |c: &str| {
            let with = shared.iter().filter(|(_, theirs)| theirs.contains(c));
            ((shared.len() as f32 + 1.0) / with.count() as f32).ln()
        };
        let mut alike: Vec<(f32, u64, &str)> = shared
            .iter()
            .map(|(session, theirs)| {
                let last = talks[session].iter().map(|m| m.created_at).max();
                let score = theirs.iter().map(|c| weight(c)).sum();
                (score, last.unwrap_or(0), *session)
            })
            .collect();
        alike.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
        alike.truncate(MAX_CASES);
        alike.sort_by_key(|(_, last, _)| *last);
        alike
            .into_iter()
            .filter_map(|(_, _, session)| {
                let turns = talks.get_mut(session)?;
                turns.sort_by_key(|m| place(m).map(|(_, at)| at));
                let ids: Vec<String> = turns.iter().map(|m| m.id.to_string()).collect();
                Some(json!({
                    "project": super::project_of(turns[0]),
                    "turn_ids": ids,
                    "text": told(turns),
                }))
            })
            .collect()
    }

    /// The current lessons that name most of the commands in `batch`.
    pub(super) fn known_lessons(&self, batch: &[MemoryNode]) -> Vec<Value> {
        let ran: HashSet<&str> = batch
            .iter()
            .filter_map(commands)
            .flat_map(str::lines)
            .filter_map(started)
            .collect();
        let mut known: Vec<(usize, MemoryNode)> = self
            .db
            .list_memories_page(Some(LESSON), None, false, now_us(), 0, usize::MAX)
            .memories
            .into_iter()
            .filter(|m| self.is_current(m))
            .map(|m| (ran.iter().filter(|c| m.content.contains(**c)).count(), m))
            .filter(|(alike, _)| *alike > 0)
            .collect();
        known.sort_by_key(|(alike, m)| std::cmp::Reverse((*alike, m.created_at)));
        known
            .iter()
            .take(MAX_KNOWN_LESSONS)
            .map(|(_, m)| {
                json!({
                    "id": m.id.to_string(),
                    "project": super::project_of(m),
                    "text": m.content,
                })
            })
            .collect()
    }
}
