//! Things that go by another name now. A new name mostly comes up in passing,
//! and often nobody says the earlier one. The assistant then gets what is
//! saved about things like it, and says which one it is.

use super::facts::{FactInput, NewName, has_tag};
use super::*;

use mentedb::Renamed;
use mentedb::recall::RecallRequest;

/// Most changes of name taken from one batch.
const MOST: usize = 5;
/// Memories handed out to find an earlier name, for each of the two searches.
const LOOKED_AT: usize = 16;
const CHARS: usize = 300;

pub(super) fn mentions(text: &str, name: &str) -> bool {
    text.to_lowercase().contains(&name.trim().to_lowercase())
}

impl MenteDbServer {
    /// Saved facts closest to `text`, not turns and not reminders.
    fn facts_near(&self, text: &str, most: usize) -> Vec<MemoryNode> {
        let vector = self.db.embed_text(text).ok().flatten().unwrap_or_default();
        if vector.is_empty() {
            return Vec::new();
        }
        let found = self.db.recall_detailed(&RecallRequest {
            query_text: Some(text),
            ..RecallRequest::new(&vector, most * 2)
        });
        let hits = found.map(|f| f.hits).unwrap_or_default();
        hits.iter()
            .filter_map(|h| self.db.get_memory(h.id).ok())
            .filter(|n| n.memory_type != MemoryType::Episodic && n.intention.is_none())
            .filter(|n| !HIDDEN_TAGS.iter().any(|t| has_tag(n, t)))
            .take(most)
            .collect()
    }

    /// The texts of these turns.
    fn texts_of(&self, turns: &[String]) -> impl Iterator<Item = String> {
        turns.iter().filter_map(|id| {
            let id = parse_uuid(id.trim()).map(MemoryId).ok()?;
            self.db.get_memory(id).ok().map(|n| n.content)
        })
    }

    /// Whether a fact from before these turns speaks of `name`.
    fn is_known(&self, name: &str, turns: &[String]) -> bool {
        let turns: Vec<MemoryId> = turns
            .iter()
            .filter_map(|id| parse_uuid(id.trim()).map(MemoryId).ok())
            .collect();
        let graph = self.db.graph();
        let from_them = |fact: &MemoryNode| {
            let sources = graph.graph().outgoing(fact.id);
            sources
                .iter()
                .any(|(to, e)| e.edge_type == EdgeType::Derived && turns.contains(to))
        };
        self.facts_near(name, 40)
            .iter()
            .any(|fact| mentions(&fact.content, name) && !from_them(fact))
    }

    /// Both names the right way round. The one that memories knew before is
    /// the earlier one, whatever the model made of the sentence.
    fn in_order(&self, names: Renamed, turns: &[String]) -> Renamed {
        if self.is_known(&names.new, turns) && !self.is_known(&names.old, turns) {
            return Renamed {
                old: names.new,
                new: names.old,
            };
        }
        names
    }

    /// Puts each change of name with both names on the fact that tells it, or
    /// on one of its own, and returns those that lack the earlier name.
    pub(super) fn put_names(
        &self,
        given: Vec<NewName>,
        facts: &mut Vec<FactInput>,
    ) -> Vec<NewName> {
        let mut open = Vec::new();
        for name in given.into_iter().take(MOST) {
            let old = name.old.as_deref().map(str::trim).unwrap_or_default();
            if old.is_empty() {
                // Worth knowing even if the earlier name is never found.
                if !facts.iter().any(|f| mentions(&f.content, &name.new)) {
                    facts.extend(FactInput::of_new_name(&name));
                }
                open.push(name);
                continue;
            }
            let written = Renamed {
                old: old.to_string(),
                new: name.new.clone(),
            };
            let checked = written.checked();
            let Some(names) = checked.map(|n| self.in_order(n, &name.source_turn_ids)) else {
                continue;
            };
            let tells = |f: &&mut FactInput| {
                mentions(&f.content, &names.old) && mentions(&f.content, &names.new)
            };
            if let Some(fact) = facts.iter_mut().find(tells) {
                fact.renamed = Some(names.into());
                continue;
            }
            let said = self
                .texts_of(&name.source_turn_ids)
                .any(|turn| mentions(&turn, &names.old));
            facts.push(FactInput::of_names(names, said, name.source_turn_ids));
        }
        open
    }

    /// For each new name without an earlier one, the memories to find it in.
    pub(super) fn earlier_names(&self, open: &[NewName]) -> Vec<serde_json::Value> {
        let mut out = Vec::new();
        for name in open {
            let what = name.what.as_deref().unwrap_or_default();
            let said = self.texts_of(&name.source_turn_ids);
            let mut memories: Vec<String> = Vec::new();
            for text in std::iter::once(what.to_string()).chain(said.take(1)) {
                for fact in self.facts_near(&text, LOOKED_AT) {
                    let fact: String = fact.content.chars().take(CHARS).collect();
                    if !mentions(&fact, &name.new) && !memories.contains(&fact) {
                        memories.push(fact);
                    }
                }
            }
            if !memories.is_empty() {
                out.push(serde_json::json!({
                    "new": name.new,
                    "what": name.what,
                    "source_turn_ids": name.source_turn_ids,
                    "memories": memories,
                }));
            }
        }
        out
    }
}
