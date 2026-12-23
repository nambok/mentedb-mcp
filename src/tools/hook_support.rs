//! Engine-backed helpers for the lifecycle hook daemon.
//!
//! These run inside the daemon process, which is the single owner of the
//! local database, so hooks and any MCP stdio clients never race on the
//! engine's in-memory index and cognitive state.

use super::*;

/// Most of what the user said in a session that comes back after a compaction.
const SAID_MAX: usize = 40;

pub(super) fn now_us() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

impl MenteDbServer {
    /// Recall context for a user prompt: hybrid search plus always-scoped
    /// memories plus pain warnings. Read-only, used by the UserPromptSubmit
    /// hook so nothing is stored until the turn completes.
    pub(crate) fn hook_context(&self, prompt: &str, k: usize) -> serde_json::Value {
        let db = &*self.db;
        let embedding = self.embedding_provider.embed(prompt).unwrap_or_default();

        let hits = db
            .recall_hybrid_at(&embedding, Some(prompt), k, now_us(), None, None, None)
            .unwrap_or_default();
        let mut memories = resolve_memory_ids(db, &hits);

        // Always-scoped memories are served every turn regardless of similarity.
        let seen: std::collections::HashSet<MemoryId> =
            memories.iter().map(|sm| sm.memory.id).collect();
        for sm in recall_all_memories(db) {
            if sm.memory.tags.iter().any(|t| t == "scope:always") && !seen.contains(&sm.memory.id) {
                memories.push(sm);
            }
        }

        let keywords: Vec<String> = prompt
            .split_whitespace()
            .map(|w| w.to_lowercase())
            .collect();
        let pains = db.get_pain_warnings(&keywords);

        json!({
            "memories": memories
                .iter()
                .map(|sm| {
                    let mut item = json!({
                        "content": sm.memory.content,
                        "memory_type": format!("{:?}", sm.memory.memory_type),
                        "scope": if sm.memory.tags.iter().any(|t| t == "scope:always") { "always" } else { "contextual" },
                    });
                    add_history(db, &sm.memory, &mut item);
                    item
                })
                .collect::<Vec<_>>(),
            "pain": pains
                .iter()
                .map(|p| json!({ "description": p.description, "intensity": p.intensity }))
                .collect::<Vec<_>>(),
        })
    }

    /// Session-start context: the accumulated user profile plus every
    /// always-scoped memory.
    ///
    /// `compacted` names a session whose conversation was just replaced by a
    /// summary: what the user said there that still holds comes back with it.
    pub(crate) fn hook_session_context(&self, compacted: Option<&str>) -> serde_json::Value {
        let db = &*self.db;
        let profile = db.user_profile();
        let always: Vec<MemoryNode> = recall_all_memories(db)
            .into_iter()
            .map(|sm| sm.memory)
            .filter(|m| m.tags.iter().any(|t| t == "scope:always"))
            // Shown above the rules, not as one of them.
            .filter(|m| !m.tags.iter().any(|t| t == USER_PROFILE))
            .collect();

        // A configured model does this in the background; then nobody is asked.
        let waiting = if self.llm().is_some() {
            0
        } else {
            self.waiting_turns()
        };
        json!({
            "profile": profile.as_ref().map(|m| &m.content),
            "profile_id": profile.as_ref().map(|m| m.id.to_string()),
            "always": always.iter().map(|m| &m.content).collect::<Vec<_>>(),
            // The same ones, for the client to keep track of what it shows.
            "always_in_view": always
                .iter()
                .map(|m| json!({ "id": m.id.to_string(), "version": db.version_in_view(m) }))
                .collect::<Vec<_>>(),
            "waiting_turns": waiting,
            "said": compacted.map(|s| self.said_in(s)).unwrap_or_default(),
        })
    }

    /// What the user said in a session that still holds, in their own right:
    /// rules first, then the rest, newest first.
    fn said_in(&self, session: &str) -> Vec<serde_json::Value> {
        let rule = |n: &MemoryNode| {
            matches!(
                n.memory_type,
                MemoryType::Procedural | MemoryType::AntiPattern | MemoryType::Correction
            )
        };
        let turns: std::collections::HashSet<MemoryId> =
            self.db.memory_ids_with_tag("turn").into_iter().collect();
        let mut said: Vec<MemoryNode> = self
            .db
            .memory_ids_in_session(session)
            .into_iter()
            .filter(|id| !turns.contains(id))
            .filter_map(|id| self.db.get_memory(id).ok())
            .filter(|n| rule(n) || n.memory_type == MemoryType::Semantic)
            .filter(|n| n.intention.is_none() && self.db.is_active_at(n, now_us()))
            // Shown already, at the top.
            .filter(|n| !n.tags.iter().any(|t| t == "scope:always"))
            .filter(|n| {
                let origin = n.provenance.as_ref();
                let status = origin.and_then(|p| p.status.as_ref());
                origin.and_then(|p| p.said_by.as_ref()) == Some(&mentedb::Speaker::User)
                    && match status {
                        None | Some(mentedb::Status::Stated) => true,
                        // "Never do X", said to turn X down.
                        Some(mentedb::Status::Rejected) => n.memory_type == MemoryType::AntiPattern,
                        _ => false,
                    }
            })
            .collect();
        let when = |n: &MemoryNode| n.event_time.unwrap_or(n.created_at);
        said.sort_by_key(|n| (!rule(n), std::cmp::Reverse(when(n))));
        said.truncate(SAID_MAX);
        said.iter()
            .map(|n| {
                json!({
                    "id": n.id.to_string(),
                    "version": self.db.version_in_view(n),
                    "content": n.content,
                })
            })
            .collect()
    }

    /// Store a lightweight episodic "action" note, captured live during a
    /// session (e.g. a file edit or command). Deliberately does NOT run the
    /// full process_turn pipeline: tool actions fire many times per turn, so
    /// this is a direct tagged store. Low salience lets decay and
    /// consolidation fold these into higher-level memories over time.
    pub(crate) fn hook_store_note(
        &self,
        content: &str,
        project: Option<&str>,
    ) -> anyhow::Result<()> {
        let embedding = self.embedding_provider.embed(content).unwrap_or_default();
        let mut node = MemoryNode::new(
            AgentId(Uuid::nil()),
            MemoryType::Episodic,
            content.to_string(),
            embedding,
        );
        node.tags.push("action".to_string());
        node.salience = 0.4;
        if let Some(p) = project {
            node.tags.push(format!("scope:project:{p}"));
        }
        self.db.store(node)?;
        Ok(())
    }
}
