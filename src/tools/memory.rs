use super::*;
use crate::remind::ProjectHistoryRequest;

/// Close a memory that is out of date. One that is closed already stays as it is.
fn retire(db: &MenteDb, id: MemoryId) -> mentedb::prelude::MenteResult<()> {
    if db.get_memory(id)?.is_invalidated() {
        return Ok(());
    }
    let now = u64::try_from(chrono::Utc::now().timestamp_micros()).unwrap_or(0);
    db.invalidate_memory(id, now)
}

#[rmcp::tool_router(router = tool_router_memory, vis = "pub")]
impl MenteDbServer {
    #[rmcp::tool(
        description = "Store an important fact, preference, decision, or correction. Use types: semantic (facts), procedural (how-to), correction (fixes), anti_pattern (mistakes to avoid). Add tags for retrieval. For rules about HOW to perform an action (commit style, PR format), add a trigger:<action> tag (trigger:git-commit, trigger:pr-create) so the rule surfaces right before that action runs. When the user asks to be reminded of something, say when in remind."
    )]
    async fn store_memory(
        &self,
        Parameters(req): Parameters<StoreMemoryRequest>,
    ) -> Result<CallToolResult, McpError> {
        // Cap content at 4KB to prevent context window abuse
        const MAX_CONTENT_BYTES: usize = 4096;
        if req.content.len() > MAX_CONTENT_BYTES {
            return error_result(&format!(
                "Content too large ({} bytes, max {}). Summarize before storing.",
                req.content.len(),
                MAX_CONTENT_BYTES
            ));
        }

        let memory_type = match parse_memory_type(&req.memory_type) {
            Ok(mt) => mt,
            Err(e) => return error_result(&e),
        };

        let embedding = self
            .embedding_provider
            .embed(&req.content)
            .map_err(|e| McpError::internal_error(format!("Embedding failed: {e}"), None))?;
        let agent_id = match req.agent_id.as_deref() {
            Some(id_str) => match parse_uuid(id_str) {
                Ok(id) => id,
                Err(e) => return error_result(&e),
            },
            None => Uuid::nil(),
        };
        let mut node = MemoryNode::new(AgentId(agent_id), memory_type, req.content, embedding);

        if let Some(date) = req.date.as_deref().filter(|d| !d.trim().is_empty()) {
            match super::reminders::past_time(date) {
                Ok(at) => node.created_at = at.min(node.created_at),
                Err(e) => return error_result(&e),
            }
        }
        node.situations = super::facts::situations(&req.situations);
        if let Some(remind) = &req.remind {
            match super::reminders::intention(remind) {
                Ok((intention, moments)) => {
                    node.intention = Some(intention);
                    node.situations = moments;
                }
                Err(e) => return error_result(&e),
            }
        }
        node.provenance = Some(Provenance::new(SourceKind::Mcp, node.agent_id).with_origin(
            req.said_by.as_deref().and_then(Speaker::parse),
            req.status.as_deref().and_then(Status::parse),
        ));

        let mut tags = req.tags.unwrap_or_default();
        // Scope tag: 'always' memories are surfaced on every process_turn.
        if !tags.iter().any(|t| t.starts_with("scope:")) {
            let scope = match req.scope.as_deref() {
                None | Some("contextual") => "contextual",
                Some("always") => "always",
                Some(other) => {
                    return error_result(&format!(
                        "Invalid scope '{other}' (expected 'contextual' or 'always')"
                    ));
                }
            };
            tags.push(format!("scope:{scope}"));
        }
        node.tags = tags;

        if let Some(metadata) = req.metadata {
            for (k, v) in metadata {
                let attr = match v {
                    serde_json::Value::String(s) => AttributeValue::String(s),
                    serde_json::Value::Number(n) => {
                        if let Some(i) = n.as_i64() {
                            AttributeValue::Integer(i)
                        } else if let Some(f) = n.as_f64() {
                            AttributeValue::Float(f)
                        } else {
                            AttributeValue::String(n.to_string())
                        }
                    }
                    serde_json::Value::Bool(b) => AttributeValue::Boolean(b),
                    other => AttributeValue::String(other.to_string()),
                };
                node.attributes.insert(k, attr);
            }
        }

        let id = node.id;
        let db = &*self.db;
        match db.store_with_outcome(node) {
            Ok(outcome) => {
                let id = stored_id(id, &outcome);
                let status = match outcome {
                    StoreOutcome::Stored => "stored",
                    StoreOutcome::Duplicate { .. } => "duplicate",
                };
                tracing::info!(id = %id, memory_type = %req.memory_type, status, "memory stored");
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    json!({ "id": id.to_string(), "status": status }).to_string(),
                )]))
            }
            Err(e) => {
                tracing::error!(error = %e, "store_memory failed");
                error_result(&format!("Failed to store memory: {e}"))
            }
        }
    }

    #[rmcp::tool(
        description = "Get one memory by UUID. Same as get_memory; use search_memories to look something up by topic."
    )]
    async fn recall_memory(
        &self,
        Parameters(req): Parameters<RecallMemoryRequest>,
    ) -> Result<CallToolResult, McpError> {
        let id = match parse_uuid(&req.id) {
            Ok(id) => id,
            Err(e) => return error_result(&e),
        };

        let db = &*self.db;
        match find_memory_by_id(db, id) {
            Ok(Some(sm)) => {
                tracing::info!(id = %id, "memory recalled");
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    memory_node_to_json(&sm.memory).to_string(),
                )]))
            }
            Ok(None) => {
                tracing::warn!(id = %id, "memory not found");
                error_result(&format!("Memory not found: {id}"))
            }
            Err(e) => {
                tracing::error!(id = %id, error = %e, "recall_memory failed");
                error_result(&format!("Recall failed: {e}"))
            }
        }
    }

    #[rmcp::tool(
        description = "Search memories by meaning and keyword, or pass a memory UUID to get its full text. Use to look up a topic, or to read a shortened context entry in full."
    )]
    async fn search_memories(
        &self,
        Parameters(req): Parameters<SearchMemoriesRequest>,
    ) -> Result<CallToolResult, McpError> {
        // If the query looks like a UUID, do a direct ID lookup
        if let Ok(uuid) = Uuid::parse_str(req.query.trim()) {
            let db = &*self.db;
            if let Ok(Some(mem)) = find_memory_by_id(db, uuid) {
                let mut item = json!({
                    "id": uuid.to_string(),
                    "content": mem.memory.content,
                    "memory_type": format!("{:?}", mem.memory.memory_type),
                    "tags": mem.memory.tags,
                    "salience": mem.memory.salience,
                    "created_at": mem.memory.created_at,
                });
                add_history(db, &mem.memory, &mut item);
                return Ok(CallToolResult::success(vec![ContentBlock::text(
                    item.to_string(),
                )]));
            } else {
                return error_result(&format!("Memory not found: {uuid}"));
            }
        }

        let k = req.limit.unwrap_or(10);

        if self.using_hash_fallback {
            tracing::warn!(
                "Search results may be unreliable: embedding model failed to load, using hash fallback"
            );
        }

        let embedding = self
            .embedding_provider
            .embed(&req.query)
            .map_err(|e| McpError::internal_error(format!("Embedding failed: {e}"), None))?;

        let type_filter = match req.memory_type.as_deref() {
            Some(t) => Some(parse_memory_type(t).map_err(|e| {
                McpError::internal_error(format!("Invalid memory_type filter: {e}"), None)
            })?),
            None => None,
        };

        let db = &*self.db;
        // Fetch extra candidates when filtering by type since some will be excluded
        let fetch_k = if type_filter.is_some() { k * 3 } else { k };
        match db.recall_hybrid_at(
            &embedding,
            Some(&req.query),
            fetch_k,
            super::hook_support::now_us(),
            None,
            None,
            None,
        ) {
            Ok(results) => {
                tracing::info!(query = %req.query, k = k, results = results.len(), "search completed");
                let mut items: Vec<serde_json::Value> = Vec::new();
                for (id, score) in &results {
                    if let Ok(Some(mem)) = find_memory_by_id(db, id.0) {
                        if let Some(ref tf) = type_filter
                            && mem.memory.memory_type != *tf
                        {
                            continue;
                        }
                        let boosted_score = if mem.memory.memory_type == MemoryType::AntiPattern {
                            score * 1.5
                        } else {
                            *score
                        };
                        let mut item = json!({
                            "id": id.to_string(),
                            "score": boosted_score,
                            "content": mem.memory.content,
                            "memory_type": format!("{:?}", mem.memory.memory_type),
                            "tags": mem.memory.tags,
                            "salience": mem.memory.salience,
                        });
                        add_history(db, &mem.memory, &mut item);
                        items.push(item);
                    } else {
                        if type_filter.is_some() {
                            continue;
                        }
                        items.push(json!({ "id": id.to_string(), "score": score }));
                    }
                }
                // Re-sort by score so boosted anti-patterns bubble up, then truncate
                items.sort_by(|a, b| {
                    let sa = a["score"].as_f64().unwrap_or(0.0);
                    let sb = b["score"].as_f64().unwrap_or(0.0);
                    sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
                });
                items.truncate(k);
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    json!({ "results": items, "count": items.len() }).to_string(),
                )]))
            }
            Err(e) => {
                tracing::error!(query = %req.query, error = %e, "search_memories failed");
                error_result(&format!("Search failed: {e}"))
            }
        }
    }

    #[rmcp::tool(
        description = "How a project went, from first to last: what was decided, tried, dropped and replaced, with dates. Use it when the user asks how something came about, what was tried before or why it is the way it is now. A search finds what resembles the question, this also what came before and after it."
    )]
    async fn get_project_history(
        &self,
        Parameters(req): Parameters<ProjectHistoryRequest>,
    ) -> Result<CallToolResult, McpError> {
        /// About 3,000 tokens.
        const ROOM: usize = 13_000;
        const NAMES: usize = 60;
        let (project, question) = (req.project.trim(), req.question.trim());
        if project.is_empty() || question.is_empty() {
            return error_result("project and question are required");
        }
        let mut names: Vec<(String, u64)> = self.db.scope_counts().by_project.into_iter().collect();
        names.retain(|(_, count)| *count > 0);
        names.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let name = names
            .iter()
            .map(|(n, _)| n.as_str())
            .find(|n| n.to_lowercase() == project.to_lowercase())
            .unwrap_or(project);
        let told = match self
            .db
            .project_history(name, question, ROOM, None, None, &HIDDEN_TAGS)
        {
            Ok(told) => told,
            Err(e) => return error_result(&format!("Reading the project failed: {e}")),
        };
        let result = if told.facts.is_empty() {
            let known: Vec<&str> = names.iter().take(NAMES).map(|(n, _)| n.as_str()).collect();
            json!({ "project": project, "history": [], "known_projects": known })
        } else {
            let history: Vec<serde_json::Value> = told
                .facts
                .iter()
                .map(|n| {
                    let mut item = json!({ "date": n.date(), "content": n.content });
                    if let Some(note) = n.origin_note() {
                        item["note"] = json!(note);
                    }
                    if let Some(until) = n.valid_until {
                        item["until"] = json!(mentedb::core::memory::date_text(until));
                    }
                    item
                })
                .collect();
            json!({ "project": name, "history": history, "left_out": told.left_out })
        };
        Ok(CallToolResult::success(vec![ContentBlock::text(
            result.to_string(),
        )]))
    }

    #[rmcp::tool(
        description = "Get a specific memory by UUID. Returns all fields including content, type, tags, metadata, timestamps, salience, and confidence."
    )]
    async fn get_memory(
        &self,
        Parameters(req): Parameters<GetMemoryRequest>,
    ) -> Result<CallToolResult, McpError> {
        let id = match parse_uuid(&req.id) {
            Ok(id) => id,
            Err(e) => return error_result(&e),
        };

        let db = &*self.db;
        match find_memory_by_id(db, id) {
            Ok(Some(sm)) => {
                tracing::info!(id = %id, "memory retrieved");
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    memory_node_to_json(&sm.memory).to_string(),
                )]))
            }
            Ok(None) => {
                tracing::warn!(id = %id, "memory not found");
                error_result(&format!("Memory not found: {id}"))
            }
            Err(e) => {
                tracing::error!(id = %id, error = %e, "get_memory failed");
                error_result(&format!("Failed to get memory: {e}"))
            }
        }
    }

    #[rmcp::tool(
        description = "Delete one memory by ID when the user asks to forget it. It does not come back from the conversation it was drawn from. If a fact only changed, store the new one instead; if it is out of date with nothing in its place, set keep_history."
    )]
    async fn forget_memory(
        &self,
        Parameters(req): Parameters<ForgetMemoryRequest>,
    ) -> Result<CallToolResult, McpError> {
        let id = match parse_uuid(&req.id) {
            Ok(id) => id,
            Err(e) => return error_result(&e),
        };

        if let Some(reason) = &req.reason {
            tracing::info!(id = %id, reason = %reason, "forgetting memory");
        }

        let db = &*self.db;
        if req.keep_history.unwrap_or(false) {
            return match retire(db, MemoryId(id)) {
                Ok(()) => Ok(CallToolResult::success(vec![ContentBlock::text(
                    json!({ "status": "retired", "id": id.to_string() }).to_string(),
                )])),
                Err(e) => error_result(&format!("Failed to retire memory: {e}")),
            };
        }
        match db.forget_as_asked(MemoryId(id)) {
            Ok(()) => {
                tracing::info!(id = %id, "memory forgotten");
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    json!({ "status": "forgotten", "id": id.to_string() }).to_string(),
                )]))
            }
            Err(e) => {
                tracing::error!(id = %id, error = %e, "forget_memory failed");
                error_result(&format!("Failed to forget memory: {e}"))
            }
        }
    }

    #[rmcp::tool(
        description = "Erase ALL memories for good, from the disk too. Requires confirm='CONFIRM' as a safety check. Use when the user explicitly asks to reset, clear, or start fresh."
    )]
    async fn forget_all(
        &self,
        Parameters(req): Parameters<ForgetAllRequest>,
    ) -> Result<CallToolResult, McpError> {
        if req.confirm != "CONFIRM" {
            return error_result(
                "Safety check failed. Set confirm to exactly 'CONFIRM' to delete all memories.",
            );
        }

        let reason = req.reason.as_deref().unwrap_or("user requested reset");
        tracing::warn!(reason = %reason, "erasing ALL memories");

        let db = Arc::clone(&self.db);
        let done = tokio::task::spawn_blocking(move || erase_everything(&db))
            .await
            .map_err(|e| McpError::internal_error(format!("Reset failed: {e}"), None))?;
        let (total, residual) = match done {
            Ok(done) => done,
            Err(e) => return error_result(&format!("Could not erase everything: {e}")),
        };
        Ok(CallToolResult::success(vec![ContentBlock::text(
            json!({
                "status": "reset_complete",
                "total_found": total,
                "forgotten": total.saturating_sub(self.db.memory_count()),
                "residual_found": residual,
                "reason": reason,
            })
            .to_string(),
        )]))
    }
}

/// Erase owner by owner until nothing is left. Gives how many memories there
/// were, and whether a check of the files still found any of their bytes.
fn erase_everything(db: &MenteDb) -> MenteResult<(usize, bool)> {
    let total = db.memory_count();
    let mut residual = false;
    let users: std::collections::HashSet<UserId> = recall_all_memories(db)
        .into_iter()
        .map(|m| m.memory.user_id)
        .collect();
    for user in users {
        let opts = EraseOptions {
            max_cascade: usize::MAX,
            ..EraseOptions::default()
        };
        let receipt = db.erase_owner(None, Some(user), opts)?;
        residual |= receipt.verification.is_some_and(|v| v.residual_found);
    }
    Ok((total, residual))
}
