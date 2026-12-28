use super::*;

#[rmcp::tool_router(router = tool_router_consolidation, vis = "pub")]
impl MenteDbServer {
    #[rmcp::tool(
        description = "Merge clusters of similar episodic memories into one semantic memory each. Writes: the sources are closed, not deleted. Only looks at memories over a day old and read more than twice."
    )]
    async fn consolidate_memories(
        &self,
        Parameters(req): Parameters<ConsolidateMemoriesRequest>,
    ) -> Result<CallToolResult, McpError> {
        let min_cluster_size = req.min_cluster_size.unwrap_or(2);
        let similarity_threshold = req.similarity_threshold.unwrap_or(0.85);

        let candidates = self
            .db
            .find_consolidation_candidates(min_cluster_size, similarity_threshold)
            .map_err(|e| McpError::internal_error(format!("Consolidation failed: {e}"), None))?;

        if candidates.is_empty() {
            return Ok(CallToolResult::success(vec![ContentBlock::text(
                json!({ "status": "no_clusters", "clusters": [], "consolidated": [] }).to_string(),
            )]));
        }

        let mut consolidated_results: Vec<serde_json::Value> = Vec::new();
        for candidate in &candidates {
            match self.db.consolidate_cluster(&candidate.memories) {
                Ok(merged_id) => {
                    consolidated_results.push(json!({
                        "topic": candidate.topic,
                        "avg_similarity": candidate.avg_similarity,
                        "source_memory_ids": candidate.memories.iter().map(|id| id.to_string()).collect::<Vec<_>>(),
                        "merged_memory_id": merged_id.to_string(),
                    }));
                }
                Err(e) => {
                    tracing::warn!(topic = %candidate.topic, error = %e, "failed to consolidate cluster");
                }
            }
        }

        tracing::info!(
            clusters = candidates.len(),
            threshold = similarity_threshold,
            "memory consolidation complete"
        );

        Ok(CallToolResult::success(vec![ContentBlock::text(
            json!({
                "status": "complete",
                "clusters_found": candidates.len(),
                "consolidated": consolidated_results,
            })
            .to_string(),
        )]))
    }

    #[rmcp::tool(
        description = "Kept for compatibility, no need to call it. Decay is worked out when a memory is read, so this changes nothing."
    )]
    async fn apply_decay(&self) -> Result<CallToolResult, McpError> {
        let updated = self
            .db
            .apply_decay_global()
            .map_err(|e| McpError::internal_error(format!("Decay failed: {e}"), None))?;

        tracing::info!(updated, "decay applied globally");

        Ok(CallToolResult::success(vec![ContentBlock::text(
            json!({
                "status": "complete",
                "memories_updated": updated,
            })
            .to_string(),
        )]))
    }

    #[rmcp::tool(
        description = "Shorten one long memory to its key sentences. Overwrites the stored text and cannot be undone."
    )]
    async fn compress_memory(
        &self,
        Parameters(req): Parameters<CompressMemoryRequest>,
    ) -> Result<CallToolResult, McpError> {
        let id = match parse_uuid(&req.id) {
            Ok(id) => id,
            Err(e) => return error_result(&e),
        };

        let db = &*self.db;
        match find_memory_by_id(db, id) {
            Ok(Some(sm)) => {
                let compressed = self.db.compress_memory(&sm.memory);
                let original_length = sm.memory.content.len();

                // Persist compressed content
                let mut updated = sm.memory.clone();
                updated.content = compressed.compressed_content.clone();
                let _ = db.store(updated);

                tracing::info!(
                    id = %id,
                    original_len = original_length,
                    ratio = compressed.compression_ratio,
                    "memory compressed"
                );

                Ok(CallToolResult::success(vec![ContentBlock::text(
                    json!({
                        "id": id.to_string(),
                        "original_length": original_length,
                        "compressed_content": compressed.compressed_content,
                        "compression_ratio": compressed.compression_ratio,
                        "key_facts": compressed.key_facts,
                    })
                    .to_string(),
                )]))
            }
            Ok(None) => error_result(&format!("Memory not found: {id}")),
            Err(e) => error_result(&format!("Failed to get memory: {e}")),
        }
    }

    #[rmcp::tool(
        description = "Clean up faded memories. DELETES every episodic memory it marks archive or delete (old, low salience); there is no preview. Call only when the user asks for a cleanup."
    )]
    async fn evaluate_archival(&self) -> Result<CallToolResult, McpError> {
        let decisions = self
            .db
            .evaluate_archival_global()
            .map_err(|e| McpError::internal_error(format!("Archival eval failed: {e}"), None))?;

        let mut keep = Vec::new();
        let mut archive = Vec::new();
        let mut delete = Vec::new();
        let mut consolidate = Vec::new();

        for (id, decision) in &decisions {
            let id_str = id.to_string();
            match decision {
                ArchivalDecision::Keep => keep.push(id_str),
                ArchivalDecision::Archive | ArchivalDecision::Delete => {
                    let _ = self.db.forget(*id);
                    if matches!(decision, ArchivalDecision::Delete) {
                        delete.push(id_str);
                    } else {
                        archive.push(id_str);
                    }
                }
                ArchivalDecision::Consolidate(ids) => {
                    consolidate.push(json!({
                        "id": id_str,
                        "merge_with": ids.iter().map(|i| i.to_string()).collect::<Vec<_>>(),
                    }));
                }
            }
        }

        tracing::info!(
            total = decisions.len(),
            keep = keep.len(),
            archive = archive.len(),
            delete = delete.len(),
            consolidate = consolidate.len(),
            "archival evaluation complete"
        );

        Ok(CallToolResult::success(vec![ContentBlock::text(
            json!({
                "status": "complete",
                "total_evaluated": decisions.len(),
                "keep": { "count": keep.len(), "ids": keep },
                "archive": { "count": archive.len(), "ids": archive },
                "delete": { "count": delete.len(), "ids": delete },
                "consolidate": { "count": consolidate.len(), "items": consolidate },
            })
            .to_string(),
        )]))
    }

    #[rmcp::tool(
        description = "Permanently erase one memory when the user asks for it to be gone for good. Unlike forget_memory this also removes everything derived from it and overwrites its bytes on disk, and returns a receipt with hashes, never content. ancestors_kept names what it was made from, such as the conversation turn: set include_sources to erase that too."
    )]
    async fn erase_memory(
        &self,
        Parameters(req): Parameters<EraseMemoryRequest>,
    ) -> Result<CallToolResult, McpError> {
        let id = match parse_uuid(&req.id) {
            Ok(id) => MemoryId(id),
            Err(e) => return error_result(&e),
        };
        let opts = EraseOptions {
            include_sources: req.include_sources.unwrap_or(false),
            ..EraseOptions::default()
        };
        self.erasing(move |db| db.erase(id, opts)).await
    }

    #[rmcp::tool(
        description = "Permanently erase everything one session wrote, when the user asks for a whole conversation to be gone for good: its memories, everything derived from them, and every copy of their bytes on disk, with one receipt."
    )]
    async fn erase_session(
        &self,
        Parameters(req): Parameters<EraseSessionRequest>,
    ) -> Result<CallToolResult, McpError> {
        let opts = EraseOptions {
            include_sources: req.include_sources.unwrap_or(false),
            ..EraseOptions::default()
        };
        self.erasing(move |db| db.erase_session(&req.session_id, opts))
            .await
    }

    #[rmcp::tool(
        description = "Permanently ERASES every memory of one user or agent at once, with no preview: replaced ones too, everything derived from them, and every copy of their bytes on disk. Returns a receipt. Call only on an explicit request."
    )]
    async fn gdpr_forget(
        &self,
        Parameters(req): Parameters<GdprForgetRequest>,
    ) -> Result<CallToolResult, McpError> {
        let id = |v: &Option<String>| v.as_deref().map(parse_uuid).transpose();
        let (user, agent) = match (id(&req.user_id), id(&req.subject)) {
            (Ok(user), Ok(agent)) => (user.map(UserId), agent.map(AgentId)),
            (Err(e), _) | (_, Err(e)) => return error_result(&e),
        };
        tracing::info!(reason = %req.reason, "erasing all memories of an owner");
        let opts = EraseOptions {
            max_cascade: usize::MAX,
            ..EraseOptions::default()
        };
        self.erasing(move |db| db.erase_owner(agent, user, opts))
            .await
    }
}

impl MenteDbServer {
    /// Run an erase away from the threads that answer, and give its receipt.
    async fn erasing<R: serde::Serialize + Send + 'static>(
        &self,
        erase: impl FnOnce(&MenteDb) -> MenteResult<R> + Send + 'static,
    ) -> Result<CallToolResult, McpError> {
        let db = Arc::clone(&self.db);
        let done = tokio::task::spawn_blocking(move || erase(&db))
            .await
            .map_err(|e| McpError::internal_error(format!("Erase failed: {e}"), None))?;
        match done {
            Ok(receipt) => Ok(CallToolResult::success(vec![ContentBlock::text(
                json!({ "status": "erased", "receipt": receipt }).to_string(),
            )])),
            Err(e) => error_result(&format!("Could not erase: {e}")),
        }
    }
}
