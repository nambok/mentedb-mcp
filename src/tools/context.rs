use super::*;

#[rmcp::tool_router(router = tool_router_context, vis = "pub")]
impl MenteDbServer {
    #[rmcp::tool(
        description = "Build one block of text from the memories that match a query, within a token budget. Token counts are estimates. For a normal turn use process_turn."
    )]
    async fn assemble_context(
        &self,
        Parameters(req): Parameters<AssembleContextRequest>,
    ) -> Result<CallToolResult, McpError> {
        let format = match req.format.as_deref().unwrap_or("structured") {
            "compact" => OutputFormat::Compact,
            "delta" => OutputFormat::Delta,
            _ => OutputFormat::Structured,
        };

        let embedding = self
            .embedding_provider
            .embed(&req.query)
            .map_err(|e| McpError::internal_error(format!("Embedding failed: {e}"), None))?;

        let db = &*self.db;
        match db.recall_hybrid_at(
            &embedding,
            Some(&req.query),
            50,
            super::hook_support::now_us(),
            None,
            None,
            None,
        ) {
            Ok(results) => {
                let scored_memories: Vec<ScoredMemory> = results
                    .iter()
                    .filter_map(|(id, score)| {
                        find_memory_by_id(db, id.0)
                            .ok()
                            .flatten()
                            .map(|sm| ScoredMemory {
                                memory: sm.memory,
                                score: *score,
                            })
                    })
                    .collect();

                let config = AssemblyConfig {
                    token_budget: req.token_budget,
                    format,
                    include_edges: false,
                    include_metadata: true,
                };

                let window = if matches!(config.format, OutputFormat::Delta) {
                    let mut sent = self.sent_context.lock().await;
                    let before = sent.last_served.clone();
                    let matched: Vec<MemoryId> =
                        scored_memories.iter().map(|sm| sm.memory.id).collect();
                    let window = ContextAssembler::assemble_delta(
                        scored_memories,
                        vec![],
                        &mut sent,
                        &config,
                    );
                    // The engine counts every match as sent. What did not fit
                    // the budget was not, and has to come next time.
                    let served: Vec<MemoryId> = window
                        .blocks
                        .iter()
                        .flat_map(|b| b.memories.iter().map(|sm| sm.memory.id))
                        .chain(matched.into_iter().filter(|id| before.contains(id)))
                        .collect();
                    sent.update(&served);
                    window
                } else {
                    ContextAssembler::assemble(scored_memories, vec![], &config)
                };

                let blocks_json: Vec<serde_json::Value> = window
                    .blocks
                    .iter()
                    .map(|b| {
                        json!({
                            "zone": format!("{:?}", b.zone),
                            "memory_count": b.memories.len(),
                            "estimated_tokens": b.estimated_tokens,
                            "memories": b.memories.iter().map(|sm| json!({
                                "id": sm.memory.id.to_string(),
                                "content": sm.memory.content,
                                "memory_type": format!("{:?}", sm.memory.memory_type),
                                "score": sm.score,
                            })).collect::<Vec<_>>(),
                        })
                    })
                    .collect();

                let result = json!({
                    "query": req.query,
                    "token_budget": req.token_budget,
                    "total_tokens": window.total_tokens,
                    "format": window.format,
                    "blocks": blocks_json,
                    "metadata": {
                        "total_candidates": window.metadata.total_candidates,
                        "included_count": window.metadata.included_count,
                        "excluded_count": window.metadata.excluded_count,
                        "zones_used": window.metadata.zones_used,
                    },
                });
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    result.to_string(),
                )]))
            }
            Err(e) => error_result(&format!("Context assembly failed: {e}")),
        }
    }

    #[rmcp::tool(description = "Get the memory count and server version.")]
    async fn get_stats(&self) -> Result<CallToolResult, McpError> {
        let db = &*self.db;
        let memory_count = db.memory_count();
        let result = json!({
            "status": "operational",
            "engine": "mentedb",
            "version": env!("CARGO_PKG_VERSION"),
            "memory_count": memory_count,
        });
        Ok(CallToolResult::success(vec![ContentBlock::text(
            result.to_string(),
        )]))
    }
}
