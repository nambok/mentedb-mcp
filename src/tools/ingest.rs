use super::*;

#[rmcp::tool_router(router = tool_router_ingest, vis = "pub")]
impl MenteDbServer {
    #[rmcp::tool(
        description = "Extract memories from a past conversation with a language model and store them. Pass a real provider: the default, mock, stores placeholder facts. Not for the current turn, use process_turn."
    )]
    async fn ingest_conversation(
        &self,
        Parameters(req): Parameters<IngestConversationRequest>,
    ) -> Result<CallToolResult, McpError> {
        // The configured model belongs to the configured provider. A call that
        // names another one gets neither its key nor its model name.
        let configured = self.llm().map(|l| l.config.clone());
        let provider_name = match &req.provider {
            Some(p) => p.trim().to_lowercase(),
            None => configured
                .as_ref()
                .map_or("mock".to_string(), |c| c.provider.clone()),
        };
        let configured = configured.filter(|c| c.provider == provider_name);
        let llm = LlmConfig::new(
            &provider_name,
            req.api_key
                .or_else(|| configured.as_ref().and_then(|c| c.api_key.clone())),
            req.model.or_else(|| configured.and_then(|c| c.model)),
        );

        let agent_id = match req.agent_id.as_deref() {
            Some(id_str) => match parse_uuid(id_str) {
                Ok(id) => id,
                Err(e) => return error_result(&e),
            },
            None => Uuid::nil(),
        };

        let config = match llm.map(|l| l.extraction()) {
            None => ExtractionConfig::default(),
            Some(Ok(config)) => config,
            Some(Err(e)) => return error_result(&e),
        };

        // Gather existing memories for dedup/contradiction checks via HNSW
        let existing_memories = {
            let db = &*self.db;
            let conv_embedding = self
                .embedding_provider
                .embed(&req.conversation)
                .map_err(|e| McpError::internal_error(format!("Embedding failed: {e}"), None))?;
            let similar = db.recall_similar(&conv_embedding, 20).unwrap_or_default();
            resolve_memory_ids(db, &similar)
                .into_iter()
                .map(|sm| sm.memory)
                .collect::<Vec<MemoryNode>>()
        };

        let result = if provider_name == "mock" {
            let mock_provider = MockExtractionProvider::with_realistic_response();
            let pipeline = ExtractionPipeline::new(mock_provider, config);
            pipeline
                .process(
                    &req.conversation,
                    &existing_memories,
                    self.embedding_provider.as_ref(),
                )
                .await
                .map_err(|e| McpError::internal_error(friendly_extraction_error(&e), None))?
        } else {
            let http_provider = mentedb_extraction::HttpExtractionProvider::new(config)
                .map_err(|e| McpError::internal_error(friendly_extraction_error(&e), None))?;
            let pipeline = ExtractionPipeline::new(http_provider, ExtractionConfig::default());
            pipeline
                .process(
                    &req.conversation,
                    &existing_memories,
                    self.embedding_provider.as_ref(),
                )
                .await
                .map_err(|e| McpError::internal_error(friendly_extraction_error(&e), None))?
        };

        let db = &*self.db;
        let stored_ids =
            store_extraction_results(&result, db, self.embedding_provider.as_ref(), agent_id)?;

        let stats = &result.stats;
        tracing::info!(
            stored = stored_ids.len(),
            rejected_quality = stats.rejected_quality,
            rejected_duplicate = stats.rejected_duplicate,
            contradictions = stats.contradictions_found,
            "conversation ingestion complete"
        );

        let response = json!({
            "status": "complete",
            "stats": {
                "total_extracted": stats.total_extracted,
                "accepted": stats.accepted,
                "rejected_quality": stats.rejected_quality,
                "rejected_duplicate": stats.rejected_duplicate,
                "contradictions_found": stats.contradictions_found,
            },
            "stored_ids": stored_ids,
        });

        Ok(CallToolResult::success(vec![ContentBlock::text(
            response.to_string(),
        )]))
    }
}
