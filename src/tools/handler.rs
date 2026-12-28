use super::*;

/// Tools that leave the database as it is.
const READ_ONLY_TOOLS: [&str; 15] = [
    "search_memories",
    "get_project_history",
    "get_memory",
    "recall_memory",
    "get_unprocessed_turns",
    "assemble_context",
    "get_stats",
    "get_related",
    "find_path",
    "get_subgraph",
    "find_contradictions",
    "detect_interference",
    "check_stream",
    "predict_topics",
    "get_cognitive_state",
];

#[rmcp::tool_handler(router = self.tool_router)]
impl ServerHandler for MenteDbServer {
    fn get_info(&self) -> InitializeResult {
        let mut instructions = String::from(
            "MenteDB gives you persistent memory across sessions. Start with these tools:\n\
             \n\
             1. process_turn: Call on EVERY turn. Pass user_message + assistant_response (can be empty). Returns past context, stores the turn, reports contradictions.\n\
             2. store_memory: Save important facts (preferences, decisions, corrections). Add type + tags. Use scope: 'always' for critical rules that must be surfaced every turn (e.g. 'never do X').\n\
             3. search_memories: Look up what you know. Pass a query OR a memory UUID for full content. Use proactively when the user mentions a project or topic.\n\
             4. forget_memory: Delete a memory when the user asks to forget. erase_memory or erase_session when it must be gone for good, also from the disk.\n\
             5. list_reminders, update_reminder: What the user wants to be reminded of, saved with store_memory and remind. Mark one done once the thing itself is done, not when you brought it up.\n\
             6. get_project_history: How a project went from first to last, with what was dropped and why.\n\
             7. get_unprocessed_turns and save_facts: only when asked to organize memories. Read a batch of stored turns, save the lasting facts in them.\n\
             \n\
             SCOPE: Set scope: 'always' for hard rules/constraints the user wants enforced every turn. Default 'contextual' is retrieved by similarity.\n\
             ACTION RULES: when the user states a rule about HOW to perform a class of action (commit message style, PR format, push policy), tag it trigger:<action> in lowercase kebab case: trigger:git-commit, trigger:pr-create, trigger:git-push. These surface automatically right before that action runs, so do NOT also mark them scope: 'always'.\n\
             TYPES: semantic (facts/preferences), procedural (how-to), correction (was wrong now right), anti_pattern (never do X), episodic (what happened), reasoning (why a decision was made).\n\
             QUALITY: One fact per memory. Self-contained. Include project context. Under 200 words. Don't store chitchat, temp info, or large code blocks.\n\
             USE THE CONTEXT: process_turn returns summaries with IDs. Reference them. Call search_memories(id) for full text.\n\
             If pain_warnings are returned, WARN the user. If contradictions > 0, flag it.\n\
             RESILIENCE: Even if process_turn fails or errors on a turn, ALWAYS call it again on the next turn. Never skip because of a prior failure.",
        );

        if !self.tool_router.has_route("process_turn") {
            instructions = crate::instructions_with_hooks(&instructions);
        }

        if self.using_hash_fallback {
            instructions.push_str(
                "\n\nWARNING: Running on test embeddings. \
                 Search results and context retrieval may be unreliable.",
            );
        }

        InitializeResult::new(
            ServerCapabilities::builder()
                .enable_tools()
                .enable_resources()
                .build(),
        )
        .with_server_info(Implementation::new(
            "mentedb-mcp",
            crate::version::current(),
        ))
        .with_instructions(&instructions)
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let _busy = self.activity.begin();
        if let Some(daemon) = &self.daemon {
            crate::daemon::settle(daemon).await;
        }
        let reads_only = READ_ONLY_TOOLS.contains(&request.name.as_ref());
        let call = rmcp::handler::server::tool::ToolCallContext::new(self, request, context);
        let result = crate::daemon::apart(self.tool_router.call(call)).await;
        // The index and the graph reach the disk on flush. Without it a killed
        // daemon would lose what this call was just told is stored.
        if !reads_only && let Err(e) = self.db.flush() {
            tracing::warn!(error = %e, "flush after a tool call failed");
        }
        result
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _cx: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<ListResourcesResult, McpError> {
        Ok(ListResourcesResult::with_all_items(vec![
            Resource::new("mentedb://stats", "stats"),
            Resource::new("mentedb://memories", "memories"),
        ]))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _cx: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<ReadResourceResponse, McpError> {
        self.read_resource_result(request).map(Into::into)
    }

    async fn list_resource_templates(
        &self,
        _request: Option<PaginatedRequestParams>,
        _cx: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<ListResourceTemplatesResult, McpError> {
        Ok(ListResourceTemplatesResult::with_all_items(vec![
            ResourceTemplate::new("mentedb://memories/{id}", "memory")
                .with_description("Access a specific memory by UUID")
                .with_mime_type("application/json"),
            ResourceTemplate::new("mentedb://cognitive/state", "cognitive_state")
                .with_description(
                    "Cognitive state: pain signals, phantom memories, trajectory predictions",
                )
                .with_mime_type("application/json"),
        ]))
    }
}

impl MenteDbServer {
    /// Serve a `resources/read` request for the URIs this server exposes.
    fn read_resource_result(
        &self,
        request: ReadResourceRequestParams,
    ) -> Result<ReadResourceResult, McpError> {
        let uri = &request.uri;
        let uri_str = uri.as_str();

        if uri_str == "mentedb://stats" {
            let db = &*self.db;
            let memory_count = db.memory_count();
            let stats = json!({
                "status": "operational",
                "engine": "mentedb",
                "version": env!("CARGO_PKG_VERSION"),
                "memory_count": memory_count,
            });
            return Ok(ReadResourceResult::new(vec![ResourceContents::text(
                stats.to_string(),
                uri.clone(),
            )]));
        }

        if uri_str == "mentedb://memories" {
            let tools: Vec<serde_json::Value> = vec![
                json!({ "name": "store_memory", "description": "Store a new memory with content, type, tags, metadata" }),
                json!({ "name": "get_memory", "description": "Retrieve a memory by UUID with full details" }),
                json!({ "name": "recall_memory", "description": "Recall a specific memory by UUID" }),
                json!({ "name": "search_memories", "description": "Semantic similarity search with type filtering" }),
                json!({ "name": "relate_memories", "description": "Create typed edges between memories" }),
                json!({ "name": "forget_memory", "description": "Delete a memory" }),
                json!({ "name": "forget_all", "description": "Delete ALL memories (requires confirm='CONFIRM')" }),
                json!({ "name": "ingest_conversation", "description": "Extract memories from raw conversation via LLM" }),
                json!({ "name": "assemble_context", "description": "Build optimized context window with token budget" }),
                json!({ "name": "get_related", "description": "Traverse relationships from a memory" }),
                json!({ "name": "find_path", "description": "Shortest path between memories" }),
                json!({ "name": "get_subgraph", "description": "Extract local neighborhood subgraph" }),
                json!({ "name": "find_contradictions", "description": "Find contradicting memories via graph edges" }),
                json!({ "name": "propagate_belief", "description": "Propagate confidence changes through graph" }),
                json!({ "name": "consolidate_memories", "description": "Cluster and merge similar memories" }),
                json!({ "name": "apply_decay", "description": "Time-based salience decay" }),
                json!({ "name": "compress_memory", "description": "Extract key sentences from a memory" }),
                json!({ "name": "evaluate_archival", "description": "Categorize memories for keep/archive/delete" }),
                json!({ "name": "erase_memory", "description": "Erase a memory for good, with a receipt" }),
                json!({ "name": "erase_session", "description": "Erase what a session wrote for good" }),
                json!({ "name": "gdpr_forget", "description": "Erase everything of a user or agent for good" }),
                json!({ "name": "record_pain", "description": "Record negative experiences for avoidance" }),
                json!({ "name": "detect_phantoms", "description": "Find knowledge gaps in content" }),
                json!({ "name": "resolve_phantom", "description": "Mark a knowledge gap as resolved" }),
                json!({ "name": "record_trajectory", "description": "Track conversation turns for prediction" }),
                json!({ "name": "predict_topics", "description": "Predict next topics from trajectory" }),
                json!({ "name": "detect_interference", "description": "Find confusable memory pairs" }),
                json!({ "name": "check_stream", "description": "Monitor LLM output for contradictions" }),
                json!({ "name": "write_inference", "description": "Write-time contradiction and edge detection" }),
                json!({ "name": "register_entity", "description": "Register entity for phantom detection" }),
                json!({ "name": "get_cognitive_state", "description": "Full cognitive state snapshot" }),
                json!({ "name": "get_unprocessed_turns", "description": "Stored turns not yet turned into facts" }),
                json!({ "name": "save_facts", "description": "Save facts taken from stored turns" }),
                json!({ "name": "get_project_history", "description": "How a project went, from first to last" }),
                json!({ "name": "list_reminders", "description": "What the user asked to be reminded of" }),
                json!({ "name": "update_reminder", "description": "Mark a reminder done, cancelled, moved or waiting" }),
                json!({ "name": "get_stats", "description": "Database statistics" }),
                json!({ "name": "process_turn", "description": "Process a conversation turn. Stores new memories and returns relevant context from past conversations. MUST be called every turn." }),
            ];
            let info = json!({
                "description": "MenteDB memory tools",
                "tool_count": tools.len(),
                "tools": tools,
            });
            return Ok(ReadResourceResult::new(vec![ResourceContents::text(
                info.to_string(),
                uri.clone(),
            )]));
        }

        if uri_str == "mentedb://cognitive/state" {
            let active_pain: Vec<serde_json::Value> = self
                .db
                .all_pain_signals()
                .iter()
                .map(|s| {
                    json!({
                        "memory_id": s.memory_id.to_string(),
                        "intensity": s.intensity,
                        "description": s.description,
                    })
                })
                .collect();

            let phantoms: Vec<serde_json::Value> = self
                .db
                .get_active_phantoms()
                .iter()
                .map(|p| {
                    json!({
                        "gap": p.gap_description,
                        "priority": format!("{:?}", p.priority),
                    })
                })
                .collect();

            let trajectory_info = self.db.get_resume_context();

            let result = json!({
                "pain_signals": active_pain,
                "phantom_memories": phantoms,
                "trajectory": trajectory_info,
            });

            return Ok(ReadResourceResult::new(vec![ResourceContents::text(
                result.to_string(),
                uri.clone(),
            )]));
        }

        if let Some(id_str) = uri_str.strip_prefix("mentedb://memories/") {
            let id = Uuid::parse_str(id_str).map_err(|e| {
                McpError::resource_not_found(
                    "invalid_uuid",
                    Some(json!({ "error": e.to_string() })),
                )
            })?;

            let db = &*self.db;
            match db.get_memory(MemoryId(id)) {
                Ok(mem) => {
                    let result = memory_node_to_json(&mem);
                    return Ok(ReadResourceResult::new(vec![ResourceContents::text(
                        result.to_string(),
                        uri.clone(),
                    )]));
                }
                Err(e) => {
                    return Err(McpError::resource_not_found(
                        "memory_not_found",
                        Some(json!({ "error": format!("Memory not found: {e}") })),
                    ));
                }
            }
        }

        Err(McpError::resource_not_found(
            "resource_not_found",
            Some(json!({ "uri": uri_str })),
        ))
    }
}
