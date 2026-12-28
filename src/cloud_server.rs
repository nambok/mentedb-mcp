use rmcp::ErrorData as McpError;
use rmcp::RoleServer;
use rmcp::ServerHandler;
use rmcp::ServiceExt;
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::tool::ToolCallContext;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::*;
use rmcp::service::RequestContext;
use rmcp::transport::io::stdio;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::cloud_client::CloudClient;
use crate::remind::{ListRemindersRequest, ProjectHistoryRequest, Remind, UpdateReminderRequest};

// -- Request types (match the cloud API's expected arguments) --

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub struct ProcessTurnRequest {
    #[schemars(
        description = "The user's message or question from this turn. Used for context retrieval and memory extraction."
    )]
    pub user_message: String,
    #[schemars(
        description = "The assistant's response from this turn. Can be empty if calling before drafting a response."
    )]
    pub assistant_response: Option<String>,
    #[schemars(
        description = "Conversation turn number (monotonically increasing). Used for trajectory tracking."
    )]
    pub turn_id: u64,
    #[schemars(
        description = "Current project or workspace name for scoping memories, e.g. 'mentedb-mcp' or 'my-app'."
    )]
    pub project_context: Option<String>,
    #[schemars(description = "Optional agent UUID. Defaults to nil UUID if not provided.")]
    pub agent_id: Option<String>,
    #[schemars(
        description = "Originating session id; stored turns are tagged with it so injection recall can exclude the requesting session's own turns."
    )]
    pub session_id: Option<String>,
    #[schemars(
        description = "Commands run in this turn, in order. After one that failed, a new line with FAILED: and the error. How a finished job was done is learned from them"
    )]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub commands: Vec<String>,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub struct StoreMemoryItem {
    #[schemars(description = "The text content of the memory to store")]
    pub content: String,
    #[schemars(
        description = "Memory type: episodic, semantic, procedural, anti_pattern, reasoning, or correction"
    )]
    pub memory_type: String,
    #[schemars(description = "Optional tags for categorization")]
    pub tags: Option<Vec<String>>,
    #[schemars(description = "Memory scope: 'contextual' (default) or 'always'")]
    pub scope: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub struct StoreMemoriesRequest {
    #[schemars(description = "Memories to store in one batch transaction (at most 100)")]
    pub memories: Vec<StoreMemoryItem>,
    #[schemars(
        description = "Optional agent UUID; stored memories belong to this agent for scoped retrieval"
    )]
    pub agent_id: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub struct StoreMemoryRequest {
    #[schemars(description = "The text content of the memory to store")]
    pub content: String,
    #[schemars(
        description = "Memory type: episodic, semantic, procedural, anti_pattern, reasoning, or correction"
    )]
    pub memory_type: String,
    #[schemars(description = "Optional tags for categorization")]
    pub tags: Option<Vec<String>>,
    #[schemars(
        description = "Memory scope: 'contextual' (default) = retrieved by semantic similarity. 'always' = returned on every process_turn call, regardless of conversation topic."
    )]
    pub scope: Option<String>,
    #[schemars(
        description = "Makes this a reminder: content says what is to be done, this says when. It comes up at that time or moment until it is marked done or cancelled with update_reminder. Reminders the user asks for in conversation are saved for you"
    )]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remind: Option<Remind>,
    #[schemars(
        description = "For a procedural or anti_pattern memory: 3 to 5 messages someone might send at a moment when it matters without thinking of it, each different and in other words than the rule. It then comes up at such moments. Written for you within hours when left out"
    )]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub situations: Vec<String>,
    #[schemars(
        description = "Whose word it is: user (they said it or clearly agreed), assistant (only the assistant said it) or other (someone else's, passed on). Leave out when not known"
    )]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub said_by: Option<String>,
    #[schemars(
        description = "How it was meant: stated, planned (for later), suggested (proposed, the user has not agreed), quoted (someone else's view) or rejected (turned down). Leave out when not known"
    )]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[schemars(
        description = "When this was said or learned, if not now: 2026-01-31, or 2026-01-31T09:30:00+01:00"
    )]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub date: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub struct SearchMemoriesRequest {
    #[schemars(
        description = "Search query text for semantic search, OR a memory UUID to get full content by ID"
    )]
    pub query: String,
    #[schemars(description = "Maximum number of results to return (default: 10, max: 50)")]
    pub limit: Option<usize>,
    #[schemars(
        description = "Optional memory type filter: episodic, semantic, procedural, anti_pattern, reasoning, correction"
    )]
    pub memory_type: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub struct ForgetMemoryRequest {
    #[schemars(description = "UUID of the memory to delete")]
    pub id: String,
    #[schemars(
        description = "Retire it instead of deleting it: it is no longer recalled, and its history still shows it. For a memory that is out of date"
    )]
    pub keep_history: Option<bool>,
    #[schemars(description = "Optional reason for deletion")]
    pub reason: Option<String>,
}

/// Cloud-backed MCP server that proxies all tool calls to the MenteDB cloud API.
/// No local database is opened — multiple instances can run concurrently.
pub struct CloudMenteDbServer {
    /// The account in use, looked up at every call: somebody may sign in, or
    /// change accounts, while the session is open.
    account: std::sync::Mutex<Option<Account>>,
    /// Offer every tool the cloud has, not only those written down here.
    all_tools: bool,
    pub tool_router: ToolRouter<Self>,
}

/// Where an account is and its key, with the client that uses them.
type Account = ((String, String), std::sync::Arc<CloudClient>);

impl CloudMenteDbServer {
    pub fn new(with_hooks: bool, all_tools: bool) -> Self {
        let mut tool_router = Self::tool_router();
        if with_hooks {
            tool_router.remove_route("process_turn");
        }
        Self {
            account: std::sync::Mutex::new(None),
            all_tools,
            tool_router,
        }
    }

    fn client(&self) -> Option<std::sync::Arc<CloudClient>> {
        let now = crate::load_cloud_credentials()?;
        let mut account = self.account.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((known, client)) = account.as_ref()
            && *known == now
        {
            return Some(client.clone());
        }
        let client = std::sync::Arc::new(CloudClient::new(now.0.clone(), now.1.clone()));
        *account = Some((now, client.clone()));
        Some(client)
    }

    async fn proxy_tool(
        &self,
        name: &str,
        mut args: serde_json::Value,
    ) -> Result<CallToolResult, McpError> {
        // The cloud does not know the user's clock, and a reminder may be for
        // "tomorrow".
        if matches!(name, "process_turn" | "store_memory" | "update_reminder") {
            args["local_time"] = crate::remind::local_time().into();
        }
        let Some(client) = self.client() else {
            return error_result(&format!(
                "Nobody is signed in to MenteDB yet. The user can sign in now: {}. Memory works \
                 right after that, in this session too.",
                crate::claude_code::how_to_sign_in()
            ));
        };
        match client.call_tool(name, args).await {
            Ok(resp) => {
                let text = resp
                    .content
                    .first()
                    .map(|c| c.text.clone())
                    .unwrap_or_default();
                if resp.is_error {
                    error_result(&text)
                } else {
                    Ok(CallToolResult::success(vec![ContentBlock::text(text)]))
                }
            }
            Err(e) => error_result(&e),
        }
    }
}

fn error_result(msg: &str) -> Result<CallToolResult, McpError> {
    Ok(CallToolResult::error(vec![ContentBlock::text(
        msg.to_string(),
    )]))
}

#[rmcp::tool_router]
impl CloudMenteDbServer {
    #[rmcp::tool(
        description = "Call once every turn. Stores the turn, extracts facts from it, and returns relevant past memories and pinned rules. Skip it only if hooks already inject context and capture turns, or each turn is stored twice."
    )]
    async fn process_turn(
        &self,
        Parameters(req): Parameters<ProcessTurnRequest>,
    ) -> Result<CallToolResult, McpError> {
        self.proxy_tool(
            "process_turn",
            serde_json::to_value(&req).unwrap_or_default(),
        )
        .await
    }

    #[rmcp::tool(
        description = "Store several memories in one call, at most 100. Use instead of repeated store_memory calls. Near duplicates are skipped."
    )]
    async fn store_memories(
        &self,
        Parameters(req): Parameters<StoreMemoriesRequest>,
    ) -> Result<CallToolResult, McpError> {
        self.proxy_tool(
            "store_memories",
            serde_json::to_value(&req).unwrap_or_default(),
        )
        .await
    }

    #[rmcp::tool(
        description = "Store one lasting fact, preference, decision, correction or procedure, and always when the user says to remember something. For a rule about HOW to perform an action (commit style, PR format), add a trigger:<action> tag such as trigger:git-commit."
    )]
    async fn store_memory(
        &self,
        Parameters(req): Parameters<StoreMemoryRequest>,
    ) -> Result<CallToolResult, McpError> {
        self.proxy_tool(
            "store_memory",
            serde_json::to_value(&req).unwrap_or_default(),
        )
        .await
    }

    #[rmcp::tool(
        description = "Search memories by meaning and keyword, or pass a memory UUID to get its full text. Use before answering about the user's own facts or past decisions."
    )]
    async fn search_memories(
        &self,
        Parameters(req): Parameters<SearchMemoriesRequest>,
    ) -> Result<CallToolResult, McpError> {
        self.proxy_tool(
            "search_memories",
            serde_json::to_value(&req).unwrap_or_default(),
        )
        .await
    }

    #[rmcp::tool(
        description = "How a project went, from first to last: what was decided, tried, dropped and replaced, with dates. Use it when the user asks how something came about, what was tried before or why it is the way it is now. A search finds what resembles the question, this also what came before and after it."
    )]
    async fn get_project_history(
        &self,
        Parameters(req): Parameters<ProjectHistoryRequest>,
    ) -> Result<CallToolResult, McpError> {
        self.proxy_tool(
            "get_project_history",
            serde_json::to_value(&req).unwrap_or_default(),
        )
        .await
    }

    #[rmcp::tool(
        description = "Delete one memory by UUID when the user says to forget it. If a fact only changed, store the new one instead; if it is out of date with nothing in its place, set keep_history."
    )]
    async fn forget_memory(
        &self,
        Parameters(req): Parameters<ForgetMemoryRequest>,
    ) -> Result<CallToolResult, McpError> {
        self.proxy_tool(
            "forget_memory",
            serde_json::to_value(&req).unwrap_or_default(),
        )
        .await
    }

    #[rmcp::tool(
        description = "What the user asked to be reminded of and is not done yet: what is to be done, and the time or the moment it is for. Use it when they ask what is open or what they wanted to do later."
    )]
    async fn list_reminders(
        &self,
        Parameters(req): Parameters<ListRemindersRequest>,
    ) -> Result<CallToolResult, McpError> {
        self.proxy_tool(
            "list_reminders",
            serde_json::to_value(&req).unwrap_or_default(),
        )
        .await
    }

    #[rmcp::tool(
        description = "Say what became of a reminder: done once the thing itself has been done, cancelled when the user does not want it any more, moved for another time or moment, waiting to open one again that was closed by mistake. Until then it comes up again each time its moment comes. Having shown it is not done."
    )]
    async fn update_reminder(
        &self,
        Parameters(req): Parameters<UpdateReminderRequest>,
    ) -> Result<CallToolResult, McpError> {
        self.proxy_tool(
            "update_reminder",
            serde_json::to_value(&req).unwrap_or_default(),
        )
        .await
    }
}

impl ServerHandler for CloudMenteDbServer {
    fn get_info(&self) -> InitializeResult {
        let instructions = "MenteDB gives you persistent memory across sessions. Your tools:\n\
             \n\
             1. process_turn: Call on EVERY turn. Pass user_message + assistant_response (can be empty). Returns past context, stores the turn, reports contradictions.\n\
             2. store_memory: Save important facts (preferences, decisions, corrections). Add type + tags. Use scope: 'always' for critical rules that must be surfaced every turn (e.g. 'never do X').\n\
             3. search_memories: Look up what you know. Pass a query OR a memory UUID for full content. Use proactively when the user mentions a project or topic.\n\
             4. forget_memory: Delete a memory when the user says 'forget' or 'don't remember that'.\n\
             5. store_memories: Store several memories in one call.\n\
             6. list_reminders, update_reminder: What the user wants to be reminded of. Mark one done once the thing itself is done, not when you brought it up.\n\
             7. get_project_history: How a project went from first to last, with what was dropped and why.\n\
             \n\
             SCOPE: Set scope: 'always' for hard rules/constraints the user wants enforced every turn. Default 'contextual' is retrieved by similarity.\n\
             ACTION RULES: tag a rule about HOW to perform an action trigger:<action> (trigger:git-commit, trigger:pr-create), so it can surface when that action runs. Do NOT also mark it scope: 'always'.\n\
             TYPES: semantic (facts/preferences), procedural (how-to), correction (was wrong now right), anti_pattern (never do X), episodic (what happened), reasoning (why a decision was made).\n\
             QUALITY: One fact per memory. Self-contained. Include project context. Under 200 words. Don't store chitchat, temp info, or large code blocks.\n\
             USE THE CONTEXT: process_turn returns summaries with IDs. Reference them. Call search_memories(id) for full text.\n\
             If pain_warnings are returned, WARN the user. If contradictions > 0, flag it.\n\
             RESILIENCE: Even if process_turn fails or errors on a turn, ALWAYS call it again on the next turn. Never skip because of a prior failure.";
        // With the plugin, its hooks or its skill say who saves the turns.
        let instructions = if self.tool_router.has_route("process_turn") && !self.all_tools {
            instructions.to_string()
        } else {
            crate::instructions_with_hooks(instructions)
        };
        let can = ServerCapabilities::builder()
            .enable_tools()
            .enable_tool_list_changed()
            .build();
        InitializeResult::new(can)
            .with_server_info(Implementation::new(
                "mentedb-mcp",
                env!("CARGO_PKG_VERSION"),
            ))
            .with_instructions(instructions)
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _cx: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        if self.all_tools
            && let Some(client) = self.client()
        {
            match client.list_tools().await {
                Ok(mut tools) => {
                    if !self.tool_router.has_route("process_turn") {
                        tools.retain(|t| t.name != "process_turn");
                    }
                    return Ok(ListToolsResult::with_all_items(tools));
                }
                Err(e) => tracing::warn!(error = %e, "could not get the list of tools"),
            }
        }
        Ok(ListToolsResult::with_all_items(self.tool_router.list_all()))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        cx: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        // One the cloud has and this program does not know.
        if self.all_tools
            && request.name != "process_turn"
            && !self.tool_router.has_route(&request.name)
        {
            let args = serde_json::Value::Object(request.arguments.unwrap_or_default());
            return self
                .proxy_tool(&request.name, args)
                .await
                .map(CallToolResponse::from);
        }
        let context = ToolCallContext::new(self, request, cx);
        self.tool_router.call(context).await
    }
}

/// Start the cloud-mode MCP server on stdio transport.
pub async fn run(with_hooks: bool, all_tools: bool) -> anyhow::Result<()> {
    let server = CloudMenteDbServer::new(with_hooks, all_tools);

    tracing::info!("Starting cloud MCP server on stdio transport (no local database)");

    let service = server.serve(stdio()).await.inspect_err(|e| {
        tracing::error!("Server error: {:?}", e);
    })?;

    if crate::load_cloud_credentials().is_none() {
        // The session is open and somebody signs in: the tools can be listed.
        let peer = service.peer().clone();
        tokio::spawn(async move {
            while crate::load_cloud_credentials().is_none() {
                tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            }
            if let Err(e) = peer.notify_tool_list_changed().await {
                tracing::warn!(error = %e, "could not say that the tools changed");
            }
        });
    }

    let _ = service.waiting().await;

    tracing::info!("Cloud MCP server shut down");
    Ok(())
}
