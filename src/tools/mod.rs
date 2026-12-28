mod cases;
mod cognitive;
mod consolidation;
mod context;
mod enrichment;
mod facts;
mod names;
pub(crate) use cases::shown_whole;
pub(crate) use facts::SKILL;
mod graph;
mod handler;
mod hook_support;
mod inference;
mod ingest;
mod memory;
mod process_turn;
mod process_turn_analysis;
mod process_turn_helpers;
mod reminders;
mod types;

pub use types::*;

use std::sync::Arc;

use mentedb::{EraseOptions, MenteDb, StoreOutcome};
use mentedb_cognitive::trajectory::DecisionState;
use mentedb_cognitive::{CognitiveLlmService, PainSignal, TrajectoryNode};
use mentedb_consolidation::ArchivalDecision;
use mentedb_context::{AssemblyConfig, ContextAssembler, DeltaTracker, OutputFormat, ScoredMemory};
use mentedb_core::edge::EdgeType;
use mentedb_core::error::MenteResult;
use mentedb_core::memory::{AttributeValue, MemoryType};
use mentedb_core::provenance::{Provenance, SourceKind, Speaker, Status};
use mentedb_core::types::{AgentId, MemoryId, UserId};
use mentedb_core::{MemoryEdge, MemoryNode};
use mentedb_embedding::CandleEmbeddingProvider;
use mentedb_embedding::HashEmbeddingProvider;
use mentedb_embedding::provider::EmbeddingProvider;

/// Shares one embedding model instance between the server (which embeds text
/// before storing) and the engine db (whose own embed-and-recall paths, the
/// injection context and action recall the daemon serves, call `embed_text`).
/// Without this the db opens with no embedder, so those engine-side paths
/// embed nothing and recall degrades to keyword or returns empty. One model,
/// two owners, via a cheap Arc delegate.
struct SharedEmbedder(Arc<dyn EmbeddingProvider>);

impl EmbeddingProvider for SharedEmbedder {
    fn embed(&self, text: &str) -> mentedb_core::error::MenteResult<Vec<f32>> {
        self.0.embed(text)
    }
    fn embed_batch(&self, texts: &[&str]) -> mentedb_core::error::MenteResult<Vec<Vec<f32>>> {
        self.0.embed_batch(texts)
    }
    fn dimensions(&self) -> usize {
        self.0.dimensions()
    }
    fn model_name(&self) -> &str {
        self.0.model_name()
    }
}
use mentedb_extraction::{
    ExtractionConfig, ExtractionPipeline, MockExtractionProvider, ProcessedExtractionResult,
};
use mentedb_extraction::{ExtractionLlmJudge, HttpExtractionProvider};
use mentedb_graph::{extract_subgraph, find_contradictions, shortest_path};
use rmcp::ErrorData as McpError;
use rmcp::ServerHandler;
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::*;
use serde_json::json;
use tokio::sync::Mutex;
use uuid::Uuid;

use crate::config::{LlmConfig, ServerConfig};
use crate::daemon::{Activity, Daemon, SessionOptions};

/// Parse a decision state string into a DecisionState enum.
pub(crate) fn parse_decision_state(s: &str) -> DecisionState {
    let lower = s.to_lowercase();
    if lower == "investigating" {
        DecisionState::Investigating
    } else if lower == "interrupted" {
        DecisionState::Interrupted
    } else if lower == "completed" {
        DecisionState::Completed
    } else if let Some(choice) = lower.strip_prefix("narrowed_to:") {
        DecisionState::NarrowedTo(choice.trim().to_string())
    } else if let Some(decision) = lower.strip_prefix("decided:") {
        DecisionState::Decided(decision.trim().to_string())
    } else {
        // Fall back to Investigating for unrecognized strings
        DecisionState::Investigating
    }
}

/// Tests and CI run on the deterministic hash embedder: loading the model is
/// slow, and on a cold runner it is a download.
pub(crate) fn hash_embeddings_forced() -> bool {
    std::env::var_os("MENTEDB_FORCE_HASH_EMBEDDINGS").is_some()
}

/// Memories that are not for reading: what was said, and what the engine keeps
/// for itself.
pub(crate) const HIDDEN_TAGS: [&str; 5] = [
    "turn",
    "conversation-turn",
    "action",
    "community_summary",
    "user_profile",
];

/// The tools a session gets unless it asks for all of them.
pub(crate) const ESSENTIAL_TOOLS: [&str; 11] = [
    "process_turn",
    "store_memory",
    "search_memories",
    "get_project_history",
    "forget_memory",
    "erase_memory",
    "erase_session",
    "list_reminders",
    "update_reminder",
    "get_unprocessed_turns",
    "save_facts",
];

/// A configured language model, ready to use.
pub(crate) struct Llm {
    config: LlmConfig,
    extraction: ExtractionConfig,
    /// Contradiction verification, entity resolution, and topic
    /// canonicalization.
    service: CognitiveLlmService<ExtractionLlmJudge>,
}

/// One client's view of the database: the database, the model and everything
/// learned are shared, the tool set and what was already sent are its own.
#[derive(Clone)]
pub struct MenteDbServer {
    db: Arc<MenteDb>,
    embedding_provider: Arc<dyn EmbeddingProvider>,
    delta_tracker: Arc<Mutex<DeltaTracker>>,
    /// What assemble_context already sent in this session.
    sent_context: Arc<Mutex<DeltaTracker>>,
    llm: Arc<std::sync::RwLock<Option<Arc<Llm>>>>,
    enrichment: Arc<enrichment::Progress>,
    facts: Arc<facts::Facts>,
    /// True when tests run without the embedding model.
    using_hash_fallback: bool,
    activity: Arc<Activity>,
    /// Set for a tool session: hooks may have handed the daemon turns that its
    /// reads have to wait for.
    daemon: Option<Arc<Daemon>>,
    pub tool_router: ToolRouter<Self>,
}

impl MenteDbServer {
    /// Load the embedding model and take over the database. Fails when the
    /// model does not load: vectors from a stand-in would stay in the database
    /// and spoil recall for good.
    pub fn new(
        mut db: MenteDb,
        config: ServerConfig,
        activity: Arc<Activity>,
    ) -> anyhow::Result<Self> {
        let using_hash_fallback = hash_embeddings_forced();
        let embedding_provider: Arc<dyn EmbeddingProvider> = if using_hash_fallback {
            Arc::new(HashEmbeddingProvider::new(config.embedding_dim))
        } else {
            let provider = CandleEmbeddingProvider::with_cache_dir(crate::model::dir())
                .map_err(|e| anyhow::anyhow!("the embedding model did not load: {e}"))?;
            tracing::info!(
                model = provider.model_name(),
                dimensions = provider.dimensions(),
                "Using local Candle embeddings"
            );
            Arc::new(provider)
        };

        // Wire the same embedding model into the db so the engine's own
        // embed-and-recall paths (the daemon's injection context and action
        // recall) embed with the real model instead of the db's empty default.
        db.set_embedder(Box::new(SharedEmbedder(embedding_provider.clone())));

        let server = Self {
            db: Arc::new(db),
            embedding_provider,
            delta_tracker: Arc::default(),
            sent_context: Arc::default(),
            llm: Arc::default(),
            enrichment: Arc::default(),
            facts: Arc::new(facts::Facts::new(&config.data_dir)),
            using_hash_fallback,
            activity,
            daemon: None,
            tool_router: Self::tools(false, false),
        };
        server.finish_facts();
        server.set_llm(config.llm);
        Ok(server)
    }

    /// The same database for one more client.
    pub fn for_session(&self, options: &SessionOptions, daemon: Arc<Daemon>) -> Self {
        self.set_llm(options.llm.clone());
        Self {
            delta_tracker: Arc::default(),
            sent_context: Arc::default(),
            daemon: Some(daemon),
            tool_router: Self::tools(options.full_tools, options.with_hooks),
            ..self.clone()
        }
    }

    /// Every tool, or in the default mode only the essential ones, which
    /// agents follow better.
    fn tools(full: bool, with_hooks: bool) -> ToolRouter<Self> {
        let mut router = Self::tool_router_memory()
            + Self::tool_router_graph()
            + Self::tool_router_cognitive()
            + Self::tool_router_consolidation()
            + Self::tool_router_inference()
            + Self::tool_router_ingest()
            + Self::tool_router_process_turn()
            + Self::tool_router_context()
            + Self::tool_router_facts()
            + Self::tool_router_reminders();
        if !full {
            for tool in router.list_all() {
                if !ESSENTIAL_TOOLS.contains(&tool.name.as_ref()) {
                    router.remove_route(&tool.name);
                }
            }
        }
        if with_hooks {
            router.remove_route("process_turn");
        }
        router
    }

    /// Use this language model from now on. One database has one; a client
    /// that configures none leaves it as it is.
    fn set_llm(&self, config: Option<LlmConfig>) {
        let Some(config) = config else { return };
        if self.llm().is_some_and(|l| l.config == config) {
            return;
        }
        let built = config.extraction().and_then(|extraction| {
            let provider =
                HttpExtractionProvider::new(extraction.clone()).map_err(|e| e.to_string())?;
            Ok((extraction, provider))
        });
        match built {
            Ok((extraction, provider)) => {
                tracing::info!(provider = %config.provider, "language model configured");
                let llm = Llm {
                    config,
                    extraction,
                    service: CognitiveLlmService::new(ExtractionLlmJudge::new(provider)),
                };
                *self.llm.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(llm));
            }
            Err(e) => tracing::warn!(error = %e, "enrichment is off"),
        }
    }

    pub(crate) fn llm(&self) -> Option<Arc<Llm>> {
        self.llm.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Get a reference to the database for shutdown handling.
    pub fn db_ref(&self) -> Arc<MenteDb> {
        Arc::clone(&self.db)
    }
}

pub(crate) fn parse_memory_type(s: &str) -> Result<MemoryType, String> {
    match s.to_lowercase().as_str() {
        "episodic" => Ok(MemoryType::Episodic),
        "semantic" => Ok(MemoryType::Semantic),
        "procedural" => Ok(MemoryType::Procedural),
        "anti_pattern" | "antipattern" => Ok(MemoryType::AntiPattern),
        "reasoning" => Ok(MemoryType::Reasoning),
        "correction" => Ok(MemoryType::Correction),
        other => Err(format!("Unknown memory type: {other}")),
    }
}

pub(crate) fn parse_edge_type(s: &str) -> Result<EdgeType, String> {
    match s.to_lowercase().as_str() {
        "caused" => Ok(EdgeType::Caused),
        "before" => Ok(EdgeType::Before),
        "related" | "relates_to" => Ok(EdgeType::Related),
        "contradicts" => Ok(EdgeType::Contradicts),
        "supports" => Ok(EdgeType::Supports),
        "supersedes" | "obsoletes" => Ok(EdgeType::Supersedes),
        "derived" | "requires" => Ok(EdgeType::Derived),
        "part_of" => Ok(EdgeType::PartOf),
        other => Err(format!("Unknown edge type: {other}")),
    }
}

pub(crate) fn parse_uuid(s: &str) -> Result<Uuid, String> {
    Uuid::parse_str(s).map_err(|e| format!("Invalid UUID: {e}"))
}

pub(crate) fn error_result(msg: &str) -> Result<CallToolResult, McpError> {
    Ok(CallToolResult::error(vec![ContentBlock::text(
        msg.to_string(),
    )]))
}

/// Translate a low level extraction error into a clear, actionable message
/// instead of leaking a raw provider validation string (e.g. "prompt is
/// required when stop is not true"). Enrichment degrades gracefully, so the
/// message always reassures that stored memories are safe.
pub(crate) fn friendly_extraction_error(e: &mentedb_extraction::ExtractionError) -> String {
    use mentedb_extraction::ExtractionError as E;
    let cause = match e {
        E::AuthError(_) => {
            "the LLM provider rejected the credentials (check llm_api_key or MENTEDB_LLM_API_KEY)"
        }
        E::ModelNotFound(_) => "the configured model was not found (check llm_model)",
        E::ConfigError(_) => "the LLM provider is misconfigured (check llm_provider and llm_model)",
        E::RateLimitExceeded { .. } => {
            "the LLM provider is rate limiting (enrichment will retry later)"
        }
        E::ParseError(_) => "the LLM response could not be parsed",
        E::Truncated { .. } => {
            "the model hit its output token limit before finishing \
             (raise MENTEDB_LLM_MAX_OUTPUT_TOKENS)"
        }
        E::EmbeddingError(_) => "the embedding provider failed",
        E::ProviderError(_) | E::HttpError(_) => {
            "the LLM provider rejected the request, usually a provider or model mismatch \
             (check llm_provider and llm_model)"
        }
    };
    format!("Memory enrichment is paused: {cause}. Your memories are still saved.")
}

/// Serialize a MemoryNode to a JSON value with all fields.
pub(crate) fn memory_node_to_json(mem: &MemoryNode) -> serde_json::Value {
    let attrs: serde_json::Map<String, serde_json::Value> = mem
        .attributes
        .iter()
        .map(|(k, v)| {
            let val = match v {
                AttributeValue::String(s) => serde_json::Value::String(s.clone()),
                AttributeValue::Integer(i) => json!(*i),
                AttributeValue::Float(f) => json!(*f),
                AttributeValue::Boolean(b) => json!(*b),
                AttributeValue::Bytes(b) => json!(format!("<{} bytes>", b.len())),
            };
            (k.clone(), val)
        })
        .collect();
    json!({
        "id": mem.id.to_string(),
        "agent_id": mem.agent_id.to_string(),
        "content": mem.content,
        "memory_type": format!("{:?}", mem.memory_type),
        "tags": mem.tags,
        "attributes": attrs,
        "created_at": mem.created_at,
        "accessed_at": mem.accessed_at,
        "access_count": mem.access_count,
        "salience": mem.salience,
        "confidence": mem.confidence,
        "space_id": mem.space_id.to_string(),
        "said_by": mem.provenance.as_ref().and_then(|p| p.said_by.as_ref()).map(|s| s.as_str()),
        "status": mem.provenance.as_ref().and_then(|p| p.status.as_ref()).map(|s| s.as_str()),
    })
}

/// Tag of the one memory that holds the user's profile.
pub(crate) const USER_PROFILE: &str = "user_profile";

/// The project a memory belongs to, from its `scope:project:` tag.
pub(crate) fn project_of(node: &MemoryNode) -> Option<&str> {
    node.tags
        .iter()
        .find_map(|t| t.strip_prefix("scope:project:"))
        .filter(|p| !p.is_empty())
}

/// What a reader needs to weigh a memory: the day it is from, the project it
/// belongs to (two projects can say the same thing with another value), a note
/// when it is not the user's own word, and for a reminder what it is for.
pub(crate) fn add_when_and_who(node: &MemoryNode, item: &mut serde_json::Value) {
    item["date"] = json!(node.date());
    if let Some(project) = project_of(node) {
        item["project"] = json!(project);
    }
    if let Some(note) = node.origin_note() {
        item["note"] = json!(note);
    }
    reminders::add(node, item);
}

/// The same, with the version of the fact this one replaced and what changed
/// since that may have ended it.
pub(crate) fn add_history(db: &MenteDb, node: &MemoryNode, item: &mut serde_json::Value) {
    add_when_and_who(node, item);
    if let Some(earlier) = db.earlier_version(node.id) {
        item["earlier"] = json!({
            "content": earlier.content,
            "date": earlier.date(),
            "until": node.date(),
        });
    }
    let since = db.changes_since(node.id);
    if !since.is_empty() {
        item["since"] = since
            .iter()
            .map(|c| {
                json!({
                    "id": c.change.id.to_string(),
                    "content": c.change.content,
                    "date": c.change.date(),
                    "why": c.why,
                })
            })
            .collect();
    }
}

/// Retrieve all memories from the database using direct page_map access.
///
/// Use only when every memory is needed (consolidation, decay, archival).
/// For similarity-based retrieval, prefer `recall_similar` / `recall_hybrid_at`.
pub(crate) fn recall_all_memories(db: &MenteDb) -> Vec<ScoredMemory> {
    db.memory_ids()
        .into_iter()
        .filter_map(|id| {
            db.get_memory(id)
                .ok()
                .map(|memory| ScoredMemory { memory, score: 1.0 })
        })
        .collect()
}

/// Resolve HNSW result IDs into full `ScoredMemory` objects.
pub(crate) fn resolve_memory_ids(db: &MenteDb, ids: &[(MemoryId, f32)]) -> Vec<ScoredMemory> {
    ids.iter()
        .filter_map(|(id, score)| {
            db.get_memory(*id).ok().map(|memory| ScoredMemory {
                memory,
                score: *score,
            })
        })
        .collect()
}

/// Find a specific memory by UUID using direct page_map lookup.
pub(crate) fn find_memory_by_id(
    db: &MenteDb,
    target_id: Uuid,
) -> Result<Option<ScoredMemory>, String> {
    match db.get_memory(MemoryId(target_id)) {
        Ok(memory) => Ok(Some(ScoredMemory { memory, score: 1.0 })),
        Err(_) => Ok(None),
    }
}

/// Store extraction results (accepted + contradictions) into the database.
pub(crate) fn store_extraction_results(
    result: &ProcessedExtractionResult,
    db: &MenteDb,
    embedding_provider: &dyn EmbeddingProvider,
    agent_id: Uuid,
) -> Result<Vec<String>, McpError> {
    let mut stored_ids = Vec::new();
    let accepted = result.to_store.iter().map(|m| (m, false));
    let contradicting = result.contradictions.iter().map(|(m, _)| (m, true));

    for (memory, contradicts) in accepted.chain(contradicting) {
        let mem_type = mentedb_extraction::map_extraction_type_to_memory_type(&memory.memory_type);
        let embedding = embedding_provider
            .embed(&memory.content)
            .map_err(|e| McpError::internal_error(format!("Embedding failed: {e}"), None))?;
        let mut node = MemoryNode::new(
            AgentId(agent_id),
            mem_type,
            memory.content.clone(),
            embedding,
        );
        node.tags = memory.tags.clone();
        let (said_by, status) = memory.origin();
        node.provenance =
            Some(Provenance::new(SourceKind::Chat, node.agent_id).with_origin(said_by, status));
        if contradicts {
            node.tags.push("has_contradiction".to_string());
        }
        let id = node.id;
        match db.store_with_outcome(node) {
            Ok(outcome) => stored_ids.push(stored_id(id, &outcome).to_string()),
            Err(e) => tracing::error!(error = %e, "failed to store extracted memory"),
        }
    }

    Ok(stored_ids)
}

/// The memory that holds the content after a store: the new one, or the one
/// that already said the same.
pub(crate) fn stored_id(new: MemoryId, outcome: &StoreOutcome) -> MemoryId {
    match outcome {
        StoreOutcome::Stored => new,
        StoreOutcome::Duplicate { of } => *of,
    }
}
