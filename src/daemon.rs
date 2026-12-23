//! Local hook daemon: a long-running process that owns the embedded database
//! and serves lifecycle hooks over localhost HTTP.
//!
//! Why a daemon: the Candle embedding model takes hundreds of milliseconds to
//! load and the engine's index, graph, and cognitive state persist only on
//! flush. A per-turn hook process would pay the model load on every prompt
//! and race a concurrently running MCP server on flush (last writer wins).
//! One daemon owns the database; hook invocations are thin HTTP calls.
//!
//! Registration: the daemon binds an ephemeral 127.0.0.1 port and writes
//! `daemon.json` (port, pid, token) into the data directory with 0600 perms.
//! Requests must carry the token in `x-mentedb-token`, and must come from a
//! program on this machine, not a web page. The engine is flushed after every
//! write so a kill never loses data.
//!
//! The tool server uses the same daemon: `/v1/mcp` upgrades to a two way
//! stream that carries one client's MCP session.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::config::ServerConfig;
use crate::hook::spool;
use crate::state;
use crate::tools::{MenteDbServer, ProcessTurnRequest};
use rmcp::handler::server::wrapper::Parameters;

const DAEMON_FILE: &str = "daemon.json";
/// Name of the stream `/v1/mcp` upgrades to.
pub const SESSION_PROTOCOL: &str = "mentedb-mcp";
/// How long recall waits for a turn that was just handed over, so a question
/// right after an answer already sees it.
const RECALL_WAITS_FOR_TURNS: Duration = Duration::from_millis(1_500);
/// A queued entry that fails this often is set aside so the rest can go on.
const MAX_ATTEMPTS: u64 = 3;

/// Connection info for a running daemon, registered in the data directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonInfo {
    pub port: u16,
    pub pid: u32,
    pub token: String,
}

pub fn info_path(data_dir: &Path) -> PathBuf {
    data_dir.join(DAEMON_FILE)
}

pub fn read_info(data_dir: &Path) -> Option<DaemonInfo> {
    let raw = std::fs::read_to_string(info_path(data_dir)).ok()?;
    serde_json::from_str(&raw).ok()
}

/// What a tool session asks for when it opens.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionOptions {
    #[serde(default)]
    pub full_tools: bool,
    /// The client's hooks store every turn. A second copy through the tool
    /// would be one too many.
    #[serde(default)]
    pub with_hooks: bool,
    /// The language model the client configured, if any. The daemon keeps it in
    /// memory only.
    #[serde(default)]
    pub llm: Option<crate::config::LlmConfig>,
}

/// When the daemon was last used, and whether it is being used now.
pub struct Activity {
    start: Instant,
    last_ms: AtomicU64,
    busy: AtomicUsize,
}

/// Held while something is using the daemon.
pub struct Busy(Arc<Activity>);

impl Activity {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            start: Instant::now(),
            last_ms: AtomicU64::new(0),
            busy: AtomicUsize::new(0),
        })
    }

    fn touch(&self) {
        let now = self.start.elapsed().as_millis() as u64;
        self.last_ms.store(now, Ordering::Relaxed);
    }

    pub fn begin(self: &Arc<Self>) -> Busy {
        self.busy.fetch_add(1, Ordering::Relaxed);
        self.touch();
        Busy(Arc::clone(self))
    }

    fn idle_for(&self) -> Duration {
        if self.busy.load(Ordering::Relaxed) > 0 {
            return Duration::ZERO;
        }
        let last = Duration::from_millis(self.last_ms.load(Ordering::Relaxed));
        self.start.elapsed().saturating_sub(last)
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        self.0.busy.fetch_sub(1, Ordering::Relaxed);
        self.0.touch();
    }
}

/// Stop after this long without use: the loaded model takes a few hundred
/// megabytes. MENTEDB_IDLE_MINUTES overrides it, 0 means never.
fn idle_limit() -> Option<Duration> {
    let minutes = std::env::var("MENTEDB_IDLE_MINUTES")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|m| m.is_finite() && *m >= 0.0)
        .unwrap_or(30.0);
    (minutes > 0.0).then(|| Duration::from_secs_f64(minutes * 60.0))
}

pub struct Daemon {
    data_dir: PathBuf,
    token: String,
    /// Set once the model is loaded and requests can be served.
    server: OnceLock<Arc<MenteDbServer>>,
    /// What it is doing until then.
    doing: Mutex<String>,
    failure: Mutex<Option<String>>,
    activity: Arc<Activity>,
    shutdown: CancellationToken,
    /// One drain at a time, so turns are stored in the order they happened.
    drain: tokio::sync::Mutex<()>,
}

pub type DaemonState = Arc<Daemon>;

impl Daemon {
    fn authorized(&self, headers: &HeaderMap) -> bool {
        headers
            .get("x-mentedb-token")
            .is_some_and(|t| t.as_bytes() == self.token.as_bytes())
    }

    /// The server, for a caller that holds the token.
    fn server(&self, headers: &HeaderMap) -> Result<&Arc<MenteDbServer>, StatusCode> {
        if !self.authorized(headers) {
            return Err(StatusCode::UNAUTHORIZED);
        }
        self.server.get().ok_or(StatusCode::SERVICE_UNAVAILABLE)
    }

    fn set_doing(&self, what: String) {
        *self.doing.lock().unwrap_or_else(|e| e.into_inner()) = what;
    }

    /// Store everything the hooks have queued.
    async fn drain(&self) {
        let Some(server) = self.server.get() else {
            return;
        };
        let _one = self.drain.lock().await;
        let _busy = self.activity.begin();
        let dir = state::local_dir(&self.data_dir);
        loop {
            let mut entries = std::collections::VecDeque::from(spool::claim(&dir));
            if entries.is_empty() {
                return;
            }
            while let Some(mut entry) = entries.pop_front() {
                if let Err(e) = store_entry(server, &entry).await {
                    let attempts = entry["attempts"].as_u64().unwrap_or(0) + 1;
                    tracing::error!(error = %e, attempts, "storing a queued entry failed");
                    entry["attempts"] = json!(attempts);
                    if attempts < MAX_ATTEMPTS {
                        entries.push_front(entry);
                    } else {
                        spool::set_aside(&dir, &entry);
                    }
                }
                // Only now is it safe to forget the entry.
                spool::keep(&dir, entries.make_contiguous());
            }
        }
    }
}

/// Store one queued hook entry.
async fn store_entry(server: &Arc<MenteDbServer>, e: &serde_json::Value) -> anyhow::Result<()> {
    let text = |k: &str| e.get(k).and_then(|v| v.as_str()).map(str::to_string);
    match text("kind").as_deref() {
        Some("turn") => {
            let Some(user_message) = text("user_message").filter(|m| !m.is_empty()) else {
                return Ok(());
            };
            run_turn(
                server,
                TurnRequest {
                    user_message,
                    assistant_response: text("assistant_response"),
                    turn_id: e.get("turn_id").and_then(|v| v.as_u64()).unwrap_or(1),
                    project_context: text("project"),
                    session_id: text("session_id"),
                    commands: e
                        .get("commands")
                        .and_then(|v| serde_json::from_value(v.clone()).ok())
                        .unwrap_or_default(),
                },
            )
            .await?;
        }
        Some("note") => {
            if let Some(content) = text("content").filter(|c| !c.is_empty()) {
                server.hook_store_note(&content, text("project").as_deref())?;
                server.db_ref().flush()?;
            }
        }
        Some("injection_outcome") => {
            let shown: Vec<String> = e
                .get("shown_ids")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default();
            record_outcome(server, &shown, &text("assistant_text").unwrap_or_default())?;
        }
        _ => {}
    }
    Ok(())
}

/// Run work that keeps a thread busy, such as embedding a text. The thread may
/// be the one that listens for connections: it hands that job over first, or
/// the daemon would look dead to everyone else until the work is done.
pub async fn apart<F: Future>(work: F) -> F::Output {
    use tokio::runtime::{Handle, RuntimeFlavor};
    let handle = Handle::current();
    if handle.runtime_flavor() == RuntimeFlavor::CurrentThread {
        return work.await;
    }
    tokio::task::block_in_place(|| handle.block_on(work))
}

/// Wait a moment for turns that were handed over but not stored yet.
pub async fn settle(state: &DaemonState) {
    let state = Arc::clone(state);
    // Its own task: giving up on the wait must not cut a write short.
    let drain = tokio::spawn(async move { apart(state.drain()).await });
    let _ = tokio::time::timeout(RECALL_WAITS_FOR_TURNS, drain).await;
}

/// Refuse anything a web page could send. A page can reach a loopback port,
/// also under a name of its own that resolves here, but then the browser says
/// so in these headers.
async fn local_callers_only(
    State(state): State<DaemonState>,
    req: Request,
    next: Next,
) -> Response {
    let headers = req.headers();
    let host_ok = headers
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .is_some_and(|h| {
            let name = h.rsplit_once(':').map_or(h, |(name, _)| name);
            matches!(name, "127.0.0.1" | "localhost" | "[::1]")
        });
    if !host_ok || headers.contains_key(header::ORIGIN) {
        return StatusCode::FORBIDDEN.into_response();
    }
    if !state.authorized(headers) {
        return next.run(req).await;
    }
    let _busy = state.activity.begin();
    apart(next.run(req)).await
}

async fn health(State(state): State<DaemonState>) -> Json<serde_json::Value> {
    let ready = state.server.get().is_some();
    let doing = state
        .doing
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    Json(json!({
        "ok": true,
        "version": crate::version::current(),
        "pid": std::process::id(),
        "ready": ready,
        "state": if ready { "ready" } else { doing.as_str() },
    }))
}

async fn shutdown(State(state): State<DaemonState>, headers: HeaderMap) -> StatusCode {
    if !state.authorized(&headers) {
        return StatusCode::UNAUTHORIZED;
    }
    tracing::info!("asked to stop");
    state.shutdown.cancel();
    StatusCode::OK
}

/// Store what the hooks queued. Answers at once; recall waits for it.
async fn drain(
    State(state): State<DaemonState>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, StatusCode> {
    state.server(&headers)?;
    let task = Arc::clone(&state);
    tokio::spawn(async move { apart(task.drain()).await });
    Ok(Json(json!({ "ok": true })))
}

/// One client's tool session, for as long as the client keeps it open.
async fn mcp_session(
    State(state): State<DaemonState>,
    mut req: Request,
) -> Result<Response, StatusCode> {
    let server = state.server(req.headers())?;
    let options: SessionOptions = req
        .headers()
        .get("x-mentedb-session")
        .and_then(|v| serde_json::from_slice(v.as_bytes()).ok())
        .unwrap_or_default();
    let session = server.for_session(&options, Arc::clone(&state));
    let upgrade = hyper::upgrade::on(&mut req);
    // A child: the session cancels its token when it ends.
    let shutdown = state.shutdown.child_token();
    tokio::spawn(async move {
        let stream = match upgrade.await {
            Ok(up) => hyper_util::rt::TokioIo::new(up),
            Err(e) => {
                tracing::warn!(error = %e, "tool session did not open");
                return;
            }
        };
        let serve = rmcp::ServiceExt::serve_with_ct(session, stream, shutdown);
        match serve.await {
            Ok(running) => drop(running.waiting().await),
            Err(e) => tracing::debug!(error = %e, "tool session ended before it started"),
        }
    });
    Ok((
        StatusCode::SWITCHING_PROTOCOLS,
        [
            (header::CONNECTION, "upgrade"),
            (header::UPGRADE, SESSION_PROTOCOL),
        ],
    )
        .into_response())
}

#[derive(Deserialize)]
struct ContextRequest {
    prompt: String,
    #[serde(default)]
    limit: Option<usize>,
}

async fn context(
    State(state): State<DaemonState>,
    headers: HeaderMap,
    Json(req): Json<ContextRequest>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let server = state.server(&headers)?;
    settle(&state).await;
    Ok(Json(
        server.hook_context(&req.prompt, req.limit.unwrap_or(8)),
    ))
}

#[derive(Deserialize)]
struct TurnRequest {
    user_message: String,
    #[serde(default)]
    assistant_response: Option<String>,
    turn_id: u64,
    #[serde(default)]
    project_context: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    commands: Vec<String>,
}

async fn turn(
    State(state): State<DaemonState>,
    headers: HeaderMap,
    Json(req): Json<TurnRequest>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let server = state.server(&headers)?;
    let result = run_turn(server, req).await.map_err(|e| {
        tracing::error!(error = %e, "daemon process_turn failed");
        StatusCode::INTERNAL_SERVER_ERROR
    })?;
    Ok(Json(result))
}

async fn run_turn(server: &MenteDbServer, req: TurnRequest) -> anyhow::Result<serde_json::Value> {
    let result = server
        .process_turn(Parameters(ProcessTurnRequest {
            user_message: req.user_message,
            assistant_response: req.assistant_response,
            turn_id: req.turn_id,
            project_context: req.project_context,
            agent_id: None,
            session_id: req.session_id,
            commands: req.commands,
        }))
        .await?;

    // Durability: the engine's index, graph, and cognitive state only persist
    // on flush; without this a daemon kill would lose the turn's links.
    if let Err(e) = server.db_ref().flush() {
        tracing::warn!(error = %e, "post-turn flush failed");
    }

    let text = result
        .content
        .first()
        .and_then(|c| c.as_text())
        .map(|t| t.text.clone())
        .unwrap_or_default();
    Ok(serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text })))
}

#[derive(Deserialize)]
struct SessionContextRequest {
    /// A session whose conversation was just replaced by a summary.
    #[serde(default)]
    compacted: Option<String>,
}

async fn session_context(
    State(state): State<DaemonState>,
    headers: HeaderMap,
    Json(req): Json<SessionContextRequest>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let server = state.server(&headers)?;
    settle(&state).await;
    Ok(Json(server.hook_session_context(req.compacted.as_deref())))
}

#[derive(Deserialize)]
struct NoteRequest {
    content: String,
    #[serde(default)]
    project: Option<String>,
}

async fn note(
    State(state): State<DaemonState>,
    headers: HeaderMap,
    Json(req): Json<NoteRequest>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let server = state.server(&headers)?;
    server
        .hook_store_note(&req.content, req.project.as_deref())
        .map_err(|e| {
            tracing::warn!(error = %e, "hook note store failed");
            StatusCode::INTERNAL_SERVER_ERROR
        })?;
    // Durable immediately: an interrupted session must not lose captured work.
    if let Err(e) = server.db_ref().flush() {
        tracing::warn!(error = %e, "post-note flush failed");
    }
    Ok(Json(json!({ "ok": true })))
}

async fn flush(
    State(state): State<DaemonState>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let server = state.server(&headers)?;
    let drained = Arc::clone(&state);
    drained.drain().await;
    if let Err(e) = server.db_ref().flush() {
        tracing::warn!(error = %e, "flush failed");
        return Err(StatusCode::INTERNAL_SERVER_ERROR);
    }
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize)]
struct InjectionContextRequest {
    query: String,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    exclude_ids: Vec<String>,
    /// What the user just said, when `query` holds more than that.
    #[serde(default)]
    message: Option<String>,
    /// What the client has shown, with the version of each.
    #[serde(default)]
    in_view: Vec<InViewItem>,
    #[serde(default)]
    max_items: Option<usize>,
    #[serde(default)]
    max_episodic: Option<usize>,
}

#[derive(Deserialize)]
struct InViewItem {
    id: String,
    version: String,
}

fn memory_ids(ids: &[String]) -> Vec<mentedb::prelude::MemoryId> {
    ids.iter()
        .filter_map(|s| uuid::Uuid::parse_str(s).ok())
        .map(mentedb::prelude::MemoryId)
        .collect()
}

#[derive(Deserialize)]
struct ActionRulesRequest {
    /// The meaning of the action about to happen (the command, the intent).
    /// `trigger` is accepted as a back-compat alias for older hooks.
    #[serde(default, alias = "trigger")]
    action: String,
    #[serde(default)]
    k: Option<usize>,
    /// Rules the assistant has in front of it. Left out, and no weaker ones
    /// take their place.
    #[serde(default)]
    exclude_ids: Vec<String>,
}

/// The memories that bear on an action the agent is about to take, for the
/// pre-tool hook. The action's meaning is embedded and recalled semantically
/// (governing memories re-ranked by type), not looked up by a trigger tag, so
/// any action matches, not a fixed vocabulary. One embed is the cost; the hook
/// bounds it with a timeout and fails open.
async fn action_rules(
    State(state): State<DaemonState>,
    headers: HeaderMap,
    Json(req): Json<ActionRulesRequest>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let server = state.server(&headers)?;
    let db = server.db_ref();
    let embedding = db
        .embed_text(&req.action)
        .ok()
        .flatten()
        .unwrap_or_default();
    let k = req.k.unwrap_or(6).min(12);
    // Local single-user connector: no per-agent or per-user isolation,
    // mirror the injection-context route's global owner scope.
    let rules = db
        .recall_for_action(&embedding, Some(req.action.as_str()), None, None, k + 4)
        .map_err(|e| {
            tracing::error!(error = %e, "action rules recall failed");
            StatusCode::INTERNAL_SERVER_ERROR
        })?;
    let shown = memory_ids(&req.exclude_ids);
    let items: Vec<serde_json::Value> = rules
        .iter()
        .filter(|n| !shown.contains(&n.id))
        // The steps of a whole job belong to the request for it, not to each
        // command on the way.
        .filter(|n| !n.tags.iter().any(|t| t == crate::tools::SKILL))
        .take(k)
        .map(|n| {
            let mut item = json!({
                "id": n.id.to_string(),
                "version": db.version_in_view(n),
                "content": n.content,
                "created_at": n.created_at,
            });
            crate::tools::add_when_and_who(n, &mut item);
            item
        })
        .collect();
    Ok(Json(json!({ "rules": items })))
}

/// Injection-ready context through the engine's attention policy.
async fn injection_context(
    State(state): State<DaemonState>,
    headers: HeaderMap,
    Json(req): Json<InjectionContextRequest>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let server = state.server(&headers)?;
    settle(&state).await;
    let db = server.db_ref();
    let embedding = db.embed_text(&req.query).ok().flatten().unwrap_or_default();
    let in_view: Vec<mentedb::InView> = req
        .in_view
        .iter()
        .filter_map(|v| {
            Some(mentedb::InView {
                id: mentedb::prelude::MemoryId(uuid::Uuid::parse_str(&v.id).ok()?),
                version: v.version.clone(),
            })
        })
        .collect();
    let mut exclude = memory_ids(&req.exclude_ids);
    exclude.extend(in_view.iter().map(|v| v.id));

    let query = mentedb::injection::InjectionQuery {
        embedding: &embedding,
        query_text: Some(&req.query),
        session_id: req.session_id.as_deref(),
        agent_id: None,
        // Local single-user connector: no per-user isolation, recall globally
        // on the user axis (the engine's nil/shared owner).
        user_id: None,
        exclude_ids: &exclude,
        max_items: req.max_items.unwrap_or(6).min(20),
        max_episodic: req.max_episodic.unwrap_or(2).min(10),
        // The injection request carries no project context, recall across all
        // projects.
        current_project: None,
    };
    let selected = match req.message.as_deref().filter(|m| !m.trim().is_empty()) {
        Some(message) => db.recall_for_message(message, &query),
        None => db.recall_for_injection_report(&query),
    }
    .map_err(|e| {
        tracing::error!(error = %e, "injection recall failed");
        StatusCode::INTERNAL_SERVER_ERROR
    })?;

    let memories: Vec<serde_json::Value> = selected
        .items
        .iter()
        .map(|c| {
            let mut item = json!({
                "id": c.node.id.to_string(),
                "version": db.version_in_view(&c.node),
                "content": c.node.content,
                "memory_type": memory_type_str(&c.node.memory_type),
                "tags": c.node.tags,
                "created_at": c.node.created_at.to_string(),
                "score": c.score,
                "reason": c.reason.as_str(),
            });
            crate::tools::add_history(&db, &c.node, &mut item);
            item
        })
        .collect();
    let corrections: Vec<serde_json::Value> = db
        .corrections(&in_view, None, None)
        .iter()
        .map(|c| {
            let now = c.change.now().map(|n| {
                let mut item = json!({
                    "id": n.id.to_string(),
                    "version": db.version_in_view(n),
                    "content": n.content,
                });
                crate::tools::add_when_and_who(n, &mut item);
                item
            });
            json!({
                "id": c.id.to_string(),
                "change": c.change.as_str(),
                "version": c.version,
                "now": now,
            })
        })
        .collect();
    Ok(Json(json!({
        "memories": memories,
        "corrections": corrections,
        "pain": [],
    })))
}

#[derive(Deserialize)]
struct InjectionOutcomeRequest {
    #[serde(default)]
    shown_ids: Vec<String>,
    #[serde(default)]
    assistant_text: String,
}

/// Close the attention loop: usage detection against the reply.
async fn injection_outcome(
    State(state): State<DaemonState>,
    headers: HeaderMap,
    Json(req): Json<InjectionOutcomeRequest>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let server = state.server(&headers)?;
    let (shown, used) =
        record_outcome(server, &req.shown_ids, &req.assistant_text).map_err(|e| {
            tracing::error!(error = %e, "injection outcome failed");
            StatusCode::INTERNAL_SERVER_ERROR
        })?;
    Ok(Json(json!({ "shown": shown, "used": used })))
}

fn record_outcome(
    server: &MenteDbServer,
    shown_ids: &[String],
    assistant_text: &str,
) -> anyhow::Result<(usize, usize)> {
    let db = server.db_ref();
    let shown: Vec<mentedb::prelude::MemoryId> = shown_ids
        .iter()
        .filter_map(|s| uuid::Uuid::parse_str(s).ok())
        .map(mentedb::prelude::MemoryId)
        .collect();
    let reply_embedding = if assistant_text.is_empty() {
        None
    } else {
        db.embed_text(assistant_text).ok().flatten()
    };
    // The reply itself tells which memories it drew on; those used together
    // bring each other along later.
    let counts = db.record_outcome(&mentedb::InjectionOutcome {
        shown: &shown,
        reply: Some(assistant_text),
        reply_embedding: reply_embedding.as_deref(),
        ..Default::default()
    })?;
    if let Err(e) = db.flush() {
        tracing::warn!(error = %e, "post-outcome flush failed");
    }
    Ok(counts)
}

/// Dump every memory for `mentedb-mcp sync` (local to cloud migration).
/// What another store needs to hold `n` as this one does.
fn export_item(n: &mentedb_core::MemoryNode) -> serde_json::Value {
    use mentedb_core::intention::time_text;
    let origin = n.provenance.as_ref();
    let mut item = json!({
        "id": n.id.to_string(),
        "content": n.content,
        "memory_type": memory_type_str(&n.memory_type),
        "tags": n.tags,
        "created_at": n.created_at,
        "date": time_text(n.effective_time()),
        "situations": n.situations,
        "said_by": origin.and_then(|p| p.said_by.as_ref()).map(|s| s.as_str()),
        "status": origin.and_then(|p| p.status.as_ref()).map(|s| s.as_str()),
    });
    if let Some(i) = &n.intention {
        item["remind"] = json!({
            "when": i.when,
            "due": i.due.map(time_text),
            "expires": i.expires.map(time_text),
            "moments": n.situations,
        });
        item["reminder_state"] = json!(i.state.as_str());
    }
    item
}

/// Every memory that holds today. One that was replaced is left out: sent on
/// its own it would read as current again.
async fn export(
    State(state): State<DaemonState>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let server = state.server(&headers)?;
    let db = server.db_ref();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64;
    let memories: Vec<serde_json::Value> = db
        .memory_ids()
        .into_iter()
        .filter_map(|id| db.get_memory(id).ok())
        .filter(|n| db.is_active_at(n, now))
        // Another database writes its own from the facts.
        .filter(|n| !n.tags.iter().any(|t| t == crate::tools::USER_PROFILE))
        .map(|n| export_item(&n))
        .collect();
    Ok(Json(json!({ "memories": memories })))
}

fn memory_type_str(mt: &mentedb::prelude::MemoryType) -> &'static str {
    use mentedb::prelude::MemoryType;
    match mt {
        MemoryType::Episodic => "episodic",
        MemoryType::Semantic => "semantic",
        MemoryType::Procedural => "procedural",
        MemoryType::Correction => "correction",
        MemoryType::AntiPattern => "anti_pattern",
        MemoryType::Reasoning => "reasoning",
    }
}

/// Run the daemon until it is asked to stop or has been idle for long enough.
/// Returns without an error when another daemon already serves this database.
pub async fn run(config: ServerConfig) -> anyhow::Result<()> {
    let local = state::local_dir(&config.data_dir);
    let result = serve(config).await;
    if let Err(e) = &result {
        tracing::error!(error = %e, "daemon failed");
        state::set_problem(&local, state::START, &e.to_string());
    }
    result
}

/// Open the database, waiting for a daemon that is on its way out. None when
/// another daemon is going to serve it.
async fn open_database(data_dir: &Path) -> anyhow::Result<Option<mentedb::MenteDb>> {
    // Enrichment only runs once a language model is configured, which a tool
    // session can do after the database is open.
    let config = mentedb::CognitiveConfig {
        enrichment_config: mentedb::EnrichmentConfig {
            enabled: true,
            ..mentedb::EnrichmentConfig::default()
        },
        // Before an action only what governs it is shown, never what happened:
        // a log of the same command run before is always the nearest match, and
        // is no rule. Many such logs surround a rule, so look further for it.
        action_type_weights: [0.0, 0.5, 1.0, 1.0, 0.7, 1.0],
        action_overfetch: 25,
        ..mentedb::CognitiveConfig::default()
    };
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some((_, other)) = crate::daemon_client::running(data_dir).await
            && !crate::version::is_newer(&crate::version::current(), &other.version)
        {
            tracing::info!("another daemon already serves this database");
            return Ok(None);
        }
        match mentedb::MenteDb::open_with_config(data_dir, config.clone()) {
            Ok(db) => return Ok(Some(db)),
            Err(e) if e.to_string().contains("locked") => {
                if Instant::now() >= deadline {
                    anyhow::bail!(
                        "the database at {} is in use by another program, most likely an older \
                         MenteDB started by another session. Close the other sessions and try again",
                        data_dir.display()
                    );
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            Err(e) => anyhow::bail!("could not open the database: {e}"),
        }
    }
}

/// Load the model and start serving requests.
async fn load(
    state: &DaemonState,
    db: mentedb::MenteDb,
    config: ServerConfig,
) -> anyhow::Result<()> {
    if !crate::tools::hash_embeddings_forced() && !crate::model::installed() {
        crate::model::ensure(|done, total| {
            state.set_doing(format!(
                "downloading the embedding model, {}%",
                done * 100 / total.max(1)
            ));
        })
        .await?;
    }
    state.set_doing("loading the embedding model".to_string());
    let activity = Arc::clone(&state.activity);
    let server =
        tokio::task::spawn_blocking(move || MenteDbServer::new(db, config, activity)).await??;
    let _ = state.server.set(Arc::new(server));
    state::clear_problem(&state::local_dir(&state.data_dir), state::START);
    tracing::info!("ready");
    apart(state.drain()).await;
    Ok(())
}

/// Merge memories that say the same thing, here rather than inside a turn that
/// someone is waiting for. The engine decides whether the day's merge is due.
/// It does not count as use: the daemon still stops when nobody needs it.
async fn merge_when_due(state: &DaemonState) {
    while let Some(server) = state.server.get().map(Arc::clone) {
        let merge = tokio::task::spawn_blocking(move || server.db_ref().consolidate_if_due());
        match merge.await {
            Ok(Ok(Some(merged))) => tracing::info!(merged, "similar memories merged"),
            Ok(Ok(None)) => {}
            Ok(Err(e)) => tracing::warn!(error = %e, "could not merge similar memories"),
            Err(e) => tracing::warn!(error = %e, "merging similar memories stopped early"),
        }
        tokio::select! {
            () = tokio::time::sleep(Duration::from_secs(60 * 60)) => {}
            () = state.shutdown.cancelled() => return,
        }
    }
}

async fn serve(config: ServerConfig) -> anyhow::Result<()> {
    let data_dir = config.data_dir.clone();
    std::fs::create_dir_all(&data_dir)?;
    let Some(db) = open_database(&data_dir).await? else {
        return Ok(());
    };

    let state: DaemonState = Arc::new(Daemon {
        data_dir: data_dir.clone(),
        token: uuid::Uuid::new_v4().to_string(),
        server: OnceLock::new(),
        // Say so from the first answer, or a hook would wait for it.
        doing: Mutex::new(
            if crate::tools::hash_embeddings_forced() || crate::model::installed() {
                "loading the embedding model"
            } else {
                "downloading the embedding model"
            }
            .to_string(),
        ),
        failure: Mutex::new(None),
        activity: Activity::new(),
        shutdown: CancellationToken::new(),
        drain: tokio::sync::Mutex::new(()),
    });
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/context", post(context))
        .route("/v1/turn", post(turn))
        .route("/v1/note", post(note))
        .route("/v1/flush", post(flush))
        .route("/v1/drain", post(drain))
        .route("/v1/shutdown", post(shutdown))
        .route("/v1/mcp", get(mcp_session))
        .route("/v1/session-context", post(session_context))
        .route("/v1/export", post(export))
        .route("/v1/injection-context", post(injection_context))
        .route("/v1/injection-outcome", post(injection_outcome))
        .route("/v1/action-rules", post(action_rules))
        .layer(axum::middleware::from_fn_with_state(
            Arc::clone(&state),
            local_callers_only,
        ))
        .with_state(Arc::clone(&state));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    let info = DaemonInfo {
        port,
        pid: std::process::id(),
        token: state.token.clone(),
    };
    write_info(&data_dir, &info)?;
    tracing::info!(port, data_dir = %data_dir.display(), "daemon listening");

    {
        let state = Arc::clone(&state);
        tokio::spawn(async move {
            if let Err(e) = load(&state, db, config).await {
                *state.failure.lock().unwrap_or_else(|e| e.into_inner()) = Some(e.to_string());
                state.shutdown.cancel();
                return;
            }
            merge_when_due(&state).await;
        });
    }
    if let Some(limit) = idle_limit() {
        let state = Arc::clone(&state);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep((limit / 4).min(Duration::from_secs(15))).await;
                if state.server.get().is_some() && state.activity.idle_for() >= limit {
                    tracing::info!("idle, stopping");
                    state.shutdown.cancel();
                    return;
                }
            }
        });
    }
    {
        let state = Arc::clone(&state);
        tokio::spawn(async move {
            stop_signal().await;
            state.shutdown.cancel();
        });
    }

    let stopping = state.shutdown.clone();
    let serving = axum::serve(listener, app)
        .with_graceful_shutdown(async move { stopping.cancelled().await });
    let stopping = state.shutdown.clone();
    tokio::select! {
        served = serving => served?,
        // A request that hangs must not keep the database open for good.
        () = async {
            stopping.cancelled().await;
            tokio::time::sleep(Duration::from_secs(10)).await;
        } => tracing::warn!("requests were still open at shutdown"),
    }

    if let Some(server) = state.server.get() {
        // Let the entry being stored finish; the rest stays queued.
        let _ = tokio::time::timeout(Duration::from_secs(10), state.drain.lock()).await;
        if let Err(e) = server.db_ref().close() {
            tracing::warn!(error = %e, "database close failed during daemon shutdown");
        }
    }
    // Last, so that whoever waits for this file to go finds the database free.
    {
        let _lock = lock_info(&data_dir);
        if read_info(&data_dir).is_some_and(|i| i.pid == info.pid) {
            std::fs::remove_file(info_path(&data_dir)).ok();
        }
    }
    tracing::info!("daemon stopped");
    let failure = state
        .failure
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    match failure {
        Some(reason) => anyhow::bail!(reason),
        None => Ok(()),
    }
}

/// The next daemon may write its file at the moment the last one removes its own.
fn lock_info(data_dir: &Path) -> Option<std::fs::File> {
    state::lock_file(&state::local_dir(data_dir).join("daemon.lock")).ok()
}

/// The registration file carries the auth token: it must never exist
/// world-readable, so create it 0600 from the first byte.
fn write_info(data_dir: &Path, info: &DaemonInfo) -> anyhow::Result<()> {
    let tmp = data_dir.join(format!("{DAEMON_FILE}.{}", info.pid));
    std::fs::remove_file(&tmp).ok();
    crate::write_secret_file(&tmp, &serde_json::to_string(info)?)?;
    let _lock = lock_info(data_dir);
    std::fs::rename(&tmp, info_path(data_dir))?;
    Ok(())
}

async fn stop_signal() {
    let ctrl_c = tokio::signal::ctrl_c();
    #[cfg(unix)]
    {
        let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler");
        tokio::select! {
            _ = ctrl_c => {},
            _ = sigterm.recv() => {},
        }
    }
    #[cfg(not(unix))]
    {
        let _ = ctrl_c.await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn long_work_does_not_hold_up_the_network() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            stream.write_all(b"here").await.unwrap();
        });
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = Arc::clone(&done);
        let work = tokio::spawn(apart(async move {
            std::thread::sleep(Duration::from_secs(3));
            flag.store(true, Ordering::Release);
        }));
        tokio::time::sleep(Duration::from_millis(100)).await;
        let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap();
        let mut said = String::new();
        stream.read_to_string(&mut said).await.unwrap();
        assert_eq!(said, "here");
        assert!(!done.load(Ordering::Acquire), "it waited for the work");
        work.await.unwrap();
    }
}
