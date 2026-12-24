# CLAUDE.md

Project instructions for AI coding assistants working on mentedb-mcp.

## Project Overview

MCP (Model Context Protocol) server for MenteDB, the cognition aware database for AI agent memory.
Standalone Rust binary, not part of the mentedb workspace. Published as `mentedb-mcp` on crates.io.

## Build Commands

```bash
cargo build                     # Build
cargo test --features local     # Run tests
cargo fmt --all                 # Format
cargo clippy -- -D warnings     # Lint (treat warnings as errors)
cargo run -- --help             # Show CLI help
cargo build --profile e2e && node scripts/test-local.mjs target/e2e/mentedb-mcp   # Local mode end to end
node scripts/test-install.mjs target/e2e/mentedb-mcp   # Every way to install it, and every pair
```

## Architecture

- `src/main.rs`: Entry point, CLI args (clap), tracing setup, launches server
- `src/clients.rs`: The table of clients: where each keeps its settings and how setup edits them
- `src/claude_code.rs`: What of MenteDB is on in Claude Code (plugins, hooks from setup), and which one works when several are
- `src/install.rs`: Commands about installs: setup, use, doctor, uninstall
- `src/program.rs`: The copy of the program that hooks run, and its daily update
- `src/local.rs`: Local mode: setup, prepare, stop, status and the checks for doctor
- `src/model.rs`: Downloads and checks the embedding model
- `src/state.rs`: Files local mode keeps next to the database, locks, atomic writes
- `src/relay.rs`: Stdio side of a local tool session, passes messages to the daemon
- `src/daemon_client.rs`: Finds, starts, replaces and calls the daemon
- `src/tools/mod.rs`: MenteDbServer struct, constructor, shared helpers, combined router
- `src/tools/types.rs`: Request/response type structs for all tools
- `src/tools/memory.rs`: Memory CRUD tools (store, recall, search, get, forget)
- `src/tools/graph.rs`: Knowledge graph tools (relate, get_related, find_path, subgraph, contradictions)
- `src/tools/cognitive.rs`: Cognitive tools (pain, phantoms, trajectory, interference)
- `src/tools/inference.rs`: Write inference and stream checking tools
- `src/tools/consolidation.rs`: Maintenance tools (consolidate, decay, compress, archival, GDPR)
- `src/tools/ingest.rs`: Conversation ingestion via LLM extraction
- `src/tools/process_turn.rs`: Main per-turn pipeline orchestrator
- `src/tools/process_turn_helpers.rs`: Memory-focused helpers for the turn
- `src/tools/enrichment.rs`: Runs the engine's enrichment pipeline in the background
- `src/tools/facts.rs`: Lets the assistant turn stored turns into facts
- `src/tools/reminders.rs`: Reminders: saved with `remind`, listed, marked done, cancelled or moved
- `src/remind.rs`: What a reminder is for, as an assistant gives it, and the user's clock (local and cloud)
- `src/tools/hook_support.rs`: Engine calls used by the local daemon for hooks
- `src/tools/process_turn_analysis.rs`: Analysis helpers (sentiment, phantoms, trajectory, maintenance)
- `src/tools/context.rs`: Context assembly and stats
- `src/tools/handler.rs`: ServerHandler impl (get_info, resources)
- `src/cloud_server.rs`: Cloud-mode MCP server (proxies to API via proxy_tool helper)
- `src/cloud_client.rs`: CloudClient HTTP wrapper, proxies tool calls to MenteDB Cloud API
- `src/hook/`: Claude Code lifecycle hooks (events, backends, retry spool, what the assistant has in view)
- `src/daemon.rs`: Local daemon, the one process that opens the embedded database, for hooks and tools
- `src/config.rs`: Server configuration struct

## Dependencies

- `rmcp` v3.x: Official Rust MCP SDK (uses `#[rmcp::tool_router]`, `#[rmcp::tool_handler]`, `Parameters<T>`)
- `mentedb` + sub-crates: Database engine (from crates.io, optional, behind the `local` feature)
- `schemars` v1.x: JSON Schema generation for tool parameter types

## Conventions

- No emojis in code, comments, or documentation
- No dashes (em/en dash) in prose, use commas instead
- Conventional commits: `feat:`, `fix:`, `chore:`, single line, no emojis
- All clippy warnings treated as errors
- Edition 2024

## Key Patterns

Tools use the rmcp 3.x pattern:

```rust
#[rmcp::tool_router]
impl MyServer {
    #[rmcp::tool(description = "...")]
    async fn my_tool(&self, Parameters(req): Parameters<MyRequest>) -> Result<CallToolResult, McpError> {
        // ...
    }
}

#[rmcp::tool_handler]
impl ServerHandler for MyServer {
    fn get_info(&self) -> ServerInfo { ... }
}
```

Parameter structs derive `Deserialize` and `schemars::JsonSchema`. Use `#[schemars(description = "...")]`
for field descriptions.

The server struct must have a `pub tool_router: ToolRouter<Self>` field, initialized with `Self::tool_router()`.
