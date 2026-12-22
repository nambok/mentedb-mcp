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
```

## Architecture

- `src/main.rs`: Entry point, CLI args (clap), tracing setup, launches server
- `src/server.rs`: Server lifecycle, opens MenteDb, starts stdio transport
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
- `src/tools/enrichment.rs`: Runs the engine's enrichment pipeline when a turn asks for it
- `src/tools/hook_support.rs`: Engine calls used by the local daemon for hooks
- `src/tools/process_turn_analysis.rs`: Analysis helpers (sentiment, phantoms, trajectory, maintenance)
- `src/tools/context.rs`: Context assembly and stats
- `src/tools/handler.rs`: ServerHandler impl (get_info, resources)
- `src/cloud_server.rs`: Cloud-mode MCP server (proxies to API via proxy_tool helper)
- `src/cloud_client.rs`: CloudClient HTTP wrapper, proxies tool calls to MenteDB Cloud API
- `src/hook/`: Claude Code lifecycle hooks (events, backends, retry spool)
- `src/daemon.rs`: Local daemon that owns the embedded database for the hooks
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
