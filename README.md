# MenteDB MCP Server

> **Beta.** MenteDB is under active development. APIs may change between minor versions.

The MCP (Model Context Protocol) server for MenteDB, the mind database for AI agents.

[![Crates.io](https://img.shields.io/crates/v/mentedb-mcp)](https://crates.io/crates/mentedb-mcp) [![CI](https://github.com/nambok/mentedb-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/nambok/mentedb-mcp/actions/workflows/ci.yml) [![dependency status](https://deps.rs/repo/github/nambok/mentedb-mcp/status.svg)](https://deps.rs/repo/github/nambok/mentedb-mcp) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

## What is this?

This MCP server lets any AI agent (Claude, GPT, Copilot, or any MCP compatible client) use MenteDB as persistent memory. Fresh installs run a local embedded database by default; once you log in it switches to MenteDB Cloud, which removes local file locks and syncs across sessions and devices.

## Quick Start

Install and configure in one command:

```bash
npx mentedb-mcp@latest setup copilot
```

Then authenticate:

```bash
npx mentedb-mcp@latest login
```

Login is optional: without it, everything runs locally (see Local mode). On a remote or SSH session the browser cannot reach the CLI callback; after you authorize, the dashboard shows a connection code to paste into the waiting terminal.

That's it. Your agent now has persistent memory that works across all your sessions and devices. Replace `copilot` with `cursor` or `claude` for other editors.

### Claude Code: hooks instead of MCP (recommended)

For Claude Code (the CLI), MenteDB integrates through lifecycle hooks rather than MCP tools:

```bash
npx mentedb-mcp@latest setup claude-code
```

This writes six hooks into `~/.claude/settings.json` (and every other Claude Code config directory you use). The npx launcher always runs the latest version, and the hooks keep themselves current: when a new release adds a hook event, the next session start registers it automatically, so setup is a one time step.

| Hook | What it does |
|------|-------------|
| `UserPromptSubmit` | Recalls context for your prompt and injects it before the model responds. Each line says the project the memory is from (if it has one), its day, and why it was chosen |
| `PostToolUse` | Captures significant actions (file edits, non-trivial commands) as they happen, so a long agentic session never loses work if it is interrupted |
| `PreToolUse` | Before each shell command, sends the command text to MenteDB, with the passwords, keys and tokens it recognises removed, and injects the stored rules that bear on it, matched by meaning rather than a fixed list of actions, so commit style and PR format preferences apply at the moment they matter. It never approves or blocks a command, gives up after 1.5 seconds, and prints nothing on failure |
| `Stop` | Stores the completed turn (your prompt plus the assistant's answer) through the full cognitive pipeline |
| `PreCompact` | Makes everything captured so far durable before Claude Code compacts a long session |
| `SessionStart` | Injects your user profile (who you are, and the preferences you stated yourself) and always-scoped memories at session start, resume, and right after context compaction. After a compaction also what you said earlier in that conversation and still holds, up to 40 entries, rules first |

Why hooks beat MCP for memory:

- Zero token overhead: no tool schemas enter the model context (MCP tool definitions cost thousands of tokens per session)
- Deterministic: memory runs on every turn; the model never forgets to call it
- Post-compaction recovery: the SessionStart hook re-injects standing context after Claude Code compacts, which MCP tools cannot do
- Hooks never fail the turn: any error is logged to `~/.mentedb/` and the turn proceeds normally. Recall in `UserPromptSubmit` gives up after 8 seconds (override with `MENTEDB_HOOK_RECALL_BUDGET_MS`)

The hook backend follows your login state: cloud when authenticated (each hook is a single HTTP call), otherwise a local daemon that owns the embedded database and starts automatically on first use (`mentedb-mcp daemon`). The daemon keeps the embedding model loaded and flushes to disk after every stored turn.

### How it works

Once logged in, the MCP server runs as a thin HTTP client: all memory operations (store, search, recall) are handled by MenteDB Cloud. This means:

- No local database locks
- Multiple editor sessions can run simultaneously
- Memories sync across devices automatically
- Embeddings and extraction are handled server-side (no local GPU needed)

### Local mode

Keep every memory on your own computer, with no account and no API key. In Claude Code, install the plugin:

```
/plugin marketplace add nambok/mentedb-mcp
/plugin install mentedb-local@mentedb
```

The plugin uses the Claude account you are already signed in to, on a Claude plan or an API key. A small Claude helper turns your saved conversations into facts, rules and reminders in the background of your session. It is on by default, counts toward your normal Claude usage, and can be turned off in the plugin's settings.

For any other tool, run setup with its name:

```bash
npx mentedb-mcp@latest setup codex --local
```

The names are `codex`, `gemini`, `copilot`, `cursor`, `opencode`, `devin`, `zed`, `cline` and `claude` (Claude Desktop). Setup downloads the program and a small language model once, checks that a memory can be stored and found, and only then changes the tool's settings.

Memories are kept in `~/.mentedb/`. One background program owns the database, so all your sessions and tools can use it at the same time. It stops after 30 idle minutes and starts again when needed. `mentedb-mcp doctor --local` finds problems, and `mentedb-mcp uninstall codex` removes a tool and keeps your memories.

The full guide, with each tool, troubleshooting and notes for organizations, is at [mentedb.com/docs/local](https://mentedb.com/docs/local).

### Alternative: install from source

If you prefer building from source instead of npx:

```bash
cargo install mentedb-mcp
mentedb-mcp setup copilot
mentedb-mcp login
```

### Updating

After upgrading, instructions auto-update on server startup. To manually review and confirm changes:

```bash
mentedb-mcp update copilot
```

The `update` command shows you the exact instructions that will be written and asks for confirmation. If you've customized the MenteDB block, it warns you and creates a `.bak` backup. Your own instructions outside the MenteDB block are always preserved.

## CLI Commands

| Command | Description |
|---------|-------------|
| `setup <client>` | Auto-configure copilot, cursor, claude (Desktop MCP), or claude-code (hooks) |
| `update <client>` | Update agent instructions (preserves customizations) |
| `login` | Authenticate with MenteDB Cloud via browser |
| `logout` | Remove cloud credentials |
| `status` | Print a health summary from local state: auth, daemon, cloud reachability, retry spool, last sync (exits 1 when unhealthy) |
| `doctor` | Diagnose the full memory pipeline (credentials, hooks, capture, spool) |
| `accounts` | Manage named accounts: `add`, `list`, `use`, `remove` |
| `sync` | Push memories from the local database up to MenteDB Cloud, with their dates and reminders. Facts that were replaced stay behind |
| `hook <event>` | Process a lifecycle hook: user-prompt, stop, session-start, post-tool-use, pre-tool-use, pre-compact |
| `daemon` | Run the local hook daemon (started automatically by hooks when needed) |

## Authentication

```bash
npx mentedb-mcp@latest login
```

This opens your browser to authorize the CLI. Once authenticated, credentials are saved to `~/.mentedb/cloud.json` and the MCP server connects to MenteDB Cloud on subsequent runs.

To check your connection:

```bash
npx mentedb-mcp@latest status
```

To revoke access:

```bash
npx mentedb-mcp@latest logout
```

You can also revoke sessions from the web dashboard at [app.mentedb.com](https://app.mentedb.com).

## Manual Configuration

### Claude Desktop

Add to `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS), `~/.config/claude/claude_desktop_config.json` (Linux), or `%APPDATA%\Claude\claude_desktop_config.json` (Windows):

```json
{
  "mcpServers": {
    "mentedb": {
      "command": "npx",
      "args": ["-y", "mentedb-mcp@latest"]
    }
  }
}
```

### Cursor

Add to your Cursor MCP configuration:

```json
{
  "mcpServers": {
    "mentedb": {
      "command": "npx",
      "args": ["-y", "mentedb-mcp@latest"],
      "transportType": "stdio"
    }
  }
}
```

### GitHub Copilot CLI

Add to `~/.copilot/mcp-config.json`:

```json
{
  "mcpServers": {
    "mentedb": {
      "command": "npx",
      "args": ["-y", "mentedb-mcp@latest"],
      "alwaysAllow": [
        "process_turn", "store_memory", "search_memories", "forget_memory"
      ]
    }
  }
}
```

The `alwaysAllow` list lets memory tools run without approval prompts.

## Tools

By default the server exposes only the essential tools: 7 in cloud mode (after login), 8 in local mode, where `store_memories` is not available.

| Tool | Description |
|------|-------------|
| `process_turn` | **Call every turn**, unless hooks already do it. Stores the turn and returns relevant memories, pinned rules and warnings. Accepts `project_context` and `agent_id` for scoping. |
| `store_memory` | Store an important fact with type, tags, and optional scope. |
| `store_memories` | Cloud mode only. Store several memories in one batch transaction (one lock and flush, near duplicate rejection). Accepts optional `agent_id` for scoped ownership. |
| `search_memories` | Search by meaning and keyword, or get full content by memory UUID. Accepts `limit` (default 10, max 50) and `memory_type` filter. |
| `forget_memory` | Delete a memory by ID. Accepts optional `reason` for audit logging. |
| `list_reminders` | What the user asked to be reminded of and is not done yet. With `closed`, also what is done, cancelled or expired. |
| `update_reminder` | Mark a reminder `done`, `cancelled`, `moved` (with the new time or moment) or `waiting` again. |
| `get_unprocessed_turns`, `save_facts` | Local mode only. Hand out stored turns and save the facts and reminders found in them. Once a day, when there is something new, also the facts your profile is written from. |

The hosted endpoint `https://api.mentedb.com/mcp` (used by the Claude plugin and custom connectors) exposes 18 tools: the seven above plus `list_memories`, `get_recent_activity`, `get_session_context`, `get_injection_context`, `get_action_rules`, `ingest_agent_file`, `get_ingest_status`, `record_injection_outcome`, `store_memory_multimodal`, `erase_memory`, and `erase_session`.

`forget_memory` removes a memory from recall. `erase_memory` and `erase_session` remove it for good, along with everything derived from it, and return a receipt.

### Reminders

"When the release is out, remind me to rotate the key" is saved as a reminder: what is to be done, and the moment or the time it is for. It comes up when a message shows that the moment has come, or from its time on, and it is marked shown, not done. In a new session it comes up again, until it is marked done or cancelled, or until it expires (30 days after its time, unless told otherwise). MenteDB Cloud recognises reminders in every turn, and the local plugin when it organizes stored turns. In either mode `store_memory` takes them at once, with `remind`:

```json
{
  "content": "Rotate the signing key",
  "memory_type": "semantic",
  "remind": {
    "when": "the 2.4 release is out",
    "moments": ["2.4 just went live, all green", "release is done, what is next?"]
  }
}
```

`due` takes a time instead of a moment, or besides it. Without an offset it is read on the clock of the user's computer; for this the time and its offset are sent to the cloud with each turn.

### What a session has in view

With hooks, a memory that was shown is not sent again until the context it is in is compacted or cleared. If it is edited, replaced or deleted in the meantime, the next prompt says what was told and what holds now, under "Corrections". A subagent has a context of its own. Without hooks, `process_turn` returns what is relevant each time.

### Multi agent isolation

Pass an `agent_id` (any stable UUID per agent) to `process_turn` and `store_memories` and each agent recalls only its own memories plus shared ones (stored without an agent). Omit it and everything stays globally visible, matching single agent behavior. A coding agent and a research agent sharing one database no longer contaminate each other's context.

### Plan limits

Hitting a monthly limit never breaks recall: reads keep working, new turns are served read only, and the injected context carries a notice so the assistant can tell the user. Upgrading unblocks instantly.

### What `process_turn` returns

| Field | Description |
|-------|-------------|
| `context` | Up to 10 memories, most relevant first. In cloud mode, all always-scoped memories as well; in local mode they count toward the 10 |
| `stored` | Number of memories stored from this turn. In local mode this is the turn itself |
| `contradictions` | Local mode: places where the reply disagrees with the returned memories. Cloud mode: stored facts that the turn contradicts, with details in `contradiction_details` |
| `pain_warnings` | Array of `{ signal_id, intensity, description }` for recorded pain signals whose keywords appear in the message (omitted when empty) |
| `proactive_recalls` | Memories surfaced by detected action keywords (omitted when empty) |
| `detected_actions` | Action keywords recognized in the turn (omitted when empty) |

### Automatic Enrichment

In local mode, when an LLM provider is configured, `process_turn` runs an enrichment pipeline about every 50 turns:

| Phase | What it does |
|-------|-------------|
| **Extraction** | Converts raw conversations into structured semantic facts and entity nodes |
| **Entity Linking** | Resolves duplicates and aliases (such as "JS" and "JavaScript") with rules and the model |
| **Community Detection** | Groups related entities and generates summaries per community |

It needs nothing beyond an LLM provider. The results are stored as memories, so later turns can recall them.

Configure an LLM provider via environment variables (the provider defaults to `mock`, which disables enrichment, so it must be set explicitly):

```bash
# OpenAI
export MENTEDB_LLM_PROVIDER=openai
export MENTEDB_LLM_API_KEY=sk-...   # falls back to OPENAI_API_KEY

# Or Anthropic
export MENTEDB_LLM_PROVIDER=anthropic
export MENTEDB_LLM_API_KEY=sk-ant-...

# Or Ollama (local, no key needed)
export MENTEDB_LLM_PROVIDER=ollama
```

In cloud mode the server does its own version and needs no configuration: it extracts facts from each turn, checks them against stored ones, merges near duplicates every few hours, and rebuilds your profile once a day.

Without an LLM provider, local mode still stores and recalls every turn. A fact stored again with a changed value replaces the old one, but facts that conflict in different words are not matched.

### Ranking

Both modes search by vector and keyword together and blend in how recently a memory was used. Local mode uses the engine defaults, which fuse the two lists by rank. MenteDB Cloud fuses by normalized score, so a clearly stronger match stays ahead.

### Memory Types

| Type | Use for | Example |
|------|---------|---------|
| `semantic` | Facts, preferences, project details | "User prefers Rust over Go" |
| `episodic` | What happened in a specific interaction | "Debugged OOM in prod on Jan 5" |
| `procedural` | How to do things | "To release: bump version, tag, push" |
| `correction` | Something was wrong and is now right | "API key goes in .env, not config.toml" |
| `anti_pattern` | Things to never do | "Never force-push to main" |
| `reasoning` | Why a decision was made | "Chose DynamoDB over Postgres for scaling" |

### Memory Scope

| Scope | Behavior |
|-------|----------|
| `contextual` (default) | Retrieved by semantic similarity when relevant to the conversation |
| `always` | Returned on every `process_turn` call regardless of topic. Use for critical rules. |

Set `scope: 'always'` when the user says "always remember this" or states a hard constraint.

### Memory Quality Guidelines

- **One fact per memory**: don't combine unrelated facts in a single memory
- **Self-contained**: "User prefers tabs over spaces in Python" not just "prefers tabs"
- **Include context**: "For mentedb-mcp, deploy with..." not just "deploy with..."
- **Keep under 200 words**: summarize if needed
- **Don't store**: greetings, temporary info, large code blocks, chitchat

### Resilience

Even if `process_turn` fails or errors on a turn, always call it again on the next turn. Never skip because of a prior failure.

### Local mode: full tools (`--full-tools`)

In local mode (`--local`), you can expose all 36 tools with `--full-tools` for advanced memory operations including graph traversal, consolidation and cognitive systems. Some of them delete or rewrite memories at once: `evaluate_archival`, `gdpr_forget`, `compress_memory` and `forget_all`.

## Configuration

### CLI Arguments

```
mentedb-mcp [OPTIONS]

Options:
  --local                     Force local mode, even when logged in to the cloud
  --data-dir <PATH>           Data directory path [default: ~/.mentedb]
  --embedding-dim <DIM>       Dimension of the hash fallback used only if the local embedding model fails to load [default: 128]
  --llm-provider <PROVIDER>   LLM provider for local extraction: openai, anthropic, ollama, mock [default: mock]
  --llm-api-key <KEY>         API key for the LLM provider (overrides env var)
  --llm-model <MODEL>         Model name override for the LLM provider
  --full-tools                Expose all 36 tools (local mode only, default: 8 essential tools)
  -h, --help                  Print help
```

### Environment Variables

| Variable | Description |
|----------|-------------|
| `MENTEDB_API_KEY` | `mdb_` API key; when set it takes precedence over the logged in account |
| `MENTEDB_API_URL` | Override cloud API URL (default: https://api.mentedb.com) |
| `MENTEDB_CLOUD_URL` | Override cloud dashboard URL (for login flow) |
| `MENTEDB_LLM_PROVIDER` | LLM provider: `openai`, `anthropic`, `ollama`, `mock` |
| `MENTEDB_LLM_API_KEY` | API key for LLM extraction (falls back to `OPENAI_API_KEY`) |
| `MENTEDB_LLM_MODEL` | Model name override |
| `MENTEDB_HOOK_RECALL_BUDGET_MS` | Time limit for recall in the `UserPromptSubmit` hook (default 8000) |

The server writes logs to both stderr and a rolling file at `~/.mentedb/mentedb-mcp.log`.

## Architecture

**Cloud mode (after login):** The server runs as a lightweight HTTP proxy on stdio transport. Memory operations are forwarded to MenteDB Cloud, which runs the MenteDB engine on ECS Fargate with per-user data directories on encrypted EFS, embeddings via Cohere embed-english-v3 (1024 dimensions) on AWS Bedrock, and server-side LLM extraction. There is no local database. Credentials, logs, and turns that could not be sent yet are kept under `~/.mentedb/`.

**Local mode (`--local`):** The server uses the full MenteDB engine with its embedded storage engine, local Candle embeddings (all-MiniLM-L6-v2, 384 dimensions), and optional LLM extraction. This mode supports all 36 tools including knowledge graph, consolidation, and cognitive systems.

## Issues

Found a bug or have a feature request? [Open an issue](https://github.com/nambok/mentedb-mcp/issues).

## License

Apache-2.0
