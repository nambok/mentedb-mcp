# Reference

Every command, option, variable, hook and tool of `mentedb-mcp`. To install it, see the [README](../README.md).

## Commands

| Command | Description |
|---------|-------------|
| `setup` | Look which tools are on this computer and ask which to set up. In a script it changes nothing and prints the exact commands |
| `setup <client>` | Set up a tool: `claude-code`, `codex`, `gemini`, `copilot`, `cursor`, `opencode`, `devin`, `zed`, `cline` or `claude` (Claude Desktop). With `--local`, memories stay on this computer |
| `update <client>` | Update the tool's settings and instructions. Your own instructions are kept, and so are hooks you changed. Without a name, every tool that is set up |
| `use local`, `use cloud` | Keep memories on this computer or in your account, and switch the other off. For Claude Code, or for the tool you name: `use local cursor`. Memories that are already stored stay where they are |
| `uninstall <client>` | Take MenteDB out of a tool. Memories are kept, unless you add `--delete-data`. After the last tool the program, the language model and the hooks' own files go too. A plugin stays on: it tells you how to remove it. While Claude Code uses MenteDB in another settings folder (`CLAUDE_CONFIG_DIR`), the program and the model stay, and it names that folder |
| `prepare` | Fetch the language model, check that local memory works and start it |
| `stop` | Stop the local background program. It starts again when needed |
| `login` | Authenticate with MenteDB Cloud via browser |
| `logout` | Remove cloud credentials |
| `status` | Print a health summary from local state: auth, daemon, cloud reachability, retry spool, last sync (exits 1 when unhealthy) |
| `doctor` | Check how MenteDB is installed in every tool and whether it works (exits 1 when something needs you). With `--fix`, repair what needs no decision: hooks left by an earlier setup, missing hooks, a program that is gone |
| `accounts` | Manage named accounts: `add`, `list`, `use`, `remove` |
| `sync --to-cloud` | Push memories from the local database up to MenteDB Cloud, with their dates and reminders. Facts that were replaced stay behind |
| `hook <event>` | Process a lifecycle hook: user-prompt, stop, session-start, post-tool-use, pre-tool-use, pre-compact |
| `daemon` | Run the local hook daemon (started automatically by hooks when needed) |

## Updating

After upgrading, instructions auto-update on server startup. To manually review and confirm changes:

```bash
mentedb-mcp update copilot
```

The `update` command writes the instructions right away. If you've customized the MenteDB block, it first keeps a copy of the file that ends in `.mentedb-backup`. Your own instructions outside the MenteDB block are always preserved.

## Install from source

If you prefer building from source instead of npx:

```bash
cargo install mentedb-mcp
mentedb-mcp setup copilot
mentedb-mcp login
```

## Claude Code hooks

The two plugins bring these hooks with them. Without a plugin, this command adds them:

```bash
npx mentedb-mcp@latest setup claude-code
```

This writes seven hooks into `~/.claude/settings.json` (and every other Claude Code config directory you use). The hooks run a copy of the program in `~/.mentedb/bin`, so they need neither Node.js nor a network to start. If that copy is missing or damaged, they go through npx, and the next session puts it back. On Windows, hooks from `setup` always go through npx. Once a day a session looks for a newer version in the background, which takes over only after it has shown that it runs, and when a release adds a hook event, the next session start registers it, so setup is a one time step. Without a network your turns wait on this computer and are sent later.

| Hook | What it does |
|------|-------------|
| `UserPromptSubmit` | Recalls context for your prompt and injects it before the model responds. Each line says the project the memory is from (if it has one), its day, and why it was chosen |
| `PostToolUse` | Captures significant actions (file edits, non-trivial commands) as they happen, so a long agentic session never loses work if it is interrupted |
| `PostToolUseFailure` | Remembers which shell commands failed and how, so that a job is learned without its wrong turns |
| `PreToolUse` | Before each shell command, sends the command text to MenteDB, with the passwords, keys and tokens it recognises removed, and injects the stored rules that bear on it, matched by meaning rather than a fixed list of actions, so commit style and PR format preferences apply at the moment they matter. It never approves or blocks a command, gives up after 1.5 seconds, and prints nothing on failure |
| `Stop` | Stores the completed turn: your prompt, the assistant's answer and the shell commands it ran, with the passwords, keys and tokens it recognises removed |
| `PreCompact` | Makes everything captured so far durable before Claude Code compacts a long session |
| `SessionStart` | Injects your user profile (who you are, and the preferences you stated yourself) and always-scoped memories at session start, resume, and right after context compaction. After a compaction also what you said earlier in that conversation and still holds, up to 40 entries, rules first |

Why hooks beat MCP for memory:

- Zero token overhead: no tool schemas enter the model context (MCP tool definitions cost thousands of tokens per session)
- Deterministic: memory runs on every turn; the model never forgets to call it
- Post-compaction recovery: the SessionStart hook re-injects standing context after Claude Code compacts, which MCP tools cannot do
- Hooks never fail the turn: any error is logged to `~/.mentedb/` and the turn proceeds normally. Recall in `UserPromptSubmit` gives up after 8 seconds (override with `MENTEDB_HOOK_RECALL_BUDGET_MS`)

Hooks started with `--local` use the local daemon, which owns the embedded database, starts on first use (`mentedb-mcp daemon`), keeps the embedding model loaded and flushes to disk after every stored turn. Hooks without it use your account, with a single HTTP call each. Until you have signed in they recall nothing and keep what you say in a queue on this computer (up to 1000 entries) for your account. If this computer already has memories, they are used and added to instead. Either way you are told in the session.

With hooks, memory needs no tools. To let Claude also search, save or forget memories when you ask, add them once after `setup claude-code --local`, with the path of the program from `doctor`:

```bash
claude mcp add --scope user mentedb -- <path to mentedb-mcp> --local --with-hooks
```

### Turn memory off in one session

Type `/mentedb:off`, or `mentedb off` as the whole message. With the local plugin the command is `/mentedb-local:off`. In that session nothing is recalled, nothing new is saved and Claude cannot use the memory tools. `/mentedb:on` turns it back on. The message is answered on your computer and never reaches the model. Other sessions keep their memory, and so does the next one you start, also after `/clear`.

What was recalled before stays in the conversation until you start a new one.

### Several installs in Claude Code

- A plugin next to the hooks of an earlier `setup` for the same memory: the plugin takes those hooks out at its first session and says so. It removes only what setup wrote and nobody changed, and keeps a copy in `settings.json.mentedb-backup`.
- Local memory and an account both on: both store and recall, and what both of them know is given to Claude once. An update never switches one off. `use local` or `use cloud` leaves only that one on.
- `setup` where a plugin does the job already: it says so and adds nothing.

## Authentication

```bash
npx mentedb-mcp@latest login
```

This opens your browser. When you approve there, the program gets a key of its own and keeps it in `~/.mentedb/cloud.json`, which only your user can read.

The key never passes through the browser: the page hands over a code that works once, within 10 minutes, and only for the program that opened it. The key can recall and save memories. It cannot delete all of them, change your settings or make other keys, and it ends when nobody uses it for 90 days.

To check your connection:

```bash
npx mentedb-mcp@latest status
```

To sign out, which also ends the key:

```bash
npx mentedb-mcp@latest logout
```

If a key got out, or a computer is lost, revoke it under [API keys](https://app.mentedb.com/sessions). The list shows when and from which address each key was last used, and **Revoke all** ends every one of them. An open session notices at its next call.

## Manual Configuration

### Claude Desktop

Add to `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS), `~/.config/Claude/claude_desktop_config.json` (Linux), or `%APPDATA%\Claude\claude_desktop_config.json` (Windows):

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

By default the server exposes only the essential tools: 8 in cloud mode (after login), 11 in local mode, where `store_memories` is not available.

| Tool | Description |
|------|-------------|
| `process_turn` | **Call every turn**, unless hooks already do it. Stores the turn and returns relevant memories, pinned rules and warnings. Accepts `project_context` and `agent_id` for scoping. |
| `store_memory` | Store an important fact with type, tags, and optional scope. |
| `store_memories` | Cloud mode only. Store several memories in one batch transaction (one lock and flush, near duplicate rejection). Accepts optional `agent_id` for scoped ownership. |
| `search_memories` | Search by meaning and keyword, or get full content by memory UUID. Accepts `limit` (default 10, max 50) and `memory_type` filter. |
| `get_project_history` | How a project went, from first to last: what was decided, tried, dropped and replaced, with dates. Takes the `project` and the `question`; about 13,000 characters at most, and what is closest to the question when there is more. With an unknown name it returns the known ones. |
| `forget_memory` | Delete a memory by ID. With `keep_history` it is only retired: no longer recalled, and still in the history. Accepts optional `reason` for audit logging. |
| `erase_memory`, `erase_session` | Erase one memory, or everything one session wrote, for good. In cloud mode they are part of the hosted endpoint below. |
| `list_reminders` | What the user asked to be reminded of and is not done yet. With `closed`, also what is done, cancelled or expired. |
| `update_reminder` | Mark a reminder `done`, `cancelled`, `moved` (with the new time or moment) or `waiting` again. |
| `get_unprocessed_turns`, `save_facts` | Local mode only. Hand out stored turns and save the facts and reminders found in them. Once a day, when there is something new, also the facts your profile is written from. |

The hosted endpoint `https://api.mentedb.com/mcp` (used by the Claude plugin and custom connectors) exposes 19 tools: the eight above plus `list_memories`, `get_recent_activity`, `get_session_context`, `get_injection_context`, `get_action_rules`, `ingest_agent_file`, `get_ingest_status`, `record_injection_outcome`, `store_memory_multimodal`, `erase_memory`, and `erase_session`.

`forget_memory` removes a memory from recall. `erase_memory` and `erase_session` remove it for good, along with everything derived from it, overwrite its bytes on disk, and return a receipt. The receipt has hashes, never the content. In local mode they cover the memory database. What your coding tool keeps of a conversation, such as its transcript, is not part of it.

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

### Skills

When a conversation shows a whole job of several steps done and working, such as a release or a key rotation, how it is done is saved as a skill: the commands in order, the waits and checks between them, when not to use it and what shows that it is done. Failed attempts are left out, and what fixed them is in its place from the start. The next time someone wants that job done for another target, the steps come up by themselves. A job done again in a better way replaces the old steps.

There is nothing to turn on. The Claude Code hooks send the commands along. Any other client can pass them to `process_turn` as `commands`, one string each in order. After one that failed, add a new line with `FAILED:` and the error.

### Lessons

A skill comes from one job. A lesson comes from several: when commands of the same kind were run on different days, the conversations are compared, and what they have in common is saved as a short lesson, with the kind of target it is for. When one of them went the other way, that becomes a second lesson, for the kind where the step is not needed or does harm. A lesson that turns out to be too wide is replaced by a narrower one.

Lessons are always drawn from the conversations themselves, never from other lessons, and the memories they came from stay as they are. There is nothing to turn on here either.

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

Without an LLM provider, local mode still stores and recalls every turn. A fact stored again with a changed value stays beside the old one, and the newer one comes first. Store it with `memory_type: "correction"`, or let the local plugin organize your turns, and the old one is closed.

### Ranking

Both modes search by vector and keyword together and blend in how recently a memory was used. They fuse the two by score, so a clearly stronger match stays ahead.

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

In local mode (`--local`), you can expose all 38 tools with `--full-tools` for advanced memory operations including graph traversal, consolidation and cognitive systems. Some of them delete or rewrite memories at once: `evaluate_archival`, `compress_memory`, `gdpr_forget`, which erases everything of one user (`user_id`) or agent (`subject`) for good, and `forget_all`, which erases everything.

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
  --full-tools                Expose all 38 tools (local mode only, default: 11 essential tools)
  -h, --help                  Print help
```

### Environment Variables

| Variable | Description |
|----------|-------------|
| `MENTEDB_API_KEY` | `mdb_` API key; when set it takes precedence over the logged in account |
| `MENTEDB_API_URL` | Override cloud API URL (default: https://api.mentedb.com) |
| `MENTEDB_CLOUD_URL` | Override cloud dashboard URL (for login flow) |
| `MENTEDB_NO_BROWSER` | `1` makes `login` print its link instead of opening the browser |
| `MENTEDB_ACCOUNT_ONLY` | `1` makes the memory tools use the account only, and offer every tool the cloud has. The cloud plugin sets it |
| `MENTEDB_LLM_PROVIDER` | LLM provider: `openai`, `anthropic`, `ollama`, `mock` |
| `MENTEDB_LLM_API_KEY` | API key for LLM extraction (falls back to `OPENAI_API_KEY`) |
| `MENTEDB_LLM_MODEL` | Model name override |
| `MENTEDB_HOOK_RECALL_BUDGET_MS` | Time limit for recall in the `UserPromptSubmit` hook (default 8000) |

The server writes logs to both stderr and a rolling file at `~/.mentedb/mentedb-mcp.log`.

## Local and cloud

**Cloud mode (after login):** The server runs as a lightweight HTTP proxy on stdio transport. Memory operations are forwarded to MenteDB Cloud, which runs the MenteDB engine on ECS Fargate with per-user data directories on encrypted EFS, embeddings via Cohere embed-english-v3 (1024 dimensions) on AWS Bedrock, and server-side LLM extraction. There is no local database. Credentials, logs, and turns that could not be sent yet are kept under `~/.mentedb/`.

**Local mode (`--local`):** The server uses the full MenteDB engine with its embedded storage engine, local Candle embeddings (all-MiniLM-L6-v2, 384 dimensions), and optional LLM extraction. This mode supports all 38 tools including knowledge graph, consolidation, and cognitive systems.
