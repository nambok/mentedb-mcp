# MenteDB plugin for Claude

One install gives Claude persistent memory backed by your MenteDB account:
recall before answering, capture after replying, replacement of facts that changed, and
context that survives compaction.

## Install

```
/plugin marketplace add nambok/mentedb-mcp
/plugin install mentedb@mentedb
```

Start a new session and sign in:

```
/mentedb:login
```

Your browser opens. Sign in or make an account there and choose Connect. That
is the whole setup: memory works from your next message, and there is no key to
copy. What you said before signing in is kept and sent then.

On a remote computer, over SSH, run `npx mentedb-mcp@latest login` in a
terminal there. On a machine without a person, set `MENTEDB_API_KEY` to a key
from app.mentedb.com/connect; it is used before any sign in.

## What it bundles

- The memory tools, connected to the account you signed in to.
- `/mentedb:login`, to sign in or to change accounts.
- The `memory` skill: standing instructions that make Claude recall relevant
  context before every reply and capture every completed turn, without being
  asked. The skill is surface aware: where lifecycle hooks are active it
  steps back and lets them run the loop, so nothing is stored twice.
- Lifecycle hooks, the same handlers Claude Code uses (`mentedb-mcp hook`).
  Where the surface fires hook events, memory is fully deterministic:
  injection and capture happen on every turn whether or not the model
  cooperates. Where per turn events are not fired yet, the skill carries the
  behavior and the hooks are already in place for the day they switch on.

## Using it in Claude Code

The plugin and `npx mentedb-mcp@latest setup claude-code` run the same hooks,
so one of them is enough. If setup was run before, the plugin takes those hooks
out at its first session and tells you.

If local memory is on as well, both keep your memories. To use one of them only:

```
npx mentedb-mcp@latest use local
npx mentedb-mcp@latest use cloud
```
