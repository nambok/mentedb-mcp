# MenteDB Local for Claude Code

Claude Code remembers your preferences, decisions and past work, and the
memories stay on your own machine. No account and no API key.

## Install

You need Claude Code and Node.js 18 or newer. Inside Claude Code, run:

```
/plugin marketplace add nambok/mentedb-mcp
/plugin install mentedb-local@mentedb
```

Then start a new session. The first one downloads the program and a small
language model, so memory may be missing from your first prompt or two.

## Check that it works

1. Tell Claude: `My favorite test color is teal.`
2. Start a new session with `/clear`.
3. Ask: `What is my favorite test color?`

## What it does

| When | What happens |
|---|---|
| A session starts | Loads who you are and what you said you prefer, and the rules you asked it to always follow |
| You send a prompt | Finds related memories and gives them to Claude |
| Claude runs a command | Adds any stored rule that applies. It never approves or blocks a command |
| Claude edits a file or runs a command | Saves a short note of it |
| Claude finishes | Saves the turn |

You can also ask Claude to remember, look up, correct or forget something.

What Claude was shown stays in its context, so it is not sent again until the
context is compacted. When a memory it was shown is changed, replaced or
deleted, your next prompt tells Claude what holds now.

## Reminders

Say "when the release is out, remind me to rotate the key" or "remind me on
Friday to send the invoice". It comes up when you mention that the moment has
come, or with your first prompt after that time, and again in later sessions
until it is done. Tell Claude when it is done, not wanted any more or for
another time, or ask what is still open. MenteDB does not send notifications:
a reminder needs a prompt from you to come up.

## Organizing memories

Turns are saved word for word. When enough of them are waiting, Claude turns
them into short facts in the background of your open session, using the small
Haiku model. This counts toward your own Claude usage. You can run it yourself
with `/mentedb-local:organize`, or turn it off in the plugin's settings.

A fact keeps the day it was said and whose word it was. When Claude sees it
again, the day is behind it, and so is who said it when that was not you, so a
suggestion does not come back as something you said. When a fact replaced
another, the line also says what it was before and until when.

## For organizations

People can install this themselves unless your managed settings limit plugins or
hooks. To approve it for everyone, add this to managed settings:

```json
{
  "extraKnownMarketplaces": {
    "mentedb": { "source": { "source": "github", "repo": "nambok/mentedb-mcp" } }
  },
  "enabledPlugins": { "mentedb-local@mentedb": true }
}
```

- If you set `strictKnownMarketplaces`, add the same source there.
- If you set `allowManagedHooksOnly`, enabling the plugin as above is what lets
  its hooks run.
- If you deploy `managed-mcp.json`, servers from plugins are turned off, so the
  memory tools and organizing will not work.
- To review updates first, set `ref` on the source to a full commit SHA.

## Where your data goes

Memories are stored in `~/.mentedb` and searched on your machine. Two things
are downloaded once: the program from `registry.npmjs.org`, checked against a
hash in this plugin, and the language model from `huggingface.co`.

Claude itself is not local. Recalled memories become part of your prompt, so
they are sent to your model provider like anything else you type.

## If the cloud plugin is on too

This repository also has `mentedb`, which stores memories in MenteDB Cloud.
With both on, both keep your memories, so what you say also goes to your account.
To use one of them only:

```
npx mentedb-mcp@latest use local
npx mentedb-mcp@latest use cloud
```

## Update it

Claude Code keeps the version you installed. To get the newest, run this in a
terminal and start a new session:

```
claude plugin marketplace update mentedb
claude plugin update mentedb-local@mentedb
```

## Remove it

```
/plugin uninstall mentedb-local@mentedb
```

Your memories stay in `~/.mentedb`. Delete that folder to erase them.
