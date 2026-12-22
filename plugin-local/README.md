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
| A session starts | Loads the rules you asked it to always follow |
| You send a prompt | Finds related memories and gives them to Claude |
| Claude runs a command | Adds any stored rule that applies. It never approves or blocks a command |
| Claude edits a file or runs a command | Saves a short note of it |
| Claude finishes | Saves the turn |

You can also ask Claude to remember, look up, correct or forget something.

## Where your data goes

Memories are stored in `~/.mentedb` and searched on your machine. Two things
are downloaded once: the program from `registry.npmjs.org`, checked against a
hash in this plugin, and the language model from `huggingface.co`.

Claude itself is not local. Recalled memories become part of your prompt, so
they are sent to your model provider like anything else you type.

## Use one plugin, not both

This repository also has `mentedb`, which stores memories in MenteDB Cloud.
Install one of the two.

## Remove it

```
/plugin uninstall mentedb-local@mentedb
```

Your memories stay in `~/.mentedb`. Delete that folder to erase them.
