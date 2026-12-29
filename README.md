# MenteDB for Claude Code and other AI tools

[![Crates.io](https://img.shields.io/crates/v/mentedb-mcp)](https://crates.io/crates/mentedb-mcp) [![CI](https://github.com/nambok/mentedb-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/nambok/mentedb-mcp/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/nambok/mentedb-mcp/blob/main/LICENSE)

Your AI tool remembers your preferences, decisions and past work from one session to the next. Install it once and keep working as usual. Keep the memories on your own computer, with no account, or in MenteDB Cloud, shared by all your devices.

Building your own agent instead? Use the [MenteDB library, server or API](https://github.com/nambok/mentedb).

## Claude Code

Add the marketplace:

```
/plugin marketplace add nambok/mentedb-mcp
```

Then choose where your memories are kept, and install that one:

| | On your own computer | In the cloud |
|---|---|---|
| **Install** | `/plugin install mentedb-local@mentedb` | `/plugin install mentedb@mentedb` |
| **Account** | None | A MenteDB account |
| **Then** | Start a new session | Start a new session and type `/mentedb:login` |
| **Memories are kept** | In `~/.mentedb` on your computer | In MenteDB Cloud, the same on all your devices |
| **Model that writes the facts** | The Claude account already signed in to Claude Code. It counts toward your normal usage and can be turned off in the plugin's settings | Included |
| **Needs** | Node.js 18 or newer | Node.js 18 or newer |

`/mentedb:login` opens your browser. Sign in or make an account there, choose Connect, and go on: memory works from your next message. There is no key to copy.

To check that it works, say `My favorite test color is teal.`, type `/clear`, then ask `What is my favorite test color?` The first local session downloads the program and a small language model, so memory starts after a minute or two.

Did you set MenteDB up in Claude Code before? Leave it as it is. The plugin takes the old hooks out at its first session and tells you. If your computer and the cloud are both on, both keep your memories. To use one of them only:

```bash
npx mentedb-mcp@latest use local     # keep memories on this computer
npx mentedb-mcp@latest use cloud     # use your account
```

Memories that are already stored stay where they are.

To work without memory for a while, type `/mentedb:off` (with the local plugin `/mentedb-local:off`). It holds for that session only, and `/mentedb:on` turns it back on.

## Other tools

Run setup. It looks which tools are on your computer and asks which to set up:

```bash
npx mentedb-mcp@latest setup --local
```

You can also name the tool, for example `setup codex --local`.

| Tool | Name | How memory runs |
|---|---|---|
| Codex | `codex` | Automatic, after you type `/hooks` in Codex and trust the MenteDB hooks |
| Gemini CLI | `gemini` | Automatic, in folders you trust |
| Copilot (VS Code and CLI) | `copilot` | The assistant calls it |
| Cursor | `cursor` | The assistant calls it, once you add the rule that setup prints |
| Claude Desktop | `claude` | The assistant calls it, once you add the instruction that setup prints |
| opencode, Zed, Cline, Devin Desktop | `opencode`, `zed`, `cline`, `devin` | The assistant calls it |

To use the cloud instead, leave out `--local`. Setup then opens your browser to sign in:

```bash
npx mentedb-mcp@latest setup cursor
```

On claude.ai and in the Claude apps there is nothing to install. Add `https://api.mentedb.com/mcp` as a custom connector and sign in.

## What happens by itself

Everything goes through one call per turn, `process_turn`. It finds the memories that matter for your message and saves the turn. In Claude Code, and where the table above says automatic, that call is made for you on every message. In the other tools the assistant is told to make it, so now and then it may skip a turn.

In Claude Code:

| When | What happens |
|---|---|
| A session starts | Loads who you are, what you said you prefer, and the rules you asked it to always follow |
| You send a prompt | Finds related memories and gives them to Claude |
| Claude runs a command | Adds any stored rule that applies. It never approves or blocks a command |
| Claude edits a file or runs a command | Saves a short note of it |
| Claude finishes | Saves the turn |

Saved turns are turned into short facts, rules, reminders and a profile in the background, by Claude with the local plugin and on the server with the cloud. In other tools that run locally, turns are saved and recalled as they are, unless you [set a model](https://github.com/nambok/mentedb-mcp/blob/main/docs/REFERENCE.md#automatic-enrichment).

You can also just ask: "remember that", "forget that", or "when the release is out, remind me to rotate the key".

## Your data

- **Local:** memories are stored and searched on your computer. The program comes from `registry.npmjs.org` and the language model from `huggingface.co`, once.
- **Cloud:** turns are sent to MenteDB Cloud. Passwords, keys and tokens that the client recognises are removed first, but no filter catches every secret.
- **Both:** recalled memories become part of your prompt, so they go to the company behind your AI tool like anything else you type.

Already have local memories and want them in the cloud? Run `npx mentedb-mcp@latest login`, then `npx mentedb-mcp@latest sync --to-cloud`.

## When something is wrong

```bash
npx mentedb-mcp@latest doctor           # what is set up, and whether it works
npx mentedb-mcp@latest doctor --fix     # repair what can be repaired without asking you
```

## Remove it

```
/plugin uninstall mentedb-local@mentedb
```

Then run `npx mentedb-mcp@latest uninstall claude-code`: it takes out what setup and the plugin put on your computer.

For any other tool, run `npx mentedb-mcp@latest uninstall codex` with its name. Local memories stay in `~/.mentedb`, unless you add `--delete-data`.

## More

- [Claude Code guide](https://mentedb.com/docs/claude-code): the two plugins compared, and moving from one to the other
- [Local guide](https://mentedb.com/docs/local): each tool, troubleshooting, what is stored where
- [For organizations](https://github.com/nambok/mentedb-mcp/blob/main/plugin-local/README.md#for-organizations): turn it on for a team with managed settings
- [Tools and connection settings](https://mentedb.com/docs/mcp): what the assistant can call, and settings to paste by hand
- [Reference](https://github.com/nambok/mentedb-mcp/blob/main/docs/REFERENCE.md): every command, option, environment variable and hook
- [Changelog](https://github.com/nambok/mentedb-mcp/blob/main/CHANGELOG.md)

Found a bug or missing something? [Open an issue](https://github.com/nambok/mentedb-mcp/issues).

## License

Apache-2.0
