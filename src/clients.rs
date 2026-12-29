//! The clients MenteDB can set up, as data: where each keeps its settings,
//! what an MCP server looks like there, and which hooks it runs.
//!
//! Adding a client means adding a row to `CLIENTS`. Changing a client's files
//! follows the same rules everywhere: a file that does not parse is left alone,
//! only entries that are ours are touched, the version before the change is
//! kept next to the file, and a file that needs no change is not written.

use std::path::{Path, PathBuf};

use anyhow::Context;
use serde_json::{Map, Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum ClientId {
    /// Claude Code: lifecycle hooks, no MCP tool schemas
    ClaudeCode,
    /// OpenAI Codex: tools and hooks
    Codex,
    /// Gemini CLI: tools and hooks
    Gemini,
    /// GitHub Copilot, for VS Code and Copilot CLI
    Copilot,
    /// Cursor
    Cursor,
    /// opencode
    Opencode,
    /// Devin Desktop and Devin CLI (formerly Windsurf)
    #[value(alias = "windsurf")]
    Devin,
    /// Zed
    Zed,
    /// Cline CLI
    Cline,
    /// Claude Desktop
    #[value(alias = "claude-desktop")]
    Claude,
}

/// Where memories are kept.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum Memory {
    /// On this computer
    Local,
    /// In a MenteDB Cloud account
    Cloud,
}

impl Memory {
    pub fn other(self) -> Self {
        match self {
            Memory::Local => Memory::Cloud,
            Memory::Cloud => Memory::Local,
        }
    }

    pub fn word(self) -> &'static str {
        match self {
            Memory::Local => "local",
            Memory::Cloud => "cloud",
        }
    }

    /// The Claude Code plugin for it.
    pub fn plugin(self) -> &'static str {
        match self {
            Memory::Local => "mentedb-local",
            Memory::Cloud => "mentedb",
        }
    }
}

/// A file, per system. `~/` is the home directory, `%APPDATA%/` the Windows
/// one. None where the client's documentation does not say.
struct Place {
    macos: Option<&'static str>,
    linux: Option<&'static str>,
    windows: Option<&'static str>,
    /// A variable that moves the client's folder, and the file's name in it.
    /// An empty name means that the variable is the file.
    env: Option<(&'static str, &'static str)>,
}

const fn everywhere(path: &'static str) -> Place {
    Place {
        macos: Some(path),
        linux: Some(path),
        windows: Some(path),
        env: None,
    }
}

const fn moved_by(path: &'static str, var: &'static str, name: &'static str) -> Place {
    Place {
        env: Some((var, name)),
        ..everywhere(path)
    }
}

const fn windows_in(path: &'static str, windows: Option<&'static str>) -> Place {
    Place {
        windows,
        ..everywhere(path)
    }
}

impl Place {
    fn resolve(&self, home: &Path) -> Option<PathBuf> {
        if let Some((var, name)) = self.env
            && let Some(value) = std::env::var_os(var).filter(|v| !v.is_empty())
        {
            let base = PathBuf::from(value);
            return Some(if name.is_empty() {
                base
            } else {
                base.join(name)
            });
        }
        let path = if cfg!(target_os = "macos") {
            self.macos
        } else if cfg!(windows) {
            self.windows
        } else {
            self.linux
        }?;
        Some(match path.strip_prefix("%APPDATA%/") {
            Some(rest) => std::env::var_os("APPDATA")
                .filter(|v| !v.is_empty())
                .map_or_else(|| home.join("AppData").join("Roaming"), PathBuf::from)
                .join(rest),
            None => home.join(path.trim_start_matches("~/")),
        })
    }
}

/// What an MCP server entry looks like.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Entry {
    /// command, args, env
    Plain,
    /// The same with `"type": "stdio"`
    Stdio,
    /// The same with the list of tools to offer
    StdioTools,
    /// `"type": "local"`, command and arguments in one list
    CommandList,
}

enum Format {
    /// Servers under this path in a JSON file
    Json(&'static [&'static str], Entry),
    /// `[mcp_servers.mentedb]` in a TOML file
    Toml,
}

struct Hook {
    event: &'static str,
    run: &'static str,
    matcher: Option<&'static str>,
    timeout: Option<u64>,
}

const fn hook(
    event: &'static str,
    run: &'static str,
    matcher: Option<&'static str>,
    timeout: Option<u64>,
) -> Hook {
    Hook {
        event,
        run,
        matcher,
        timeout,
    }
}

const SESSION_STARTS: &str = "startup|resume|clear|compact";
/// What earlier versions wrote. Without `clear`, a cleared session had no
/// memory until the next prompt.
const OLD_SESSION_STARTS: &str = "startup|resume|compact";

/// Commands, and our own tools: these are refused while memory is off.
const BEFORE_TOOLS: &str = "Bash|mcp__.*mentedb.*";
const OLD_BEFORE_TOOLS: &str = "Bash";

/// The timeout matters for PreToolUse: it runs directly in front of the user's
/// tool call and the client's default hook timeout is far too long to risk
/// there; 5 seconds caps the worst case while the hook's internal budget keeps
/// the normal case near-instant and fail-open.
const CLAUDE_CODE_HOOKS: &[Hook] = &[
    hook("UserPromptSubmit", "user-prompt", None, None),
    hook("Stop", "stop", None, None),
    hook("SessionStart", "session-start", Some(SESSION_STARTS), None),
    hook(
        "PostToolUse",
        "post-tool-use",
        Some("Write|Edit|MultiEdit|NotebookEdit|Bash"),
        None,
    ),
    // Which attempts failed is part of how a job is done.
    hook("PostToolUseFailure", "post-tool-use", Some("Bash"), None),
    hook("PreToolUse", "pre-tool-use", Some(BEFORE_TOOLS), Some(5)),
    hook("PreCompact", "pre-compact", None, None),
];
const CODEX_HOOKS: &[Hook] = &[
    hook("UserPromptSubmit", "user-prompt", None, Some(30)),
    hook("Stop", "stop", None, Some(30)),
    hook(
        "SessionStart",
        "session-start",
        Some(SESSION_STARTS),
        Some(30),
    ),
];
/// Gemini counts in milliseconds.
const GEMINI_HOOKS: &[Hook] = &[
    hook("BeforeAgent", "user-prompt", None, Some(30_000)),
    hook("AfterAgent", "stop", None, Some(30_000)),
    hook("SessionStart", "session-start", None, Some(30_000)),
    // Without it, what was shown before would stay withheld afterwards.
    hook("PreCompress", "pre-compact", None, Some(30_000)),
];

struct Client {
    id: ClientId,
    key: &'static str,
    name: &'static str,
    server: Option<(Place, Format)>,
    /// Hooks, the file they are in, and the value of `--client`.
    hooks: Option<(Place, &'static [Hook], &'static str)>,
    instructions: Option<Place>,
    /// Its command, to find it on this computer.
    program: &'static str,
    /// What is left for the user to do.
    next: &'static [&'static str],
    /// Where the user has to paste `RULE`, for a client that keeps its
    /// instructions where no program can write them.
    paste: Option<&'static str>,
}

/// What such a client has to be told.
pub const RULE: &str =
    "Call the mentedb process_turn tool on every turn and use the context it returns.";

const CLIENTS: &[Client] = &[
    Client {
        id: ClientId::ClaudeCode,
        key: "claude-code",
        name: "Claude Code",
        server: None,
        // Its settings can be in several folders, see claude_config_dirs.
        hooks: Some((
            everywhere("~/.claude/settings.json"),
            CLAUDE_CODE_HOOKS,
            "claude-code",
        )),
        instructions: None,
        program: "claude",
        next: &["Restart any open Claude Code sessions."],
        paste: None,
    },
    Client {
        id: ClientId::Codex,
        key: "codex",
        name: "Codex",
        server: Some((
            moved_by("~/.codex/config.toml", "CODEX_HOME", "config.toml"),
            Format::Toml,
        )),
        hooks: Some((
            moved_by("~/.codex/hooks.json", "CODEX_HOME", "hooks.json"),
            CODEX_HOOKS,
            "codex",
        )),
        instructions: None,
        program: "codex",
        next: &[
            "Restart Codex, type /hooks and trust the MenteDB hooks. Codex does not run them before that.",
        ],
        paste: None,
    },
    Client {
        id: ClientId::Gemini,
        key: "gemini",
        name: "Gemini CLI",
        server: Some((
            everywhere("~/.gemini/settings.json"),
            Format::Json(&["mcpServers"], Entry::Plain),
        )),
        hooks: Some((
            everywhere("~/.gemini/settings.json"),
            GEMINI_HOOKS,
            "gemini",
        )),
        instructions: None,
        program: "gemini",
        next: &["Restart Gemini CLI. The server only runs in folders you trust."],
        paste: None,
    },
    Client {
        id: ClientId::Copilot,
        key: "copilot",
        name: "GitHub Copilot (VS Code and Copilot CLI)",
        server: Some((
            moved_by(
                "~/.copilot/mcp-config.json",
                "COPILOT_HOME",
                "mcp-config.json",
            ),
            Format::Json(&["mcpServers"], Entry::StdioTools),
        )),
        hooks: None,
        instructions: Some(moved_by(
            "~/.copilot/copilot-instructions.md",
            "COPILOT_HOME",
            "copilot-instructions.md",
        )),
        program: "copilot",
        next: &["Restart Copilot CLI or reload the VS Code window."],
        paste: None,
    },
    Client {
        id: ClientId::Cursor,
        key: "cursor",
        name: "Cursor",
        server: Some((
            everywhere("~/.cursor/mcp.json"),
            Format::Json(&["mcpServers"], Entry::Stdio),
        )),
        hooks: None,
        // Its global rules are not in a file.
        instructions: None,
        program: "cursor",
        next: &["Restart Cursor."],
        paste: Some("In Cursor, open Customize, then Rules, and add this user rule:"),
    },
    Client {
        id: ClientId::Opencode,
        key: "opencode",
        name: "opencode",
        server: Some((
            windows_in("~/.config/opencode/opencode.json", None),
            Format::Json(&["mcp", "servers"], Entry::CommandList),
        )),
        hooks: None,
        instructions: Some(windows_in("~/.config/opencode/AGENTS.md", None)),
        program: "opencode",
        next: &["Restart opencode."],
        paste: None,
    },
    Client {
        id: ClientId::Devin,
        key: "devin",
        name: "Devin Desktop",
        server: Some((
            windows_in(
                "~/.config/devin/mcp_config.json",
                Some("%APPDATA%/devin/mcp_config.json"),
            ),
            Format::Json(&["mcpServers"], Entry::Plain),
        )),
        hooks: None,
        instructions: Some(windows_in(
            "~/.config/devin/AGENTS.md",
            Some("%APPDATA%/devin/AGENTS.md"),
        )),
        program: "devin",
        next: &["Restart Devin Desktop."],
        paste: None,
    },
    Client {
        id: ClientId::Zed,
        key: "zed",
        name: "Zed",
        server: Some((
            windows_in(
                "~/.config/zed/settings.json",
                Some("%APPDATA%/Zed/settings.json"),
            ),
            Format::Json(&["context_servers"], Entry::Plain),
        )),
        hooks: None,
        instructions: Some(windows_in(
            "~/.config/zed/AGENTS.md",
            Some("%APPDATA%/Zed/AGENTS.md"),
        )),
        program: "zed",
        next: &["Open Settings, AI, MCP Servers and check that mentedb has a green dot."],
        paste: None,
    },
    Client {
        id: ClientId::Cline,
        key: "cline",
        name: "Cline CLI",
        server: Some((
            moved_by(
                "~/.cline/data/settings/cline_mcp_settings.json",
                "CLINE_MCP_SETTINGS_PATH",
                "",
            ),
            Format::Json(&["mcpServers"], Entry::Plain),
        )),
        hooks: None,
        instructions: Some(everywhere("~/.cline/rules/mentedb.md")),
        program: "cline",
        next: &[
            "Restart Cline. In the editor extension, open MCP Servers, Configure, and paste the \
             same entry there if mentedb is not listed.",
        ],
        paste: None,
    },
    Client {
        id: ClientId::Claude,
        key: "claude",
        name: "Claude Desktop",
        server: Some((
            Place {
                macos: Some("~/Library/Application Support/Claude/claude_desktop_config.json"),
                linux: Some("~/.config/Claude/claude_desktop_config.json"),
                windows: Some("%APPDATA%/Claude/claude_desktop_config.json"),
                env: None,
            },
            Format::Json(&["mcpServers"], Entry::Plain),
        )),
        hooks: None,
        instructions: None,
        program: "claude-desktop",
        next: &["Quit Claude Desktop completely and open it again."],
        paste: Some(
            "In Claude Desktop, open Settings and add this to your instructions for Claude:",
        ),
    },
];

fn client(id: ClientId) -> &'static Client {
    CLIENTS
        .iter()
        .find(|c| c.id == id)
        .expect("every id has a row")
}

pub fn key(id: ClientId) -> &'static str {
    client(id).key
}

pub fn name(id: ClientId) -> &'static str {
    client(id).name
}

pub fn next_steps(id: ClientId) -> &'static [&'static str] {
    client(id).next
}

pub fn paste(id: ClientId) -> Option<&'static str> {
    client(id).paste
}

pub fn all() -> impl Iterator<Item = ClientId> {
    CLIENTS.iter().map(|c| c.id)
}

/// Whether a tool is on this computer: it has its folder, or its command.
pub fn present(id: ClientId, home: &Path) -> bool {
    let c = client(id);
    let folder = match &c.server {
        Some((place, _)) => place
            .resolve(home)
            .and_then(|p| p.parent().map(Path::to_path_buf)),
        None => crate::claude_config_dirs(home)
            .into_iter()
            .find(|d| d.is_dir()),
    };
    folder.is_some_and(|d| d.is_dir()) || on_path(c.program)
}

fn on_path(program: &str) -> bool {
    let endings: &[&str] = if cfg!(windows) {
        &[".exe", ".cmd"]
    } else {
        &[""]
    };
    std::env::var_os("PATH").is_some_and(|path| {
        std::env::split_paths(&path).any(|dir| {
            endings
                .iter()
                .any(|e| dir.join(format!("{program}{e}")).is_file())
        })
    })
}

/// How clients start this program.
#[derive(Clone, Debug)]
pub struct Launch {
    pub program: String,
    pub args: Vec<String>,
}

impl Launch {
    /// The published package, always the latest.
    fn npx() -> Self {
        Self {
            program: "npx".to_string(),
            args: vec!["-y".to_string(), "mentedb-mcp@latest".to_string()],
        }
    }

    pub fn memory(&self) -> Memory {
        memory_of(&self.args)
    }

    /// The way this program was started just now, for installs that use an
    /// account.
    pub fn current() -> Self {
        let exe = std::env::current_exe()
            .ok()
            .and_then(|p| p.to_str().map(String::from));
        // npx sets npm_execpath; a program below its cache may be gone tomorrow.
        let via_npx = std::env::var_os("npm_execpath").is_some()
            || exe.as_deref().is_some_and(|p| p.contains("npx"));
        if via_npx {
            return Self::npx();
        }
        Self {
            program: exe.unwrap_or_else(|| "mentedb-mcp".to_string()),
            args: Vec::new(),
        }
    }

    /// The program that is kept on this computer, using an account. Should
    /// that not be possible, the way it was started just now.
    ///
    /// On Windows hooks go on through npx: Claude Code may run them in a
    /// PowerShell that does not know `||`, and then there is no second way.
    pub fn kept() -> Self {
        let current = Self::current();
        if cfg!(windows) || current.program != "npx" {
            return current;
        }
        match crate::program::keep_newest() {
            Ok(program) => Self::program_at(&program),
            Err(e) => {
                tracing::warn!(error = %e, "hooks go on using npx");
                current
            }
        }
    }

    /// A program on this machine, using an account.
    fn program_at(program: &Path) -> Self {
        Self {
            program: program.display().to_string(),
            args: Vec::new(),
        }
    }

    /// A program on this machine, using the local database.
    #[cfg(feature = "local")]
    pub fn local(program: &Path, extra: &[String]) -> Self {
        let mut args = vec!["--local".to_string()];
        args.extend_from_slice(extra);
        Self {
            program: program.display().to_string(),
            args,
        }
    }

    /// As a shell line. Both shells on Windows take forward slashes, and only
    /// one of them runs a quoted program, so quotes are for paths that need
    /// them.
    fn shell(&self) -> String {
        let quoted = |s: &str| {
            let s = if cfg!(windows) {
                s.replace('\\', "/")
            } else {
                s.to_string()
            };
            let plain = |c: char| c.is_alphanumeric() || "/._-:@=~+%,".contains(c);
            if s.chars().all(plain) {
                s
            } else if cfg!(windows) {
                format!("\"{s}\"")
            } else {
                format!("'{}'", s.replace('\'', r"'\''"))
            }
        };
        std::iter::once(&self.program)
            .chain(&self.args)
            .map(|s| quoted(s))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// One file to change.
pub struct Change {
    pub path: PathBuf,
    old: Option<String>,
    /// None removes the file.
    new: Option<String>,
}

impl Change {
    fn new(path: PathBuf, old: Option<String>, new: Option<String>) -> Option<Self> {
        (old != new).then_some(Self { path, old, new })
    }

    /// Where the version before the last change is kept.
    pub fn backup(&self) -> PathBuf {
        backup_of(&self.path)
    }

    pub fn apply(&self) -> anyhow::Result<()> {
        let now = read(&self.path)?;
        if now != self.old {
            anyhow::bail!(
                "{} was changed by another program in the meantime. Run the command again.",
                self.path.display()
            );
        }
        if self.old.is_some() {
            std::fs::copy(&self.path, self.backup())
                .with_context(|| format!("could not back up {}", self.path.display()))?;
        }
        match &self.new {
            // Looked at once more with the new file ready to take its place:
            // the client may be saving a setting of the user's right now.
            Some(new) => crate::state::write_checked(&self.path, new, || {
                let same = read(&self.path).is_ok_and(|now| now == self.old);
                same.then_some(()).ok_or_else(|| {
                    std::io::Error::other("another program changed it in the meantime")
                })
            })
            .with_context(|| format!("could not write {}", self.path.display()))?,
            None => std::fs::remove_file(&self.path)?,
        }
        Ok(())
    }
}

/// Only one MenteDB program at a time changes settings: two sessions that
/// start together would otherwise write over each other. Plans made inside
/// see what the one before left.
pub fn alone() -> anyhow::Result<std::fs::File> {
    let dir = crate::mentedb_dir().context("no home directory: HOME is not set")?;
    crate::state::lock_file(&dir.join("settings.lock"))
        .with_context(|| format!("could not write to {}", dir.display()))
}

fn backup_of(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".mentedb-backup");
    path.with_file_name(name)
}

fn read(path: &Path) -> anyhow::Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(s) => Ok(Some(s)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("could not read {}", path.display())),
    }
}

/// Parse a settings file whose root must be an object.
fn parse(path: &Path, raw: Option<&str>) -> anyhow::Result<Map<String, Value>> {
    let raw = raw.unwrap_or("").trim_start_matches('\u{feff}');
    if raw.trim().is_empty() {
        return Ok(Map::new());
    }
    match serde_json::from_str(raw) {
        Ok(Value::Object(map)) => Ok(map),
        Ok(_) => anyhow::bail!(
            "{} does not contain a JSON object. Nothing was changed.",
            path.display()
        ),
        Err(e) => anyhow::bail!(
            "{} is not valid JSON at line {}, column {}: {e}. Nothing was changed.",
            path.display(),
            e.line(),
            e.column()
        ),
    }
}

fn print_json(map: Map<String, Value>) -> String {
    let mut out = serde_json::to_string_pretty(&Value::Object(map)).expect("a map of values");
    out.push('\n');
    out
}

/// The object under `key`, made if missing.
fn object<'a>(
    map: &'a mut Map<String, Value>,
    key: &str,
    path: &Path,
) -> anyhow::Result<&'a mut Map<String, Value>> {
    map.entry(key)
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .with_context(|| {
            format!(
                "\"{key}\" in {} is not an object. Nothing was changed.",
                path.display()
            )
        })
}

/// The second way of a hook that runs the program kept on this computer: when
/// that one is missing, damaged or not allowed to run, the hook goes through
/// npx, and the next session puts it right.
const OR_NPX: &str = " || npx -y mentedb-mcp@latest hook ";

/// A hook's command line without its second way, if it is the one setup
/// writes, and whether it had one.
fn first_way(line: &str) -> (&str, bool) {
    if let Some((first, run)) = line.rsplit_once(OR_NPX)
        && first
            .rsplit_once(" hook ")
            .is_some_and(|(_, own)| own == run)
    {
        return (first, true);
    }
    (line, false)
}

/// A command line in words, as a shell reads them. None when a quote is open.
fn words(line: &str) -> Option<Vec<String>> {
    let mut words = Vec::new();
    let mut word: Option<String> = None;
    let mut quote = None;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), c) => word.get_or_insert_default().push(c),
            (None, '"' | '\'') => {
                word.get_or_insert_default();
                quote = Some(c);
            }
            // How a quote inside a quoted path is written.
            (None, '\\') if chars.peek() == Some(&'\'') => {
                word.get_or_insert_default().extend(chars.next());
            }
            (None, c) if c.is_whitespace() => words.extend(word.take()),
            (None, c) => word.get_or_insert_default().push(c),
        }
    }
    words.extend(word);
    quote.is_none().then_some(words)
}

/// Whether a word names this program: a path to it, or its package.
fn names_us(word: &str) -> bool {
    let name = word.rsplit(['/', '\\']).next().unwrap_or(word);
    let name = name.split('@').next().unwrap_or(name);
    name.strip_suffix(".exe").unwrap_or(name) == "mentedb-mcp"
}

fn memory_of(args: &[String]) -> Memory {
    if args.iter().any(|a| a == "--local") {
        Memory::Local
    } else {
        Memory::Cloud
    }
}

/// A command line that runs one of our hooks.
struct OurHook {
    run: &'static str,
    memory: Memory,
    /// Setup writes it like this. Anything else a person has changed.
    as_written: bool,
    /// `--data-dir`
    data_dir: Option<String>,
    claude_facts: bool,
}

/// Read a hook's command line. A line that only mentions this program, or
/// runs something else as well, is not ours to change.
fn our_hook(command: &str) -> Option<OurHook> {
    let words = words(first_way(command).0)?;
    let is_variable = |w: &String| {
        w.split_once('=')
            .is_some_and(|(name, _)| name.chars().all(|c| c.is_alphanumeric() || c == '_'))
    };
    let variables = words.iter().take_while(|w| is_variable(w)).count();
    let words = &words[variables..];
    let mut as_written = variables == 0;
    let program = words.first()?;
    let args = if names_us(program) {
        &words[1..]
    } else {
        let runner = program.rsplit(['/', '\\']).next()?;
        if !["npx", "npx.cmd", "bunx", "pnpx"].contains(&runner) {
            return None;
        }
        let at = words.iter().skip(1).position(|w| !w.starts_with('-'))? + 1;
        if !names_us(&words[at]) {
            return None;
        }
        as_written &= words[..=at] == ["npx", "-y", "mentedb-mcp@latest"];
        &words[at + 1..]
    };
    let at = args.iter().position(|w| w == "hook")?;
    let run = CLAUDE_CODE_HOOKS
        .iter()
        .map(|h| h.run)
        .find(|r| Some(*r) == args.get(at + 1).map(String::as_str))?;
    let (mut data_dir, mut claude_facts) = (None, false);
    let mut flags = args[..at].iter();
    while let Some(flag) = flags.next() {
        match flag.as_str() {
            "--local" => {}
            "--claude-facts" => claude_facts = true,
            "--data-dir" => data_dir = flags.next().cloned(),
            _ => as_written = false,
        }
    }
    let rest = &args[at + 2..];
    if rest.iter().any(|w| w.contains(['&', ';', '|', '<', '>'])) {
        return None;
    }
    as_written &= rest.is_empty() || (rest.len() == 2 && rest[0] == "--client");
    Some(OurHook {
        run,
        memory: memory_of(args),
        as_written,
        data_dir,
        claude_facts,
    })
}

/// The memory a command uses if it runs one of our hooks, also in a way of
/// its own, from a script for example. Such a line is never changed, but it
/// does handle messages.
fn runs_our_hook(command: &str) -> Option<Memory> {
    if let Some(h) = our_hook(command) {
        return Some(h.memory);
    }
    let words: Vec<String> = command.split_whitespace().map(String::from).collect();
    let at = words
        .iter()
        .position(|w| names_us(w.trim_matches(['"', '\''])))?;
    // Only options can come between the two, or it is another program's hook.
    let args = &words[at + 1..];
    let hook = args.iter().position(|w| w == "hook")?;
    let run = args.get(hook + 1)?;
    let options = (0..hook).all(|i| {
        args[i].starts_with("--") || i.checked_sub(1).is_some_and(|b| args[b] == "--data-dir")
    });
    (options && CLAUDE_CODE_HOOKS.iter().any(|h| run.starts_with(h.run))).then(|| memory_of(args))
}

/// What earlier versions wrote where this hook has its matcher now.
fn earlier_matcher(h: &Hook) -> Option<&'static str> {
    match h.matcher? {
        SESSION_STARTS => Some(OLD_SESSION_STARTS),
        BEFORE_TOOLS => Some(OLD_BEFORE_TOOLS),
        _ => None,
    }
}

/// Whether setup wrote this hook, in this version or an earlier one, and
/// nobody has changed it since.
fn written_by_setup(event: &str, group: &Map<String, Value>, entry: &Value) -> bool {
    written_from(CLAUDE_CODE_HOOKS, event, group, entry)
}

fn written_from(hooks: &[Hook], event: &str, group: &Map<String, Value>, entry: &Value) -> bool {
    let Some(ours) = our_hook(command_of(entry)).filter(|o| o.as_written) else {
        return false;
    };
    let Some(h) = hooks.iter().find(|h| h.event == event && h.run == ours.run) else {
        return false;
    };
    let only =
        |map: &Map<String, Value>, keys: &[&str]| map.keys().all(|k| keys.contains(&k.as_str()));
    let Some(fields) = entry.as_object() else {
        return false;
    };
    let hooks = group.get("hooks").and_then(Value::as_array);
    let shared = hooks.is_some_and(|l| l.len() > 1);
    let matcher = group.get("matcher").map(|m| m.as_str().unwrap_or("?"));
    let old = earlier_matcher(h).is_some_and(|old| matcher == Some(old));
    only(fields, &["type", "command", "timeout"])
        && entry["type"] == "command"
        && entry.get("timeout").is_none_or(|t| t.as_u64() == h.timeout)
        && (shared || only(group, &["matcher", "hooks"]))
        && (matcher == h.matcher || old)
}

fn command_of(hook: &Value) -> &str {
    hook["command"].as_str().unwrap_or("")
}

fn hooks_in(root: &Map<String, Value>) -> impl Iterator<Item = &Value> {
    root.get("hooks")
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(|events| events.values())
        .filter_map(Value::as_array)
        .flatten()
        .filter_map(|group| group["hooks"].as_array())
        .flatten()
}

/// Put our hooks in, next to whatever is there. With `replace`, the ones setup
/// wrote are brought to this command line. Without it that is done only for
/// those that use the other memory or whose program is gone. One that a person
/// changed stays as it is.
fn add_hooks(
    root: &mut Map<String, Value>,
    hooks: &[Hook],
    command: &str,
    suffix: &str,
    replace: bool,
    path: &Path,
) -> anyhow::Result<()> {
    let memory = memory_of(&words(command).unwrap_or_default());
    let kept = crate::program::place().map(|p| Launch::program_at(&p).shell());
    let second_way = kept.is_some_and(|kept| kept == command);
    let events = object(root, "hooks", path)?;
    for h in hooks {
        let run = format!("{}{suffix}", h.run);
        let mut line = format!("{command} hook {run}");
        if second_way {
            line += &format!("{OR_NPX}{run}");
        }
        let groups = events
            .entry(h.event)
            .or_insert_with(|| json!([]))
            .as_array_mut()
            .with_context(|| {
                format!(
                    "\"hooks.{}\" in {} is not a list. Nothing was changed.",
                    h.event,
                    path.display()
                )
            })?;
        let mut found = false;
        for group in groups.iter_mut() {
            let as_it_was = group.as_object().cloned().unwrap_or_default();
            let Some(list) = group["hooks"].as_array_mut() else {
                continue;
            };
            let mut ours = false;
            list.retain_mut(|entry| {
                let Some(hook) = our_hook(command_of(entry)).filter(|o| o.run == h.run) else {
                    return true;
                };
                let as_written = written_from(hooks, h.event, &as_it_was, entry);
                if !as_written && hook.memory != memory {
                    return true;
                }
                // One is enough; two would store and recall twice.
                if found && as_written {
                    return false;
                }
                let stale = hook.memory != memory || program_gone(command_of(entry)).is_some();
                if as_written && (replace || stale) {
                    entry["command"] = json!(line);
                }
                found = true;
                ours = true;
                true
            });
            if ours && earlier_matcher(h).is_some_and(|old| group["matcher"] == old) {
                // Another program's hook in the group keeps what it had.
                let shared = group["hooks"].as_array().is_some_and(|l| l.len() > 1);
                if !shared || h.matcher == Some(SESSION_STARTS) {
                    group["matcher"] = json!(h.matcher);
                }
            }
        }
        groups.retain(|g| g["hooks"].as_array().is_none_or(|l| !l.is_empty()));
        if !found {
            let mut entry = json!({ "type": "command", "command": line });
            if let Some(t) = h.timeout {
                entry["timeout"] = json!(t);
            }
            let mut group = Map::new();
            if let Some(m) = h.matcher {
                group.insert("matcher".into(), json!(m));
            }
            group.insert("hooks".into(), json!([entry]));
            groups.push(Value::Object(group));
        }
    }
    Ok(())
}

/// Take out the hooks for which `which` says so, and what that leaves empty.
fn remove_hooks(
    root: &mut Map<String, Value>,
    which: impl Fn(&str, &Map<String, Value>, &Value) -> bool,
) {
    let Some(events) = root.get_mut("hooks").and_then(Value::as_object_mut) else {
        return;
    };
    let mut removed = false;
    events.retain(|event, groups| {
        let Some(groups) = groups.as_array_mut() else {
            return true;
        };
        let mut touched = false;
        groups.retain_mut(|group| {
            let Some(as_it_was) = group.as_object().cloned() else {
                return true;
            };
            let Some(list) = group["hooks"].as_array_mut() else {
                return true;
            };
            let before = list.len();
            list.retain(|entry| !which(event, &as_it_was, entry));
            touched |= list.len() != before;
            list.len() == before || !list.is_empty()
        });
        removed |= touched;
        !touched || !groups.is_empty()
    });
    if removed && events.is_empty() {
        root.shift_remove("hooks");
    }
}

fn is_our_hook(_: &str, _: &Map<String, Value>, entry: &Value) -> bool {
    our_hook(command_of(entry)).is_some()
}

/// Settings for background enrichment, for the server entry. A key goes along
/// only for the provider it belongs to.
fn llm_env() -> Map<String, Value> {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let mut env = Map::new();
    let mut take = |k: &str| {
        if let Some(v) = var(k) {
            env.insert(k.to_string(), json!(v));
        }
    };
    take("MENTEDB_LLM_PROVIDER");
    take("MENTEDB_LLM_API_KEY");
    take("MENTEDB_LLM_MODEL");
    if var("MENTEDB_LLM_API_KEY").is_none()
        && var("MENTEDB_LLM_PROVIDER").is_some_and(|p| p.eq_ignore_ascii_case("openai"))
    {
        take("OPENAI_API_KEY");
    }
    env
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(|a| a.as_str().map(String::from))
        .collect()
}

/// The program and arguments an entry runs.
fn argv(entry: &Value) -> Vec<String> {
    let mut argv = match &entry["command"] {
        Value::String(program) => vec![program.clone()],
        list => strings(list),
    };
    argv.extend(strings(&entry["args"]));
    argv
}

fn is_ours(argv: &[String]) -> bool {
    argv.iter().any(|a| names_us(a))
}

/// What an entry called mentedb is, when it does not run this program.
fn someone_elses(entry: &Value) -> Option<String> {
    let argv = argv(entry);
    if is_ours(&argv) {
        return None;
    }
    let url = ["url", "serverUrl", "httpUrl"]
        .iter()
        .find_map(|k| entry[*k].as_str());
    Some(url.map_or_else(|| argv.join(" "), String::from))
}

/// A client's settings have an entry called mentedb that was added by hand. It
/// is never changed.
#[derive(Debug)]
pub struct Taken {
    pub path: PathBuf,
    pub what: String,
}

impl Taken {
    /// It is MenteDB's own hosted server.
    pub fn hosted(&self) -> bool {
        self.what.starts_with(HOSTED)
    }
}

const HOSTED: &str = "https://api.mentedb.com";

impl std::fmt::Display for Taken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} already has an entry called mentedb that was added by hand ({}). Nothing was \
             changed. Take that entry out, then run this again.",
            tilde(&self.path),
            self.what
        )
    }
}

impl std::error::Error for Taken {}

/// A path as people write it.
pub fn tilde(path: &Path) -> String {
    let home = crate::home_dir().map(PathBuf::from);
    match home.and_then(|h| path.strip_prefix(h).ok().map(Path::to_path_buf)) {
        Some(rest) => format!("~{}{}", std::path::MAIN_SEPARATOR, rest.display()),
        None => path.display().to_string(),
    }
}

/// Arguments the user added to an entry of ours.
fn user_args(argv: &[String], launch: &Launch) -> Vec<String> {
    let mut out = Vec::new();
    let mut args = argv.iter().skip(1).peekable();
    while let Some(a) = args.next() {
        if launch.memory() == Memory::Cloud && (a == "--local" || a == "--claude-facts") {
            continue;
        }
        if a == "--data-dir" {
            let value = args.next();
            if !launch.args.contains(a) {
                out.push(a.clone());
                out.extend(value.cloned());
            }
        } else if a != "-y" && !names_us(a) && !launch.args.contains(a) {
            out.push(a.clone());
        }
    }
    out
}

fn server_entry(kind: Entry, launch: &Launch, extra: &[String], old: Option<&Value>) -> Value {
    let old_argv = old.map(argv).unwrap_or_default();
    let mut args = launch.args.clone();
    for a in extra.iter().cloned().chain(user_args(&old_argv, launch)) {
        if !args.contains(&a) {
            args.push(a);
        }
    }
    // What else the user set on the entry stays.
    let mut entry = old.and_then(Value::as_object).cloned().unwrap_or_default();
    // An earlier version put its command into a hosted entry. With the address
    // left in it, a client could go on using that.
    if entry.contains_key("command") {
        for k in ["url", "serverUrl", "httpUrl", "headers"] {
            entry.shift_remove(k);
        }
    }
    if kind == Entry::CommandList {
        entry.insert("type".into(), json!("local"));
        args.insert(0, launch.program.clone());
        entry.insert("command".into(), json!(args));
    } else {
        if kind != Entry::Plain {
            entry.insert("type".into(), json!("stdio"));
        }
        entry.insert("command".into(), json!(launch.program));
        entry.insert("args".into(), json!(args));
    }
    if kind == Entry::StdioTools {
        entry.entry("tools").or_insert_with(|| json!(["*"]));
    }
    let env = llm_env();
    if !env.is_empty() {
        let key = if kind == Entry::CommandList {
            "environment"
        } else {
            "env"
        };
        let slot = entry.entry(key).or_insert_with(|| json!({}));
        if let Some(slot) = slot.as_object_mut() {
            slot.extend(env);
        }
    }
    Value::Object(entry)
}

fn parse_toml(path: &Path, raw: Option<&str>) -> anyhow::Result<toml_edit::DocumentMut> {
    raw.unwrap_or("")
        .parse()
        // Its message carries line and column.
        .map_err(|e: toml_edit::TomlError| {
            anyhow::anyhow!(
                "{} is not valid TOML. Nothing was changed.\n{e}",
                path.display()
            )
        })
}

fn toml_argv(doc: &toml_edit::DocumentMut) -> Option<Vec<String>> {
    let entry = doc.get("mcp_servers")?.get("mentedb")?;
    let mut argv = vec![entry.get("command")?.as_str()?.to_string()];
    if let Some(args) = entry.get("args").and_then(|a| a.as_array()) {
        argv.extend(args.iter().filter_map(|a| a.as_str().map(String::from)));
    }
    Some(argv)
}

fn toml_server(
    doc: &mut toml_edit::DocumentMut,
    launch: &Launch,
    extra: &[String],
    path: &Path,
) -> anyhow::Result<()> {
    let mut args = launch.args.clone();
    let old = toml_argv(doc).unwrap_or_default();
    for a in extra.iter().cloned().chain(user_args(&old, launch)) {
        if !args.contains(&a) {
            args.push(a);
        }
    }
    let wrong = || {
        format!(
            "\"mcp_servers\" in {} is not a table. Nothing was changed.",
            path.display()
        )
    };
    let servers = doc
        .entry("mcp_servers")
        .or_insert_with(|| {
            let mut t = toml_edit::Table::new();
            t.set_implicit(true);
            toml_edit::Item::Table(t)
        })
        .as_table_like_mut()
        .with_context(wrong)?;
    let entry = servers
        .entry("mentedb")
        .or_insert_with(toml_edit::table)
        .as_table_like_mut()
        .with_context(wrong)?;
    entry.insert("command", toml_edit::value(launch.program.as_str()));
    entry.insert(
        "args",
        toml_edit::value(args.iter().collect::<toml_edit::Array>()),
    );
    // The default of 10 seconds is short for a first start.
    if entry.get("startup_timeout_sec").is_none() {
        entry.insert("startup_timeout_sec", toml_edit::value(60));
    }
    for (k, v) in llm_env() {
        let env = entry
            .entry("env")
            .or_insert_with(toml_edit::table)
            .as_table_like_mut()
            .with_context(wrong)?;
        env.insert(&k, toml_edit::value(v.as_str().unwrap_or_default()));
    }
    Ok(())
}

/// The files this client reads its hooks from.
fn hook_files(c: &Client, home: &Path) -> Vec<PathBuf> {
    match &c.hooks {
        Some(_) if c.id == ClientId::ClaudeCode => crate::claude_config_dirs(home)
            .into_iter()
            .map(|d| d.join("settings.json"))
            .collect(),
        Some((place, ..)) => place.resolve(home).into_iter().collect(),
        None => Vec::new(),
    }
}

/// The server entry in a client's settings, as a command line.
fn installed_argv(c: &Client, home: &Path) -> Option<Vec<String>> {
    let (place, format) = c.server.as_ref()?;
    let raw = std::fs::read_to_string(server_file(place, home)?).ok()?;
    match format {
        Format::Json(keys, _) => {
            let root: Value = serde_json::from_str(&raw).ok()?;
            let entry = keys.iter().fold(&root, |v, k| &v[*k]).get("mentedb")?;
            Some(argv(entry))
        }
        Format::Toml => toml_argv(&raw.parse().ok()?),
    }
}

/// opencode also reads the same file under the name for JSON with comments.
fn server_file(place: &Place, home: &Path) -> Option<PathBuf> {
    let path = place.resolve(home)?;
    let commented = path.with_extension("jsonc");
    Some(if !path.exists() && commented.exists() {
        commented
    } else {
        path
    })
}

/// How a client is set up now: Some(true) for the local database, Some(false)
/// for an account.
pub fn installed(id: ClientId, home: &Path) -> Option<bool> {
    let c = client(id);
    if let Some(argv) = installed_argv(c, home).filter(|a| is_ours(a)) {
        return Some(argv.iter().any(|a| a == "--local"));
    }
    let commands: Vec<String> = hook_files(c, home)
        .iter()
        .flat_map(|p| our_commands(p))
        .collect();
    (!commands.is_empty()).then(|| {
        commands
            .iter()
            .any(|c| runs_our_hook(c) == Some(Memory::Local))
    })
}

/// Our hook command lines in a settings file.
pub fn our_commands(path: &Path) -> Vec<String> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(root) = serde_json::from_str::<Map<String, Value>>(&raw) else {
        return Vec::new();
    };
    hooks_in(&root)
        .map(command_of)
        .filter(|c| runs_our_hook(c).is_some())
        .map(String::from)
        .collect()
}

/// The hooks a client is missing, for each file it reads them from.
pub fn missing_hooks(id: ClientId, home: &Path) -> Vec<(PathBuf, Vec<&'static str>, usize)> {
    let c = client(id);
    let Some((_, hooks, _)) = &c.hooks else {
        return Vec::new();
    };
    hook_files(c, home)
        .into_iter()
        .map(|path| {
            let commands = our_commands(&path);
            let missing = hooks
                .iter()
                .filter(|h| {
                    let run = format!(" hook {}", h.run);
                    !commands.iter().any(|c| c.contains(&run))
                })
                .map(|h| h.event)
                .collect();
            (path, missing, hooks.len())
        })
        .collect()
}

/// The hooks for this memory that Claude Code's settings lack, and how many
/// there should be.
pub fn missing_in(found: &InFile, memory: Memory) -> (Vec<&'static str>, usize) {
    let there = |h: &&Hook| {
        let run = format!(" hook {}", h.run);
        found
            .commands
            .iter()
            .any(|(m, c)| *m == memory && c.contains(&run))
    };
    let missing = CLAUDE_CODE_HOOKS.iter().filter(|h| !there(h));
    (missing.map(|h| h.event).collect(), CLAUDE_CODE_HOOKS.len())
}

/// The program a tool's entry starts, if it is a path with nothing there.
pub fn entry_program_gone(id: ClientId, home: &Path) -> Option<String> {
    let program = installed_argv(client(id), home)?.into_iter().next()?;
    let path = Path::new(&program);
    (path.is_absolute() && !path.exists()).then_some(program)
}

/// The absolute path a hook runs, if nothing is there.
pub fn program_gone(command: &str) -> Option<String> {
    let (command, second_way) = first_way(command);
    if second_way {
        return None;
    }
    let program = words(command)?.into_iter().find(|w| names_us(w))?;
    let path = Path::new(&program);
    (path.is_absolute() && !path.exists()).then_some(program)
}

/// What of ours is in one Claude Code settings file.
#[derive(Default, Debug)]
pub struct InFile {
    /// Commands that run our hooks, however they got there.
    pub commands: Vec<(Memory, String)>,
    /// How many of them setup wrote and nobody changed.
    pub written: Vec<Memory>,
    /// `--data-dir` of the hooks for local memory.
    pub data_dir: Option<PathBuf>,
    pub claude_facts: bool,
    /// Our plugins, by name and marketplace, and whether they are on.
    pub plugins: Vec<(String, bool)>,
    /// An administrator allows no hooks but the managed ones.
    pub only_managed: bool,
}

pub fn in_settings(root: &Map<String, Value>) -> InFile {
    let mut found = InFile::default();
    let events = root.get("hooks").and_then(Value::as_object);
    for (event, groups) in events.into_iter().flatten() {
        for group in groups.as_array().into_iter().flatten() {
            let (Some(fields), Some(list)) = (group.as_object(), group["hooks"].as_array()) else {
                continue;
            };
            for entry in list {
                let command = command_of(entry);
                let Some(memory) = runs_our_hook(command) else {
                    continue;
                };
                found.commands.push((memory, command.to_string()));
                if written_by_setup(event, fields, entry) {
                    found.written.push(memory);
                }
                if let Some(h) = our_hook(command).filter(|h| h.memory == Memory::Local) {
                    found.data_dir = found.data_dir.or(h.data_dir.map(PathBuf::from));
                    found.claude_facts |= h.claude_facts;
                }
            }
        }
    }
    found.only_managed = root.get("allowManagedHooksOnly") == Some(&Value::Bool(true));
    let plugins = root.get("enabledPlugins").and_then(Value::as_object);
    for (id, on) in plugins.into_iter().flatten() {
        if plugin_memory(id).is_some() {
            found.plugins.push((id.clone(), *on != Value::Bool(false)));
        }
    }
    found
}

/// The memory a plugin of ours uses, by its name and marketplace.
pub fn plugin_memory(id: &str) -> Option<Memory> {
    let name = id.split('@').next()?;
    [Memory::Local, Memory::Cloud]
        .into_iter()
        .find(|m| m.plugin() == name)
}

/// Read a settings file. None when there is none.
pub fn read_settings(path: &Path) -> anyhow::Result<Option<Map<String, Value>>> {
    read(path)?.map(|raw| parse(path, Some(&raw))).transpose()
}

/// What to do to one Claude Code settings file.
#[derive(Default)]
pub struct Edit<'a> {
    /// Take out the hooks setup wrote for these.
    pub remove: &'a [Memory],
    /// Put the hooks in, started like this. The flag brings the ones already
    /// there to this command line as well.
    pub add: Option<(&'a Launch, bool)>,
    /// Switch the plugin for this memory off.
    pub plugin_off: Option<Memory>,
}

pub fn plan_edit(path: &Path, edit: &Edit) -> anyhow::Result<Option<Change>> {
    let mut files = Files::default();
    files.edit(path, |raw| {
        if raw.is_none() && edit.add.is_none() {
            return Ok(None);
        }
        let mut root = parse(path, raw)?;
        remove_hooks(&mut root, |event, group, entry| {
            written_by_setup(event, group, entry)
                && our_hook(command_of(entry)).is_some_and(|h| edit.remove.contains(&h.memory))
        });
        if let Some((launch, replace)) = edit.add {
            let line = launch.shell();
            add_hooks(&mut root, CLAUDE_CODE_HOOKS, &line, "", replace, path)?;
        }
        if let Some(memory) = edit.plugin_off
            && let Some(plugins) = root
                .get_mut("enabledPlugins")
                .and_then(Value::as_object_mut)
        {
            for (id, on) in plugins.iter_mut() {
                if plugin_memory(id) == Some(memory) && *on != Value::Bool(false) {
                    *on = Value::Bool(false);
                }
            }
        }
        Ok(Some(print_json(root)))
    })?;
    Ok(files.changes().pop())
}

/// What a client's settings are missing, so the caller can say how to add it.
pub fn manual_entry(id: ClientId, launch: &Launch) -> Option<String> {
    let (_, format) = client(id).server.as_ref()?;
    Some(match format {
        Format::Json(keys, kind) => {
            let entry = json!({ "mentedb": server_entry(*kind, launch, &[], None) });
            let whole = keys.iter().rev().fold(entry, |v, k| json!({ *k: v }));
            serde_json::to_string_pretty(&whole).ok()?
        }
        Format::Toml => {
            let mut doc = toml_edit::DocumentMut::new();
            toml_server(&mut doc, launch, &[], Path::new("")).ok()?;
            doc.to_string()
        }
    })
}

/// True when this program knows where the client keeps its servers here.
pub fn has_known_place(id: ClientId, home: &Path) -> bool {
    let c = client(id);
    c.server
        .as_ref()
        .is_none_or(|(place, _)| place.resolve(home).is_some())
}

/// Whether an entry of ours can stay as it is: the same memory, and a program
/// that is still there.
fn works(argv: &[String], launch: &Launch) -> bool {
    let gone = |p: &String| Path::new(p).is_absolute() && !Path::new(p).exists();
    memory_of(argv) == launch.memory() && !argv.first().is_none_or(gone)
}

/// Work out every file change for a setup, without writing anything. Claude
/// Code can have several folders, each in a state of its own: see `plan_edit`.
pub fn plan_setup(
    id: ClientId,
    home: &Path,
    launch: &Launch,
    replace: bool,
) -> anyhow::Result<Vec<Change>> {
    let c = client(id);
    let mut files = Files::default();
    if let Some((place, format)) = &c.server
        && let Some(path) = server_file(place, home)
    {
        // Its hooks store every turn, so the tool that does it must not.
        let extra: Vec<String> = c.hooks.iter().map(|_| "--with-hooks".to_string()).collect();
        files.edit(&path, |raw| match format {
            Format::Json(keys, kind) => {
                let mut root = parse(&path, raw)?;
                let mut servers = &mut root;
                for k in *keys {
                    servers = object(servers, k, &path)?;
                }
                let old = servers.get("mentedb").cloned();
                if let Some(what) = old.as_ref().and_then(someone_elses) {
                    let path = path.clone();
                    return Err(Taken { path, what }.into());
                }
                if replace || !old.as_ref().map(argv).is_some_and(|a| works(&a, launch)) {
                    let entry = server_entry(*kind, launch, &extra, old.as_ref());
                    servers.insert("mentedb".into(), entry);
                }
                Ok(Some(print_json(root)))
            }
            Format::Toml => {
                let mut doc = parse_toml(&path, raw)?;
                let old = toml_argv(&doc);
                let there = doc.get("mcp_servers").and_then(|s| s.get("mentedb"));
                if there.is_some() && !old.as_deref().is_some_and(is_ours) {
                    let url = there.and_then(|t| t.get("url")).and_then(|u| u.as_str());
                    let what = url.map_or_else(|| old.unwrap_or_default().join(" "), String::from);
                    let path = path.clone();
                    return Err(Taken { path, what }.into());
                }
                if replace || !old.is_some_and(|a| works(&a, launch)) {
                    toml_server(&mut doc, launch, &extra, &path)?;
                }
                Ok(Some(doc.to_string()))
            }
        })?;
    }
    if let Some((_, hooks, client_arg)) = &c.hooks {
        let suffix = format!(" --client {client_arg}");
        for path in hook_files(c, home) {
            files.edit(&path, |raw| {
                let mut root = parse(&path, raw)?;
                add_hooks(&mut root, hooks, &launch.shell(), &suffix, replace, &path)?;
                Ok(Some(print_json(root)))
            })?;
        }
    }
    if let Some(path) = c.instructions.as_ref().and_then(|p| p.resolve(home)) {
        files.edit(&path, |raw| Ok(Some(with_instructions(raw.unwrap_or("")))))?;
    }
    if id == ClientId::Cursor {
        files.edit(&old_cursor_rules(home), |raw| {
            Ok(raw.and_then(without_instructions))
        })?;
    }
    Ok(files.changes())
}

/// Takes what is ours out of the text of one file.
type Strip<'a> = &'a dyn Fn(Option<&str>) -> anyhow::Result<Option<String>>;

/// Settings without our entries. None when that leaves nothing, so that a file
/// setup made goes again. One that had nothing in it stays as it was.
fn stripped(
    path: &Path,
    raw: &str,
    strip: impl FnOnce(&mut Map<String, Value>),
) -> anyhow::Result<Option<String>> {
    let mut root = parse(path, Some(raw))?;
    let had = !root.is_empty();
    strip(&mut root);
    Ok((!had || !root.is_empty()).then(|| print_json(root)))
}

/// Go through every file that can have something of ours for this client.
fn for_each_file(
    id: ClientId,
    home: &Path,
    visit: &mut dyn FnMut(&Path, Strip) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let c = client(id);
    if let Some((place, format)) = &c.server
        && let Some(path) = server_file(place, home)
    {
        visit(&path, &|raw| {
            let Some(raw) = raw else { return Ok(None) };
            match format {
                Format::Json(keys, _) => stripped(&path, raw, |root| take_out(root, keys)),
                Format::Toml => {
                    let mut doc = parse_toml(&path, Some(raw))?;
                    let ours = toml_argv(&doc).is_some_and(|a| is_ours(&a));
                    if let Some(servers) = doc
                        .get_mut("mcp_servers")
                        .and_then(|s| s.as_table_like_mut())
                        && ours
                    {
                        servers.remove("mentedb");
                    }
                    Ok(Some(doc.to_string()))
                }
            }
        })?;
    }
    for path in hook_files(c, home) {
        visit(&path, &|raw| {
            let Some(raw) = raw else { return Ok(None) };
            stripped(&path, raw, |root| remove_hooks(root, is_our_hook))
        })?;
    }
    let mut texts: Vec<PathBuf> = c
        .instructions
        .iter()
        .filter_map(|p| p.resolve(home))
        .collect();
    if id == ClientId::Cursor {
        texts.push(old_cursor_rules(home));
    }
    for path in texts {
        visit(&path, &|raw| Ok(raw.and_then(without_instructions)))?;
    }
    Ok(())
}

/// Work out how to take our entries out again, without writing anything.
pub fn plan_removal(id: ClientId, home: &Path) -> anyhow::Result<Vec<Change>> {
    let mut files = Files::default();
    for_each_file(id, home, &mut |path, strip| files.edit(path, strip))?;
    Ok(files.changes())
}

/// Delete the copies from before our changes, now that ours is out. A copy
/// that has something the file does not have today is kept: these are returned.
pub fn drop_backups(id: ClientId, home: &Path) -> Vec<PathBuf> {
    let mut copies: Vec<(PathBuf, Option<String>)> = Vec::new();
    for_each_file(id, home, &mut |path, strip| {
        let at = copies.iter().position(|(p, _)| p == path);
        let text = match at {
            Some(at) => copies[at].1.take(),
            None => match read(&backup_of(path)) {
                Ok(Some(text)) => Some(text),
                _ => return Ok(()),
            },
        };
        let text = strip(text.as_deref()).unwrap_or(text);
        match at {
            Some(at) => copies[at].1 = text,
            None => copies.push((path.to_path_buf(), text)),
        }
        Ok(())
    })
    .ok();
    let meaning = |text: Option<String>| {
        let text = text.unwrap_or_default();
        match serde_json::from_str::<Value>(&text) {
            Ok(Value::Object(o)) if o.is_empty() => Value::Null,
            Ok(v) => v,
            Err(_) if text.trim().is_empty() => Value::Null,
            Err(_) => json!(text.trim()),
        }
    };
    let mut kept = Vec::new();
    for (path, text) in copies {
        let now = read(&path).unwrap_or(None);
        if meaning(text) == meaning(now) {
            std::fs::remove_file(backup_of(&path)).ok();
        } else {
            kept.push(backup_of(&path));
        }
    }
    kept
}

/// Names under which somebody added this program's tools to Claude Code.
pub fn tools_added(file: &Path) -> Vec<String> {
    let root = read_settings(file).ok().flatten().unwrap_or_default();
    let servers = root.get("mcpServers").and_then(Value::as_object);
    servers
        .into_iter()
        .flatten()
        .filter(|(_, entry)| is_ours(&argv(entry)))
        .map(|(name, _)| name.clone())
        .collect()
}

/// Where Claude Code keeps servers added with `claude mcp add`.
pub fn claude_state_file(folder: &Path, home: &Path) -> PathBuf {
    if folder == home.join(".claude") {
        home.join(".claude.json")
    } else {
        folder.join(".claude.json")
    }
}

/// Whether MenteDB's hosted server was added to Claude Code by hand.
pub fn hosted_server(file: &Path) -> bool {
    read_settings(file).ok().flatten().is_some_and(|root| {
        let servers = root.get("mcpServers").and_then(Value::as_object);
        servers
            .into_iter()
            .flatten()
            .any(|(_, e)| e["url"].as_str().is_some_and(|u| u.starts_with(HOSTED)))
    })
}

/// Remove our server, and the objects around it that this leaves empty.
fn take_out(map: &mut Map<String, Value>, keys: &[&str]) {
    let Some((first, rest)) = keys.split_first() else {
        if map
            .get("mentedb")
            .is_some_and(|e| someone_elses(e).is_none())
        {
            map.shift_remove("mentedb");
        }
        return;
    };
    if let Some(inner) = map.get_mut(*first).and_then(Value::as_object_mut) {
        let had = inner.len();
        take_out(inner, rest);
        if inner.is_empty() && had > 0 {
            map.shift_remove(*first);
        }
    }
}

/// Edits to several files, some of them the same one.
#[derive(Default)]
struct Files(Vec<(PathBuf, Option<String>, Option<String>)>);

impl Files {
    fn edit(
        &mut self,
        path: &Path,
        change: impl FnOnce(Option<&str>) -> anyhow::Result<Option<String>>,
    ) -> anyhow::Result<()> {
        let index = match self.0.iter().position(|(p, ..)| p == path) {
            Some(i) => i,
            None => {
                let old = read(path)?;
                self.0.push((path.to_path_buf(), old.clone(), old));
                self.0.len() - 1
            }
        };
        let current = &mut self.0[index].2;
        let new = change(current.as_deref())?;
        // A change of layout alone is no reason to write.
        let same = match (current.as_deref(), new.as_deref()) {
            (Some(a), Some(b)) => {
                a == b
                    || matches!(
                        (serde_json::from_str::<Value>(a), serde_json::from_str::<Value>(b)),
                        (Ok(x), Ok(y)) if x == y
                    )
            }
            (a, b) => a == b,
        };
        if !same {
            *current = new;
        }
        Ok(())
    }

    fn changes(self) -> Vec<Change> {
        self.0
            .into_iter()
            .filter_map(|(path, old, new)| Change::new(path, old, new))
            .collect()
    }
}

/// Earlier versions wrote Cursor's rules here, where Cursor does not look.
fn old_cursor_rules(home: &Path) -> PathBuf {
    home.join(".cursor").join("rules").join("mentedb.md")
}

const MARKER: &str = "<!-- mentedb-instructions-v";
const END_MARKER: &str = "<!-- /mentedb-instructions -->";
const BLOCK_START: &str = "# Memory\n\nYou have persistent memory via MenteDB";

/// Where our block is in an instructions file.
fn block(text: &str) -> Option<(usize, usize)> {
    let start = text.find(MARKER).or_else(|| text.find(BLOCK_START))?;
    let rest = &text[start..];
    let end = match rest.find(END_MARKER) {
        Some(i) => start + i + END_MARKER.len(),
        // Written before there was an end marker: up to the next title.
        None => {
            let title = rest.find(BLOCK_START).unwrap_or(0) + 1;
            rest[title..]
                .find("\n# ")
                .map_or(text.len(), |i| start + title + i)
        }
    };
    Some((start, end))
}

fn with_instructions(text: &str) -> String {
    let version = crate::version::current();
    let ours = format!(
        "{MARKER}{version} -->\n{}\n{END_MARKER}",
        crate::AGENT_INSTRUCTIONS.trim_end()
    );
    match block(text) {
        Some((start, end)) => format!("{}{ours}{}", &text[..start], &text[end..]),
        None if text.trim().is_empty() => format!("{ours}\n"),
        None => format!("{}\n\n{ours}\n", text.trim_end()),
    }
}

/// None when nothing but our block was in the file.
fn without_instructions(text: &str) -> Option<String> {
    let Some((start, end)) = block(text) else {
        return Some(text.to_string());
    };
    let (before, after) = (text[..start].trim_end(), text[end..].trim_start());
    match (before.is_empty(), after.is_empty()) {
        (true, true) => None,
        (true, false) => Some(after.to_string()),
        (false, true) => Some(format!("{before}\n")),
        (false, false) => Some(format!("{before}\n\n{after}")),
    }
}

/// Bring instructions that an earlier version wrote up to date. Only files
/// that already have our block.
pub fn refresh_instructions() {
    let Some(home) = crate::home_dir().map(PathBuf::from) else {
        return;
    };
    let places = CLIENTS.iter().filter_map(|c| c.instructions.as_ref());
    for path in places.filter_map(|p| p.resolve(&home)) {
        let Ok(Some(old)) = read(&path) else { continue };
        if !old.contains(MARKER) {
            continue;
        }
        let new = with_instructions(&old);
        if let Some(change) = Change::new(path, Some(old), Some(new)) {
            match change.apply() {
                Ok(()) => tracing::info!(path = %change.path.display(), "instructions updated"),
                Err(e) => tracing::warn!(error = %e, "updating instructions failed"),
            }
        }
    }
}

/// Bring installed Claude Code hooks up to this version: add events that an
/// older version did not know, and the session starts it left out.
///
/// The npx launcher updates the program on every hook invocation, but the
/// registrations in settings.json only change when something rewrites them.
/// This runs from the SessionStart hook, once per version (marker file), only
/// in settings that already carry our hooks (running setup was the consent),
/// and only adds. Returns the files it changed; every failure is skipped
/// because this runs inside a hook that must never break the session.
pub fn ensure_hooks_current(state_dir: &Path) -> Vec<String> {
    let mut updated = Vec::new();
    let marker = state_dir.join("hooks_version");
    let current = crate::version::current();
    if std::fs::read_to_string(&marker).is_ok_and(|v| v.trim() == current) {
        return updated;
    }
    let Some(home) = crate::home_dir().map(PathBuf::from) else {
        return updated;
    };
    let Ok(_alone) = alone() else {
        return updated;
    };
    for path in hook_files(client(ClientId::ClaudeCode), &home) {
        // With the command line already there, so that this never moves an
        // install from an account to the local database or back.
        let Some((mut command, memory)) = our_commands(&path).into_iter().find_map(|c| {
            let hook = our_hook(&c).filter(|h| h.as_written)?;
            let (program, _) = first_way(&c).0.rsplit_once(" hook ")?;
            Some((program.to_string(), hook.memory))
        }) else {
            continue;
        };
        // The plugin brings its own.
        if crate::claude_code::plugin_on(&path, memory) {
            continue;
        }
        // Earlier versions started through npx each time.
        let through_npx = command == Launch::npx().shell();
        if through_npx {
            command = Launch::kept().shell();
        }
        let mut files = Files::default();
        let planned = files.edit(&path, |raw| {
            let mut root = parse(&path, raw)?;
            add_hooks(
                &mut root,
                CLAUDE_CODE_HOOKS,
                &command,
                "",
                through_npx,
                &path,
            )?;
            Ok(Some(print_json(root)))
        });
        if planned.is_err() {
            continue;
        }
        for change in files.changes() {
            if change.apply().is_ok() {
                updated.push(path.display().to_string());
            }
        }
    }
    crate::state::write_atomic(&marker, &current).ok();
    updated
}

/// Another client that runs the hooks from Claude Code's settings.
///
/// Cursor and Devin load `~/.claude/settings.json` unless told not to. Where
/// MenteDB is set up in them as a server, the hook must stay silent, or every
/// turn would be stored and recalled twice.
pub fn borrowed_by(payload: &Value) -> Option<ClientId> {
    let env = |k: &str| std::env::var_os(k).is_some();
    if payload["cursor_version"].is_string() || env("GROK_HOOK_EVENT") {
        Some(ClientId::Cursor)
    } else if env("DEVIN_PROJECT_DIR") {
        Some(ClientId::Devin)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn npx() -> Launch {
        Launch::npx()
    }

    fn local() -> Launch {
        Launch {
            program: "/h/.mentedb/bin/mcp-x/package/bin/mentedb-mcp".into(),
            args: vec!["--local".into()],
        }
    }

    fn setup(raw: &str, launch: &Launch, replace: bool) -> Map<String, Value> {
        let path = Path::new("settings.json");
        let mut root = parse(path, Some(raw)).unwrap();
        add_hooks(
            &mut root,
            CLAUDE_CODE_HOOKS,
            &launch.shell(),
            "",
            replace,
            path,
        )
        .unwrap();
        root
    }

    #[test]
    fn every_id_has_a_row() {
        use clap::ValueEnum;
        for id in ClientId::value_variants() {
            assert_eq!(id.to_possible_value().unwrap().get_name(), key(*id));
        }
    }

    #[test]
    fn broken_json_is_refused_with_its_position() {
        let err = parse(Path::new("a.json"), Some("{\n  \"a\": 1,\n  oops\n}")).unwrap_err();
        assert!(err.to_string().contains("line 3, column 3"), "{err}");
        assert!(parse(Path::new("a.json"), Some("[]")).is_err());
    }

    #[test]
    fn hooks_keep_their_neighbours() {
        // The other tool's hook shares a group with ours.
        let raw = r#"{"model":"x","hooks":{"Stop":[{"hooks":[
            {"type":"command","command":"npx -y mentedb-mcp@latest hook stop"},
            {"type":"command","command":"other hook stop"}]}],"Notification":[]},"z":1}"#;
        let root = setup(raw, &local(), true);
        let stop = &root["hooks"]["Stop"][0]["hooks"];
        assert_eq!(stop[1]["command"], "other hook stop");
        assert!(command_of(&stop[0]).ends_with("mentedb-mcp --local hook stop"));
        assert_eq!(root["hooks"].as_object().unwrap().len(), 8);
        let mut root = root;
        remove_hooks(&mut root, is_our_hook);
        assert_eq!(
            Value::Object(root),
            json!({"model":"x","hooks":{"Stop":[{"hooks":[
                {"type":"command","command":"other hook stop"}]}],"Notification":[]},"z":1})
        );
    }

    #[test]
    fn setup_is_idempotent_and_leaves_one_of_each() {
        let once = setup("{}", &local(), true);
        let raw = serde_json::to_string(&once).unwrap();
        assert_eq!(setup(&raw, &local(), true), once);
        let mut doubled = once.clone();
        let stop = doubled["hooks"]["Stop"].as_array_mut().unwrap();
        stop.push(stop[0].clone());
        let raw = serde_json::to_string(&doubled).unwrap();
        assert_eq!(setup(&raw, &local(), true), once);
    }

    #[test]
    fn the_old_tool_matcher_is_upgraded_alone() {
        let ours = json!({
            "type": "command",
            "command": "npx -y mentedb-mcp@latest hook pre-tool-use",
            "timeout": 5,
        });
        let after = |matcher: &str, hooks: Value| {
            let raw = json!({"hooks":{"PreToolUse":[{"matcher":matcher,"hooks":hooks}]}});
            setup(&raw.to_string(), &npx(), false)["hooks"]["PreToolUse"][0]["matcher"].clone()
        };
        assert_eq!(after(OLD_BEFORE_TOOLS, json!([ours])), BEFORE_TOOLS);
        assert_eq!(after("Write", json!([ours])), "Write");
        let theirs = json!({"type":"command","command":"lint"});
        assert_eq!(after("Bash", json!([theirs, ours])), "Bash");
    }

    #[test]
    fn only_the_old_session_matcher_is_upgraded() {
        let with = |matcher: &str| {
            format!(
                r#"{{"hooks":{{"SessionStart":[{{"matcher":"{matcher}","hooks":[
                {{"type":"command","command":"npx -y mentedb-mcp@latest hook session-start"}}]}}]}}}}"#
            )
        };
        let after =
            |raw: &str| setup(raw, &npx(), false)["hooks"]["SessionStart"][0]["matcher"].clone();
        assert_eq!(after(&with(OLD_SESSION_STARTS)), SESSION_STARTS);
        assert_eq!(after(&with("startup")), "startup");
    }

    #[test]
    fn a_server_entry_keeps_what_the_user_added() {
        let old = json!({
            "command": "npx",
            "args": ["-y", "mentedb-mcp@latest", "--data-dir", "/d", "--full-tools"],
            "env": { "A": "b" },
            "disabled": true,
        });
        let new = server_entry(Entry::Plain, &local(), &[], Some(&old));
        assert_eq!(new["command"], local().program);
        assert_eq!(
            new["args"],
            json!(["--local", "--data-dir", "/d", "--full-tools"])
        );
        assert_eq!(new["env"]["A"], "b");
        assert_eq!(new["disabled"], true);
        assert_eq!(server_entry(Entry::Plain, &local(), &[], Some(&new)), new);

        let list = server_entry(Entry::CommandList, &local(), &[], None);
        assert_eq!(list["command"], json!([local().program, "--local"]));
        assert_eq!(
            server_entry(Entry::CommandList, &local(), &[], Some(&list)),
            list
        );
    }

    #[test]
    fn toml_keeps_comments_and_other_servers() {
        let raw = "# mine\nmodel = \"x\"\n\n[mcp_servers.other]\ncommand = \"o\" # keep\n";
        let path = Path::new("config.toml");
        let mut doc = parse_toml(path, Some(raw)).unwrap();
        toml_server(&mut doc, &local(), &[], path).unwrap();
        let out = doc.to_string();
        assert!(out.starts_with(raw), "{out}");
        assert!(out.contains("[mcp_servers.mentedb]"), "{out}");
        assert!(out.contains("startup_timeout_sec = 60"), "{out}");
        let mut again = parse_toml(path, Some(&out)).unwrap();
        toml_server(&mut again, &local(), &[], path).unwrap();
        assert_eq!(again.to_string(), out);
        let err = parse_toml(path, Some("a = 1\nb = = 2\n")).unwrap_err();
        assert!(err.to_string().contains("line 2, column 5"), "{err}");
    }

    #[test]
    fn instructions_go_in_and_out_without_a_trace() {
        assert_eq!(without_instructions(&with_instructions("")), None);
        let mine = "# Mine\n\nBe kind.\n";
        let with = with_instructions(mine);
        assert_eq!(with_instructions(&with), with);
        assert_eq!(without_instructions(&with).as_deref(), Some(mine));
        // Written by an earlier version, with a title of the user's after it.
        let old = format!("# A\n\n{MARKER}0.5.1 -->\n{BLOCK_START}. Old.\n\n## x\ny\n\n# B\nz\n");
        assert_eq!(
            without_instructions(&with_instructions(&old)).as_deref(),
            Some("# A\n\n# B\nz\n")
        );
    }

    #[test]
    fn only_commands_that_run_this_program_are_ours() {
        let written = [
            "npx -y mentedb-mcp@latest hook stop",
            "/usr/local/bin/mentedb-mcp hook user-prompt",
            "'/h/My Files/mentedb-mcp' --local --data-dir '/d e' --claude-facts hook stop",
            "\"C:/Users/A B/mentedb-mcp.exe\" --local hook pre-compact",
            r"C:\Users\a\mentedb-mcp.exe --local hook stop",
            r"'/h/it'\''s/mentedb-mcp' --local hook stop",
            "'/h/a b/bin/mentedb-mcp' hook stop || npx -y mentedb-mcp@latest hook stop",
        ];
        for c in written {
            assert!(our_hook(c).is_some_and(|h| h.as_written), "{c}");
        }
        let changed = [
            "A=1 npx -y mentedb-mcp@latest hook stop",
            "npx mentedb-mcp@0.5.40 hook stop",
            "mentedb-mcp --verbose hook stop",
        ];
        for c in changed {
            assert!(our_hook(c).is_some_and(|h| !h.as_written), "{c}");
        }
        let foreign = [
            "cd ~/src/mentedb-mcp && ./lint hook stop",
            "other-tool --watch mentedb-mcp hook stop",
            "npx -y mentedb-mcp@latest hook stop && notify done",
            "/h/mentedb-mcp hook stop || npx -y mentedb-mcp@latest hook user-prompt",
            "/h/mentedb-mcp hook stop || npx -y mentedb-mcp@latest hook stop || true",
            "npx -y mentedb-mcp@latest hook lint",
            "mentedb-mcp doctor",
            "'mentedb-mcp hook stop",
        ];
        for c in foreign {
            assert!(our_hook(c).is_none(), "{c}");
        }
        let script = "cd /x && mentedb-mcp --local hook stop";
        assert_eq!(runs_our_hook(script), Some(Memory::Local));
        let lint = "cd ~/src/mentedb-mcp && ./lint hook run";
        assert_eq!(runs_our_hook(lint), None);
    }

    #[test]
    fn what_a_person_changed_is_not_what_setup_wrote() {
        let ours = json!({
            "type": "command",
            "command": "npx -y mentedb-mcp@latest hook pre-tool-use",
            "timeout": 5,
        });
        let group = |g: Value| g.as_object().unwrap().clone();
        let plain = group(json!({"matcher":"Bash","hooks":[ours]}));
        assert!(written_by_setup("PreToolUse", &plain, &ours));
        let mut slower = ours.clone();
        slower["timeout"] = json!(9);
        assert!(!written_by_setup("PreToolUse", &plain, &slower));
        let narrow = group(json!({"matcher":"Write","hooks":[ours]}));
        assert!(!written_by_setup("PreToolUse", &narrow, &ours));
        assert!(!written_by_setup("PostToolUse", &plain, &ours));
    }

    #[test]
    fn setup_leaves_what_a_person_changed() {
        let mine = "MENTEDB_HOOK_RECALL_BUDGET_MS=3000 npx -y mentedb-mcp@latest hook stop";
        let raw = json!({"hooks":{"Stop":[{"hooks":[{"type":"command","command":mine}]}]}});
        let root = setup(&raw.to_string(), &npx(), true);
        assert_eq!(root["hooks"]["Stop"].as_array().unwrap().len(), 1);
        assert_eq!(root["hooks"]["Stop"][0]["hooks"][0]["command"], mine);
        // It uses the other memory: ours goes beside it.
        let root = setup(&raw.to_string(), &local(), true);
        assert_eq!(root["hooks"]["Stop"][0]["hooks"][0]["command"], mine);
        assert_eq!(root["hooks"]["Stop"].as_array().unwrap().len(), 2);
    }
}
