//! What of MenteDB is on in Claude Code. It can come from a plugin or from
//! setup, use local memory or an account, and be on in several places at once.
//!
//! Two rules follow from that, and this module holds both:
//! - Hooks that setup wrote are taken out again where the plugin for the same
//!   memory does their job. Only what setup wrote, and a copy is kept.
//! - Where several memories are on, all of them go on working. Finding another
//!   one never stops one that works, and nobody has to choose. Only `use local`
//!   and `use cloud` switch one off.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::clients::{self, Change, Edit, InFile, Launch, Memory, tilde};

/// The published program, as people start it.
pub const NPX: &str = "npx mentedb-mcp@latest";

const SETTINGS: &str = "settings.json";

/// Settings an administrator sets for everybody on this computer.
fn managed_settings() -> &'static Path {
    Path::new(if cfg!(target_os = "macos") {
        "/Library/Application Support/ClaudeCode/managed-settings.json"
    } else if cfg!(windows) {
        r"C:\Program Files\ClaudeCode\managed-settings.json"
    } else {
        "/etc/claude-code/managed-settings.json"
    })
}

/// Claude Code's list of installed plugins.
fn installs(folder: &Path) -> Option<Map<String, Value>> {
    let root = std::env::var_os("CLAUDE_CODE_PLUGIN_CACHE_DIR")
        .filter(|d| !d.is_empty())
        .map_or_else(|| folder.join("plugins"), PathBuf::from);
    let list = clients::read_settings(&root.join("installed_plugins.json"));
    list.ok()??.get("plugins")?.as_object().cloned()
}

/// Whether a plugin that settings switch on is on this computer at all. An
/// entry alone runs nothing. Without the list of installs, the entry counts.
fn is_installed(folder: &Path, id: &str) -> bool {
    installs(folder).is_none_or(|l| l.contains_key(id))
}

/// The plugin's name with its marketplace, and the version that is installed.
/// Claude Code stays at that one until the person updates it.
pub fn plugin_version(folder: &Folder, memory: Memory) -> Option<(String, String)> {
    installs(&folder.dir)?.into_iter().find_map(|(id, copies)| {
        let version = copies[0]["version"].as_str()?.to_string();
        (clients::plugin_memory(&id) == Some(memory)).then_some((id, version))
    })
}

/// Our plugins that are on, from settings of rising precedence.
fn plugins_on<'a>(folder: &Path, files: impl Iterator<Item = &'a InFile>) -> Vec<Memory> {
    let mut on = BTreeMap::new();
    for file in files {
        on.extend(file.plugins.iter().map(|(id, on)| (id, *on)));
    }
    on.into_iter()
        .filter(|(id, on)| *on && is_installed(folder, id))
        .filter_map(|(id, _)| clients::plugin_memory(id))
        .collect()
}

/// One folder with Claude Code settings, and what of ours is on in it.
pub struct Folder {
    pub dir: PathBuf,
    pub settings: PathBuf,
    pub found: InFile,
    plugins: Vec<Memory>,
    /// Why its settings cannot be read.
    pub broken: Option<String>,
}

impl Folder {
    fn new(dir: PathBuf) -> Self {
        let settings = dir.join(SETTINGS);
        let (found, broken) = match clients::read_settings(&settings) {
            Ok(root) => (clients::in_settings(&root.unwrap_or_default()), None),
            Err(e) => (InFile::default(), Some(e.to_string())),
        };
        let managed = in_file(managed_settings());
        let plugins = plugins_on(&dir, [&found, &managed].into_iter());
        Self {
            dir,
            settings,
            found,
            plugins,
            broken,
        }
    }

    /// The same folder as it is now.
    pub fn again(&self) -> Self {
        Self::new(self.dir.clone())
    }

    pub fn has_plugin(&self, memory: Memory) -> bool {
        self.plugins.contains(&memory)
    }

    /// Its name with the marketplace, as `/plugin` takes it.
    pub fn plugin_id(&self, memory: Memory) -> String {
        let of = |(id, on): &&(String, bool)| *on && clients::plugin_memory(id) == Some(memory);
        let found = self.found.plugins.iter().find(of);
        found.map_or_else(|| memory.plugin().to_string(), |(id, _)| id.clone())
    }

    pub fn has_hooks(&self, memory: Memory) -> bool {
        self.found.commands.iter().any(|(m, _)| *m == memory)
    }

    pub fn uses(&self, memory: Memory) -> bool {
        self.has_plugin(memory) || self.has_hooks(memory)
    }

    pub fn uses_both(&self) -> bool {
        self.uses(Memory::Local) && self.uses(Memory::Cloud)
    }

    /// Hooks from setup that the plugin has made superfluous. Not those that
    /// keep their memories in a folder of their own: the plugin does not.
    pub fn has_leftovers(&self, memory: Memory) -> bool {
        self.has_plugin(memory)
            && self.found.written.contains(&memory)
            && !(memory == Memory::Local && self.other_data().is_some())
    }

    /// The folder that setup was told to keep local memories in, if it is not
    /// the usual one.
    pub fn other_data(&self) -> Option<&Path> {
        let dir = self.found.data_dir.as_deref()?;
        (Some(dir) != crate::mentedb_dir().as_deref()).then_some(dir)
    }

    /// The program that hooks for local memory run, if it is gone.
    pub fn program_gone(&self, memory: Memory) -> Option<String> {
        let mut of = self.found.commands.iter().filter(|(m, _)| *m == memory);
        of.find_map(|(_, c)| clients::program_gone(c))
    }

    /// Hooks of ours that a person has changed or written.
    pub fn by_hand(&self) -> usize {
        self.found.commands.len() - self.found.written.len()
    }
}

fn in_file(path: &Path) -> InFile {
    let root: Option<Map<String, Value>> = clients::read_settings(path).ok().flatten();
    clients::in_settings(&root.unwrap_or_default())
}

pub fn folders(home: &Path) -> Vec<Folder> {
    let dirs = crate::claude_config_dirs(home);
    dirs.into_iter().map(Folder::new).collect()
}

/// Whether the plugin for this memory is on in the folder of a settings file.
pub fn plugin_on(settings: &Path, memory: Memory) -> bool {
    settings
        .parent()
        .is_some_and(|dir| Folder::new(dir.to_path_buf()).has_plugin(memory))
}

/// What setup did, or would do, in one folder.
pub enum Did {
    Added,
    /// Its hooks used the other memory until now.
    Moved,
    Updated,
    AlreadyThere,
    /// The plugin does the job. True when hooks from an earlier setup went.
    Plugin(bool),
    /// Local memory is on here and stays on.
    StaysLocal,
}

pub struct Step {
    pub folder: Folder,
    pub did: Did,
    pub change: Option<Change>,
}

/// Work out what to do in every folder so that this memory is used. With
/// `switch` it becomes the only one, otherwise nothing that belongs to the
/// other one is switched off, and an account is never put next to local memory.
pub fn plan(
    memory: Memory,
    launch: &Launch,
    replace: bool,
    switch: bool,
    folders: Vec<Folder>,
) -> anyhow::Result<Vec<Step>> {
    let mut steps = Vec::new();
    for folder in folders {
        if let Some(why) = &folder.broken {
            anyhow::bail!("{why}");
        }
        let plugin_off = switch.then_some(memory.other());
        let (did, change) = if folder.has_plugin(memory) {
            let mut remove = Vec::new();
            if folder.has_leftovers(memory) {
                remove.push(memory);
            }
            let tidied = !remove.is_empty();
            if switch {
                remove.push(memory.other());
            }
            let edit = Edit {
                remove: &remove,
                plugin_off,
                ..Edit::default()
            };
            let change = clients::plan_edit(&folder.settings, &edit)?;
            (Did::Plugin(tidied), change)
        } else if memory == Memory::Cloud && folder.uses(Memory::Local) && !switch {
            (Did::StaysLocal, None)
        } else {
            let edit = Edit {
                add: Some((launch, replace)),
                plugin_off,
                ..Edit::default()
            };
            let change = clients::plan_edit(&folder.settings, &edit)?;
            let did = if change.is_none() {
                Did::AlreadyThere
            } else if folder.found.written.contains(&memory.other()) {
                Did::Moved
            } else if folder.has_hooks(memory) {
                Did::Updated
            } else {
                Did::Added
            };
            (did, change)
        };
        steps.push(Step {
            folder,
            did,
            change,
        });
    }
    Ok(steps)
}

// ---- what the person has chosen, and was told -------------------------------

const NOTES: &str = "claude-code.json";
const DAY: u64 = 24 * 60 * 60;

#[derive(Default, Serialize, Deserialize)]
struct Note {
    /// Which memory works where both stay on.
    #[serde(default, rename = "use", skip_serializing_if = "Option::is_none")]
    choice: Option<Memory>,
    /// When something was said, so that it is not said in every session.
    #[serde(default)]
    told: BTreeMap<String, u64>,
}

type Notes = BTreeMap<String, Note>;

fn notes_file() -> Option<PathBuf> {
    Some(crate::mentedb_dir()?.join(NOTES))
}

fn notes() -> Notes {
    notes_file()
        .and_then(|f| std::fs::read_to_string(f).ok())
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

fn note<T>(dir: &Path, change: impl FnOnce(&mut Note) -> T) -> Option<T> {
    let file = notes_file()?;
    let _alone = crate::state::lock_file(&file.with_extension("lock")).ok()?;
    let mut all = notes();
    let out = change(all.entry(dir.display().to_string()).or_default());
    let raw = serde_json::to_string_pretty(&all).ok()?;
    crate::state::write_atomic(&file, &raw).ok()?;
    Some(out)
}

/// True for one caller only, also when several ask at the same moment. Again
/// after `every` seconds, if that is given.
fn first_to_say(dir: &Path, what: &str, every: Option<u64>) -> bool {
    let now = crate::state::now_secs();
    note(dir, |n| {
        let said = n.told.get(what).copied();
        let again = match (said, every) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(at), Some(every)) => now.saturating_sub(at) >= every,
        };
        if again {
            n.told.insert(what.to_string(), now);
        }
        again
    })
    .unwrap_or(false)
}

/// What was said is no longer so. If it comes back, it is said again.
fn no_longer(dir: &Path, what: &str) {
    let said = |n: &Note| n.told.contains_key(what);
    if notes().get(&dir.display().to_string()).is_some_and(said) {
        note(dir, |n| n.told.remove(what));
    }
}

fn choice(dir: &Path) -> Option<Memory> {
    notes().get(&dir.display().to_string())?.choice
}

/// Remember which memory works in a folder, for wherever the other one is
/// still on: a project can have it, or a hook the person wrote.
pub fn choose(dir: &Path, memory: Memory) {
    note(dir, |n| {
        n.choice = Some(memory);
    });
}

/// Remember a folder that commands do not find by themselves, because only
/// CLAUDE_CONFIG_DIR names it. Written once.
pub fn remember(dir: &Path) {
    let Ok(dir) = std::path::absolute(dir) else {
        return;
    };
    let usual = crate::home_dir().is_some_and(|home| dir.parent() == Some(Path::new(&home)))
        && dir.join(SETTINGS).exists()
        && dir.file_name().is_some_and(|name| {
            let name = name.to_string_lossy();
            name == ".claude" || name.starts_with(".claude-")
        });
    if !usual && !notes().contains_key(&dir.display().to_string()) {
        note(&dir, |_| ());
    }
}

/// Remembered folders, apart from those a command finds by itself, that still
/// use MenteDB. One whose settings cannot be read counts: it may.
pub fn elsewhere(home: &Path) -> Vec<Folder> {
    let real = |dir: &Path| dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    let found: Vec<PathBuf> = crate::claude_config_dirs(home)
        .iter()
        .map(|dir| real(dir))
        .collect();
    notes()
        .into_keys()
        .map(PathBuf::from)
        .filter(|dir| dir.is_dir() && !found.contains(&real(dir)))
        .map(Folder::new)
        .filter(|f| f.broken.is_some() || f.uses(Memory::Local) || f.uses(Memory::Cloud))
        .collect()
}

/// Nothing of ours is on any more.
pub fn forget() {
    if let Some(file) = notes_file() {
        std::fs::remove_file(file.with_extension("lock")).ok();
        std::fs::remove_file(file).ok();
    }
}

pub fn chosen(folder: &Folder) -> Option<Memory> {
    choice(&folder.dir)
}

// ---- in a hook ----------------------------------------------------------------

/// The folder of the session this hook runs in.
fn this_folder() -> Option<PathBuf> {
    std::env::var_os("CLAUDE_CONFIG_DIR")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .or_else(|| Some(PathBuf::from(crate::home_dir()?).join(".claude")))
}

/// The plugin this program was started by.
fn started_by() -> Option<Memory> {
    let root = std::env::var_os("CLAUDE_PLUGIN_ROOT").filter(|r| !r.is_empty())?;
    let manifest = Path::new(&root).join(".claude-plugin").join("plugin.json");
    let manifest = clients::read_settings(&manifest).ok()??;
    clients::plugin_memory(manifest.get("name")?.as_str()?)
}

/// What a hook has to do about other installs before its own work.
#[derive(Default)]
pub struct Visit {
    /// The person has chosen the other memory for this session.
    pub stand_down: bool,
    /// Another memory works in this session too.
    pub both: bool,
    /// For the person, shown once.
    pub person: Option<String>,
    /// For Claude, in every session it is true for.
    pub claude: Option<String>,
}

/// Look at what else is on in this session. Reads a few small files, and
/// writes only when there is something to put right or to say.
pub fn visit(mine: Memory, payload: &Value, session_starts: bool) -> Visit {
    let mut visit = Visit::default();
    let Some(dir) = this_folder() else {
        return visit;
    };
    remember(&dir);
    let folder = Folder::new(dir.clone());
    let plugin = started_by().filter(|m| *m == mine);

    if session_starts && plugin.is_some() && folder.has_leftovers(mine) {
        // Whoever has switched off changes to the settings means these too.
        // The local plugin always sets that, for the changes setup would make.
        let hands_off = std::env::var_os("MENTEDB_HOOK_NO_SELF_UPDATE").is_some();
        if mine == Memory::Local || !hands_off {
            match take_out_leftovers(&folder, mine) {
                Ok(done) => visit.person = done,
                Err(e) => tracing::warn!(error = %e, "could not remove earlier hooks"),
            }
        }
    }

    // The project can switch a plugin on, or have hooks of its own.
    let project = std::env::var_os("CLAUDE_PROJECT_DIR")
        .map(PathBuf::from)
        .or_else(|| payload["cwd"].as_str().map(PathBuf::from));
    let of_project: Vec<InFile> = project
        .iter()
        .flat_map(|p| {
            let dir = p.join(".claude");
            [dir.join(SETTINGS), dir.join("settings.local.json")]
        })
        .map(|f| in_file(&f))
        .collect();
    let managed = in_file(managed_settings());
    let files = || {
        // With this setting Claude Code runs none of the others.
        std::iter::once(&folder.found)
            .chain(&of_project)
            .filter(|_| !managed.only_managed)
            .chain(std::iter::once(&managed))
    };
    let plugins = plugins_on(&dir, files());
    let on = |m: Memory| {
        plugins.contains(&m) || files().any(|f| f.commands.iter().any(|(of, _)| *of == m))
    };

    if on(mine.other()) {
        // Claude Code has its own list of what is on, so this hook runs even
        // if the settings do not say so. What counts is that both are on.
        let Some(works) = choice(&dir) else {
            visit.both = true;
            return visit;
        };
        visit.stand_down = works != mine;
        if visit.stand_down && session_starts {
            let gone = folder.program_gone(works);
            if let Some(program) = gone.filter(|_| !plugins.contains(&works)) {
                visit.person = Some(format!(
                    "MenteDB: nothing is remembered in this session, because {program} is gone. \
                     To repair it: {NPX} doctor --fix"
                ));
            }
            if plugins.contains(&mine) {
                visit.claude = Some(format!(
                    "MenteDB: {} memory handles this session. Do not use the tools or the memory \
                     skill of the plugin {}: the user has not chosen it.",
                    works.word(),
                    mine.plugin()
                ));
            }
        }
    } else if plugins.contains(&Memory::Local) && folder.other_data().is_some() {
        // Local memory twice, in two folders.
        visit.both = true;
    } else if session_starts {
        // The one chosen is gone. If it comes back, that is a new question.
        if choice(&dir) == Some(mine.other()) {
            note(&dir, |n| n.choice = None);
        }
    }
    visit
}

/// Somebody is signed in.
pub fn signed_in() {
    if let Some(dir) = this_folder() {
        no_longer(&dir, "sign in");
        no_longer(&dir, "kept here");
    }
}

/// The account answered.
pub fn sign_in_works() {
    if let Some(dir) = this_folder() {
        no_longer(&dir, "expired");
    }
}

/// What to do to sign in, as the end of a sentence.
pub fn how_to_sign_in() -> String {
    // A plugin from before it had the command does not know it.
    let has_command = started_by() == Some(Memory::Cloud)
        && std::env::var_os("CLAUDE_PLUGIN_ROOT")
            .is_some_and(|root| Path::new(&root).join("commands").join("login.md").exists());
    if has_command {
        "type /mentedb:login".to_string()
    } else {
        format!("{NPX} login")
    }
}

/// What to say, once, when it no longer does.
pub fn expired_line() -> Option<String> {
    first_to_say(&this_folder()?, "expired", None).then(|| {
        format!(
            "MenteDB: your sign in is no longer valid, so nothing is recalled. To sign in again: \
             {}\n\
             What you say meanwhile is kept on this computer and sent after that.",
            how_to_sign_in()
        )
    })
}

/// What to say, at most once a day, while an account install has no account.
pub fn waiting_line() -> Option<String> {
    let dir = this_folder()?;
    first_to_say(&dir, "sign in", Some(DAY)).then(|| {
        format!(
            "MenteDB is waiting for you to sign in: {}\n\
             Until then nothing is recalled. What you say is kept on this computer and goes to \
             your account once you have signed in.",
            how_to_sign_in()
        )
    })
}

/// The same for somebody who already has memories on this computer.
pub fn kept_here_line() -> Option<String> {
    let dir = this_folder()?;
    first_to_say(&dir, "kept here", None).then(|| {
        format!(
            "MenteDB: you are not signed in, so memories are kept on this computer, with the ones \
             that are already here.\n\
             Use my account: {}\n\
             Keep it like this: {NPX} use local",
            how_to_sign_in()
        )
    })
}

/// Take out the hooks setup wrote where the plugin does their job. Returns
/// what to tell the person, or None when another session was faster.
pub fn take_out_leftovers(folder: &Folder, memory: Memory) -> anyhow::Result<Option<String>> {
    let _alone = clients::alone()?;
    // Again, now that nobody else of us is at it.
    if !Folder::new(folder.dir.clone()).has_leftovers(memory) {
        return Ok(None);
    }
    let edit = Edit {
        remove: &[memory],
        ..Edit::default()
    };
    let Some(change) = clients::plan_edit(&folder.settings, &edit)? else {
        return Ok(None);
    };
    change.apply()?;
    Ok(Some(format!(
        "MenteDB took out the hooks of an earlier setup, the plugin does their job. A copy of the \
         settings from before is in {}.",
        tilde(&change.backup())
    )))
}
