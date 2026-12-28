//! Putting MenteDB into tools and taking it out again: setup, use, uninstall
//! and the part of doctor that is about them. What is there already is looked
//! at first, so that nobody has to know how it was installed before.

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

use crate::claude_code::{self, Did, Folder, NPX, Step};
use crate::clients::{self, ClientId, Launch, Memory, Taken, tilde};

fn home() -> anyhow::Result<PathBuf> {
    crate::home_dir()
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("no home directory: HOME is not set"))
}

// ---- which tool -----------------------------------------------------------------

/// The memory a tool is set up for, from a plugin or by setup.
pub fn in_use(id: ClientId, home: &Path) -> Option<Memory> {
    if id == ClientId::ClaudeCode {
        let folders = claude_code::folders(home);
        return [Memory::Local, Memory::Cloud]
            .into_iter()
            .find(|m| folders.iter().any(|f| f.uses(*m)));
    }
    clients::installed(id, home).map(|local| if local { Memory::Local } else { Memory::Cloud })
}

/// What somebody typed at the list: numbers, or all of them.
fn chosen(line: &str, from: &[ClientId]) -> Option<Vec<ClientId>> {
    let line = line.trim().to_lowercase();
    if line == "all" {
        return Some(from.to_vec());
    }
    let mut ids = Vec::new();
    for word in line.split([',', ' ']).filter(|w| !w.is_empty()) {
        let n: usize = word.parse().ok()?;
        let id = *from.get(n.checked_sub(1)?)?;
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    Some(ids)
}

/// The tools a command is for when none was named: `found` is what it could
/// be. One is taken, several are asked about. Without somebody to ask nothing
/// is changed and the exact lines are printed.
fn which_tools(command: &str, found: Vec<ClientId>, home: &Path) -> anyhow::Result<Vec<ClientId>> {
    let state = |id| match in_use(id, home) {
        Some(m) => format!("set up already, {} memory", m.word()),
        None => String::new(),
    };
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        println!("Say which tool, for example one that is on this computer:\n");
        for id in found {
            let line = format!("{NPX} {command} {}", clients::key(id));
            let note = match state(id) {
                s if s.is_empty() => clients::name(id).to_string(),
                s => format!("{}, {s}", clients::name(id)),
            };
            println!("  {line:<48} {note}");
        }
        println!("\nNothing was changed.");
        std::process::exit(2);
    }
    if let [only] = found[..] {
        println!("Found {} on this computer.", clients::name(only));
        return Ok(found);
    }
    println!("These tools are on this computer:\n");
    for (i, id) in found.iter().enumerate() {
        println!("  {:>2}  {:<42} {}", i + 1, clients::name(*id), state(*id));
    }
    loop {
        print!("\nWhich ones? Type their numbers, or all. Enter alone changes nothing: ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        std::io::stdin().lock().read_line(&mut line)?;
        match chosen(&line, &found) {
            Some(ids) if ids.is_empty() => {
                println!("Nothing was changed.");
                return Ok(ids);
            }
            Some(ids) => return Ok(ids),
            None => println!("Please type numbers from the list, for example: 1 2"),
        }
    }
}

fn known_tools() -> String {
    let lines: Vec<String> = clients::all()
        .map(|id| format!("  {:<12} {}", clients::key(id), clients::name(id)))
        .collect();
    lines.join("\n")
}

/// `setup` and `update`, with the name of a tool or without one.
pub async fn setup(
    client: Option<ClientId>,
    update: bool,
    local: bool,
    data_dir: &Path,
    claude_facts: bool,
) -> anyhow::Result<()> {
    let home = home()?;
    let ids = match client {
        Some(id) => vec![id],
        None => {
            let set_up: Vec<ClientId> = clients::all()
                .filter(|id| in_use(*id, &home).is_some())
                .collect();
            let present: Vec<ClientId> = clients::all()
                .filter(|id| clients::present(*id, &home))
                .collect();
            if update && !set_up.is_empty() {
                // Bringing up to date what is there needs no question.
                set_up
            } else if present.is_empty() {
                anyhow::bail!(
                    "None of the tools MenteDB knows was found on this computer. Nothing was \
                     changed.\n\nIf yours is one of these, name it: {NPX} setup cursor\n\n{}",
                    known_tools()
                );
            } else {
                which_tools("setup", present, &home)?
            }
        }
    };
    let several = ids.len() > 1;
    let mut failed = Vec::new();
    for id in ids {
        match setup_one(id, update, local, data_dir, claude_facts).await {
            Err(e) if several => {
                println!("  [FAIL] {e:#}");
                failed.push(clients::name(id));
            }
            done => done?,
        }
    }
    if !failed.is_empty() {
        anyhow::bail!("Not set up: {}.", failed.join(", "));
    }
    Ok(())
}

async fn setup_one(
    id: ClientId,
    update: bool,
    local: bool,
    data_dir: &Path,
    claude_facts: bool,
) -> anyhow::Result<()> {
    let home = home()?;
    // A tool set up for local memory stays local until the person says
    // otherwise. Where only some of Claude Code's folders are, the plan does
    // that for each of them.
    let stays = match id {
        ClientId::ClaudeCode => {
            let folders = claude_code::folders(&home);
            let on = |m| folders.iter().any(|f| f.has_hooks(m));
            on(Memory::Local)
                && !on(Memory::Cloud)
                && !folders.iter().any(|f| f.has_plugin(Memory::Cloud))
        }
        _ => clients::installed(id, &home) == Some(true),
    };
    if stays && !local && !update {
        println!(
            "\n{} uses local memory and stays that way. To use your account instead: {NPX} use \
             cloud{}",
            clients::name(id),
            tool_argument(id)
        );
    }
    if local || stays {
        #[cfg(feature = "local")]
        return crate::local::setup(id, data_dir, claude_facts, None).await;
        #[cfg(not(feature = "local"))]
        {
            let _ = (data_dir, claude_facts);
            anyhow::bail!("This build has no local mode.");
        }
    }
    setup_cloud(id, update, None).await
}

/// Claude Code is what `use` and `uninstall` mean without a name.
fn tool_argument(id: ClientId) -> String {
    if id == ClientId::ClaudeCode {
        String::new()
    } else {
        format!(" {}", clients::key(id))
    }
}

/// With `only`, in these of Claude Code's folders, and there nothing but the
/// account is left on.
async fn setup_cloud(id: ClientId, update: bool, only: Option<Vec<Folder>>) -> anyhow::Result<()> {
    let home = home()?;
    let name = clients::name(id);
    println!("\nMenteDB for {name}, with your account\n");
    let launch = if id == ClientId::ClaudeCode {
        Launch::kept()
    } else {
        Launch::current()
    };
    let switch = only.is_some();
    let mut added = false;
    let mut on = true;
    {
        let _alone = clients::alone()?;
        if id == ClientId::ClaudeCode {
            let folders = only.unwrap_or_else(|| claude_code::folders(&home));
            let steps = claude_code::plan(Memory::Cloud, &launch, update, switch, folders)?;
            on = steps.iter().any(|s| !matches!(s.did, Did::StaysLocal));
            added = steps.iter().any(|s| s.change.is_some());
            apply(steps, Memory::Cloud, switch)?;
        } else {
            match clients::plan_setup(id, &home, &launch, update) {
                Err(e) if e.downcast_ref::<Taken>().is_some_and(Taken::hosted) => {
                    println!("  [ok] MenteDB's hosted connector is already there, added by hand");
                }
                changes => {
                    let changes = changes?;
                    if changes.is_empty() {
                        println!("  [ok] Already set up");
                    }
                    for change in changes {
                        change.apply()?;
                        println!("  [ok] Added to {}", tilde(&change.path));
                        added = true;
                    }
                }
            }
        }
    }
    if !on {
        println!("\nNothing was changed. To use your account instead: {NPX} use cloud");
        return Ok(());
    }
    let mut account = Account::check().await;
    account.print();
    println!();
    // Somebody sits here, so signing in need not be a command of its own.
    let person = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    if person && matches!(account, Account::None | Account::Rejected) {
        match crate::run_login().await {
            Ok(()) => account = Account::check().await,
            Err(e) => println!("  Not signed in: {e:#}\n"),
        }
    }
    if !clients::has_known_place(id, &home)
        && let Some(entry) = clients::manual_entry(id, &launch)
    {
        println!(
            "Where {name} keeps its settings on this system is not documented. Add this to them:\
             \n\n{entry}\n"
        );
    }
    match account {
        Account::None => {
            println!("Next: {NPX} login");
            if id == ClientId::ClaudeCode {
                println!(
                    "Until you have signed in nothing is recalled, and what you say waits on this \
                     computer."
                );
            } else {
                println!("Until you have signed in, memories are kept on this computer.");
            }
            println!(
                "To use MenteDB without an account: {NPX} setup {} --local",
                clients::key(id)
            );
            if added {
                next_steps(id, "Then: ");
            }
        }
        Account::Rejected => println!("Next: {NPX} login"),
        _ if added => next_steps(id, "Next: "),
        _ => println!("Nothing else to do."),
    }
    Ok(())
}

/// What is left to do in the tool itself.
pub fn next_steps(id: ClientId, first: &str) {
    for (i, step) in clients::next_steps(id).iter().enumerate() {
        println!("{}{step}", if i == 0 { first } else { "" });
    }
    if let Some(place) = clients::paste(id) {
        println!(
            "\nOne thing no program can do for you: {} keeps its instructions inside the app.\n\
             {place}\n\n  {}\n",
            clients::name(id),
            clients::RULE
        );
    }
}

/// Carry out the steps for Claude Code's folders and say what was done. With
/// `switch`, remember the choice where the other memory cannot be taken out.
pub fn apply(steps: Vec<Step>, memory: Memory, switch: bool) -> anyhow::Result<()> {
    for step in steps {
        let settings = tilde(&step.folder.settings);
        let other = memory.other();
        if let Some(change) = &step.change {
            change.apply()?;
        }
        claude_code::remember(&step.folder.dir);
        match step.did {
            Did::Added => println!("  [ok] Added to {settings}"),
            Did::Updated => println!("  [ok] Brought up to date in {settings}"),
            Did::AlreadyThere => println!("  [ok] Already in {settings}"),
            Did::Moved => println!(
                "  [ok] {settings} used {} memory, now it uses {} memory",
                other.word(),
                memory.word()
            ),
            Did::Plugin(tidied) => {
                println!(
                    "  [ok] The plugin {} does this in {}",
                    memory.plugin(),
                    tilde(&step.folder.dir)
                );
                if tidied {
                    println!("       Took out the hooks of an earlier setup there");
                }
            }
            Did::StaysLocal => println!("  [ok] {settings} uses local memory and stays that way"),
        }
        let after = step.folder.again();
        if switch {
            if step.folder.has_plugin(other) && !after.has_plugin(other) {
                println!("       Switched the plugin {} off there", other.plugin());
            }
            if matches!(step.did, Did::Plugin(_)) && step.folder.found.written.contains(&other) {
                println!(
                    "       Took out the hooks for {} memory there",
                    other.word()
                );
            }
            claude_code::choose(&step.folder.dir, memory);
            if after.uses(other) {
                println!(
                    "       Something that MenteDB did not write also starts {} memory there. It \
                     stays, and does nothing",
                    other.word()
                );
            }
        } else if after.uses_both() {
            println!(
                "       Your account is on there too, and both keep your memories. For this \
                 computer only: {NPX} use local"
            );
        }
    }
    Ok(())
}

// ---- the account --------------------------------------------------------------

/// Whether an account can be used, found out without storing anything in it.
pub enum Account {
    None,
    Works,
    Rejected,
    Unreachable,
}

impl Account {
    pub async fn check() -> Self {
        let Some((url, token)) = crate::load_cloud_credentials() else {
            return Account::None;
        };
        let client = crate::cloud_client::CloudClient::new(url, token);
        let ask = client.call_tool("get_session_context", serde_json::json!({}));
        match tokio::time::timeout(std::time::Duration::from_secs(8), ask).await {
            Ok(Ok(_)) => Account::Works,
            Ok(Err(e)) if e.contains("authentication failed") => Account::Rejected,
            _ => Account::Unreachable,
        }
    }

    fn print(&self) {
        println!(
            "  {}",
            match self {
                Account::None => "[  ] Not signed in yet",
                Account::Works => "[ok] Signed in, and your memories answer",
                Account::Rejected => "[!!] Your sign in is no longer valid",
                Account::Unreachable =>
                    "[  ] MenteDB Cloud could not be reached just now. What you say is kept and \
                     sent later",
            }
        );
    }
}

// ---- use ------------------------------------------------------------------------

/// Use this memory and only this one. For Claude Code that is done where both
/// are on, or everywhere if they are nowhere both on.
pub async fn use_memory(
    memory: Memory,
    id: ClientId,
    data_dir: &Path,
    claude_facts: bool,
) -> anyhow::Result<()> {
    let home = home()?;
    if memory == Memory::Cloud && crate::load_cloud_credentials().is_none() {
        anyhow::bail!(
            "You are not signed in, so nothing was changed. Run {NPX} login, then this again."
        );
    }
    let mut folders = Vec::new();
    if id == ClientId::ClaudeCode {
        folders = claude_code::folders(&home);
        if folders.iter().any(Folder::uses_both) {
            folders.retain(Folder::uses_both);
        }
    }
    let was = in_use(id, &home);
    match memory {
        Memory::Cloud => {
            setup_cloud(id, true, Some(folders)).await?;
            #[cfg(feature = "local")]
            crate::local::forget_client(id, &home, data_dir).await?;
            #[cfg(not(feature = "local"))]
            let _ = (data_dir, claude_facts);
        }
        Memory::Local => {
            #[cfg(feature = "local")]
            crate::local::setup(id, data_dir, claude_facts, Some(folders)).await?;
            #[cfg(not(feature = "local"))]
            anyhow::bail!("This build has no local mode.");
        }
    }
    if memory == Memory::Cloud && crate::hook::has_memories(data_dir) {
        println!(
            "\nThe memories on this computer stay here and are not in your account. To send a copy \
             of them: {NPX} sync --to-cloud"
        );
    } else if was.is_some() {
        println!("\nMemories that were already stored stay where they are.");
    }
    Ok(())
}

// ---- uninstall ------------------------------------------------------------------

/// Files that hooks and commands keep for their own work. No memories, no
/// sign in, and no message that still waits.
const TRACES: &[&str] = &[
    "auth_error",
    "daemon.lock",
    "hook_dedup",
    "hook_dedup.lock",
    "hook_sessions",
    "hook_sessions.lock",
    "hooks_version",
    "install.json",
    "install.lock",
    "mentedb-mcp.log",
    "prepare.lock",
    "recall_error.json",
    "settings.lock",
    "spool.lock",
    "spool_batch",
    "start_error.json",
    "told_by_both",
    "waiting_for_login",
];

fn remove_traces(dir: &Path) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let log = [
            "mentedb-hook.log.",
            "mentedb-daemon.log.",
            "mentedb-mcp.log.",
        ]
        .iter()
        .any(|start| name.starts_with(start));
        if log || TRACES.contains(&&*name) {
            let path = entry.path();
            std::fs::remove_dir_all(&path)
                .or_else(|_| std::fs::remove_file(&path))
                .ok();
        }
    }
}

/// Take MenteDB out of a tool, and off this computer once no tool is left that
/// uses it. Memories stay unless they are to go as well.
pub async fn uninstall(id: ClientId, data_dir: &Path, delete_data: bool) -> anyhow::Result<()> {
    let home = home()?;
    let name = clients::name(id);
    let others: Vec<&str> = clients::all()
        .filter(|other| *other != id && in_use(*other, &home) == Some(Memory::Local))
        .map(clients::name)
        .collect();
    if delete_data && !others.is_empty() {
        anyhow::bail!(
            "These tools still use the memories: {}. Uninstall them first. Nothing was changed.",
            others.join(", ")
        );
    }
    let elsewhere = claude_code::elsewhere(&home);
    if delete_data
        && let Some(f) = elsewhere
            .iter()
            .find(|f| f.broken.is_some() || f.uses(Memory::Local))
    {
        anyhow::bail!(
            "Claude Code in {} still uses the memories. Run uninstall with CLAUDE_CONFIG_DIR set \
             to that folder first. Nothing was changed.",
            tilde(&f.dir)
        );
    }
    println!("\nTaking MenteDB out of {name}\n");
    let kept = {
        let _alone = clients::alone()?;
        let changes = clients::plan_removal(id, &home)?;
        for change in &changes {
            change.apply()?;
            println!("  [ok] Removed from {}", tilde(&change.path));
        }
        if changes.is_empty() {
            println!("  [ok] There are no entries of ours in its settings");
        }
        clients::drop_backups(id, &home)
    };
    for backup in kept {
        println!(
            "  [  ] {} stays: it has something your settings do not have now",
            tilde(&backup)
        );
    }

    let folders = if id == ClientId::ClaudeCode {
        claude_code::folders(&home)
    } else {
        Vec::new()
    };
    let nothing_left = elsewhere.is_empty() && clients::all().all(|c| in_use(c, &home).is_none());
    #[cfg(feature = "local")]
    crate::local::forget_client(id, &home, data_dir).await?;
    if nothing_left {
        crate::program::remove();
        claude_code::forget();
    }
    #[cfg(feature = "local")]
    {
        if nothing_left {
            crate::local::remove_program();
        }
        if delete_data {
            crate::local::delete_database(data_dir).await?;
        }
    }
    if nothing_left {
        remove_traces(data_dir);
        remove_traces(&data_dir.join("local"));
        std::fs::remove_dir(data_dir.join("local")).ok();
        let queued = crate::hook::spool::depth(data_dir);
        if queued > 0 {
            println!(
                "  [  ] {queued} messages were still waiting for your account. They stay in {}",
                tilde(&crate::hook::spool::spool_path(data_dir))
            );
        }
    }
    #[cfg(not(feature = "local"))]
    if delete_data {
        anyhow::bail!("This build has no local mode, so there are no local memories to delete.");
    }

    for f in &folders {
        for memory in [Memory::Local, Memory::Cloud] {
            if f.has_plugin(memory) {
                let id = f.plugin_id(memory);
                println!(
                    "\nThe plugin {} is still on in {} and goes on working. To remove it, type this \
                     in Claude Code: /plugin uninstall {id}",
                    memory.plugin(),
                    tilde(&f.dir)
                );
            }
        }
        for name in clients::tools_added(&clients::claude_state_file(&f.dir, &home)) {
            println!(
                "\nMenteDB's tools were added to Claude Code by hand. To remove them: claude mcp \
                 remove {name}"
            );
        }
    }
    for f in &elsewhere {
        println!(
            "\nMenteDB is still used in {}, so its program and its model stay. To take it out \
             there too, run uninstall with CLAUDE_CONFIG_DIR set to that folder.",
            tilde(&f.dir)
        );
    }
    println!();
    if !delete_data && crate::hook::has_memories(data_dir) {
        println!(
            "Your memories are still in {}. To delete them too, run the same command with \
             --delete-data.",
            tilde(data_dir)
        );
    }
    if nothing_left && crate::load_cloud_credentials().is_some() {
        println!("You are still signed in. To end that: {NPX} logout");
    }
    println!("Restart {name}.");
    Ok(())
}

// ---- doctor ---------------------------------------------------------------------

#[derive(Default)]
pub struct Report {
    pub problems: usize,
}

impl Report {
    pub fn ok(&self, text: &str) {
        println!("  [ok]   {text}");
    }
    pub fn info(&self, text: &str) {
        println!("  [info] {text}");
    }
    pub fn fail(&mut self, text: &str) {
        self.problems += 1;
        println!("  [FAIL] {text}");
    }
    pub fn end(self) -> anyhow::Result<()> {
        println!();
        match self.problems {
            0 => {
                println!("  Everything looks healthy.");
                return Ok(());
            }
            1 => println!("  1 thing needs you, see above."),
            n => println!("  {n} things need you, see above."),
        }
        std::process::exit(1);
    }
}

/// How MenteDB is installed in every tool.
pub fn check_installs(report: &mut Report, home: &Path) {
    let folders = claude_code::folders(home);
    let mut nowhere = true;
    for f in &folders {
        let place = tilde(&f.dir);
        if let Some(why) = &f.broken {
            report.fail(&format!(
                "Claude Code: {why} Claude Code cannot read it either. Correct that line."
            ));
            nowhere = false;
            continue;
        }
        if !f.uses(Memory::Local) && !f.uses(Memory::Cloud) {
            continue;
        }
        nowhere = false;
        for memory in [Memory::Local, Memory::Cloud] {
            if f.has_plugin(memory) {
                report.ok(&format!(
                    "Claude Code: {} memory from the plugin {} in {place}",
                    memory.word(),
                    memory.plugin()
                ));
                if memory == Memory::Local
                    && let Some((id, version)) = claude_code::plugin_version(f, memory)
                    && version != crate::version::current()
                {
                    let market = id.split_once('@').map_or("mentedb", |(_, m)| m);
                    report.info(&format!(
                        "Claude Code: that plugin is at version {version}. To get the newest: \
                         claude plugin marketplace update {market}, then claude plugin update {id}"
                    ));
                }
            } else if f.has_hooks(memory) {
                check_hooks(report, f, memory);
            }
            if f.has_leftovers(memory) {
                report.fail(&format!(
                    "Claude Code: hooks of an earlier setup are still in {}, next to the plugin. \
                     To take them out: {NPX} doctor --fix",
                    tilde(&f.settings)
                ));
            }
        }
        if f.uses_both() {
            match claude_code::chosen(f) {
                Some(m) => report.info(&format!(
                    "Claude Code: both are on in {place}. You chose {} memory, the other one does \
                     nothing",
                    m.word()
                )),
                None => report.ok(&format!(
                    "Claude Code: this computer and your account are both on in {place}, and both \
                     keep your memories. For one of them only: {NPX} use local or {NPX} use cloud"
                )),
            }
        }
        if f.by_hand() > 0 {
            report.info(&format!(
                "Claude Code: {} of the hooks in {} were changed or added by hand. MenteDB leaves \
                 those alone",
                f.by_hand(),
                tilde(&f.settings)
            ));
        }
        if clients::hosted_server(&clients::claude_state_file(&f.dir, home)) {
            let text = "MenteDB's hosted connector is also in Claude Code. Claude can store \
                        something in your account through it. To take it out: claude mcp remove \
                        mentedb";
            if f.uses(Memory::Local) {
                report.fail(text);
            } else {
                report.info(text);
            }
        }
    }
    for id in clients::all().filter(|id| *id != ClientId::ClaudeCode) {
        let Some(memory) = in_use(id, home) else {
            continue;
        };
        nowhere = false;
        let name = clients::name(id);
        match clients::entry_program_gone(id, home) {
            Some(program) => report.fail(&format!(
                "{name}: {program} does not exist. To repair it: {NPX} doctor --fix"
            )),
            None => report.ok(&format!("{name}: {} memory", memory.word())),
        }
        for (path, missing, _) in clients::missing_hooks(id, home) {
            if !missing.is_empty() {
                report.fail(&format!(
                    "{name}: {} missing in {}. To put them back: {NPX} doctor --fix",
                    missing.join(", "),
                    tilde(&path)
                ));
            }
        }
    }
    if nowhere {
        report.fail(&format!(
            "MenteDB is not set up in any tool yet. To start: {NPX} setup"
        ));
    }
}

fn check_hooks(report: &mut Report, folder: &Folder, memory: Memory) {
    let settings = tilde(&folder.settings);
    if let Some(program) = folder.program_gone(memory) {
        report.fail(&format!(
            "Claude Code: the hooks in {settings} run {program}, which does not exist. To repair \
             it: {NPX} doctor --fix"
        ));
        return;
    }
    let (missing, all) = clients::missing_in(&folder.found, memory);
    if missing.is_empty() {
        report.ok(&format!(
            "Claude Code: {} memory, all {all} registered in {settings}",
            memory.word()
        ));
    } else {
        report.fail(&format!(
            "Claude Code: {} missing in {settings}. To put them back: {NPX} doctor --fix",
            missing.join(", ")
        ));
    }
}

/// `doctor`: the installs, and the memory they use.
pub async fn doctor(data_dir: &Path, only_local: bool, repair: bool) -> anyhow::Result<()> {
    let home = home()?;
    println!("\nMenteDB doctor v{}\n", crate::version::current());
    if repair {
        fix(data_dir).await?;
    }
    let mut report = Report::default();
    check_installs(&mut report, &home);
    let folders = claude_code::folders(&home);
    let uses = |m| {
        folders.iter().any(|f| f.uses(m))
            || clients::all()
                .filter(|id| *id != ClientId::ClaudeCode)
                .any(|id| in_use(id, &home) == Some(m))
    };
    let account = crate::load_cloud_credentials().is_some();
    // Where only local memory is used, nothing here contacts the cloud.
    if uses(Memory::Cloud) && !only_local {
        println!("\n  Your account");
        crate::check_account(&mut report, data_dir).await;
    } else if account {
        report.info(
            "You are signed in, and no tool checked here uses the account. It was not contacted",
        );
    }
    #[cfg(feature = "local")]
    if only_local || uses(Memory::Local) {
        println!("\n  This computer");
        crate::local::check(&mut report, data_dir).await?;
    }
    report.end()
}

#[cfg(feature = "local")]
fn local_launch(data_dir: &Path, found: &clients::InFile) -> anyhow::Result<Launch> {
    let dir = found.data_dir.as_deref().unwrap_or(data_dir);
    crate::local::launch_installed(dir, found.claude_facts)
}

#[cfg(not(feature = "local"))]
fn local_launch(_: &Path, _: &clients::InFile) -> anyhow::Result<Launch> {
    anyhow::bail!("This build has no local mode.")
}

/// Put right what needs no decision of the person.
pub async fn fix(data_dir: &Path) -> anyhow::Result<()> {
    let home = home()?;
    let mut repaired = false;
    for folder in claude_code::folders(&home) {
        for memory in [Memory::Local, Memory::Cloud] {
            if folder.has_leftovers(memory)
                && claude_code::take_out_leftovers(&folder, memory)?.is_some()
            {
                println!(
                    "  [ok]   Took out the hooks of an earlier setup in {}",
                    tilde(&folder.settings)
                );
                repaired = true;
            }
            if folder.has_plugin(memory) || !folder.has_hooks(memory) || folder.broken.is_some() {
                continue;
            }
            let gone = folder.program_gone(memory).is_some();
            let (missing, _) = clients::missing_in(&folder.found, memory);
            if missing.is_empty() && !gone {
                continue;
            }
            repaired = true;
            let launch = match memory {
                Memory::Cloud => Launch::kept(),
                Memory::Local => local_launch(data_dir, &folder.found)?,
            };
            let _alone = clients::alone()?;
            let edit = clients::Edit {
                add: Some((&launch, gone)),
                ..clients::Edit::default()
            };
            if let Some(change) = clients::plan_edit(&folder.settings, &edit)? {
                change.apply()?;
                println!("  [ok]   Repaired the hooks in {}", tilde(&folder.settings));
            }
        }
    }
    for id in clients::all().filter(|id| *id != ClientId::ClaudeCode) {
        let Some(memory) = in_use(id, &home) else {
            continue;
        };
        let incomplete = clients::missing_hooks(id, &home)
            .iter()
            .any(|(_, missing, _)| !missing.is_empty());
        if clients::entry_program_gone(id, &home).is_none() && !incomplete {
            continue;
        }
        repaired = true;
        let launch = match memory {
            Memory::Cloud => Launch::current(),
            Memory::Local => local_launch(data_dir, &clients::InFile::default())?,
        };
        let _alone = clients::alone()?;
        for change in clients::plan_setup(id, &home, &launch, true)? {
            change.apply()?;
            println!("  [ok]   Repaired {}", tilde(&change.path));
        }
    }
    #[cfg(feature = "local")]
    if crate::local::repair_program(data_dir)? {
        println!("  [ok]   Put the program back in its place");
        repaired = true;
    }
    if !repaired {
        println!("  Nothing to repair.");
    }
    println!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_answer_is_numbers_or_all() {
        let from = [ClientId::ClaudeCode, ClientId::Cursor, ClientId::Codex];
        assert_eq!(chosen("2", &from), Some(vec![ClientId::Cursor]));
        assert_eq!(
            chosen(" 3, 1 3\n", &from),
            Some(vec![ClientId::Codex, ClientId::ClaudeCode])
        );
        assert_eq!(chosen("ALL\n", &from), Some(from.to_vec()));
        assert_eq!(chosen("\n", &from), Some(vec![]));
        for wrong in ["0", "4", "cursor", "1 x", "-1"] {
            assert_eq!(chosen(wrong, &from), None, "{wrong}");
        }
    }
}
