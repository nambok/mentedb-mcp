// Integration tests for mentedb-mcp.
//
// Each test spawns the binary as a child process with stdio transport,
// sends JSON-RPC messages, and verifies responses. This exercises the
// full MCP protocol end-to-end.
//
// These tests require the "local" feature (embedded database).
#![cfg(feature = "local")]

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

use serde_json::{Value, json};

// -- Helpers --

fn binary_path() -> PathBuf {
    let path = env!("CARGO_BIN_EXE_mentedb-mcp");
    PathBuf::from(path)
}

fn temp_data_dir(test_name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mentedb-mcp-test-{}-{}",
        test_name,
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

struct McpProcess {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    reader: BufReader<std::process::ChildStdout>,
    data_dir: PathBuf,
    next_id: u64,
}

impl McpProcess {
    fn spawn(test_name: &str) -> Self {
        let data_dir = temp_data_dir(test_name);
        let mut child = Command::new(binary_path())
            .arg("--data-dir")
            .arg(&data_dir)
            .arg("--embedding-dim")
            .arg("128")
            .arg("--llm-provider")
            .arg("mock")
            .arg("--full-tools")
            .arg("--local")
            // Nothing of the person running the tests: not their settings, not
            // their memories, not their model files.
            .env("HOME", &data_dir)
            .env_remove("CLAUDE_CONFIG_DIR")
            .env("USERPROFILE", &data_dir)
            .env("MENTEDB_FORCE_HASH_EMBEDDINGS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("failed to spawn mentedb-mcp");

        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let reader = BufReader::new(stdout);

        McpProcess {
            child,
            stdin,
            reader,
            data_dir,
            next_id: 1,
        }
    }

    fn send(&mut self, msg: &Value) {
        let s = serde_json::to_string(msg).unwrap();
        writeln!(self.stdin, "{s}").unwrap();
        self.stdin.flush().unwrap();
    }

    fn recv(&mut self) -> Value {
        let mut line = String::new();
        self.reader.read_line(&mut line).unwrap();
        serde_json::from_str(line.trim()).unwrap_or_else(|e| {
            panic!("failed to parse JSON-RPC response: {e}\nraw: {line}");
        })
    }

    fn initialize(&mut self) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "integration-test", "version": "1.0.0" }
            }
        }));
        let resp = self.recv();

        // Send initialized notification (no response expected)
        self.send(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }));

        // Give the server time to process the notification
        std::thread::sleep(std::time::Duration::from_millis(100));

        resp
    }

    fn call_tool(&mut self, name: &str, arguments: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments,
            }
        }));
        self.recv()
    }

    fn tool_result_text(&mut self, name: &str, arguments: Value) -> Value {
        let resp = self.call_tool(name, arguments);
        eprintln!("DEBUG [{name}]: {resp}");
        let content = resp["result"]["content"]
            .as_array()
            .expect("expected content array");
        assert!(!content.is_empty(), "expected at least one content item");
        let text = content[0]["text"].as_str().expect("expected text content");
        serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()))
    }
}

impl Drop for McpProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        // The daemon outlives its sessions.
        let _ = Command::new(binary_path())
            .args(["--local", "--data-dir"])
            .arg(&self.data_dir)
            .arg("stop")
            .env("HOME", &self.data_dir)
            .env_remove("CLAUDE_CONFIG_DIR")
            .env("USERPROFILE", &self.data_dir)
            .output();
        let _ = std::fs::remove_dir_all(&self.data_dir);
    }
}

// -- Tests --

#[test]
fn test_initialize_returns_server_info() {
    let mut proc = McpProcess::spawn("init");
    let resp = proc.initialize();

    assert_eq!(resp["jsonrpc"], "2.0");
    assert!(resp["error"].is_null(), "unexpected error: {resp}");

    let result = &resp["result"];
    let info = &result["serverInfo"];
    assert_eq!(info["name"], "mentedb-mcp");
    assert!(!info["version"].as_str().unwrap().is_empty());

    let caps = &result["capabilities"];
    assert!(caps["tools"].is_object(), "expected tools capability");
}

#[test]
fn test_store_and_recall_memory() {
    let mut proc = McpProcess::spawn("store_recall");
    proc.initialize();

    let stored = proc.tool_result_text(
        "store_memory",
        json!({
            "content": "Rust ownership prevents data races at compile time",
            "memory_type": "semantic",
        }),
    );
    assert_eq!(stored["status"], "stored");
    let id = stored["id"].as_str().unwrap();
    assert!(!id.is_empty());

    let recalled = proc.tool_result_text("recall_memory", json!({ "id": id }));
    assert_eq!(
        recalled["content"],
        "Rust ownership prevents data races at compile time"
    );
    assert_eq!(recalled["memory_type"], "Semantic");
}

#[test]
fn test_store_and_search_memories() {
    let mut proc = McpProcess::spawn("store_search");
    proc.initialize();

    proc.tool_result_text(
        "store_memory",
        json!({
            "content": "Tokio is an async runtime for Rust",
            "memory_type": "semantic",
        }),
    );
    proc.tool_result_text(
        "store_memory",
        json!({
            "content": "Serde handles serialization in Rust",
            "memory_type": "semantic",
        }),
    );

    let results = proc.tool_result_text(
        "search_memories",
        json!({
            "query": "async runtime",
            "limit": 5,
        }),
    );
    let count = results["count"].as_u64().unwrap();
    assert!(count >= 1, "expected at least 1 search result, got {count}");
}

#[test]
fn test_store_relate_and_get_related() {
    let mut proc = McpProcess::spawn("relate");
    proc.initialize();

    let a = proc.tool_result_text(
        "store_memory",
        json!({
            "content": "HTTP is a request-response protocol",
            "memory_type": "semantic",
        }),
    );
    let b = proc.tool_result_text(
        "store_memory",
        json!({
            "content": "REST APIs typically use HTTP",
            "memory_type": "semantic",
        }),
    );

    let id_a = a["id"].as_str().unwrap();
    let id_b = b["id"].as_str().unwrap();

    let rel = proc.tool_result_text(
        "relate_memories",
        json!({
            "from_id": id_a,
            "to_id": id_b,
            "edge_type": "related",
        }),
    );
    assert_eq!(rel["status"], "related");

    let related = proc.tool_result_text(
        "get_related",
        json!({
            "id": id_a,
            "depth": 1,
        }),
    );
    let items = related["related"].as_array().unwrap();
    assert!(!items.is_empty(), "expected related memories");
    let found = items.iter().any(|r| r["id"].as_str().unwrap() == id_b);
    assert!(found, "expected to find memory B in related results");
}

#[test]
fn test_store_and_forget_memory() {
    let mut proc = McpProcess::spawn("forget");
    proc.initialize();

    let stored = proc.tool_result_text(
        "store_memory",
        json!({
            "content": "Temporary note to be deleted",
            "memory_type": "episodic",
        }),
    );
    let id = stored["id"].as_str().unwrap();

    let forgot = proc.tool_result_text(
        "forget_memory",
        json!({
            "id": id,
            "reason": "test cleanup",
        }),
    );
    assert_eq!(forgot["status"], "forgotten");

    // Recall should fail after forget
    let recalled = proc.tool_result_text("recall_memory", json!({ "id": id }));
    let text = recalled.as_str().unwrap_or("");
    let is_err = text.contains("not found") || text.contains("Not found");
    // Also check for isError in the raw response
    let raw = proc.call_tool("recall_memory", json!({ "id": id }));
    let is_error_flag = raw["result"]["isError"].as_bool().unwrap_or(false);
    assert!(
        is_err || is_error_flag,
        "expected recall to fail after forget, got: {recalled}"
    );
}

#[test]
fn a_retired_memory_is_kept_and_no_longer_found() {
    let mut proc = McpProcess::spawn("retire");
    proc.initialize();
    let note = "The spare keys are at the front desk";
    let stored = proc.tool_result_text(
        "store_memory",
        json!({ "content": note, "memory_type": "semantic" }),
    );
    let id = stored["id"].as_str().unwrap();
    let find = json!({ "query": note });
    let found = proc.tool_result_text("search_memories", find.clone());
    assert!(found.to_string().contains(note), "{found}");
    let retired = proc.tool_result_text("forget_memory", json!({ "id": id, "keep_history": true }));
    assert_eq!(retired["status"], "retired");
    let found = proc.tool_result_text("search_memories", find);
    assert!(!found.to_string().contains(note), "{found}");
    let kept = proc.tool_result_text("recall_memory", json!({ "id": id }));
    assert!(kept.to_string().contains(note), "{kept}");
}

#[test]
fn test_search_with_type_filter() {
    let mut proc = McpProcess::spawn("type_filter");
    proc.initialize();

    proc.tool_result_text(
        "store_memory",
        json!({
            "content": "Today I learned about pattern matching",
            "memory_type": "episodic",
        }),
    );
    proc.tool_result_text(
        "store_memory",
        json!({
            "content": "Pattern matching is a control flow construct",
            "memory_type": "semantic",
        }),
    );

    let results = proc.tool_result_text(
        "search_memories",
        json!({
            "query": "pattern matching",
            "limit": 10,
            "memory_type": "semantic",
        }),
    );
    let items = results["results"].as_array().unwrap();
    for item in items {
        assert_eq!(
            item["memory_type"], "Semantic",
            "expected only Semantic memories with type filter"
        );
    }
}

#[test]
fn test_record_pain_and_cognitive_state() {
    let mut proc = McpProcess::spawn("pain");
    proc.initialize();

    let stored = proc.tool_result_text(
        "store_memory",
        json!({
            "content": "Accidentally deleted production database",
            "memory_type": "episodic",
        }),
    );
    let memory_id = stored["id"].as_str().unwrap();

    let pain = proc.tool_result_text(
        "record_pain",
        json!({
            "memory_id": memory_id,
            "intensity": 0.9,
            "trigger_keywords": ["delete", "production", "database"],
            "description": "Never run destructive commands on production without backup",
        }),
    );
    assert_eq!(pain["status"], "recorded");

    let state = proc.tool_result_text("get_cognitive_state", json!({}));
    let pain_signals = state["pain_signals"].as_array().unwrap();
    assert!(
        !pain_signals.is_empty(),
        "expected at least one pain signal"
    );
    let found = pain_signals
        .iter()
        .any(|s| s["memory_id"].as_str().unwrap() == memory_id);
    assert!(found, "expected pain signal for the stored memory");
}

#[test]
fn test_detect_phantoms() {
    let mut proc = McpProcess::spawn("phantoms");
    proc.initialize();

    let result = proc.tool_result_text("detect_phantoms", json!({
        "content": "The FrobnicatorService handles all frobbing operations and communicates with the BarManager",
        "known_entities": ["BarManager"],
    }));
    // The detector should identify FrobnicatorService as a phantom (unknown entity)
    assert!(
        result["count"].is_number(),
        "expected count field in phantom response"
    );
}

#[test]
fn test_process_turn() {
    let mut proc = McpProcess::spawn("process_turn");
    proc.initialize();

    let result = proc.tool_result_text(
        "process_turn",
        json!({
            "user_message": "I prefer using Rust for all backend services",
            "assistant_response": "Noted, I will use Rust for backend work going forward.",
            "turn_id": 1,
            "project_context": "my-project",
        }),
    );

    assert!(result["ok"].as_bool().unwrap());
    assert!(result["context"].is_array());
    assert!(result["stored"].is_number());
    assert!(result["contradictions"].is_number());
}

#[test]
fn test_forget_all() {
    let mut proc = McpProcess::spawn("forget_all");
    proc.initialize();

    // Forget all without confirmation should fail (isError response)
    let resp = proc.call_tool("forget_all", json!({ "confirm": "nope" }));
    let content = resp["result"]["content"].as_array().unwrap();
    let text = content[0]["text"].as_str().unwrap();
    assert!(text.contains("Safety check"), "expected safety check error");

    // Forget all with confirmation should succeed
    let result = proc.tool_result_text(
        "forget_all",
        json!({ "confirm": "CONFIRM", "reason": "test reset" }),
    );
    assert_eq!(result["status"], "reset_complete");
}

/// The files below `dir` that hold `text`.
fn files_with(dir: &std::path::Path, text: &str) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            found.extend(files_with(&path, text));
        } else if std::fs::read(&path)
            .is_ok_and(|b| b.windows(text.len()).any(|w| w == text.as_bytes()))
        {
            found.push(path);
        }
    }
    found
}

#[test]
fn what_is_erased_is_gone_from_the_disk_too() {
    let mut mcp = McpProcess::spawn("erase-tools");
    mcp.initialize();
    let dir = mcp.data_dir.clone();
    let (ann, bob) = (
        "00000000-0000-0000-0000-0000000000a1",
        "00000000-0000-0000-0000-0000000000a2",
    );
    let store = |mcp: &mut McpProcess, text: &str, agent: &str| {
        let args = json!({ "content": text, "memory_type": "semantic", "agent_id": agent });
        answer(&mcp.call_tool("store_memory", args))["id"]
            .as_str()
            .unwrap()
            .to_string()
    };
    let door = store(&mut mcp, "The code of the side door is 7731 forever", ann);
    store(&mut mcp, "The greenhouse is heated with wood pellets", ann);
    store(&mut mcp, "The printer lives in the basement hallway", bob);

    let one = answer(&mcp.call_tool("erase_memory", json!({ "id": door })));
    assert_eq!(one["status"], "erased", "{one}");
    assert_eq!(one["receipt"]["verification"]["residual_found"], false);
    assert!(files_with(&dir, "side door is 7731").is_empty());

    mcp.call_tool(
        "process_turn",
        json!({ "user_message": "My locker at the pool is number forty two", "turn_id": 1, "session_id": "pool" }),
    );
    let turn = answer(&mcp.call_tool("erase_session", json!({ "session_id": "pool" })));
    assert!(
        !turn["receipt"]["requested"].as_array().unwrap().is_empty(),
        "{turn}"
    );
    assert!(files_with(&dir, "locker at the pool").is_empty());

    // Everything of one owner, and nothing of the other.
    let nobody = mcp.call_tool("gdpr_forget", json!({ "reason": "asked" }));
    assert_eq!(nobody["result"]["isError"], true);
    let all = answer(&mcp.call_tool("gdpr_forget", json!({ "subject": ann, "reason": "asked" })));
    assert_eq!(all["receipt"]["requested"].as_array().unwrap().len(), 1);
    assert!(files_with(&dir, "wood pellets").is_empty());
    assert!(!files_with(&dir, "basement hallway").is_empty());

    let reset = answer(&mcp.call_tool("forget_all", json!({ "confirm": "CONFIRM" })));
    assert_eq!(reset["residual_found"], false, "{reset}");
    assert!(files_with(&dir, "basement hallway").is_empty());
}

/// A tool's answer, which is JSON in a text block.
fn answer(resp: &Value) -> Value {
    let text = resp["result"]["content"][0]["text"].as_str().unwrap_or("");
    serde_json::from_str(text).unwrap_or_else(|_| panic!("not JSON: {resp}"))
}

#[test]
fn rules_are_handed_out_until_they_have_situations() {
    let mut mcp = McpProcess::spawn("rule-situations");
    mcp.initialize();
    let store = |mcp: &mut McpProcess, text: &str, kind: &str, when: &[&str]| {
        let args = json!({ "content": text, "memory_type": kind, "situations": when });
        answer(&mcp.call_tool("store_memory", args))["id"]
            .as_str()
            .unwrap()
            .to_string()
    };
    let bare = store(&mut mcp, "Tell support an hour ahead.", "procedural", &[]);
    store(
        &mut mcp,
        "Never ship on Friday.",
        "anti_pattern",
        &["release this today?"],
    );
    store(&mut mcp, "The office is in Boston.", "semantic", &[]);

    let waiting = |mcp: &mut McpProcess| -> Vec<String> {
        answer(&mcp.call_tool("get_unprocessed_turns", json!({})))["rules_without_situations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["id"].as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(waiting(&mut mcp), std::slice::from_ref(&bare));
    let args = json!({
        "facts": [],
        "rule_situations": [{ "id": bare, "situations": ["we take the shop down tonight"] }],
    });
    assert!(answer(&mcp.call_tool("save_facts", args))["facts"].is_array());
    assert!(waiting(&mut mcp).is_empty());
}

#[test]
fn a_reminder_is_saved_from_a_turn_and_closed_by_a_later_one() {
    let mut p = McpProcess::spawn("reminders");
    p.initialize();
    let said = |p: &mut McpProcess, n: u64, text: &str| {
        p.call_tool(
            "process_turn",
            json!({ "user_message": text, "assistant_response": "Will do.", "turn_id": n }),
        );
        let got = answer(&p.call_tool("get_unprocessed_turns", json!({})));
        assert_eq!(got["remaining"], 0, "{got}");
        got
    };
    let all = |got: &Value| -> Vec<Value> {
        let turns = got["turns"].as_array().unwrap();
        turns.iter().map(|t| t["id"].clone()).collect()
    };
    let got = said(
        &mut p,
        1,
        "When the 2.4 release is out, remind me to rotate the key.",
    );
    let turn = got["turns"][0]["id"].clone();
    // With the offset of this machine, so that "tomorrow" can be worked out.
    let time = got["turns"][0]["time"].as_str().unwrap();
    assert!(time.ends_with('Z') || time[19..].contains(':'), "{time}");
    let batch = json!({
        "facts": [{
            "content": "Rotate the signing key", "memory_type": "semantic", "said_by": "user",
            "source_turn_ids": [turn],
            "remind": { "when": "the 2.4 release is out", "moments": ["2.4 just went live"] }
        }],
        "processed_turn_ids": all(&got)
    });
    let saved = answer(&p.call_tool("save_facts", batch.clone()));
    let id = saved["facts"][0]["id"].clone();
    // Sent twice it is one.
    let again = answer(&p.call_tool("save_facts", batch));
    assert_eq!(again["facts"][0]["id"], id);
    let list = answer(&p.call_tool("list_reminders", json!({})));
    assert_eq!(list["reminders"].as_array().unwrap().len(), 1, "{list}");
    assert_eq!(list["reminders"][0]["reminder"]["state"], "waiting");

    let got = said(&mut p, 2, "The key is rotated now, all good with that one.");
    assert_eq!(got["open_reminders"][0]["id"], id);
    let refused = p.call_tool(
        "save_facts",
        json!({ "reminders": [{ "id": id, "state": "shown" }] }),
    );
    assert_eq!(refused["result"]["isError"], true, "{refused}");
    p.call_tool(
        "save_facts",
        json!({ "reminders": [{ "id": id, "state": "done" }], "processed_turn_ids": all(&got) }),
    );
    let list = answer(&p.call_tool("list_reminders", json!({})));
    assert_eq!(list["reminders"], json!([]));
    let closed = answer(&p.call_tool("list_reminders", json!({ "closed": true })));
    assert_eq!(closed["reminders"][0]["reminder"]["state"], "done");
}

/// A job done once, with a failure on the way, is saved as its clean steps.
#[test]
fn a_finished_job_is_saved_as_a_skill() {
    let mut p = McpProcess::spawn("skills");
    p.initialize();
    p.call_tool(
        "process_turn",
        json!({
            "user_message": "Release the billing service.", "assistant_response": "Released.",
            "turn_id": 1, "session_id": "a", "project_context": "shop",
            "commands": ["rel push billing\nFAILED: not tagged", "rel tag billing", "rel push billing"],
        }),
    );
    let got = answer(&p.call_tool("get_unprocessed_turns", json!({})));
    let turns = got["turns"].as_array().unwrap();
    let ran: Vec<&Value> = turns.iter().filter(|t| t["commands"].is_string()).collect();
    assert_eq!(ran.len(), 1, "{got}");
    assert_eq!(
        ran[0]["commands"],
        "$ rel push billing\nFAILED: not tagged\n$ rel tag billing\n$ rel push billing"
    );
    assert_eq!(got["known_skills"], json!([]));
    let all: Vec<Value> = turns.iter().map(|t| t["id"].clone()).collect();
    let skill = |steps: Value, replaces: Option<&Value>| {
        json!({
            "delivered_by": "rel push billing", "goal": "release the <service> service", "worked_for": "billing", "steps": steps,
            "check": ["the push succeeds", "the log is clean"], "source_turn_ids": [ran[0]["id"]],
            "replaces_id": replaces, "situations": ["ship the search service", "search is ready to go out"],
        })
    };
    let one = p.call_tool(
        "save_facts",
        json!({ "skills": [skill(json!(["rel push <service>"]), None)], "processed_turn_ids": all }),
    );
    assert_eq!(one["result"]["isError"], true, "one step is no job: {one}");
    let mut open = skill(json!(["rel tag <service>", "rel push <service>"]), None);
    open["delivered_by"] = Value::Null;
    let none = answer(&p.call_tool(
        "save_facts",
        json!({ "skills": [open], "processed_turn_ids": [] }),
    ));
    assert_eq!(
        none["facts"],
        json!([]),
        "a job that is not finished: {none}"
    );
    let steps = json!([{ "command": "rel tag <service>", "why": "a push without it is refused" }, "rel push <service>"]);
    let saved = answer(&p.call_tool(
        "save_facts",
        json!({ "skills": [skill(steps, None)], "processed_turn_ids": all }),
    ));
    let id = saved["facts"][0]["id"].clone();
    let found = answer(&p.call_tool(
        "search_memories",
        json!({ "query": "release the search service" }),
    ));
    assert!(
        found.to_string().contains("1. rel tag <service>"),
        "{found}"
    );

    p.call_tool(
        "process_turn",
        json!({
            "user_message": "Now release the search service.", "assistant_response": "Released.",
            "turn_id": 2, "session_id": "b", "project_context": "shop",
            "commands": ["rel tag search", "rel push search", "rel watch search"],
        }),
    );
    let got = answer(&p.call_tool("get_unprocessed_turns", json!({})));
    assert_eq!(got["known_skills"][0]["id"], id, "{got}");
    let turn = got["turns"][0]["id"].clone();
    let mut better = skill(
        json!([
            "rel tag <service>",
            "rel push <service>",
            "rel watch <service>"
        ]),
        Some(&id),
    );
    better["source_turn_ids"] = json!([turn]);
    let saved = answer(&p.call_tool(
        "save_facts",
        json!({ "skills": [better], "processed_turn_ids": [turn] }),
    ));
    assert_eq!(saved["facts"][0]["replaced"], id, "{saved}");
}

/// A turn that only asks for a fact comes with that fact, and a project is told
/// from first to last.
#[test]
fn a_turn_brings_what_is_known_and_a_project_its_history() {
    let mut p = McpProcess::spawn("known_history");
    p.initialize();
    let mut turn = |id: u64, user: &str, assistant: &str| {
        p.call_tool(
            "process_turn",
            json!({
                "user_message": user, "assistant_response": assistant, "turn_id": id,
                "session_id": "a", "project_context": "Kiln",
            }),
        );
        let got = answer(&p.call_tool("get_unprocessed_turns", json!({})));
        let turns = got["turns"].as_array().unwrap().clone();
        let facts = if id == 1 {
            json!([{ "content": "The kiln fires at 1100 degrees", "memory_type": "semantic",
                "source_turn_ids": [turns[0]["id"]] }])
        } else {
            json!([])
        };
        let ids: Vec<Value> = turns.iter().map(|t| t["id"].clone()).collect();
        p.call_tool(
            "save_facts",
            json!({ "facts": facts, "processed_turn_ids": ids }),
        );
        turns
    };
    let first = turn(1, "The kiln fires at 1100 degrees.", "Noted.");
    assert!(first.iter().all(|t| t["known"].is_null()), "{first:?}");
    let asked = turn(
        2,
        "How hot does the kiln fire?",
        "The kiln fires at 1100 degrees.",
    );
    assert!(
        asked
            .iter()
            .any(|t| t["known"][0]["content"] == "The kiln fires at 1100 degrees"),
        "{asked:?}"
    );

    // It had to be said again: the memory learns what it was needed for.
    let told =
        json!({ "id": asked[0]["known"][0]["id"], "moments": ["set up the kiln for tiles"] });
    let kept = answer(&p.call_tool("save_facts", json!({ "told_before": [told] })));
    assert_eq!(kept["learned_moments_of"], json!([told["id"]]), "{kept}");

    let ask = |project: &str| json!({ "project": project, "question": "how did it go" });
    let told = answer(&p.call_tool("get_project_history", ask("kiln")));
    assert_eq!(told["project"], "Kiln", "{told}");
    assert_eq!(told["history"].as_array().unwrap().len(), 1, "{told}");
    assert_eq!(
        told["history"][0]["content"],
        "The kiln fires at 1100 degrees"
    );
    let none = answer(&p.call_tool("get_project_history", ask("boat")));
    assert_eq!(none["known_projects"], json!(["Kiln"]), "{none}");
}

/// What was saved under a name is found under the name that took its place.
#[test]
fn a_fact_is_found_by_the_new_name_of_what_it_is_about() {
    let mut p = McpProcess::spawn("new_name");
    p.initialize();
    p.call_tool(
        "process_turn",
        json!({
            "user_message": "Ledgerline listens on port 7070, and we call it Copperfin from today.",
            "assistant_response": "Noted.", "turn_id": 1, "session_id": "a",
        }),
    );
    let got = answer(&p.call_tool("get_unprocessed_turns", json!({})));
    let id = got["turns"][0]["id"].clone();
    let saved = p.call_tool(
        "save_facts",
        json!({ "processed_turn_ids": [id], "facts": [
            { "content": "Ledgerline listens on port 7070", "memory_type": "semantic",
              "source_turn_ids": [id] },
            { "content": "The service is called Copperfin now", "memory_type": "semantic",
              "source_turn_ids": [id], "renamed": { "old": "Ledgerline", "new": "Copperfin" } },
        ]}),
    );
    let found = p
        .call_tool(
            "search_memories",
            json!({ "query": "Copperfin", "limit": 5 }),
        )
        .to_string();
    assert!(
        found.contains("Ledgerline listens on port 7070"),
        "{saved} {found}"
    );
}

/// Nobody said the earlier name: the memories to find it in come back, and
/// both names are joined once it is known, whichever way round they came.
#[test]
fn an_earlier_name_nobody_said_is_looked_up() {
    let mut p = McpProcess::spawn("earlier_name");
    p.initialize();
    let turn = |p: &mut McpProcess, text: &str| {
        p.call_tool(
            "process_turn",
            json!({
                "user_message": text, "assistant_response": "Noted.", "turn_id": 1,
                "session_id": "a",
            }),
        );
        let got = answer(&p.call_tool("get_unprocessed_turns", json!({})));
        got["turns"][0]["id"].clone()
    };
    let first = turn(
        &mut p,
        "Our reporting service Ledgerline listens on port 7070.",
    );
    p.call_tool(
        "save_facts",
        json!({ "processed_turn_ids": [first], "facts": [
            { "content": "The reporting service Ledgerline listens on port 7070",
              "memory_type": "semantic", "source_turn_ids": [first] },
        ]}),
    );
    let second = turn(
        &mut p,
        "The reporting service has its Copperfin sign up at last.",
    );
    let what = json!({ "new": "Copperfin", "what": "the reporting service" });
    let asked = answer(&p.call_tool(
        "save_facts",
        json!({ "processed_turn_ids": [second], "renamed": [what] }),
    ));
    let wanted = &asked["earlier_names"][0];
    assert_eq!(wanted["new"], "Copperfin", "{asked}");
    assert_eq!(wanted["source_turn_ids"], json!([second]), "{asked}");
    assert_eq!(
        wanted["memories"],
        json!(["The reporting service Ledgerline listens on port 7070"]),
        "{asked}"
    );
    // The new name is kept in any case.
    assert_eq!(asked["facts"][0]["status"], "saved", "{asked}");
    let new_name = json!({ "query": "The reporting service is now called Copperfin", "limit": 3 });
    let found = p.call_tool("search_memories", new_name).to_string();
    assert!(
        found.contains("The reporting service is now called Copperfin"),
        "{found}"
    );

    let names = json!({ "old": "Copperfin", "new": "Ledgerline", "source_turn_ids": [second] });
    let kept = answer(&p.call_tool("save_facts", json!({ "renamed": [names] })));
    assert!(kept.get("earlier_names").is_none(), "{kept}");
    let search = json!({ "query": "Copperfin", "limit": 5 });
    let found = p.call_tool("search_memories", search).to_string();
    assert!(
        found.contains("Ledgerline now seems to be called Copperfin"),
        "{found}"
    );
    assert!(found.contains("listens on port 7070"), "{found}");
}

/// Older conversations in which the same kind of commands were run come along,
/// and what they have in common is saved as one lesson.
#[test]
fn cases_are_compared_and_teach_a_lesson() {
    let mut p = McpProcess::spawn("lessons");
    p.initialize();
    let did = |p: &mut McpProcess, session: &str, text: &str, ran: Value| -> Value {
        p.call_tool(
            "process_turn",
            json!({
                "user_message": text, "assistant_response": "Done.", "turn_id": 1,
                "session_id": session, "project_context": "shop", "commands": ran,
            }),
        );
        answer(&p.call_tool("get_unprocessed_turns", json!({})))
    };
    let ids = |got: &Value| -> Vec<Value> {
        let turns = got["turns"].as_array().unwrap();
        turns.iter().map(|t| t["id"].clone()).collect()
    };
    let got = did(&mut p, "a", "Rebuild tickets", json!(["ix build tickets"]));
    assert!(got.get("earlier_cases").is_none(), "{got}");
    let first = ids(&got);
    p.call_tool("save_facts", json!({ "processed_turn_ids": first }));
    let got = did(&mut p, "b", "What is new?", json!(["git log -3"]));
    assert!(got.get("earlier_cases").is_none(), "{got}");
    p.call_tool("save_facts", json!({ "processed_turn_ids": ids(&got) }));

    let got = did(
        &mut p,
        "c",
        "Rebuild chats",
        json!(["ix mark chats", "ix build chats"]),
    );
    let cases = got["earlier_cases"].as_array().unwrap();
    assert_eq!(cases.len(), 1, "{got}");
    assert_eq!(cases[0]["turn_ids"], json!(first));
    let told = cases[0]["text"].as_str().unwrap();
    assert_eq!(
        told,
        "User: Rebuild tickets\n$ ix build tickets\n\nAssistant: Done."
    );
    assert_eq!(got["known_lessons"], json!([]));

    let lesson = |text: &str, from: Vec<Value>, replaces: Option<&Value>| {
        json!({
            "lesson": text, "source_turn_ids": from, "replaces_id": replaces,
            "situations": ["rebuild the archive index"],
        })
    };
    let from: Vec<Value> = first.iter().cloned().chain(ids(&got)).collect();
    let long = p.call_tool(
        "save_facts",
        json!({ "lessons": [lesson(&"ix ".repeat(400), from.clone(), None)] }),
    );
    assert_eq!(long["result"]["isError"], true, "{long}");
    let text = "When an index has a live feed, run ix mark before ix build.";
    let saved = answer(&p.call_tool(
        "save_facts",
        json!({ "lessons": [lesson(text, from.clone(), None)], "processed_turn_ids": ids(&got) }),
    ));
    let id = saved["facts"][0]["id"].clone();

    let got = did(&mut p, "d", "Rebuild it", json!(["ix build archive"]));
    assert_eq!(got["earlier_cases"].as_array().unwrap().len(), 2, "{got}");
    assert_eq!(got["known_lessons"][0]["text"], text, "{got}");
    let better = "Run ix mark before ix build, but only when the index has a live feed.";
    let saved = answer(&p.call_tool(
        "save_facts",
        json!({ "lessons": [lesson(better, from, Some(&id))], "processed_turn_ids": ids(&got) }),
    ));
    assert_eq!(saved["facts"][0]["replaced"], id, "{saved}");
}

/// "Make it Friday instead" only makes sense after what was said before.
#[test]
fn a_turn_comes_with_what_was_said_just_before_it() {
    let mut p = McpProcess::spawn("said-before");
    p.initialize();
    let said = |p: &mut McpProcess, session: &str, n: u64, text: &str| {
        p.call_tool(
            "process_turn",
            json!({ "user_message": text, "assistant_response": format!("Sure, {session}{n}."), "turn_id": n, "session_id": session }),
        );
        let got = answer(&p.call_tool("get_unprocessed_turns", json!({})));
        got["turns"].as_array().unwrap().clone()
    };
    said(
        &mut p,
        "a",
        1,
        "On May 4 2031 remind me to call the plumber.",
    );
    said(&mut p, "a", 2, "And how do I bleed a radiator?");
    said(&mut p, "a", 3, "The kitchen tap drips as well.");
    let first = said(&mut p, "b", 1, "The garden fence is green.");
    assert_eq!(first.len(), 2, "{first:?}");
    assert!(first.iter().all(|t| t.get("before").is_none()), "{first:?}");
    assert_eq!(first[0]["conversation"], first[1]["conversation"]);

    // Those before were read already, and only the last two exchanges come.
    let turns = said(&mut p, "a", 4, "Make it Friday instead.");
    let before: Vec<&str> = turns[0]["before"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap())
        .collect();
    assert_eq!(before.len(), 4, "{before:?}");
    assert!(
        before[0].contains("radiator") && before[2].contains("tap"),
        "{before:?}"
    );
    assert!(turns[1].get("before").is_none(), "{turns:?}");
}

/// Who the user is, and apart from that only what they said they prefer.
#[test]
fn a_profile_is_written_once_from_facts_and_names_its_sources() {
    let mut mcp = McpProcess::spawn("profile");
    mcp.initialize();
    let store = |mcp: &mut McpProcess, text: &str| {
        let args = json!({ "content": text, "memory_type": "semantic" });
        answer(&mcp.call_tool("store_memory", args))["id"].clone()
    };
    let turns = |mcp: &mut McpProcess| answer(&mcp.call_tool("get_unprocessed_turns", json!({})));
    for text in [
        "The user runs a bakery in Ghent.",
        "The oven was replaced in May.",
        "The user stayed at a hotel in Lyon.",
        "The shop closes at six.",
    ] {
        store(&mut mcp, text);
    }
    assert!(
        turns(&mut mcp).get("profile_facts").is_none(),
        "too little to go by"
    );
    let said = store(&mut mcp, "The user said they prefer orders by mail.");
    let got = turns(&mut mcp);
    assert_eq!(got["profile_facts"].as_array().unwrap().len(), 5, "{got}");

    let args = json!({ "profile": {
        "about": "The user runs a bakery in Ghent.",
        "said": [
            { "text": "prefers orders by mail", "from": [said] },
            { "text": "prefers hotels", "from": ["00000000-0000-0000-0000-000000000001"] },
        ],
    }});
    assert!(answer(&mcp.call_tool("save_facts", args))["facts"].is_array());
    // It is good for a day, whatever a later batch sends.
    assert!(turns(&mut mcp).get("profile_facts").is_none());
    let args = json!({ "profile": { "about": "Someone else." } });
    mcp.call_tool("save_facts", args);

    let printed = hook(&mcp, "session-start", json!({ "source": "startup" }));
    assert!(
        printed.contains(
            "## User profile\nThe user runs a bakery in Ghent.\n\nThe user said:\n- prefers orders by mail"
        ),
        "{printed}"
    );
    assert!(!printed.contains("hotel"), "{printed}");
    assert_eq!(printed.matches("runs a bakery").count(), 1, "{printed}");
}

/// Run a hook against the database of `mcp` and return what it printed.
fn hook(mcp: &McpProcess, event: &str, mut payload: Value) -> String {
    payload["session_id"] = json!("s1");
    let mut child = Command::new(binary_path())
        .args(["--local", "--data-dir"])
        .arg(&mcp.data_dir)
        .args(["hook", event])
        .env("HOME", &mcp.data_dir)
        .env_remove("CLAUDE_CONFIG_DIR")
        .env("USERPROFILE", &mcp.data_dir)
        .env("MENTEDB_FORCE_HASH_EMBEDDINGS", "1")
        .env("MENTEDB_HOOK_NO_SELF_UPDATE", "1")
        .env("MENTEDB_HOOK_RECALL_BUDGET_MS", "20000")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let stdin = child.stdin.take().unwrap();
    serde_json::to_writer(stdin, &payload).unwrap();
    String::from_utf8(child.wait_with_output().unwrap().stdout).unwrap()
}

#[test]
fn memory_can_be_switched_off_in_one_session() {
    let mut p = McpProcess::spawn("switch");
    p.initialize();
    p.call_tool(
        "store_memory",
        json!({ "content": "Deploys go out on Friday", "memory_type": "semantic", "scope": "always" }),
    );
    let said = |p: &McpProcess, text: &str| hook(p, "user-prompt", json!({ "prompt": text }));
    let out: Value = serde_json::from_str(&said(&p, "/mentedb:off")).unwrap();
    assert_eq!(out["decision"], "block");
    assert!(out["reason"].as_str().unwrap().contains("/mentedb:on"));

    // Nothing comes up, nothing is kept, and the tools are refused.
    assert_eq!(said(&p, "when do deploys go out"), "");
    let zebra = json!({ "last_assistant_message": "The zebra crossing is on Elm Street." });
    assert_eq!(hook(&p, "stop", zebra), "");
    let start = hook(&p, "session-start", json!({ "source": "compact" }));
    assert!(
        start.contains("off in this session") && !start.contains("Friday"),
        "{start}"
    );
    let tool = json!({ "tool_name": "mcp__mentedb__store_memory", "tool_input": {} });
    assert!(hook(&p, "pre-tool-use", tool.clone()).contains("deny"));
    let bash = json!({ "tool_name": "Bash", "tool_input": { "command": "ls" } });
    assert_eq!(hook(&p, "pre-tool-use", bash), "");
    let found = p.tool_result_text("search_memories", json!({ "query": "zebra crossing" }));
    assert!(!found.to_string().contains("zebra"), "{found}");

    let out: Value = serde_json::from_str(&said(&p, "mentedb on")).unwrap();
    assert_eq!(out["decision"], "block");
    assert_eq!(hook(&p, "pre-tool-use", tool), "");
    let start = hook(&p, "session-start", json!({ "source": "compact" }));
    assert!(start.contains("Friday"), "{start}");
}

#[test]
fn what_is_in_view_is_corrected_and_not_sent_again() {
    let mut p = McpProcess::spawn("in-view");
    p.initialize();
    let mut store = |args: Value| answer(&p.call_tool("store_memory", args))["id"].clone();
    let rule = store(json!({
        "content": "Deploys go out on Friday", "memory_type": "semantic", "scope": "always"
    }));
    let todo = store(json!({
        "content": "Renew the domain", "memory_type": "semantic",
        "remind": { "due": "2020-01-31", "expires": "2090-01-01" }
    }));

    let out = hook(&p, "session-start", json!({ "source": "startup" }));
    assert!(out.contains("Deploys go out on Friday"), "{out}");
    let out = hook(
        &p,
        "user-prompt",
        json!({ "prompt": "when do deploys go out" }),
    );
    assert!(!out.contains("Friday"), "told twice: {out}");
    assert!(out.contains("## Reminders"), "{out}");
    assert!(
        out.contains("Renew the domain (due 2020-01-31 09:00)"),
        "{out}"
    );
    let out = hook(
        &p,
        "user-prompt",
        json!({ "prompt": "and who does the deploys" }),
    );
    assert!(!out.contains("Renew the domain"), "told twice: {out}");
    hook(&p, "stop", json!({ "last_assistant_message": "You do." }));

    p.call_tool("forget_memory", json!({ "id": rule }));
    p.call_tool("update_reminder", json!({ "id": todo, "state": "done" }));
    let out = hook(
        &p,
        "user-prompt",
        json!({ "prompt": "so what is next for the site" }),
    );
    assert!(out.contains("## Corrections"), "{out}");
    assert!(
        out.contains("Deploys go out on Friday\\\" That memory was deleted."),
        "{out}"
    );
    assert!(out.contains("Renew the domain\\\" is done."), "{out}");
    let out = hook(
        &p,
        "user-prompt",
        json!({ "prompt": "fine, then the footer first" }),
    );
    assert!(!out.contains("## Corrections"), "told twice: {out}");
}

#[test]
fn a_reminder_can_be_stored_moved_and_cancelled_by_hand() {
    let mut p = McpProcess::spawn("reminder-tools");
    p.initialize();
    let bad = p.call_tool(
        "store_memory",
        json!({ "content": "Renew the domain", "memory_type": "semantic", "remind": {} }),
    );
    assert_eq!(bad["result"]["isError"], true, "{bad}");
    let id = answer(&p.call_tool(
        "store_memory",
        json!({
            "content": "Renew the domain", "memory_type": "semantic",
            "remind": { "due": "2031-01-31" }
        }),
    ))["id"]
        .clone();
    let moved = answer(&p.call_tool(
        "update_reminder",
        json!({ "id": id, "state": "moved", "remind": { "due": "2031-02-28" } }),
    ));
    assert_eq!(moved["reminder"]["reminder"]["state"], "moved");
    let due = moved["reminder"]["reminder"]["due"].as_str().unwrap();
    assert!(due.starts_with("2031-02-28T09:00:00"), "{due}");
    p.call_tool("update_reminder", json!({ "id": id, "state": "cancelled" }));
    let list = answer(&p.call_tool("list_reminders", json!({})));
    assert_eq!(list["reminders"], json!([]));
    let none = p.call_tool(
        "update_reminder",
        json!({ "id": "00000000-0000-0000-0000-000000000001", "state": "done" }),
    );
    assert_eq!(none["result"]["isError"], true, "{none}");
}

#[test]
fn a_suggestion_replaces_nothing_and_says_whose_word_it_is() {
    let mut mcp = McpProcess::spawn("fact-origin");
    mcp.initialize();
    let turn = json!({
        "user_message": "Our release notes are written by Marta every Friday.",
        "assistant_response": "You could let the release script write them.",
        "turn_id": 1,
    });
    mcp.call_tool("process_turn", turn);
    let turns = answer(&mcp.call_tool("get_unprocessed_turns", json!({})))["turns"].clone();
    let source = turns[0]["id"].as_str().expect("a stored turn").to_string();
    let said = turns[0]["time"].as_str().unwrap();
    let said = chrono::DateTime::parse_from_rfc3339(said).unwrap();
    let day = said.to_utc().format("%Y-%m-%d").to_string();
    let save = |mcp: &mut McpProcess, text: &str, by: &str, status: &str, old: Option<&str>| {
        let fact = json!({
            "content": text, "memory_type": "semantic", "source_turn_ids": [source],
            "said_by": by, "status": status, "replaces_id": old,
        });
        let saved = mcp.call_tool("save_facts", json!({ "facts": [fact] }));
        answer(&saved)["facts"][0].clone()
    };
    let look = |mcp: &mut McpProcess, saved: &Value| {
        answer(&mcp.call_tool("search_memories", json!({ "query": saved["id"] })))
    };

    let marta = "Marta writes the release notes";
    let stated = save(&mut mcp, marta, "user", "stated", None);
    let old = stated["id"].as_str().unwrap().to_string();
    let item = look(&mut mcp, &stated);
    assert_eq!(item["date"], day.as_str(), "the day it was said");
    assert!(item.get("note").is_none(), "the user said it: {item}");

    let script = "The assistant suggested that the release script writes the notes";
    let idea = save(&mut mcp, script, "assistant", "suggested", Some(&old));
    assert!(idea["replaced"].is_null(), "{idea}");
    assert!(idea["not_replaced"].is_string(), "{idea}");
    let note = look(&mut mcp, &idea)["note"].clone();
    assert!(note.as_str().unwrap().contains("assistant"), "{note}");

    let decided = save(
        &mut mcp,
        "Jonas writes the release notes",
        "user",
        "stated",
        Some(&old),
    );
    assert_eq!(decided["replaced"], old.as_str());
    let earlier = look(&mut mcp, &decided)["earlier"].clone();
    assert_eq!(earlier["content"], marta);
    assert_eq!(earlier["until"], day.as_str());
}

type Calls = std::sync::Arc<std::sync::Mutex<Vec<(String, Value)>>>;

/// A cloud that refuses to store "Refused", answers the rest, and keeps what
/// it was asked: (tool, arguments).
fn cloud_that_refuses() -> (u16, Calls) {
    use std::io::Read;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = std::sync::Arc::clone(&seen);
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut len = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap_or(0);
                }
            }
            let mut body = vec![0u8; len];
            let _ = reader.read_exact(&mut body);
            let req: Value = serde_json::from_slice(&body).unwrap_or_default();
            let refused = req["arguments"]["content"] == "Refused";
            let name = req["name"].as_str().unwrap_or_default().to_string();
            log.lock().unwrap().push((name, req["arguments"].clone()));
            let text = json!({ "stored": true, "memory_id": "cloud-id" }).to_string();
            let answer =
                json!({ "content": [{ "type": "text", "text": text }], "is_error": refused });
            let answer = answer.to_string();
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{answer}",
                answer.len(),
            );
        }
    });
    (port, seen)
}

#[test]
fn sync_carries_reminders_and_origin_and_tries_again_what_was_refused() {
    let mut p = McpProcess::spawn("sync");
    p.initialize();
    p.call_tool(
        "store_memory",
        json!({ "content": "Refused", "memory_type": "semantic" }),
    );
    p.call_tool(
        "store_memory",
        json!({
            "content": "A standing desk was suggested", "memory_type": "semantic",
            "said_by": "assistant", "status": "suggested",
            "date": "2026-02-02T10:00:00Z",
        }),
    );
    for (content, when) in [
        ("Rotate the key", "2.4 is out"),
        ("Water the plants", "back home"),
    ] {
        p.call_tool(
            "store_memory",
            json!({
                "content": content, "memory_type": "semantic",
                "remind": { "when": when, "moments": [format!("so, {when} at last")] },
            }),
        );
    }
    let list = answer(&p.call_tool("list_reminders", json!({})));
    let plants = list["reminders"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["content"] == "Water the plants")
        .unwrap()["id"]
        .clone();
    p.call_tool("update_reminder", json!({ "id": plants, "state": "done" }));

    let (port, seen) = cloud_that_refuses();
    let sync = || {
        let out = Command::new(binary_path())
            .args([
                "--data-dir",
                p.data_dir.to_str().unwrap(),
                "sync",
                "--to-cloud",
            ])
            .env("HOME", &p.data_dir)
            .env_remove("CLAUDE_CONFIG_DIR")
            .env("USERPROFILE", &p.data_dir)
            .env("MENTEDB_FORCE_HASH_EMBEDDINGS", "1")
            .env("MENTEDB_API_KEY", "test-key")
            .env("MENTEDB_API_URL", format!("http://127.0.0.1:{port}"))
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        std::mem::take(&mut *seen.lock().unwrap())
    };
    let calls = sync();
    let sent = |content: &str| {
        let found = calls.iter().find(|(_, a)| a["content"] == content);
        found
            .unwrap_or_else(|| panic!("{content} not in {calls:?}"))
            .1
            .clone()
    };
    let desk = sent("A standing desk was suggested");
    assert_eq!(
        (&desk["said_by"], &desk["status"]),
        (&json!("assistant"), &json!("suggested"))
    );
    assert_eq!(desk["date"], "2026-02-02T10:00:00Z");
    let key = sent("Rotate the key");
    assert_eq!(key["remind"]["when"], "2.4 is out");
    assert_eq!(key["remind"]["moments"], json!(["so, 2.4 is out at last"]));
    // The one that is done is closed there too, and only that one.
    let updates: Vec<&Value> = calls
        .iter()
        .filter(|(tool, _)| tool == "update_reminder")
        .map(|(_, a)| a)
        .collect();
    assert_eq!(updates, [&json!({ "id": "cloud-id", "state": "done" })]);

    // Only what was refused is sent again.
    let again = sync();
    assert_eq!(again.len(), 1, "{again:?}");
    assert_eq!(again[0].1["content"], "Refused");
    let refused = p.call_tool(
        "store_memory",
        json!({ "content": "x y z", "memory_type": "semantic", "date": "last week" }),
    );
    assert_eq!(refused["result"]["isError"], true, "{refused}");
}

#[test]
fn what_was_forgotten_does_not_come_back_by_itself() {
    let mut p = McpProcess::spawn("stays_forgotten");
    p.initialize();
    let turn = |p: &mut McpProcess, id: u64, user: &str, assistant: &str| {
        p.call_tool(
            "process_turn",
            json!({ "user_message": user, "assistant_response": assistant, "turn_id": id,
                "session_id": "a" }),
        );
    };
    let waiting = |p: &mut McpProcess| {
        let got = answer(&p.call_tool("get_unprocessed_turns", json!({})));
        got["turns"].as_array().unwrap().clone()
    };
    let save = |p: &mut McpProcess, facts: Value, turns: &[Value], touched: Value| {
        let ids: Vec<Value> = turns.iter().map(|t| t["id"].clone()).collect();
        let sent = json!({ "facts": facts, "processed_turn_ids": ids, "forgotten": touched });
        answer(&p.call_tool("save_facts", sent))
    };
    let found = |p: &mut McpProcess, text: &str| {
        let ask = json!({ "query": "three bantams", "limit": 20 });
        p.call_tool("search_memories", ask)
            .to_string()
            .contains(text)
    };

    turn(
        &mut p,
        1,
        "We keep three bantams in the orchard.",
        "Lovely.",
    );
    let told = waiting(&mut p);
    let fact = json!([{ "content": "The user keeps three bantams", "memory_type": "semantic",
        "source_turn_ids": [told[0]["id"]] }]);
    let saved = save(&mut p, fact, &told, json!([]));
    assert!(found(&mut p, "bantams in the orchard"));
    let id = saved["facts"][0]["id"].clone();
    p.call_tool("forget_memory", json!({ "id": id }));
    assert!(!found(&mut p, "bantams"));

    // The assistant brings it up: the turn says what to leave out, and is not
    // recalled once that is noted.
    turn(
        &mut p,
        2,
        "Any herb for the shade?",
        "Mint, your three bantams leave it alone.",
    );
    let echo = waiting(&mut p);
    let note = echo[0]["asked_to_forget"][0].clone();
    assert_eq!(note["text"], "The user keeps three bantams", "{echo:?}");
    let touch = |t: &Value, again: bool| json!([{ "id": note["id"], "turn_id": t["id"], "told_again": again }]);
    save(&mut p, json!([]), &echo, touch(&echo[0], false));
    assert!(!found(&mut p, "bantams leave it alone"));

    // Told again, it is like any other fact.
    turn(
        &mut p,
        3,
        "The three bantams are laying again.",
        "Good news.",
    );
    let again = waiting(&mut p);
    assert!(again[0]["asked_to_forget"][0].is_object(), "{again:?}");
    save(&mut p, json!([]), &again, touch(&again[0], true));
    turn(&mut p, 4, "The bantams need more grit.", "Noted.");
    let later = waiting(&mut p);
    assert!(
        later.iter().all(|t| t["asked_to_forget"].is_null()),
        "{later:?}"
    );
}
