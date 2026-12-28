#!/usr/bin/env node
// Every way to install MenteDB in Claude Code, and every pair of them: a real
// mentedb-mcp binary, a stand-in for Claude Code that runs the hooks the way it
// does, and a stand-in for the cloud. Clean homes, no account, no network.
//
//   node scripts/test-install.mjs <path to mentedb-mcp> [only tests matching this]
//   node scripts/test-install.mjs <path to mentedb-mcp> --survey   what happens, without judging it

import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import { spawn, spawnSync } from "node:child_process";

const windows = process.platform === "win32";
const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const named = path.resolve(process.argv[2]);
const source = windows && !fs.existsSync(named) ? `${named}.exe` : named;
const survey = process.argv.includes("--survey");
const only = !survey && process.argv[3];
const version = spawnSync(source, ["--version"], { encoding: "utf8" }).stdout.trim().split(" ").pop();
const exe = windows ? "mentedb-mcp.exe" : "mentedb-mcp";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const root = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), "mentedb install "));
const realHome = fs.realpathSync(os.homedir());
const read = (file) => JSON.parse(fs.readFileSync(file, "utf8"));
const write = (file, value) => {
  assert.ok(path.resolve(file).startsWith(root), `outside the test folder: ${file}`);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, typeof value === "string" ? value : JSON.stringify(value, null, 2));
};

// ---- a stand-in for the cloud ----------------------------------------------

const cloud = { calls: [], turns: [], valid: true, down: false };
const words = (s) => new Set(s.toLowerCase().match(/[a-z0-9]{4,}/g) || []);
const server = http.createServer((req, res) => {
  if (cloud.down) return req.socket.destroy();
  let body = "";
  req.on("data", (d) => (body += d));
  req.on("end", () => {
    const answer = (code, value) => res.writeHead(code, { "content-type": "application/json" }).end(JSON.stringify(value));
    const call = body ? JSON.parse(body) : {};
    cloud.calls.push({ url: req.url, name: call.name, body });
    if (req.url === "/auth/device/redeem") {
      const proof = createHash("sha256").update(call.code_verifier).digest("base64url");
      const ok = call.code === "one-time-code" && proof === cloud.challenge;
      cloud.challenge = null;
      return ok ? answer(200, { api_key: "mdb_invented" }) : answer(400, {});
    }
    if (!cloud.valid || req.headers.authorization !== "Bearer mdb_invented") return answer(401, {});
    if (req.url === "/auth/device/end") {
      cloud.valid = !cloud.endsKeys;
      return answer(200, { ended: cloud.endsKeys });
    }
    if (req.url === "/api/me") return answer(200, { email: "someone@example.com", plan: "free" });
    if (req.url === "/mcp") {
      assert.equal(call.method, "tools/list");
      const named = (name) => ({ name, title: name, description: "invented", inputSchema: { type: "object", properties: {} }, annotations: null });
      return answer(200, { jsonrpc: "2.0", id: call.id, result: { tools: ["process_turn", "store_memory", "only_in_the_cloud"].map(named) } });
    }
    const tool = (value) => answer(200, { content: [{ type: "text", text: JSON.stringify(value) }], is_error: false });
    const args = call.arguments || {};
    if (call.name === "process_turn") cloud.turns.push(`User: ${args.user_message}\nAssistant: ${args.assistant_response}`);
    if (call.name === "get_session_context") return tool({ profile: null, always: [] });
    if (call.name === "get_injection_context") {
      const asked = words(args.message || args.query);
      // The service keeps what each of the two said as a memory of its own.
      const halves = cloud.turns.flatMap((t) => t.split(/\n(?=Assistant: )/));
      const found = halves.filter((t) => [...words(t)].filter((w) => asked.has(w)).length > 1);
      return tool({ memories: found.map((content, i) => ({ id: `c${i}`, content, memory_type: "semantic", score: 1 })), pain: [] });
    }
    return tool({});
  });
});
const cloudUrl = await new Promise((r) => server.listen(0, "127.0.0.1", () => r(`http://127.0.0.1:${server.address().port}`)));

// ---- a computer --------------------------------------------------------------

// npx, without npm and the network: runs the program under test.
const bin = path.join(root, "bin");
write(path.join(bin, "npx"), `#!/bin/sh\necho "$@" >> "$HOME/npx-calls"\n[ -z "$NPX_DOWN" ] || exec sleep 40\nshift 2\nnpm_execpath=npx exec '${source.replaceAll("\\", "/")}' "$@"\n`);
fs.chmodSync(path.join(bin, "npx"), 0o755);
write(path.join(bin, "npx.cmd"), '@"C:\\Program Files\\Git\\bin\\bash.exe" "%~dp0npx" %*\r\n');
const bash = windows ? "C:\\Program Files\\Git\\bin\\bash.exe" : "/bin/sh";

const clean = Object.fromEntries(
  Object.entries(process.env).filter(([k]) => !/^(MENTEDB_|OPENAI_|ANTHROPIC_|CLAUDE|HF_|CODEX_|COPILOT_|CLINE_|DEVIN_|GROK_|XDG_|npm_|.*_proxy$)/i.test(k)),
);

let made = 0;
let failed = 0;
class Computer {
  constructor({ config, key, login } = {}) {
    this.home = path.join(root, `home ${++made}`);
    this.data = path.join(this.home, ".mentedb");
    this.config = path.join(this.home, config || ".claude");
    this.settings = path.join(this.config, "settings.json");
    // The copy that hooks run.
    this.program = path.join(this.data, "bin", exe);
    this.project = path.join(this.home, "work", "demo");
    this.outputs = [];
    fs.mkdirSync(this.project, { recursive: true });
    this.vars = config ? { CLAUDE_CONFIG_DIR: this.config } : {};
    if (key) this.vars.MENTEDB_API_KEY = "mdb_invented";
    if (login) this.login();
  }
  login() {
    write(path.join(this.data, "cloud.json"), { active_account: "a", accounts: { a: { api_key: "mdb_invented", cloud_url: cloudUrl } } });
  }
  env(extra = {}) {
    const env = {
      ...clean,
      HOME: this.home,
      USERPROFILE: this.home,
      APPDATA: path.join(this.home, "AppData", "Roaming"),
      PATH: `${bin}${path.delimiter}${process.env.PATH}`,
      MENTEDB_API_URL: cloudUrl,
      MENTEDB_NPM_REGISTRY: "http://127.0.0.1:1",
      HTTPS_PROXY: "http://127.0.0.1:1",
      MENTEDB_FORCE_HASH_EMBEDDINGS: "1",
      ...this.vars,
      ...extra,
    };
    // The one thing that must never happen here.
    assert.ok(env.HOME.startsWith(root) && env.HOME !== realHome);
    if (env.CLAUDE_CONFIG_DIR) assert.ok(env.CLAUDE_CONFIG_DIR.startsWith(root));
    return env;
  }
  start(program, args, { input = "", extra } = {}) {
    const began = performance.now();
    return new Promise((resolve, reject) => {
      const child = spawn(program, args, { env: this.env(extra), cwd: this.project });
      let out = "";
      let err = "";
      child.stdout.on("data", (d) => (out += d));
      child.stderr.on("data", (d) => (err += d));
      const limit = setTimeout(() => (child.kill("SIGKILL"), reject(new Error(`${args.join(" ")} did not finish\n${out}${err}`))), 120000);
      child.on("error", reject);
      child.on("close", (code) => (clearTimeout(limit), resolve({ code, out, err, ms: performance.now() - began })));
      child.stdin.on("error", () => {});
      child.stdin.end(input);
    });
  }
  // The way a person runs it, through npx.
  async cli(...args) {
    const r = await this.start(source, args, { extra: { npm_execpath: "npx" } });
    r.all = r.out + r.err;
    return r;
  }
  async ok(...args) {
    const r = await this.cli(...args);
    assert.equal(r.code, 0, `${args.join(" ")}\n${r.all}`);
    return r;
  }

  // What `/plugin install` leaves behind.
  plugin(name, { on = true, file = this.settings } = {}) {
    const id = `${name}@mentedb`;
    const from = path.join(repo, name === "mentedb" ? "plugin" : "plugin-local");
    const at = path.join(this.config, "plugins", "cache", "mentedb", name, "1");
    fs.cpSync(from, at, { recursive: true });
    if (name === "mentedb-local") {
      write(path.join(at, "launcher", "release.json"), { version, integrity: {} });
      const program = path.join(this.data, "bin", `mcp-${process.platform}-${process.arch}-${version}`, "package", "bin", exe);
      if (!fs.existsSync(program)) {
        fs.mkdirSync(path.dirname(program), { recursive: true });
        fs.copyFileSync(source, program);
        fs.chmodSync(program, 0o755);
      }
    }
    const records = path.join(this.config, "plugins", "installed_plugins.json");
    const installed = fs.existsSync(records) ? read(records) : { version: 2, plugins: {} };
    installed.plugins[id] = [{ scope: "user", installPath: at, version: "1" }];
    write(records, installed);
    const s = fs.existsSync(file) ? read(file) : {};
    s.enabledPlugins = { ...s.enabledPlugins, [id]: on };
    write(file, s);
  }

  // The hooks Claude Code would run: settings merged, the same handler in two
  // settings files once, a plugin's copy apart from them.
  hooks(event) {
    const files = [this.settings, path.join(this.project, ".claude", "settings.json"), path.join(this.project, ".claude", "settings.local.json")];
    const all = files.filter((f) => fs.existsSync(f)).flatMap((f) => {
      try {
        return [read(f)];
      } catch {
        return []; // Claude Code ignores a file it cannot read, too
      }
    });
    const found = new Map();
    const take = (from, root) => {
      for (const h of (from?.[event] || []).flatMap((g) => g.hooks)) found.set(`${root}${h.command}${h.args}`, { ...h, root });
    };
    for (const s of all) take(s.hooks, "");
    const plugins = Object.assign({}, ...all.map((s) => s.enabledPlugins));
    const records = path.join(this.config, "plugins", "installed_plugins.json");
    for (const [id, on] of Object.entries(plugins)) {
      const at = on && fs.existsSync(records) && read(records).plugins[id]?.[0].installPath;
      if (at) take(read(path.join(at, "hooks", "hooks.json")).hooks, at);
    }
    return [...found.values()];
  }
  async fire(event, payload, extra = {}) {
    const input = JSON.stringify({ session_id: "s", cwd: this.project, hook_event_name: event, ...payload });
    const runs = this.hooks(event).map((h) => {
      const vars = { CLAUDE_PROJECT_DIR: this.project, ...(h.root && { CLAUDE_PLUGIN_ROOT: h.root }), ...extra };
      const resolved = (s) => s.replaceAll("${CLAUDE_PLUGIN_ROOT}", h.root);
      return h.args
        ? this.start(h.command === "node" ? process.execPath : h.command, h.args.map(resolved), { input, extra: vars })
        : this.start(bash, ["-c", resolved(h.command)], { input, extra: vars });
    });
    const results = await Promise.all(runs);
    for (const r of results) {
      assert.equal(r.code, 0, `${event}: ${r.err}`);
      this.outputs.push(r.out);
    }
    return results.filter((r) => r.out.trim());
  }
  // The memory tools as Claude Code starts them for the plugin.
  tools() {
    const at = path.join(this.config, "plugins", "cache", "mentedb", "mentedb", "1");
    const { command, args } = read(path.join(at, ".mcp.json")).mcpServers.mentedb;
    assert.equal(command, "node");
    const child = spawn(process.execPath, args.map((a) => a.replaceAll("${CLAUDE_PLUGIN_ROOT}", at)), {
      env: this.env({ CLAUDE_PLUGIN_ROOT: at }),
      cwd: this.project,
    });
    const told = [];
    let rest = "";
    child.stdout.on("data", (d) => {
      const lines = (rest + d).split("\n");
      rest = lines.pop();
      told.push(...lines.filter(Boolean).map((l) => JSON.parse(l)));
    });
    child.stdin.on("error", () => {});
    let id = 0;
    const send = (m) => child.stdin.write(`${JSON.stringify({ jsonrpc: "2.0", ...m })}\n`);
    const ask = async (method, params = {}) => {
      const mine = ++id;
      send({ id: mine, method, params });
      await until(() => told.some((m) => m.id === mine), `${method} has no answer`);
      return told.find((m) => m.id === mine).result;
    };
    return {
      told,
      open: async () => {
        const hello = await ask("initialize", { protocolVersion: "2025-03-26", capabilities: {}, clientInfo: { name: "test", version: "1" } });
        send({ method: "notifications/initialized" });
        return hello;
      },
      names: async () => (await ask("tools/list")).tools.map((t) => t.name),
      call: (name, args = {}) => ask("tools/call", { name, arguments: args }),
      close: () => (child.stdin.end(), child.kill()),
    };
  }
  // /mentedb:login, as the plugin's command file has it.
  async signIn() {
    const at = path.join(this.config, "plugins", "cache", "mentedb", "mentedb", "1");
    const [, line] = /^!`(.+)`$/m.exec(fs.readFileSync(path.join(at, "commands", "login.md"), "utf8"));
    const r = await this.start(bash, ["-c", line.replaceAll("${CLAUDE_PLUGIN_ROOT}", at.replaceAll("\\", "/"))]);
    assert.equal(r.code, 0, r.err);
    return { ...r, link: /https?:\/\/\S+\/auth\/device\S+/.exec(r.out)?.[0] };
  }
  // What the person sees of a set of hooks.
  static said(results) {
    return results.flatMap((r) => {
      try {
        return JSON.parse(r.out).systemMessage || [];
      } catch {
        return [];
      }
    });
  }
  async session(id, source = "startup") {
    return this.fire("SessionStart", { session_id: id, source });
  }
  async turn(id, prompt, reply) {
    const asked = await this.fire("UserPromptSubmit", { session_id: id, prompt });
    await this.fire("Stop", { session_id: id, last_assistant_message: reply });
    return asked;
  }
  get daemon() {
    try {
      return read(path.join(this.database || this.data, "daemon.json"));
    } catch {
      return null;
    }
  }
  async local() {
    const i = this.daemon;
    if (!i) return [];
    const ask = async (route) =>
      (await fetch(`http://127.0.0.1:${i.port}${route}`, { method: "POST", headers: { "x-mentedb-token": i.token, "content-type": "application/json" }, body: "{}" })).json();
    await ask("/v1/flush");
    return (await ask("/v1/export")).memories.map((m) => m.content);
  }

  // Tell it something, end the session, ask in the next one. How often it was
  // stored where, and how often it came back.
  async remembers(tag = `heron${made}`) {
    const id = `${tag}-${Math.random().toString(36).slice(2, 8)}`;
    cloud.turns = [];
    const first = await this.session(`${id}-a`);
    await this.turn(`${id}-a`, `The lighthouse keeper of our village is called ${tag}.`, `Noted, the keeper is ${tag}.`);
    let kept = [];
    for (let i = 0; i < 40 && !kept.length; i++) {
      kept = (await this.local().catch(() => [])).filter((m) => m.includes(`keeper is ${tag}`));
      if (cloud.turns.length) break;
      if (!kept.length) await sleep(100);
    }
    const second = await this.session(`${id}-b`);
    const asked = await this.fire("UserPromptSubmit", { session_id: `${id}-b`, prompt: "What is the lighthouse keeper of our village called?" });
    kept = (await this.local().catch(() => [])).filter((m) => m.includes(`keeper is ${tag}`));
    return {
      local: kept.length,
      cloud: cloud.turns.filter((t) => t.includes(tag)).length,
      // How often the same sentence reached the assistant. One of two memories
      // may bring the question and the other one the reply.
      recalled: Math.max(...[`village is called ${tag}.`, `keeper is ${tag}.`].map((said) => asked.map((r) => r.out).join("\n").split(said).length - 1)),
      first: Computer.said(first),
      second: Computer.said(second),
    };
  }
  async off() {
    // With two folders of memories there are two of them.
    for (const folder of new Set([this.data, this.database || this.data])) {
      try {
        process.kill(read(path.join(folder, "daemon.json")).pid, "SIGTERM");
      } catch {}
    }
  }
}

const machines = [];
const computer = (options) => {
  const c = new Computer(options);
  machines.push(c);
  return c;
};
const ways = {
  "setup cloud": (c) => c.ok("setup", "claude-code"),
  "setup local": (c) => c.ok("setup", "claude-code", "--local"),
  "cloud plugin": (c) => c.plugin("mentedb"),
  "local plugin": (c) => c.plugin("mentedb-local"),
};

// ---- the program that is kept for the hooks ---------------------------------------

// In place and in use, as after the first session of this version.
async function kept(c, way) {
  await ways[way](c);
  await c.session("the first one");
  fs.rmSync(path.join(c.home, "npx-calls"), { force: true });
  assert.equal(versionOf(c.program), version);
}
// Hooks as an earlier version wrote them. Returns what this one makes of them.
async function throughNpx(c) {
  await ways["setup cloud"](c);
  const s = read(c.settings);
  for (const h of Object.values(s.hooks).flat().flatMap((g) => g.hooks)) h.command = h.command.replace(/^.* hook /, "npx -y mentedb-mcp@latest hook ");
  const now = read(c.settings);
  write(c.settings, s);
  fs.rmSync(c.data, { recursive: true });
  c.login();
  assert.ok(ours(c).every((x) => x.startsWith("npx ")));
  return now;
}
const versionOf = (program) => (spawnSync(program, ["--version"], { encoding: "utf8" }).stdout || "").trim().split(" ").pop();
const looked = (c) => path.join(path.dirname(c.program), "mentedb-mcp.looked");
const ago = (file, hours) => fs.utimesSync(file, Date.now() / 1000 - hours * 3600, Date.now() / 1000 - hours * 3600);
const npxCalls = (c) => (fs.existsSync(path.join(c.home, "npx-calls")) ? text(path.join(c.home, "npx-calls")).split("\n").filter(Boolean) : []);
async function until(what, note) {
  for (let i = 0; i < 200; i++) {
    try {
      if (what()) return;
    } catch {}
    await sleep(100);
  }
  assert.fail(`waited 20 seconds: ${note}`);
}
// Another version: says so, and works like the one under test.
function stubAt(program, says) {
  const part = path.join(path.dirname(path.dirname(program)), "stub");
  fs.mkdirSync(path.dirname(program), { recursive: true });
  write(part, `#!/bin/sh\n[ "$1" = --version ] && { echo mentedb-mcp ${says}; exit; }\nexec '${source}' "$@"\n`);
  fs.chmodSync(part, 0o755);
  fs.renameSync(part, program);
}
const stub = (c, says) => stubAt(c.program, says);
const damages = {
  "missing": (p) => fs.rmSync(p),
  "the folder missing": (p) => fs.rmSync(path.dirname(p), { recursive: true }),
  "half written": (p) => {
    const half = fs.readFileSync(source).subarray(0, 3_000_000);
    fs.rmSync(p);
    fs.writeFileSync(p, half, { mode: 0o755 });
  },
  "not executable": (p) => fs.chmodSync(p, 0o644),
};

// ---- what has to be true ---------------------------------------------------------

const CLOUD = "npx -y mentedb-mcp@latest hook stop";
const once = (r, where, note = "") =>
  assert.deepEqual([r.local, r.cloud, r.recalled], where === "local" ? [1, 0, 1] : [0, 1, 1], `not once in ${where} ${note}`);
const nothing = (r, note) => assert.deepEqual([r.local, r.cloud, r.recalled], [0, 0, 0], note);
const commands = (c, file = c.settings) =>
  fs.existsSync(file) ? Object.values(read(file).hooks || {}).flat().flatMap((g) => g.hooks.map((h) => h.command)) : [];
const ours = (c) => commands(c).filter((x) => x.includes("mentedb-mcp"));
const text = (file) => fs.readFileSync(file, "utf8");
// Both are on: each keeps it once, and it is told once.
const inBoth = (r, note = "") => assert.deepEqual([r.local, r.cloud, r.recalled], [1, 1, 1], `not once in both ${note}`);
const PAIRS = [["setup local", "cloud plugin"], ["local plugin", "cloud plugin"], ["cloud plugin", "setup local"], ["setup cloud", "local plugin"]];
const kinds = (way) => (way.includes("local") ? "local" : "cloud");

const checks = {
  async "every way and every pair: a message is stored and recalled once"() {
    const names = Object.keys(ways);
    const rows = [...names.map((n) => [n]), ...names.flatMap((a) => names.map((b) => [a, b]))];
    for (const row of rows) {
      const c = computer({ login: true });
      for (const way of row) await ways[way](c);
      const r = await c.remembers();
      // Setup after setup moves the hooks, setup next to a plugin adds to it.
      const on = new Set(c.hooks("Stop").map((h) => (h.root ? h.root.includes("mentedb-local") : h.command.includes("--local")) ? "local" : "cloud"));
      if (on.size === 2) inBoth(r, row.join(" then "));
      else once(r, [...on][0], row.join(" then "));
      assert.ok(r.first.length <= 1 && r.second.length === 0, `${row}: said ${JSON.stringify([r.first, r.second])}`);
      await c.off();
    }
  },

  async "both on: both go on working, and nobody is asked anything"() {
    for (const row of PAIRS) {
      const c = computer({ login: true });
      for (const way of row) await ways[way](c);
      const r = await c.remembers();
      inBoth(r, row);
      assert.deepEqual([r.first, r.second], [[], []], row);
      const d = await c.ok("doctor");
      assert.match(d.all, /both on.*both keep your memories.*healthy/s);
      await c.off();
    }
  },

  async "an account that works goes on working when local memory is found next to it, and the other way round"() {
    for (const [first, second] of PAIRS) {
      const c = computer({ login: true });
      await ways[first](c);
      once(await c.remembers(`gull${made}`), kinds(first), first);
      await ways[second](c);
      const r = await c.remembers(`crane${made}`);
      inBoth(r, `${first}, later ${second}`);
      await c.off();
    }
  },

  async "both on and nobody signed in: kept here once, without a word about signing in"() {
    for (const row of PAIRS) {
      const c = computer();
      for (const way of row) await ways[way](c);
      const r = await c.remembers();
      once(r, "local", row);
      assert.deepEqual([r.first, r.second], [[], []], row);
      await c.off();
    }
  },

  async "use local and use cloud leave one, and can be changed again"() {
    for (const row of [["setup local", "cloud plugin"], ["local plugin", "cloud plugin"], ["cloud plugin", "setup local"], ["setup cloud", "local plugin"]]) {
      const c = computer({ login: true });
      for (const way of row) await ways[way](c);
      for (const want of ["cloud", "local", "cloud"]) {
        const was = commands(c).some((x) => x.includes("--local") === (want === "cloud"));
        const { all } = await c.ok("use", want);
        if (was) assert.match(all, /Took out the hooks|now it uses/, `${row} use ${want} does not say what it changed`);
        const r = await c.remembers(`${want}bird${made}${Math.random().toString(36).slice(2, 5)}`);
        once(r, want, `${row} use ${want}`);
        assert.deepEqual(r.first, [], `${row} use ${want}`);
        const d = await c.ok("doctor");
        assert.match(d.all, /healthy/);
      }
      await c.off();
    }
  },

  async "use cloud after weeks of local memory offers to send them, and sends nothing"() {
    const c = computer({ login: true });
    await ways["setup local"](c);
    await c.remembers();
    cloud.turns = [];
    cloud.calls = [];
    const r = await c.ok("use", "cloud");
    assert.match(r.all, /stay here and are not in your account.*sync --to-cloud/s);
    await c.session("after");
    assert.deepEqual(cloud.turns, []);
    assert.deepEqual(cloud.calls.filter((x) => x.body.includes("lighthouse")), []);
    const none = computer({ login: true });
    assert.doesNotMatch((await none.ok("use", "cloud")).all, /sync/);
  },

  async "use cloud needs an account"() {
    const c = computer();
    await ways["setup local"](c);
    const before = text(c.settings);
    const r = await c.cli("use", "cloud");
    assert.equal(r.code, 1);
    assert.match(r.all, /not signed in.*login/s);
    assert.equal(text(c.settings), before);
  },

  async "a choice holds where the other one cannot be switched off"() {
    const c = computer({ login: true });
    await ways["setup cloud"](c);
    c.plugin("mentedb-local", { file: path.join(c.project, ".claude", "settings.json") });
    inBoth(await c.remembers(), "plugin of the project");
    c.plugin("mentedb-local");
    await c.ok("use", "cloud");
    // The project still has it on, which counts more than the person's file.
    const r = await c.remembers(`dove${made}`);
    once(r, "cloud", "only the project has it now");
    assert.deepEqual(r.first, []);
    const mine = `MINE=1 ${CLOUD}`;
    const d = computer({ login: true });
    write(d.settings, { hooks: { Stop: [{ hooks: [{ type: "command", command: mine }] }] } });
    await ways["setup local"](d);
    await d.ok("use", "cloud");
    assert.ok(commands(d).includes(mine));
    assert.ok(!commands(d).some((x) => x.includes("--local")));
  },

  async "a choice ends with the install it was for"() {
    const c = computer({ login: true });
    await ways["setup local"](c);
    await ways["cloud plugin"](c);
    await c.ok("use", "cloud");
    c.plugin("mentedb", { on: false });
    await ways["setup local"](c);
    await c.session("between");
    await ways["cloud plugin"](c);
    const r = await c.remembers();
    inBoth(r);
    assert.deepEqual(r.first, []);
  },

  async "hooks of an earlier setup go when the plugin does the job, and only those"() {
    for (const kind of ["cloud", "local"]) {
      const c = computer({ login: true });
      const stranger = { type: "command", command: "cd ~/src/mentedb-mcp && ./lint hook stop" };
      const mine = { type: "command", command: "true" };
      write(c.settings, { model: "opus", hooks: { Stop: [{ hooks: [mine] }], PreToolUse: [{ matcher: "Write", hooks: [stranger] }] }, env: { A: "1" } });
      const original = text(c.settings);
      await ways[`setup ${kind}`](c);
      c.plugin(kind === "local" ? "mentedb-local" : "mentedb");
      const before = text(c.settings);
      const d = await c.cli("doctor");
      assert.equal(d.code, 1);
      assert.match(d.all, /earlier setup.*doctor --fix/s);
      const said = Computer.said(await c.session("x"));
      assert.equal(said.length, 1);
      assert.match(said[0], /took out the hooks of an earlier setup/);
      assert.ok(!said[0].includes("\n"));
      const after = read(c.settings);
      delete after.enabledPlugins;
      assert.deepEqual(after, JSON.parse(original));
      assert.equal(text(`${c.settings}.mentedb-backup`), before);
      assert.deepEqual(Computer.said(await c.session("y")), []);
      assert.match((await c.ok("doctor")).all, /healthy/);
      await c.off();
    }
  },

  async "setup adds nothing where a plugin does the job"() {
    for (const [plugin, args, says] of [
      ["mentedb", [], /plugin mentedb does this/],
      ["mentedb-local", ["--local"], /plugin mentedb-local does this/],
      ["mentedb-local", [], /stays that way.*use cloud/s],
    ]) {
      const c = computer({ login: true });
      c.plugin(plugin);
      const before = text(c.settings);
      const r = await c.ok("setup", "claude-code", ...args);
      assert.match(r.all, says);
      assert.equal(text(c.settings), before, `${plugin} ${args}`);
    }
  },

  async "doctor --fix does the same repair"() {
    const c = computer({ login: true });
    await ways["setup cloud"](c);
    await ways["cloud plugin"](c);
    const r = await c.ok("doctor", "--fix");
    assert.match(r.all, /Took out the hooks.*healthy/s);
    assert.deepEqual(ours(c), []);
    assert.match((await c.ok("doctor", "--fix")).all, /Nothing to repair/);
  },

  async "what a person wrote or changed is never touched"() {
    const own = {
      Stop: [{ hooks: [{ type: "command", command: `MENTEDB_HOOK_RECALL_BUDGET_MS=3000 ${CLOUD}` }] }],
      PreToolUse: [{ matcher: "Write", hooks: [{ type: "command", command: "npx -y mentedb-mcp@latest hook pre-tool-use", timeout: 30 }] }],
      PostToolUse: [{ hooks: [{ type: "command", command: "cd ~/src/mentedb-mcp && ./lint hook run" }] }],
    };
    const has = (c, when) => {
      const now = read(c.settings).hooks;
      for (const [event, [group]] of Object.entries(own)) {
        assert.ok((now[event] || []).some((g) => JSON.stringify(g) === JSON.stringify(group)), `${event} after ${when}`);
      }
    };
    const c = computer({ login: true });
    write(c.settings, { hooks: own });
    for (const step of [["setup", "claude-code"], ["update", "claude-code"], ["setup", "claude-code", "--local"], ["use", "cloud"], ["use", "local"], ["doctor", "--fix"]]) {
      await c.cli(...step);
      has(c, step.join(" "));
    }
    for (const kind of ["mentedb", "mentedb-local"]) {
      c.plugin(kind);
      await c.session(kind);
      has(c, kind);
    }
    await c.ok("uninstall", "claude-code");
    assert.ok(commands(c).includes(own.PostToolUse[0].hooks[0].command));
  },

  async "a settings file that cannot be read is left alone, and said"() {
    const broken = '{ "model": "opus", }';
    for (const step of [["setup", "claude-code"], ["setup", "claude-code", "--local"], ["use", "local"], ["uninstall", "claude-code"], ["doctor"], ["doctor", "--fix"]]) {
      const c = computer({ login: true });
      write(c.settings, broken);
      const r = await c.cli(...step);
      assert.equal(r.code, 1, step.join(" "));
      assert.match(r.all, /settings\.json/);
      assert.equal(text(c.settings), broken);
      assert.ok(!fs.existsSync(`${c.settings}.mentedb-backup`));
    }
  },

  async "sessions that start at the same moment do not damage the file"() {
    for (let round = 0; round < 4; round++) {
      const c = computer({ login: true });
      write(c.settings, { model: "opus" });
      await ways["setup cloud"](c);
      await ways["cloud plugin"](c);
      const before = text(c.settings);
      const all = (await Promise.all([1, 2, 3, 4, 5, 6].map((n) => c.session(`s${n}`)))).flat();
      assert.equal(Computer.said(all).length, 1);
      assert.deepEqual(ours(c), []);
      assert.equal(read(c.settings).model, "opus");
      assert.equal(text(`${c.settings}.mentedb-backup`), before);
      const left = fs.readdirSync(c.config).filter((f) => !["settings.json", "settings.json.mentedb-backup", "plugins"].includes(f));
      assert.deepEqual(left, []);
    }
  },

  async "each folder is looked at by itself"() {
    const c = computer({ login: true, config: ".claude-work" });
    const home = path.join(c.home, ".claude", "settings.json");
    write(home, { model: "opus" });
    write(c.settings, {});
    await ways["setup cloud"](c);
    await ways["cloud plugin"](c);
    const before = text(home);
    await c.session("x");
    assert.deepEqual(ours(c), []);
    assert.equal(text(home), before, "the plugin is not in that folder");
    assert.equal(commands(c, home).length, 7);
  },

  async "a plugin that is switched off or not installed does not count"() {
    const c = computer({ login: true });
    await ways["setup cloud"](c);
    c.plugin("mentedb-local", { on: false });
    c.plugin("mentedb", { on: false });
    const before = text(c.settings);
    once(await c.remembers(), "cloud");
    assert.equal(text(c.settings), before);
    write(c.settings, { ...read(c.settings), enabledPlugins: { "mentedb-local@mentedb": true } });
    write(path.join(c.config, "plugins", "installed_plugins.json"), { version: 2, plugins: {} });
    once(await c.remembers(`wren${made}`), "cloud", "not installed");
  },

  async "a folder that setup was told to use stays the one"() {
    const c = computer({ login: true });
    const other = path.join(c.home, "my memories");
    await c.ok("setup", "claude-code", "--local", "--data-dir", other);
    const again = await c.ok("setup", "claude-code", "--local");
    assert.match(again.all, /Memories stay in .*my memories/);
    assert.ok(ours(c).every((x) => x.includes("my memories")));
    c.plugin("mentedb-local");
    const before = text(c.settings);
    // The plugin keeps its own folder, and neither stops the other.
    assert.deepEqual(Computer.said(await c.session("x")), []);
    assert.equal(text(c.settings), before);
    c.database = other;
    once(await c.remembers(), "local");
  },

  async "nobody signed in: said to the person, and kept for the account"() {
    for (const way of ["setup cloud", "cloud plugin"]) {
      const c = computer();
      await ways[way](c);
      const r = await c.remembers(`puffin${made}`);
      nothing(r, way);
      assert.equal(r.first.length, 1);
      assert.match(r.first[0], way === "cloud plugin" ? /sign in: type \/mentedb:login/ : /sign in: npx mentedb-mcp@latest login/);
      assert.deepEqual(r.second, []);
      assert.ok(!fs.existsSync(path.join(c.data, "records.db")), "it went into a database here");
      const d = await c.cli("doctor");
      assert.equal(d.code, 1);
      assert.match(d.all, /Nobody is signed in.*login/s);
      c.login();
      cloud.turns = [];
      await c.session("later");
      await c.turn("later", "The harbour bell rings at seven.", "Noted, at seven.");
      assert.equal(cloud.turns.filter((t) => t.includes(`puffin${made}`)).length, 1, "it did not arrive, or twice");
      assert.match((await c.ok("doctor")).all, /healthy/);
    }
  },

  async "nobody signed in, with memories here: kept with those, and said once"() {
    const c = computer();
    await ways["setup local"](c);
    await c.remembers();
    await c.ok("uninstall", "claude-code");
    await ways["cloud plugin"](c);
    const r = await c.remembers(`tern${made}`);
    once(r, "local");
    assert.equal(r.first.length, 1);
    assert.match(r.first[0], /kept on this computer.*login.*use local/s);
    assert.deepEqual(r.second, []);
  },

  async "who then chooses this computer finds what was said before"() {
    const c = computer();
    await ways["cloud plugin"](c);
    nothing(await c.remembers(`plover${made}`));
    await c.ok("use", "local");
    await c.session("later");
    await c.turn("later", "The harbour bell rings at seven.", "Noted, at seven.");
    for (let i = 0; i < 40 && !(await c.local()).some((m) => m.includes(`plover${made}`)); i++) await sleep(100);
    assert.ok((await c.local()).some((m) => m.includes(`plover${made}`)));
  },

  async "setup without a name looks first, and changes nothing by itself in a pipe"() {
    // Whatever this computer has must not be found.
    const extra = { PATH: windows ? process.env.PATH : `${bin}:/usr/bin:/bin` };
    const run = async (c, ...args) => {
      const r = await c.start(source, args, { extra: { npm_execpath: "npx", ...extra } });
      return { ...r, all: r.out + r.err };
    };
    const none = computer();
    let r = await run(none, "setup");
    assert.equal(r.code, 1);
    for (const name of ["claude-code", "cursor", "codex", "zed"]) assert.match(r.all, new RegExp(name));
    const c = computer({ login: true });
    write(c.settings, {});
    write(path.join(c.home, ".cursor", "mcp.json"), {});
    const before = [text(c.settings), text(path.join(c.home, ".cursor", "mcp.json"))];
    r = await run(c, "setup");
    assert.equal(r.code, 2);
    assert.match(r.all, /setup claude-code .*\n.*setup cursor .*\n[^]*Nothing was changed/);
    assert.deepEqual([text(c.settings), text(path.join(c.home, ".cursor", "mcp.json"))], before);
    await c.ok("setup", "cursor");
    r = await run(c, "setup");
    assert.match(r.all, /setup cursor .*set up already, cloud memory/);
    r = await run(c, "update");
    assert.equal(r.code, 0, r.all);
    assert.deepEqual(ours(c), [], "update set up a tool that was not");
  },

  async "setup without a name asks in a terminal"() {
    if (windows || spawnSync("python3", ["--version"]).status !== 0) return "no terminal here";
    const answer = async (c, line, ...args) => {
      const play = [
        "import os,pty,sys,time",
        "pid,fd=pty.fork()",
        "if pid==0: os.execv(sys.argv[2],sys.argv[2:])",
        "out=b''; sent=False",
        "while True:",
        "  try: d=os.read(fd,4096)",
        "  except OSError: break",
        "  if not d: break",
        "  out+=d",
        "  if not sent and b'changes nothing: ' in out or not sent and b'[y/N]' in out: os.write(fd,sys.argv[1].encode()); sent=True",
        "sys.stdout.buffer.write(out); sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid,0)[1]))",
      ].join("\n");
      return c.start("python3", ["-c", play, line, source, ...args], { extra: { PATH: `${bin}:/usr/bin:/bin`, npm_execpath: "npx" } });
    };
    const c = computer({ login: true });
    write(c.settings, {});
    let r = await answer(c, "", "setup");
    assert.equal(r.code, 0, r.out + r.err);
    assert.match(r.out, /Found Claude Code on this computer/);
    assert.equal(ours(c).length, 7);
    const cursor = path.join(c.home, ".cursor", "mcp.json");
    write(cursor, {});
    r = await answer(c, "\n", "setup");
    assert.match(r.out, /1 +Claude Code +set up already, cloud memory[^]*2 +Cursor[^]*Nothing was changed/);
    assert.deepEqual(read(cursor), {});
    r = await answer(c, "2\n", "setup");
    assert.equal(r.code, 0, r.out + r.err);
    assert.ok(read(cursor).mcpServers.mentedb);
    const l = computer({ login: true });
    await ways["setup local"](l);
    r = await answer(l, "\n", "sync");
    assert.match(r.out, /Nothing was sent/);
  },

  async "sync after local setup sends nothing by itself"() {
    const c = computer({ login: true });
    await ways["setup local"](c);
    await c.remembers();
    cloud.calls = [];
    const r = await c.cli("sync");
    assert.equal(r.code, 1);
    assert.match(r.all, /npx mentedb-mcp@latest sync --to-cloud/);
    assert.deepEqual(cloud.calls, []);
  },

  async "an entry added by hand to another tool stays as it is"() {
    const hosted = { mcpServers: { mentedb: { url: "https://api.mentedb.com/mcp", headers: { Authorization: "Bearer x" } }, other: { command: "x" } } };
    const foreign = { mcpServers: { mentedb: { command: "/opt/thing", args: ["--serve"] } } };
    for (const [entry, code] of [[hosted, 0], [foreign, 1]]) {
      const c = computer({ login: true });
      const file = path.join(c.home, ".cursor", "mcp.json");
      write(file, entry);
      const before = text(file);
      assert.equal((await c.cli("setup", "cursor")).code, code);
      const r = await c.cli("setup", "cursor", "--local");
      assert.equal(r.code, 1);
      assert.match(r.all, /added by hand.*Nothing was changed/s);
      await c.cli("update", "cursor");
      await c.cli("doctor", "--fix");
      await c.cli("uninstall", "cursor");
      assert.equal(text(file), before);
    }
    const c = computer({ login: true });
    const toml = '[mcp_servers.mentedb]\nurl = "https://api.mentedb.com/mcp"\n';
    write(path.join(c.home, ".codex", "config.toml"), toml);
    await c.cli("setup", "codex", "--local");
    await c.cli("uninstall", "codex");
    assert.equal(text(path.join(c.home, ".codex", "config.toml")), toml);
  },

  async "another tool changes sides without a trace of the other"() {
    const c = computer({ login: true });
    const file = path.join(c.home, ".cursor", "mcp.json");
    write(file, { mcpServers: { other: { command: "x" } } });
    await c.ok("setup", "cursor");
    await c.ok("use", "local", "cursor");
    assert.ok(read(file).mcpServers.mentedb.args.includes("--local"));
    assert.match((await c.ok("setup", "cursor")).all, /stays that way.*use cloud cursor/s);
    assert.ok(read(file).mcpServers.mentedb.args.includes("--local"));
    await c.ok("use", "cloud", "cursor");
    assert.ok(!JSON.stringify(read(file)).includes("--local"));
    assert.deepEqual(read(file).mcpServers.other, { command: "x" });
  },

  async "a program that is gone is found and put back"() {
    const c = computer({ login: true });
    await ways["setup local"](c);
    await c.off();
    const gone = path.join(c.data, "bin", "mcp-old", "package", "bin", "mentedb-mcp");
    const now = path.join(c.data, "bin", fs.readdirSync(path.join(c.data, "bin"))[0], "package", "bin", exe);
    // Setup writes forward slashes on every system.
    const slashes = (p) => (windows ? p.replaceAll("\\", "/") : p);
    write(c.settings, text(c.settings).replaceAll(slashes(now), slashes(gone)));
    assert.ok(ours(c).every((x) => x.includes("mcp-old")), "the test changed nothing");
    const d = await c.cli("doctor");
    assert.equal(d.code, 1);
    assert.match(d.all, /does not exist.*doctor --fix/s);
    await c.ok("doctor", "--fix");
    once(await c.remembers(), "local");
  },

  async "a missing hook is found and put back, at the memory it was for"() {
    for (const kind of ["cloud", "local"]) {
      const c = computer({ login: true });
      await ways[`setup ${kind}`](c);
      const s = read(c.settings);
      delete s.hooks.Stop;
      write(c.settings, s);
      const d = await c.cli("doctor");
      assert.equal(d.code, 1);
      assert.match(d.all, /Stop missing.*doctor --fix/s);
      await c.ok("doctor", "--fix");
      once(await c.remembers(), kind);
    }
  },

  async "doctor says it when nothing is set up, and what is"() {
    const none = await computer({ login: true }).cli("doctor");
    assert.equal(none.code, 1);
    assert.match(none.all, /not set up in any tool.*setup/s);
    for (const [way, says] of Object.entries({
      "setup cloud": /cloud memory, all 7 registered/,
      "setup local": /local memory, all 7 registered/,
      "cloud plugin": /cloud memory from the plugin mentedb in/,
      "local plugin": /local memory from the plugin mentedb-local in/,
    })) {
      const c = computer({ login: true });
      await ways[way](c);
      if (way === "local plugin") await c.session("x");
      const r = await c.ok("doctor");
      assert.match(r.all, says);
      assert.match(r.all, /healthy/);
    }
    cloud.valid = false;
    try {
      const c = computer({ login: true });
      await ways["cloud plugin"](c);
      const r = await c.cli("doctor");
      assert.equal(r.code, 1);
      assert.match(r.all, /no longer valid.*login/s);
    } finally {
      cloud.valid = true;
    }
  },

  async "without a network a hook is quick and the turn is sent later"() {
    for (const way of windows ? ["cloud plugin"] : ["setup cloud", "cloud plugin"]) {
      const c = computer({ login: true });
      await ways[way](c);
      await c.session("online");
      cloud.turns = [];
      cloud.down = true;
      c.vars.NPX_DOWN = "1";
      const began = performance.now();
      await c.session("offline");
      await c.turn("offline", "The mill by the river is called Osprey.", "Noted, Osprey.");
      const took = performance.now() - began;
      assert.ok(took < 7000, `${way}: ${Math.round(took)} ms`);
      const calls = fs.existsSync(path.join(c.home, "npx-calls")) ? text(path.join(c.home, "npx-calls")) : "";
      const first = way === "cloud plugin" ? 1 : 0;
      assert.equal(calls.split(" hook ").length - 1, first, `${way}: a hook went through npx\n${calls}`);
      cloud.down = false;
      await c.session("online again");
      await c.turn("online again", "The harbour bell rings at seven.", "Noted, at seven.");
      assert.equal(cloud.turns.filter((t) => t.includes("Osprey")).length, 1, way);
    }
  },

  async "the very first session without a network says so and is not held up"() {
    if (windows) return "npx is a script there, and stopping it does not stop what it started";
    const c = computer({ login: true });
    c.plugin("mentedb");
    c.vars.NPX_DOWN = "1";
    const began = performance.now();
    const said = Computer.said(await c.session("x"));
    assert.ok(performance.now() - began < 25000);
    assert.equal(said.length, 1);
    assert.match(said[0], /could not be downloaded.*keeps trying/s);
    delete c.vars.NPX_DOWN;
    once(await c.remembers(), "cloud");
  },

  async "one sign in from inside a session is all the cloud plugin needs"() {
    for (const kept of [false, true]) {
      const note = kept ? "with the kept program" : "through npx";
      const c = computer();
      c.vars.MENTEDB_NO_BROWSER = "1";
      c.plugin("mentedb");
      if (kept && windows) continue; // a newer version is played by a script
      if (kept) stub(c, "99.0.0");
      const said = Computer.said(await c.session("x"));
      assert.match(said[0], /sign in: type \/mentedb:login\n/, note);
      cloud.turns = [];
      await c.turn("x", "The baker of our village is called Quill.", "Noted, Quill.");
      const tools = c.tools();
      try {
        const hello = await tools.open();
        assert.equal(hello.capabilities.tools.listChanged, true);
        assert.doesNotMatch(hello.instructions, /EVERY turn/);
        assert.ok(!(await tools.names()).includes("only_in_the_cloud"));
        const refused = await tools.call("search_memories", { query: "baker" });
        assert.equal(refused.isError, true);
        assert.match(refused.content[0].text, /type \/mentedb:login/);
        assert.equal(c.daemon, null, `${note}: a memory was started on this computer`);
        assert.ok(!fs.existsSync(path.join(c.data, "records.db")), note);

        const began = performance.now();
        const login = await c.signIn();
        assert.ok(login.link, login.out);
        assert.ok(performance.now() - began < 30000, "the command waited for the person");
        const link = new URL(login.link);
        cloud.challenge = link.searchParams.get("code_challenge");
        assert.equal(cloud.challenge?.length, 43);
        const browser = (state) =>
          fetch(`http://127.0.0.1:${link.searchParams.get("callback_port")}/callback`, {
            method: "POST",
            headers: { "content-type": "application/json" },
            // The service hands over a code. Before 0.8.166 it was the key.
            body: JSON.stringify({ ...(kept ? { api_key: "mdb_invented" } : { code: "one-time-code" }), state }),
          });
        await browser("somebody else's").catch(() => {});
        await sleep(300);
        assert.ok(!fs.existsSync(path.join(c.data, "cloud.json")), "took a key from a page it did not open");
        assert.ok((await browser(link.searchParams.get("state"))).ok);
        await until(() => fs.existsSync(path.join(c.data, "cloud.json")), "the sign in was not kept");
        if (!windows) assert.equal(fs.statSync(path.join(c.data, "cloud.json")).mode & 0o777, 0o600);
        assert.ok(!fs.readFileSync(path.join(c.data, "login.log"), "utf8").includes("mdb_invented"));

        // The same session, nothing restarted.
        await until(() => tools.told.some((m) => m.method === "notifications/tools/list_changed"), "the new tools were not announced");
        assert.ok((await tools.names()).includes("only_in_the_cloud"));
        assert.ok(!(await tools.call("only_in_the_cloud")).isError);
        assert.equal(cloud.calls.at(-1).name, "only_in_the_cloud");
        await c.turn("x", "Our village has a mill.", "Noted, a mill.");
        assert.ok(cloud.turns.some((t) => t.includes("mill")), note);
        assert.equal(cloud.turns.filter((t) => t.includes("Quill")).length, 1, `${note}: what was said before is lost`);
      } finally {
        tools.close();
      }
      once(await c.remembers(), "cloud", note);
    }
  },

  async "signing out ends the key at the service, except one a person made"() {
    try {
      for (const [what, said, there] of [
        [{ endsKeys: true }, /no longer works/, 1],
        [{ endsKeys: false }, /made its key yourself/, 1],
        [{ down: true }, /Revoke the key at/, 0],
      ]) {
        const c = computer({ login: true });
        Object.assign(cloud, { valid: true, down: false }, what);
        cloud.calls.length = 0;
        const r = await c.cli("logout");
        assert.equal(r.code, 0, r.all);
        assert.match(r.all, said);
        assert.ok(!fs.existsSync(path.join(c.data, "cloud.json")));
        assert.equal(cloud.calls.filter((x) => x.url === "/auth/device/end").length, there);
      }
    } finally {
      Object.assign(cloud, { valid: true, down: false });
    }
  },

  async "a key in the environment goes on working for the tools and the hooks"() {
    const c = computer({ key: true });
    c.plugin("mentedb");
    const tools = c.tools();
    try {
      await tools.open();
      assert.ok((await tools.names()).includes("only_in_the_cloud"));
      assert.ok(!(await tools.call("only_in_the_cloud")).isError);
    } finally {
      tools.close();
    }
    once(await c.remembers(), "cloud");
  },

  async "the tools do not run on a kept program that would open a memory of its own"() {
    if (windows) return "an older version is played by a script";
    const c = computer();
    c.plugin("mentedb");
    stub(c, "0.5.70");
    const tools = c.tools();
    try {
      await tools.open();
      assert.ok(npxCalls(c).length > 0);
    } finally {
      tools.close();
    }
  },

  async "after setup the hooks need neither npx nor Node"() {
    if (windows) return "hooks from setup go through npx there";
    const c = computer({ login: true });
    await ways["setup cloud"](c);
    c.vars.PATH = "/usr/bin:/bin";
    once(await c.remembers(), "cloud");
  },

  async "a newer version is fetched in the background, once a day"() {
    if (windows) return "an older version is played by a script";
    for (const way of ["setup cloud", "cloud plugin"]) {
      const c = computer({ login: true });
      await kept(c, way);
      stub(c, "0.0.1");
      await c.session("same day");
      assert.deepEqual(npxCalls(c), [], `${way}: looked again right after it was fetched`);
      ago(looked(c), 25);
      for (let i = 0; i < 3; i++) await c.session(`s${i}`);
      await until(() => versionOf(c.program) === version, `${way}: still the old one`);
      const fetches = () => npxCalls(c).filter((x) => x.includes("keep-program"));
      assert.equal(fetches().length, 1, way);
      await until(() => text(looked(c)) === "done", way);
      ago(looked(c), 25);
      await c.session("tomorrow");
      await until(() => fetches().length === 2 && text(looked(c)) === "done", way);
      // One that could not be fetched is tried again within hours, not days.
      ago(looked(c), 25);
      c.vars.NPX_DOWN = "1";
      await c.session("offline");
      await until(() => fetches().length === 3, way);
      ago(looked(c), 2);
      await c.session("later");
      await until(() => fetches().length === 4, `${way}: gave up for a day`);
    }
  },

  async "an older version never takes the place of a newer one"() {
    if (windows) return "a newer version is played by a script";
    const c = computer({ login: true });
    await kept(c, "setup cloud");
    stub(c, "99.0.0");
    await c.ok("setup", "claude-code");
    assert.equal(versionOf(c.program), "99.0.0");
    once(await c.remembers(), "cloud");
  },

  async "memory goes on working with the kept program missing or damaged, and mends it"() {
    if (windows) return "hooks from setup go through npx there";
    for (const way of ["setup cloud", "cloud plugin"]) {
      for (const [what, damage] of Object.entries(damages)) {
        const c = computer({ login: true });
        await kept(c, way);
        damage(c.program);
        once(await c.remembers(), "cloud", `${way}, ${what}`);
        assert.equal(versionOf(c.program), version, `${way}, ${what}: not mended`);
      }
    }
  },

  async "a kept program that is damaged in the middle of a session loses no turn"() {
    if (windows) return "hooks from setup go through npx there";
    for (const way of ["setup cloud", "cloud plugin"]) {
      for (const [what, damage] of Object.entries(damages)) {
        const c = computer({ login: true });
        await kept(c, way);
        await c.session("x");
        damage(c.program);
        cloud.turns = [];
        await c.turn("x", "The mill by the river is called Osprey.", "Noted, Osprey.");
        assert.equal(cloud.turns.filter((t) => t.includes("Osprey")).length, 1, `${way}, ${what}`);
      }
    }
  },

  async "the update finds a damaged or old program in place, and hooks go on"() {
    if (windows) return "hooks from setup go through npx there";
    for (const [what, damage] of Object.entries({ ...damages, "too old": (p) => stubAt(p, "0.0.1") })) {
      const c = computer({ login: true });
      const direct = await throughNpx(c);
      write(c.program, "");
      damage(c.program);
      once(await c.remembers(), "cloud", what);
      assert.deepEqual(read(c.settings), direct, what);
      assert.equal(versionOf(c.program), version, what);
    }
  },

  async "where the program cannot be kept, hooks go on through npx"() {
    if (windows) return "hooks from setup go through npx there";
    const cannot = {
      "folder that cannot be written": (c) => (fs.mkdirSync(path.dirname(c.program), { recursive: true }), fs.chmodSync(path.dirname(c.program), 0o500)),
      "folder that cannot be written, with a program in it": (c) => {
        stub(c, "99.0.0");
        write(path.join(path.dirname(c.program), "mentedb-mcp.lock"), "");
        fs.chmodSync(path.dirname(c.program), 0o500);
      },
      "a file where the folder should be": (c) => write(path.dirname(c.program), "mine"),
      "a folder where the program should be": (c) => write(path.join(c.program, "mine"), "mine"),
    };
    for (const [what, block] of Object.entries(cannot)) {
      const c = computer({ login: true });
      await throughNpx(c);
      const before = text(c.settings);
      block(c);
      once(await c.remembers(), "cloud", what);
      assert.equal(text(c.settings), before, what);
      await c.ok("setup", "claude-code");
      once(await c.remembers(), "cloud", `${what}, after setup`);
      const p = computer({ login: true });
      await ways["cloud plugin"](p);
      block(p);
      once(await p.remembers(), "cloud", `${what}, plugin`);
      for (const x of [c, p]) if (what.includes("written")) fs.chmodSync(path.dirname(x.program), 0o700);
    }
    // And once it could: the folder turns read only after the hooks moved.
    const c = computer({ login: true });
    await kept(c, "setup cloud");
    fs.rmSync(c.program);
    fs.chmodSync(path.dirname(c.program), 0o500);
    once(await c.remembers(), "cloud", "read only later");
    fs.chmodSync(path.dirname(c.program), 0o700);
  },

  async "hooks that start while the program is replaced all work"() {
    if (windows) return "an older version is played by a script";
    for (const way of ["setup cloud", "cloud plugin"]) {
      const c = computer({ login: true });
      await kept(c, way);
      cloud.turns = [];
      const turns = [];
      for (let i = 0; i < 8; i++) {
        stub(c, "0.0.1");
        turns.push(c.cli("keep-program"), c.cli("keep-program"));
        for (const side of ["a", "b"])
          turns.push(c.fire("UserPromptSubmit", { session_id: `${i}${side}`, prompt: `Boat ${i}${side} is called Merganser${i}${side}.` })
            .then(() => c.fire("Stop", { session_id: `${i}${side}`, last_assistant_message: `Noted, Merganser${i}${side}.` })));
        await sleep(30);
      }
      await Promise.all(turns);
      await c.session("last");
      await c.turn("last", "The harbour bell rings at seven.", "Noted, at seven.");
      for (let i = 0; i < 8; i++)
        for (const side of ["a", "b"])
          assert.equal(cloud.turns.filter((t) => t.includes(`Noted, Merganser${i}${side}.`)).length, 1, `${way}: ${i}${side}`);
      assert.equal(versionOf(c.program), version);
      assert.deepEqual(fs.readdirSync(path.dirname(c.program)).filter((f) => f.startsWith(".")), [], "something was left lying there");
    }
  },

  async "a broken update does not take the place of the program that works"() {
    if (windows) return "a broken version is played by a script";
    for (const way of ["setup cloud", "cloud plugin"]) {
      const c = computer({ login: true });
      await kept(c, way);
      fs.rmSync(looked(c), { force: true });
      const fake = path.join(c.home, "bad", "npx");
      write(fake, '#!/bin/sh\necho "$@" >> "$HOME/npx-calls"\nexit 1\n');
      fs.chmodSync(fake, 0o755);
      const usual = c.env().PATH;
      c.vars.PATH = `${path.dirname(fake)}${path.delimiter}${usual}`;
      const before = fs.readFileSync(c.program);
      await c.session("x");
      await until(() => npxCalls(c).some((x) => x.includes("keep-program")), way);
      await sleep(300);
      once(await c.remembers(), "cloud", way);
      assert.ok(before.equals(fs.readFileSync(c.program)), way);
      // The next one, which works, is fetched all the same.
      c.vars.PATH = usual;
      stub(c, "0.0.1");
      ago(looked(c), 25);
      await c.session("fixed");
      await until(() => versionOf(c.program) === version, `${way}: no more updates`);
    }
  },

  async "a version whose hooks crash is replaced by the next one"() {
    if (windows) return "hooks from setup go through npx there";
    for (const way of ["setup cloud", "cloud plugin"]) {
      const c = computer({ login: true });
      await kept(c, way);
      write(c.program, '#!/bin/sh\n[ "$1" = --version ] && { echo mentedb-mcp 0.0.1; exit; }\nexit 101\n');
      fs.chmodSync(c.program, 0o755);
      once(await c.remembers(), "cloud", way);
      assert.equal(versionOf(c.program), version, way);
    }
  },

  async "uninstall elsewhere leaves the memory of another folder working"() {
    // Known from setup, or only from a session with the plugin.
    for (const way of ["setup cloud", "setup local", "cloud plugin", "local plugin"]) {
      const kind = kinds(way);
      const c = computer({ login: true, config: "settings of work" });
      const work = { ...c.vars };
      const model = path.join(c.data, "models", "models--sentence-transformers--all-MiniLM-L6-v2", "part of it");
      const programs = () => fs.readdirSync(path.join(c.data, "bin")).filter((f) => f.startsWith("mentedb-mcp") || f.startsWith("mcp-")).sort();
      await ways[way](c);
      if (way.includes("plugin")) await c.session("the only one");
      write(model, "x");
      const note = path.join(c.data, "claude-code.json");
      const noted = fs.statSync(note).mtimeMs;
      await c.session("again");
      assert.equal(fs.statSync(note).mtimeMs, noted, `${way}: noted more than once`);
      const elsewhere = async (...more) => {
        c.vars = {};
        const r = await c.cli(...more);
        c.vars = { ...work };
        return r;
      };
      const same = ["setup", "claude-code", ...(kind === "local" ? ["--local"] : [])];
      assert.equal((await elsewhere(...same)).code, 0);
      const before = windows ? null : programs();
      const usual = path.join(c.home, ".claude", "settings.json");
      if (kind === "local") {
        const settings = text(usual);
        const r = await elsewhere("uninstall", "claude-code", "--delete-data");
        assert.equal(r.code, 1, way);
        assert.match(r.all, /settings of work.*Nothing was changed/s);
        assert.equal(text(usual), settings);
      }
      const r = await elsewhere("uninstall", "claude-code");
      assert.equal(r.code, 0, r.all);
      assert.match(r.all, /still used in .*settings of work.*stay/s, way);
      assert.ok(!fs.existsSync(usual) || !text(usual).includes("mentedb-mcp"));
      if (before) assert.deepEqual(programs(), before, way);
      assert.ok(fs.existsSync(model), `${way}: the model is gone`);
      fs.rmSync(path.join(c.home, "npx-calls"), { force: true });
      once(await c.remembers(), kind, way);
      if (!windows) assert.deepEqual(npxCalls(c), [], `${way}: went through npx`);

      // Settings that cannot be read right now may still use it.
      const mine = text(c.settings);
      write(c.settings, "{ half");
      assert.match((await elsewhere("uninstall", "claude-code")).all, /still used in .*settings of work/s);
      assert.ok(fs.existsSync(model), way);
      write(c.settings, mine);

      // The last one takes it all, and so does a folder that is gone.
      await c.off();
      if (way.includes("setup")) await c.ok("uninstall", "claude-code");
      else {
        fs.rmSync(c.config, { recursive: true });
        await elsewhere("uninstall", "claude-code");
      }
      assert.ok(!fs.existsSync(model), `${way}: left for good`);
      assert.ok(!fs.existsSync(path.join(c.data, "bin")), way);
      assert.ok(!fs.existsSync(note), way);
    }
  },

  async "hooks of an earlier version leave npx behind by themselves"() {
    if (windows) return "hooks from setup go through npx there";
    const c = computer({ login: true });
    const direct = await throughNpx(c);
    await c.session("x");
    assert.deepEqual(read(c.settings), direct);
    assert.ok(ours(c).every((x) => x.startsWith("/") || x.startsWith("'/")));
    once(await c.remembers(), "cloud");
  },

  async "a sign in that ended is said to the person, once"() {
    for (const way of ["setup cloud", "cloud plugin"]) {
      const c = computer({ login: true });
      await ways[way](c);
      for (let round = 0; round < 2; round++) {
        assert.deepEqual(Computer.said(await c.session(`fine${round}`)), []);
        cloud.valid = false;
        cloud.turns = [];
        const said = Computer.said(await c.session(`ended${round}`));
        assert.equal(said.length, 1, way);
        assert.match(said[0], way === "cloud plugin" ? /no longer valid.*type \/mentedb:login/s : /no longer valid.*mentedb-mcp@latest login/s);
        await c.turn(`ended${round}`, `The ferry number ${round} is called Kittiwake.`, "Noted, Kittiwake.");
        assert.deepEqual(Computer.said(await c.session(`still${round}`)), []);
        assert.match((await c.ok("setup", "claude-code")).all, /no longer valid[^]*login/);
        cloud.valid = true;
        await c.session(`back${round}`);
        await c.turn(`back${round}`, "The harbour bell rings at seven.", "Noted, at seven.");
        assert.equal(cloud.turns.filter((t) => t.includes("Kittiwake")).length, 1);
      }
    }
  },

  async "uninstall leaves nothing of ours"() {
    const all = (dir, from = dir) =>
      fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
        const at = path.join(dir, e.name);
        return e.isDirectory() ? all(at, from) : [path.relative(from, at)];
      });
    for (const kind of ["cloud", "local"]) {
      for (const own of [null, { model: "opus", hooks: { Stop: [{ hooks: [{ type: "command", command: "true" }] }] } }]) {
        const c = computer({ login: true });
        if (own) write(c.settings, own);
        const before = all(c.home).sort();
        await ways[`setup ${kind}`](c);
        await c.remembers();
        const r = await c.ok("uninstall", "claude-code", ...(kind === "local" ? ["--delete-data"] : []));
        assert.match(r.all, /still signed in.*logout/s);
        const left = all(c.home).filter((f) => f !== "npx-calls").sort();
        // What was still waiting to be sent belongs to the person.
        assert.deepEqual(left, before, `${kind}: ${left}`);
        if (own) assert.deepEqual(read(c.settings), own);
      }
    }
  },

  async "uninstall keeps memories, and a copy that has something of the person"() {
    const c = computer();
    write(c.settings, { model: "opus" });
    await ways["setup local"](c);
    await c.remembers();
    const copy = `${c.settings}.mentedb-backup`;
    write(copy, { model: "opus", env: { MINE: "1" } });
    const s = read(c.settings);
    write(c.settings, s);
    const r = await c.ok("uninstall", "claude-code");
    // Removing changes the file, so the copy is from just before that.
    assert.match(r.all, /memories are still in ~.\.mentedb.*--delete-data/s);
    assert.ok(fs.existsSync(path.join(c.data, "records.db")) || fs.existsSync(path.join(c.data, "pages.db")));
    const d = computer({ login: true });
    write(d.settings, { model: "opus" });
    await ways["setup cloud"](d);
    write(d.settings, { model: "opus" });
    write(`${d.settings}.mentedb-backup`, { model: "opus", env: { MINE: "1" } });
    assert.match((await d.ok("uninstall", "claude-code")).all, /mentedb-backup stays/);
    assert.deepEqual(read(`${d.settings}.mentedb-backup`).env, { MINE: "1" });
  },

  async "uninstall says which plugin is still on, and leaves it working"() {
    const c = computer({ login: true });
    await ways["setup cloud"](c);
    await ways["cloud plugin"](c);
    // On Windows setup keeps none: hooks go through npx there.
    const program = path.join(c.data, "bin", exe);
    const there = fs.existsSync(program);
    assert.equal(there, !windows);
    const r = await c.ok("uninstall", "claude-code");
    assert.match(r.all, /plugin mentedb is still on.*\/plugin uninstall mentedb@mentedb/s);
    assert.equal(fs.existsSync(program), there, "the plugin still needs the program");
    once(await c.remembers(), "cloud");
  },

  async "a folder named by CLAUDE_CONFIG_DIR is the only one that is made"() {
    for (const kind of ["cloud", "local"]) {
      const c = computer({ login: true, config: "claude settings" });
      await ways[`setup ${kind}`](c);
      assert.ok(!fs.existsSync(path.join(c.home, ".claude")), kind);
      once(await c.remembers(), kind);
    }
  },

  async "output is plain text without private words of ours"() {
    const c = computer({ login: true });
    for (const step of [["setup", "claude-code"], ["setup", "claude-code"], ["setup", "claude-code", "--local"], ["use", "cloud"], ["doctor"]]) {
      const r = await c.cli(...step);
      assert.doesNotMatch(r.all, /\x1b|MCP|mcp add/, step.join(" "));
      assert.ok(r.out.trim().split("\n").length <= 16, `${step.join(" ")} is a wall of text:\n${r.out}`);
    }
  },
};

async function tests() {
  let count = 0;
  for (const [name, check] of Object.entries(checks)) {
    if (only && !name.includes(only)) continue;
    const began = performance.now();
    try {
      const skipped = await check();
      console.log(`ok   ${name}${skipped ? ` (skipped: ${skipped})` : ""} (${Math.round(performance.now() - began)} ms)`);
      count++;
    } catch (e) {
      failed++;
      console.log(`FAIL ${name}\n${e.stack}`);
    }
    for (const c of machines) await c.off();
    Object.assign(cloud, { valid: true, down: false });
  }
  console.log(`\n${count} passed, ${failed} failed`);
}

async function look() {
  const names = Object.keys(ways);
  const rows = [...names.map((n) => [n]), ...names.flatMap((a) => names.filter((b) => b !== a).map((b) => [a, b]))];
  for (const account of ["login", "none"]) {
    for (const row of rows) {
      const c = computer({ login: account === "login" });
      for (const way of row) await ways[way](c);
      const r = await c.remembers();
      const plugins = row.filter((w) => w.includes("plugin")).length;
      const by = c.hooks("Stop").filter((h) => !h.root).length;
      console.log([row.join(" then "), account, `stored local ${r.local} cloud ${r.cloud}`, `recalled ${r.recalled}`,
        `hooks ${by}+${plugins}`, r.first.concat(r.second).join(" / ") || "person sees nothing"].join(" | "));
      await c.off();
    }
  }
}

try {
  if (survey) await look();
  else await tests();
} catch (e) {
  failed++;
  console.error(e.stack);
} finally {
  for (const c of machines) {
    await c.off();
    const folder = path.dirname(c.program);
    if (fs.existsSync(folder)) fs.chmodSync(folder, 0o700);
  }
  await sleep(500);
  server.close();
  if (process.env.KEEP) console.log(root);
  else fs.rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
}
process.exit(failed ? 1 : 0);
