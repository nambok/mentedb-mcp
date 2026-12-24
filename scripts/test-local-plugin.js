#!/usr/bin/env node
// Tests the local plugin's launcher against a fake registry and a fake program.
// No network, account or API key. The fake program is Node itself.
const assert = require("assert");
const crypto = require("crypto");
const fs = require("fs");
const http = require("http");
const os = require("os");
const path = require("path");
const zlib = require("zlib");
const { spawn } = require("child_process");
const { test, before, after, beforeEach } = require("node:test");

const src = path.join(__dirname, "..", "plugin-local");
const target = `${process.platform}-${process.arch}`;
const win = process.platform === "win32";
const exe = win ? "mentedb-mcp.exe" : "mentedb-mcp";
let server, port, body, hits, work, plugin, home, log;

function tgz(name, data) {
  const h = Buffer.alloc(512);
  h.write(name, 0); h.write("0000755\0", 100);
  h.write(data.length.toString(8).padStart(11, "0") + "\0", 124);
  h.write("0", 156);
  return zlib.gzipSync(Buffer.concat([h, data, Buffer.alloc((512 - (data.length % 512)) % 512 + 1024)]), { level: 1 });
}
const program = Buffer.from(`#!${process.execPath}
const fs = require("fs");
const args = process.argv.slice(2).join(" ");
let input = "";
if (!args.endsWith("prepare")) input = fs.readFileSync(0, "utf8");
fs.appendFileSync(process.env.FAKE_LOG, JSON.stringify({ args, input, facts: process.env.MENTEDB_CLAUDE_FACTS, handsOff: process.env.MENTEDB_HOOK_NO_SELF_UPDATE }) + "\\n");
process.stdout.write("out:" + args);
if (process.env.FAKE_EXIT) process.exit(+process.env.FAKE_EXIT);
`);
const calls = () => (fs.existsSync(log) ? fs.readFileSync(log, "utf8").trim().split("\n").map(JSON.parse) : []);
const installed = () => path.join(home, ".mentedb", "bin", `mcp-${target}-9.9.9`, "package", "bin", exe);

function run(args, { env = {}, input = "{}" } = {}) {
  return new Promise((resolve) => {
    const c = spawn(process.execPath, [path.join(plugin, "launcher", "launch.js"), ...args], {
      env: { ...process.env, HOME: home, USERPROFILE: home, FAKE_LOG: log, MENTEDB_NPM_REGISTRY: `http://127.0.0.1:${port}`, ...env },
    });
    let out = "", err = "";
    c.stdout.on("data", (d) => (out += d)); c.stderr.on("data", (d) => (err += d));
    c.stdin.on("error", () => {}); c.stdin.end(input);
    c.on("close", (code) => resolve({ code, out, err }));
  });
}
const until = async (f) => { for (let i = 0; i < 100 && !f(); i++) await new Promise((r) => setTimeout(r, 50)); assert(f()); };

before(async () => {
  server = http.createServer((q, s) => { hits.push(q.url); if (!body) { s.statusCode = 503; return s.end(); } s.end(body); });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  port = server.address().port;
});
after(() => server.close());
beforeEach(() => {
  work = fs.mkdtempSync(path.join(os.tmpdir(), "mentedb plugin "));
  plugin = path.join(work, "plugin"); home = path.join(work, "home"); log = path.join(work, "log");
  fs.cpSync(src, plugin, { recursive: true }); fs.mkdirSync(home);
  hits = []; body = tgz(`package/bin/${exe}`, program);
  const integrity = { [target]: "sha512-" + crypto.createHash("sha512").update(body).digest("base64") };
  fs.writeFileSync(path.join(plugin, "launcher", "release.json"), JSON.stringify({ version: "9.9.9", integrity }));
});

// A script cannot stand in for an .exe, so running the program is checked on
// Mac and Linux here and with the real build on Windows.
const posix = { skip: win && "needs the real .exe" };

test("first session installs, prepares in the background and passes the hook through", posix, async () => {
  const r = await run(["hook", "session-start"], { input: '{"session_id":"a"}' });
  assert.equal(r.code, 0); assert.equal(r.out, "out:--local hook session-start");
  await until(() => calls().length === 2);
  assert.deepEqual(calls().map((c) => c.args).sort(), ["--local hook session-start", "--local prepare"]);
  assert.equal(calls().find((c) => c.args.includes("hook")).input, '{"session_id":"a"}');
  assert.deepEqual(hits, [`/@mentedb/mcp-${target}/-/mcp-${target}-9.9.9.tgz`]);
});
test("later sessions never touch the network", posix, async () => {
  await run(["hook", "session-start"]); hits = []; body = null;
  assert.equal((await run(["hook", "user-prompt"])).out, "out:--local hook user-prompt");
  assert.equal((await run(["serve"])).out, "out:--local --with-hooks");
  assert.deepEqual(hits, []);
});
test("the program is always told to leave settings.json alone", posix, async () => {
  await run(["hook", "session-start"]); await run(["serve"]);
  await until(() => calls().length === 3);
  assert.deepEqual(calls().map((c) => c.handsOff), ["1", "1", "1"]);
});
test("other hooks step aside before the install and never download", async () => {
  for (const e of ["user-prompt", "pre-tool-use", "post-tool-use", "pre-compact", "stop"]) {
    const r = await run(["hook", e]);
    assert.deepEqual([r.code, r.out, r.err], [0, "", ""]);
  }
  assert.deepEqual(hits, []);
});
test("a changed download is refused and nothing is left behind", async () => {
  body = tgz(`package/bin/${exe}`, Buffer.concat([program, Buffer.from("//x")]));
  const r = await run(["hook", "session-start"]);
  assert.equal(r.code, 0); assert.match(JSON.parse(r.out).systemMessage, /did not match its expected hash/);
  assert(!fs.existsSync(installed()));
});
test("no network: says so, does not break the session, recovers next time", async () => {
  const good = body; body = null;
  const r = await run(["hook", "session-start"]);
  assert.equal(r.code, 0); assert.match(JSON.parse(r.out).systemMessage, /HTTP 503.*next session/);
  assert.equal((await run(["serve"])).code, 1);
  body = good; await run(["hook", "session-start"]); assert(fs.existsSync(installed()));
});
test("sessions starting together end with one good copy", posix, async () => {
  const rs = await Promise.all(Array.from({ length: 6 }, (_, i) => run(i % 2 ? ["serve"] : ["hook", "session-start"])));
  for (const r of rs) assert.equal(r.code, 0, r.err);
  assert.deepEqual(fs.readdirSync(path.join(home, ".mentedb", "bin")), [`mcp-${target}-9.9.9`]);
});
test("a failing program never fails a turn", posix, async () => {
  await run(["hook", "session-start"]);
  assert.equal((await run(["hook", "stop"], { env: { FAKE_EXIT: "2" } })).code, 0);
});
test("an unsupported machine gets a clear message", async () => {
  fs.writeFileSync(path.join(plugin, "launcher", "release.json"), JSON.stringify({ version: "9.9.9", integrity: { "plan9-mips": "x" } }));
  assert.match(JSON.parse((await run(["hook", "session-start"])).out).systemMessage, /no build for .*plan9-mips/);
});
test("the setting that lets Claude organize memories reaches the program", posix, async () => {
  await run(["hook", "session-start"]);
  await until(() => calls().length === 2);
  await run(["hook", "session-start"], { env: { CLAUDE_PLUGIN_OPTION_CLAUDE_FACTS: "false" } });
  assert.deepEqual(calls().filter((c) => c.args.includes("hook")).map((c) => c.facts), ["1", "0"]);
});

test("the plugin's version is the one it is pinned to, or people keep the old copy", () => {
  const read = (...p) => JSON.parse(fs.readFileSync(path.join(src, ...p), "utf8")).version;
  assert.strictEqual(read(".claude-plugin", "plugin.json"), read("launcher", "release.json"), "run scripts/pin-local-plugin.js");
});
