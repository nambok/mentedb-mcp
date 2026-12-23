#!/usr/bin/env node
"use strict";
// Runs the MenteDB program for the local plugin. The first run downloads one
// pinned version from the npm registry, checks it against the hash shipped in
// this plugin, and keeps it under ~/.mentedb/bin. Later runs use that copy and
// need no network.
//
//   launch.js hook <event>   a Claude Code lifecycle hook
//   launch.js serve          the memory tools, over stdio

const crypto = require("crypto");
const fs = require("fs");
const os = require("os");
const path = require("path");
const zlib = require("zlib");
const { spawn, spawnSync } = require("child_process");
const release = require("./release.json");

const REGISTRY = (process.env.MENTEDB_NPM_REGISTRY || "https://registry.npmjs.org").replace(/\/+$/, "");
const exe = process.platform === "win32" ? "mentedb-mcp.exe" : "mentedb-mcp";
const target = `${process.platform}-${process.arch}`;
const home = path.join(os.homedir(), ".mentedb");
const root = path.join(home, "bin", `mcp-${target}-${release.version}`);
const binary = path.join(root, "package", "bin", exe);

function extract(tgz, wanted) {
  const tar = zlib.gunzipSync(tgz);
  const text = (at, len) => tar.toString("utf8", at, at + len).replace(/\0[\s\S]*$/, "");
  for (let at = 0; at + 512 <= tar.length; ) {
    if (tar[at] === 0) break;
    const prefix = text(at + 345, 155);
    const name = (prefix ? `${prefix}/` : "") + text(at, 100);
    const size = parseInt(text(at + 124, 12).trim() || "0", 8);
    if (name === wanted) return tar.subarray(at + 512, at + 512 + size);
    at += 512 + Math.ceil(size / 512) * 512;
  }
  throw new Error(`${wanted} is missing from the download`);
}

async function install(budgetMs) {
  if (fs.existsSync(binary)) return;
  const expected = release.integrity[target];
  if (!expected) {
    throw new Error(`there is no build for ${target}. Supported: ${Object.keys(release.integrity).join(", ")}`);
  }
  const name = `mcp-${target}`;
  const url = `${REGISTRY}/@mentedb/${name}/-/${name}-${release.version}.tgz`;
  let tgz;
  try {
    const res = await fetch(url, { signal: AbortSignal.timeout(budgetMs) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    tgz = Buffer.from(await res.arrayBuffer());
  } catch (e) {
    throw new Error(`could not download ${url} (${(e.cause && e.cause.code) || e.message})`);
  }
  const [algo, digest] = expected.split(/-(.*)/s);
  if (crypto.createHash(algo).update(tgz).digest("base64") !== digest) {
    throw new Error("the download did not match its expected hash, so it was not used");
  }
  // Unpack aside, then rename, so sessions starting together never see a
  // partial file. If another one finishes first, its copy is identical.
  fs.mkdirSync(path.dirname(root), { recursive: true });
  const tmp = fs.mkdtempSync(`${root}.tmp-`);
  try {
    fs.mkdirSync(path.join(tmp, "package", "bin"), { recursive: true });
    fs.writeFileSync(path.join(tmp, "package", "bin", exe), extract(tgz, `package/bin/${exe}`), { mode: 0o755 });
    try {
      fs.renameSync(tmp, root);
    } catch (e) {
      if (!fs.existsSync(binary)) throw e;
    }
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

function prepareInBackground() {
  spawn(binary, ["--local", "prepare"], { env, detached: true, stdio: "ignore", windowsHide: true })
    .on("error", () => {})
    .unref();
}

// The plugin setting reaches hooks as CLAUDE_PLUGIN_OPTION_CLAUDE_FACTS.
const env = {
  ...process.env,
  // The hooks come with the plugin, so the program must leave settings.json alone.
  MENTEDB_HOOK_NO_SELF_UPDATE: "1",
  MENTEDB_CLAUDE_FACTS: /^(false|0)$/i.test(process.env.CLAUDE_PLUGIN_OPTION_CLAUDE_FACTS || "") ? "0" : "1",
};

async function hook(event) {
  const first = !fs.existsSync(binary);
  if (first) {
    // Only session start may wait for a download. Every other hook runs in
    // front of the user's work, so it steps aside.
    if (event !== "session-start") return 0;
    try {
      await install(100_000);
    } catch (e) {
      const systemMessage = `MenteDB local memory is off for this session: ${e.message}. It will try again next session.`;
      process.stdout.write(JSON.stringify({ systemMessage }));
      return 0;
    }
    prepareInBackground();
  }
  const run = spawnSync(binary, ["--local", "hook", event], { env, stdio: "inherit", windowsHide: true });
  if (run.error) process.stderr.write(`mentedb: ${run.error.message}\n`);
  return 0; // memory must never fail a turn
}

async function serve() {
  await install(100_000);
  // The hooks already save each turn, so the tools must not offer to do it again.
  const child = spawn(binary, ["--local", "--with-hooks"], { env, stdio: "inherit", windowsHide: true });
  for (const sig of ["SIGINT", "SIGTERM", "SIGHUP"]) process.on(sig, () => child.kill(sig));
  return new Promise((resolve, reject) => {
    child.on("error", reject);
    child.on("exit", (code) => resolve(code === null ? 1 : code));
  });
}

async function main([mode, event]) {
  if (mode === "hook" && event) return hook(event);
  if (mode === "serve") return serve();
  throw new Error("usage: launch.js hook <event> | serve");
}

main(process.argv.slice(2)).then(
  (code) => { process.exitCode = code; },
  (e) => {
    process.stderr.write(`mentedb: ${e.message}\n`);
    process.exitCode = 1;
  },
);
