#!/usr/bin/env node
"use strict";
// Runs the MenteDB program for the cloud plugin.
//
//   launch.js <event>   a Claude Code lifecycle hook
//   launch.js serve     the memory tools, over stdio
//   launch.js login     sign in, in the browser
//
// The program that an earlier session put under ~/.mentedb/bin is used as it
// is. It needs no network to start and keeps itself up to date in the
// background. Only while it is not there yet does npx fetch it.

const fs = require("fs");
const os = require("os");
const path = require("path");
const { spawn, spawnSync } = require("child_process");

const windows = process.platform === "win32";
const program = path.join(os.homedir(), ".mentedb", "bin", windows ? "mentedb-mcp.exe" : "mentedb-mcp");
const npx = windows ? "npx.cmd" : "npx";
const latest = ["-y", "mentedb-mcp@latest"];
const event = process.argv[2];

// The first version that takes a sign in while a session is open.
const SIGNS_IN = [0, 5, 71];

function keptIsNewEnough() {
  if (!fs.statSync(program, { throwIfNoEntry: false })?.size) return false;
  const run = spawnSync(program, ["--version"], { encoding: "utf8", windowsHide: true });
  const has = /(\d+)\.(\d+)\.(\d+)/.exec(run.stdout || "")?.slice(1).map(Number);
  if (!has) return false;
  const at = SIGNS_IN.findIndex((n, i) => n !== has[i]);
  return at < 0 || has[at] > SIGNS_IN[at];
}

// The account is the only place for these tools, also before anybody signed in.
function serve() {
  const kept = keptIsNewEnough();
  const child = spawn(kept ? program : npx, kept ? [] : latest, {
    env: { ...process.env, MENTEDB_ACCOUNT_ONLY: "1" },
    stdio: "inherit",
    windowsHide: true,
    shell: windows && !kept,
  });
  for (const sig of ["SIGINT", "SIGTERM", "SIGHUP"]) process.on(sig, () => child.kill(sig));
  child.on("error", (e) => {
    process.stderr.write(`mentedb: ${e.message}\n`);
    process.exitCode = 1;
  });
  child.on("exit", (code) => (process.exitCode = code ?? 1));
}

// The sign in goes on by itself while the session does: this returns as soon as
// the browser has the page, and the next message finds the account.
async function login() {
  const kept = keptIsNewEnough();
  const dir = path.join(os.homedir(), ".mentedb");
  fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
  const log = path.join(dir, "login.log");
  fs.rmSync(log, { force: true });
  const out = fs.openSync(log, "w", 0o600);
  let ended = false;
  const child = spawn(kept ? program : npx, [...(kept ? [] : latest), "login"], {
    detached: true,
    stdio: ["ignore", out, out],
    windowsHide: true,
    shell: windows && !kept,
  });
  child.on("error", () => (ended = true)).on("exit", () => (ended = true));
  child.unref();
  // Without the program, npx fetches it first.
  for (const until = Date.now() + 90_000; Date.now() < until; ) {
    const said = fs.readFileSync(log, "utf8");
    const link = /https?:\/\/\S+\/auth\/device\S+/.exec(said)?.[0];
    if (link) {
      const opened = !said.includes("Could not open browser");
      console.log(
        (opened ? "The browser shows a MenteDB page. " : "Open this page in a browser on this computer. ") +
          "Sign in or make an account there and choose Connect, within 5 minutes. " +
          "Then go on here: memory works from the next message on, without a restart.",
      );
      console.log(`The page, if it did not open: ${link}`);
      console.log("On a remote computer, over SSH, run this in a terminal there instead: npx mentedb-mcp@latest login");
      if (process.env.MENTEDB_API_KEY) {
        console.log("MENTEDB_API_KEY is set as well, and that key is used first. Take it out of the shell profile to use the sign in.");
      }
      return;
    }
    if (ended) break;
    await new Promise((r) => setTimeout(r, 150));
  }
  console.log("Signing in did not start. Run this in a terminal instead: npx mentedb-mcp@latest login");
}

function main() {
  if (!event) return;
  if (event === "serve") return serve();
  if (event === "login") return login();
  // Missing, damaged or not allowed to run: npx does it, and puts it right.
  if (fs.statSync(program, { throwIfNoEntry: false })?.size) {
    const run = spawnSync(program, ["hook", event], { stdio: "inherit", windowsHide: true });
    if (run.status === 0) return;
  }
  const starting = event === "session-start";
  const run = spawnSync(npx, [...latest, "hook", event], {
    stdio: "inherit",
    windowsHide: true,
    shell: windows,
    // Without a network npm would go on trying for more than a minute, and the
    // person would wait for it.
    timeout: 20_000,
  });
  if ((run.error || run.status !== 0) && starting) {
    // A slow connection gets all the time it needs, with nobody waiting.
    spawn(npx, [...latest, "keep-program"], { detached: true, stdio: "ignore", windowsHide: true, shell: windows })
      .on("error", () => {})
      .unref();
    const systemMessage =
      "MenteDB could not be downloaded, so nothing is remembered until it is. It keeps trying. " +
      "If you are online, check with: npx mentedb-mcp@latest doctor";
    process.stdout.write(JSON.stringify({ systemMessage }));
  }
}

// Memory must never fail a turn. The tools say when they ended, and how.
process.exitCode = 0;
main();
