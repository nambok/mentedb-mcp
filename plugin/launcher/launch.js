#!/usr/bin/env node
"use strict";
// Runs a MenteDB hook for the plugin: launch.js <event>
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
const event = process.argv[2];

function main() {
  if (!event) return;
  // Missing, damaged or not allowed to run: npx does it, and puts it right.
  if (fs.statSync(program, { throwIfNoEntry: false })?.size) {
    const run = spawnSync(program, ["hook", event], { stdio: "inherit", windowsHide: true });
    if (run.status === 0) return;
  }
  const npx = windows ? "npx.cmd" : "npx";
  const starting = event === "session-start";
  const run = spawnSync(npx, ["-y", "mentedb-mcp@latest", "hook", event], {
    stdio: "inherit",
    windowsHide: true,
    shell: windows,
    // Without a network npm would go on trying for more than a minute, and the
    // person would wait for it.
    timeout: 20_000,
  });
  if ((run.error || run.status !== 0) && starting) {
    // A slow connection gets all the time it needs, with nobody waiting.
    spawn(npx, ["-y", "mentedb-mcp@latest", "keep-program"], { detached: true, stdio: "ignore", windowsHide: true, shell: windows })
      .on("error", () => {})
      .unref();
    const systemMessage =
      "MenteDB could not be downloaded, so nothing is remembered until it is. It keeps trying. " +
      "If you are online, check with: npx mentedb-mcp@latest doctor";
    process.stdout.write(JSON.stringify({ systemMessage }));
  }
}

main();
// Memory must never fail a turn.
process.exitCode = 0;
