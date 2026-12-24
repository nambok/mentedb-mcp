#!/usr/bin/env node
// Pins the local plugin to a published release: node scripts/pin-local-plugin.js [version]
// Run it after the npm packages for that version are published.
// The plugin's own version goes with it: Claude Code keeps the copy it has
// until that changes.
const fs = require("fs");
const path = require("path");
const targets = ["darwin-arm64", "darwin-x64", "linux-arm64", "linux-x64", "win32-x64"];
(async () => {
  const get = async (p) => {
    const r = await fetch(`https://registry.npmjs.org/${p}`);
    if (!r.ok) throw new Error(`${p}: HTTP ${r.status}`);
    return r.json();
  };
  const version = process.argv[2] || (await get("mentedb-mcp/latest")).version;
  const integrity = {};
  for (const t of targets) integrity[t] = (await get(`@mentedb%2fmcp-${t}/${version}`)).dist.integrity;
  const out = path.join(__dirname, "..", "plugin-local", "launcher", "release.json");
  fs.writeFileSync(out, JSON.stringify({ version, integrity }, null, 2) + "\n");
  const manifest = path.join(__dirname, "..", "plugin-local", ".claude-plugin", "plugin.json");
  const plugin = JSON.parse(fs.readFileSync(manifest, "utf8"));
  plugin.version = version;
  fs.writeFileSync(manifest, JSON.stringify(plugin, null, 2) + "\n");
  console.log(`local plugin pinned to ${version}`);
})().catch((e) => { console.error(e.message); process.exit(1); });
