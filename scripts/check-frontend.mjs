import fs from "node:fs";
import assert from "node:assert/strict";

const html = fs.readFileSync("frontend/index.html", "utf8");
const js = fs.readFileSync("frontend/app.js", "utf8");
const css = fs.readFileSync("frontend/styles.css", "utf8");
const config = fs.readFileSync("frontend/config.js", "utf8");
const worker = fs.readFileSync("frontend/service-worker.js", "utf8");
const manifest = JSON.parse(fs.readFileSync("frontend/manifest.webmanifest", "utf8"));

const ids = [...html.matchAll(/\bid=["']([^"']+)["']/g)].map(match => match[1]);
const idCounts = new Map();
for (const id of ids) idCounts.set(id, (idCounts.get(id) || 0) + 1);
const duplicates = [...idCounts].filter(([, count]) => count > 1).map(([id]) => id);
assert.deepEqual(duplicates, [], "Duplicate HTML IDs: " + duplicates.join(", "));

const selectors = [...js.matchAll(/(?:\$|document\.querySelector)\(["']#([A-Za-z0-9_-]+)["']\)/g)]
  .map(match => match[1]);
const missing = [...new Set(selectors)].filter(id => !idCounts.has(id));
assert.deepEqual(missing, [], "JavaScript selectors missing from HTML: " + missing.join(", "));

const functionNames = [...js.matchAll(/function\s+([A-Za-z_$][\w$]*)\s*\(/g)].map(match => match[1]);
const functionCounts = new Map();
for (const name of functionNames) functionCounts.set(name, (functionCounts.get(name) || 0) + 1);
const duplicateFunctions = [...functionCounts].filter(([, count]) => count > 1).map(([name]) => name);
assert.deepEqual(duplicateFunctions, [], "Duplicate function declarations: " + duplicateFunctions.join(", "));

assert.ok(html.indexOf('src="config.js"') < html.indexOf('src="app.js"'), "config.js must load before app.js");
assert.ok(html.includes('id="apiBaseUrlInput"'), "Backend URL input must exist");
assert.ok(html.includes('id="saveApiBaseUrl"'), "Save backend URL control must exist");
assert.ok(html.includes('id="testApiConnection"'), "Test connection control must exist");
assert.ok(js.includes("function normalizeApiBaseUrl"), "Backend URL validation must exist");
assert.ok(js.includes('"/api/health"'), "Connection test must probe the health endpoint");
assert.ok(config.includes("NOVA_API_BASE_URL"), "Runtime API configuration hook must remain available");
assert.ok(css.includes(".backend-connection-card"), "Backend settings must have responsive styles");
assert.ok(worker.includes("nova-ai-shell-v3"), "PWA cache version must be updated");
assert.ok(manifest.name && manifest.start_url && Array.isArray(manifest.icons), "PWA manifest must contain required fields");

console.log("Frontend checks passed: " + ids.length + " unique DOM IDs, " +
  new Set(selectors).size + " static selectors, " + functionNames.length + " function declarations.");
