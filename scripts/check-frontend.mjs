import fs from "node:fs";
import assert from "node:assert/strict";

const html = fs.readFileSync("frontend/index.html", "utf8");
const js = fs.readFileSync("frontend/app.js", "utf8");
const css = fs.readFileSync("frontend/styles.css", "utf8");
const config = fs.readFileSync("frontend/config.js", "utf8");
const worker = fs.readFileSync("frontend/service-worker.js", "utf8");
const monitoringHtml = fs.readFileSync("frontend/monitoring.html", "utf8");
const monitoringJs = fs.readFileSync("frontend/monitoring.js", "utf8");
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
const directListeners = [...js.matchAll(/\$\(["']#([A-Za-z0-9_-]+)["']\)\s*\?*\.addEventListener/g)].map(match => match[1]);
const listenerCounts = new Map();
for (const id of directListeners) listenerCounts.set(id, (listenerCounts.get(id) || 0) + 1);
const duplicateListeners = [...listenerCounts].filter(([, count]) => count > 1).map(([id]) => id);
assert.deepEqual(duplicateListeners, [], "Duplicate direct event listeners: " + duplicateListeners.join(", "));

assert.ok(html.indexOf('src="config.js"') < html.indexOf('src="app.js"'), "config.js must load before app.js");
assert.ok(html.includes('id="apiBaseUrlInput"'), "Backend URL input must exist");
assert.ok(html.includes('id="saveApiBaseUrl"'), "Save backend URL control must exist");
assert.ok(html.includes('id="testApiConnection"'), "Test connection control must exist");
assert.ok(js.includes("function normalizeApiBaseUrl"), "Backend URL validation must exist");
assert.ok(js.includes('"/api/health"'), "Connection test must probe the health endpoint");
assert.ok(config.includes("NOVA_API_BASE_URL"), "Runtime API configuration hook must remain available");
assert.ok(css.includes(".backend-connection-card"), "Backend settings must have responsive styles");
assert.ok(worker.includes("nova-ai-shell-v4"), "PWA cache version must be updated");
assert.ok(worker.includes("APP_SHELL_PATHS.has(url.pathname)"), "Service worker must cache only explicit app-shell paths");
assert.ok(worker.includes('key.startsWith("nova-ai-shell-")'), "Service worker must only delete prior NOVA app caches");
assert.ok(worker.includes('url.pathname.split("/").includes("api")'), "Service worker must bypass API endpoints to protect private responses");
assert.ok(!worker.includes("cache.put(event.request, copy)"), "Service worker must not dynamically cache arbitrary GET responses");
assert.ok(manifest.name && manifest.start_url && Array.isArray(manifest.icons), "PWA manifest must contain required fields");
const monitoringIds = [...monitoringHtml.matchAll(/\bid=["']([^"']+)["']/g)].map(match => match[1]);
const monitoringIdSet = new Set(monitoringIds);
assert.equal(monitoringIdSet.size, monitoringIds.length, "Monitoring page must not contain duplicate IDs");
const monitoringSelectors = [...monitoringJs.matchAll(/\$\(["']([A-Za-z0-9_-]+)["']\)/g)].map(match => match[1]);
const missingMonitoringIds = [...new Set(monitoringSelectors)].filter(id => !monitoringIdSet.has(id));
assert.deepEqual(missingMonitoringIds, [], "Monitoring JavaScript selectors missing from HTML: " + missingMonitoringIds.join(", "));
assert.ok(monitoringHtml.includes('src="config.js"'), "Monitoring page must load shared API configuration");
assert.ok(monitoringJs.includes('nova.api_base_url') && monitoringJs.includes("fetch(API + path,"), "Monitoring dashboard must use the configured backend URL");

console.log("Frontend checks passed: " + ids.length + " unique DOM IDs, " +
  new Set(selectors).size + " static selectors, " + functionNames.length + " function declarations.");
