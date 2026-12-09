"use strict";
const $ = (id) => document.getElementById(id);
const API = (() => {
  try {
    const stored = localStorage.getItem("nova.api_base_url") || "";
    let base = String(stored || window.NOVA_API_BASE_URL || "").trim();
    while (base.endsWith("/")) base = base.slice(0, -1);
    return base;
  } catch {
    let base = String(window.NOVA_API_BASE_URL || "").trim();
    while (base.endsWith("/")) base = base.slice(0, -1);
    return base;
  }
})();;
function node(tag, text, className) {
  const el = document.createElement(tag);
  if (text !== undefined && text !== null) el.textContent = String(text);
  if (className) el.className = className;
  return el;
}
function row(label, value, status) {
  const el = node("div", null, "row");
  const left = node("span", label);
  const right = node("span", value, status ? "status " + status : "");
  el.append(left, right);
  return el;
}
async function get(path) {
  const response = await fetch(API + path, {headers: {"Accept":"application/json"}, cache:"no-store"});
  if (!response.ok) throw new Error(path + " returned HTTP " + response.status);
  return response.json();
}
function showFailure(id, message) {
  const target = $(id);
  target.replaceChildren(node("p", message, "empty error"));
}
function renderComponents(data) {
  const target = $("components");
  target.replaceChildren();
  const checks = Array.isArray(data && data.checks) ? data.checks : [];
  if (!checks.length) { target.append(node("p","No component checks were returned.","empty")); return; }
  checks.forEach(item => {
    const el = node("div",null,"row");
    const info = node("span");
    info.append(node("b", item.component || "Unknown component"), node("br"));
    info.append(node("small", item.detail || ""));
    el.append(info, node("span", item.status || "unknown", "status " + (item.status || "")));
    target.append(el);
  });
}
function renderRoutes(data) {
  const target = $("routes"); target.replaceChildren();
  const routes = Array.isArray(data && data.top_routes) ? data.top_routes : [];
  if (!routes.length) { target.append(node("p","No requests recorded in this process yet.","empty")); return; }
  const max = Math.max(1, ...routes.map(x => Number(x.count) || 0));
  routes.forEach(item => {
    const line = node("div",null,"bar-row");
    line.append(node("span",item.route || "/unknown"));
    const track = node("div",null,"bar-track");
    const bar = node("div",null,"bar");
    bar.style.width = Math.max(2, (Number(item.count) || 0) / max * 100) + "%";
    track.append(bar);
    line.append(track,node("b",item.count || 0));
    target.append(line);
  });
}
function renderBlockers(data, readiness) {
  const target = $("blockers"); target.replaceChildren();
  const blockers = Array.isArray(readiness && readiness.blockers) ? readiness.blockers : [];
  const warnings = Array.isArray(data && data.warnings) ? data.warnings : [];
  if (!blockers.length && !warnings.length) { target.append(node("p","No reported readiness blockers.","muted")); return; }
  if (blockers.length) {
    target.append(node("b","Blockers"));
    const ul = node("ul",null,"list");
    blockers.forEach(x => ul.append(node("li",x)));
    target.append(ul);
  }
  if (warnings.length) {
    target.append(node("b","Warnings"));
    const ul = node("ul",null,"list");
    warnings.forEach(x => ul.append(node("li",x)));
    target.append(ul);
  }
}
async function refresh() {
  $("overallStatus").textContent = "Refreshing…";
  const results = await Promise.allSettled([
    get("/api/health"), get("/api/system/diagnostics"), get("/api/monitoring/summary"),
    get("/api/readiness"), get("/api/runtime/status")
  ]);
  const [health, diagnostics, metrics, readiness, runtime] = results.map(x => x.status === "fulfilled" ? x.value : null);
  const failures = results.filter(x => x.status === "rejected");
  const operational = diagnostics && diagnostics.status;
  $("overallStatus").textContent = operational || (health && health.status) || (failures.length ? "Some checks unavailable" : "Unknown");
  $("healthDot").className = "dot " + (operational === "operational" ? "good" : operational ? "" : "bad");
  $("updatedAt").textContent = new Date().toLocaleString();
  if (metrics) {
    $("requests").textContent = metrics.window_events ?? "—";
    $("windowNote").textContent = "Recent events · limit " + (metrics.retention_limit ?? "—");
    $("errors").textContent = metrics.server_errors ?? "—";
    $("p50").textContent = metrics.latency_ms && metrics.latency_ms.p50 != null ? metrics.latency_ms.p50 : "—";
    $("p95").textContent = metrics.latency_ms && metrics.latency_ms.p95 != null ? metrics.latency_ms.p95 : "—";
    renderRoutes(metrics);
    const r = $("reliability"); r.replaceChildren();
    r.append(row("Client errors (4xx)",metrics.client_errors ?? 0));
    r.append(row("Server errors (5xx)",metrics.server_errors ?? 0,metrics.server_errors ? "error" : "ready"));
    r.append(row("Fallback events",metrics.fallback_events_total ?? 0));
    r.append(row("Fallback policy",diagnostics && diagnostics.model_fallback && diagnostics.model_fallback.enabled ? "Enabled" : "Disabled"));
    r.append(row("Telemetry scope","This process only"));
  } else {
    ["requests","errors","p50","p95"].forEach(id => $(id).textContent = "Unavailable");
    showFailure("routes", "Monitoring endpoint unavailable: " + (results[2].reason && results[2].reason.message || "request failed"));
    showFailure("reliability", "Monitoring counters could not be loaded.");
  }
  if (diagnostics) renderComponents(diagnostics);
  else showFailure("components","System diagnostics endpoint unavailable.");
  const rt = $("runtime"); rt.replaceChildren();
  if (runtime) {
    const rtInfo = runtime.runtime || {};
    rt.append(row("Runtime probe", runtime.diagnostics && runtime.diagnostics.status || "unknown",
      runtime.diagnostics && runtime.diagnostics.status === "ready" ? "ready" : "degraded"));
    rt.append(row("Approved models",Array.isArray(runtime.allowed_models) ? runtime.allowed_models.length : 0));
    rt.append(row("Fallback enabled",diagnostics && diagnostics.model_fallback && diagnostics.model_fallback.enabled ? "Yes" : "No"));
  } else rt.append(node("p","Runtime probe unavailable.","empty error"));
  if (health) rt.append(row("API service",health.service || "NOVA API",health.status === "ok" ? "ready" : "degraded"));
  if (readiness) {
    const training = readiness.independent_training || {};
    rt.append(row("NOVA-Scratch checkpoint",training.checkpoint_available ? "Available" : "Not registered",training.checkpoint_available ? "ready" : "optional"));
    rt.append(row("Build commit",readiness.application && readiness.application.build_commit || "Not supplied"));
  }
  if (diagnostics && readiness) renderBlockers(diagnostics,readiness);
  else showFailure("blockers","Readiness details could not be loaded.");
  if (failures.length) $("overallStatus").textContent += " · " + failures.length + " check(s) unavailable";
}
$("refresh").addEventListener("click", refresh);
refresh();
setInterval(() => { if (!document.hidden) refresh(); }, 30000);
