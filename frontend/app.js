const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const authScreen = $("#authScreen");
const workspace = $("#workspace");
const authForm = $("#authForm");
const authNotice = $("#authNotice");
const chatForm = $("#chatForm");
const input = $("#messageInput");
const messages = $("#messages");
const welcome = $("#welcome");
const sidebar = $("#sidebar");
const conversation = [];
let activeConversationId = null;
let conversationTitle = "";
const projects = [];
let authMode = "signin";
let currentView = "home";
let toastTimer;
const API_BASE_STORAGE_KEY = "nova.api_base_url";
function normalizeApiBaseUrl(value) {
  const raw = String(value || "").trim();
  if (!raw) return "";
  let url;
  try { url = new URL(raw); } catch { throw new Error("Enter a complete backend URL, including https://."); }
  const localHosts = new Set(["localhost", "127.0.0.1", "10.0.2.2", "::1"]);
  if (url.protocol !== "https:" && !(url.protocol === "http:" && localHosts.has(url.hostname))) {
    throw new Error("Use an HTTPS backend URL. Plain HTTP is only allowed for local development.");
  }
  if (url.username || url.password || url.search || url.hash) {
    throw new Error("The backend URL must not contain credentials, query parameters or a fragment.");
  }
  return (url.origin + url.pathname).replace(/\/+$/, "");
}
function initialApiBaseUrl() {
  let saved = "";
  try { saved = localStorage.getItem(API_BASE_STORAGE_KEY) || ""; } catch {}
  try { return normalizeApiBaseUrl(saved || window.NOVA_API_BASE_URL || ""); }
  catch { return ""; }
}
let API_BASE_URL = initialApiBaseUrl();
let selectedModel = "";
let selectedMode = "general";
let installPromptEvent = null;
let authConfig = {configured:false};
let authSession = null;
const scheduleDrafts = [];

function toast(message) {
  const el = $("#toast");
  el.textContent = message;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2800);
}

function setAuthMode(mode) {
  authMode = mode;
  const signup = mode === "signup";
  $("#authTitle").innerHTML = signup ? "Create your <span>NOVA</span> space" : "Welcome to <span>NOVA</span>";
  $("#authSubtitle").textContent = signup ? "Set up your profile to get started." : "Sign in to your workspace and continue creating.";
  $("#nameField").hidden = !signup;
  $("#authName").required = signup;
  $("#authPassword").autocomplete = signup ? "new-password" : "current-password";
  $("#authSubmit").textContent = signup ? "Create account" : "Sign in";
  $("#authSwitchText").textContent = signup ? "Already have an account?" : "New to NOVA?";
  $("#authSwitch").textContent = signup ? "Sign in" : "Create an account";
  authNotice.textContent = authConfig.configured ? "Sign in or create an account to access your private workspace." : "Secure accounts are waiting for NOVA’s separate database connection.";
  authNotice.hidden = false;
}
$("#authSwitch").addEventListener("click", () => setAuthMode(authMode === "signin" ? "signup" : "signin"));
function getAccessToken() {
  if (authSession?.access_token) return authSession.access_token;
  try { return sessionStorage.getItem("nova.access_token"); } catch { return null; }
}
function saveAuthSession(data) {
  authSession = data;
  try {
    sessionStorage.setItem("nova.access_token", data.access_token);
    sessionStorage.setItem("nova.refresh_token", data.refresh_token || "");
    sessionStorage.setItem("nova.user", JSON.stringify(data.user || {}));
  } catch {}
}
function clearAuthSession() {
  authSession = null;
  try { ["nova.access_token","nova.refresh_token","nova.user"].forEach(key => sessionStorage.removeItem(key)); } catch {}
}
async function authCall(path, body) {
  const response = await fetch(API_BASE_URL + path, {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const data = await response.json().catch(()=>({}));
  if (!response.ok) throw new Error(data.detail || data.msg || data.message || "Account request failed.");
  return data;
}
async function loadAuthConfiguration() {
  try {
    const response = await fetch(API_BASE_URL + "/api/auth/config");
    authConfig = await response.json();
    authNotice.textContent = authConfig.configured ? "Sign in or create an account to access your private workspace." : "NOVA accounts activate after its separate database is connected.";
  } catch {
    authConfig = {configured:false};
    authNotice.textContent = "NOVA backend is not connected.";
  }
}
authForm.addEventListener("submit", async event => {
  event.preventDefault();
  if (!authConfig.configured) {
    authNotice.textContent = "NOVA accounts are not active yet. Connect a separate NOVA database first.";
    return;
  }
  const signup = authMode === "signup";
  const email = $("#authEmail").value.trim();
  const password = $("#authPassword").value;
  const name = $("#authName").value.trim();
  $("#authSubmit").disabled = true;
  try {
    const data = await authCall(signup ? "/api/auth/signup" : "/api/auth/signin", {email,password,...(signup ? {name} : {})});
    if (signup && !data.access_token) {
      authNotice.textContent = "Account request received. Check your email for a confirmation link, then sign in.";
      return;
    }
    if (!data.access_token) throw new Error("No active session returned. Confirm your email and sign in.");
    saveAuthSession(data);
    const user = data.user || {};
    const displayName = user.user_metadata?.display_name || user.email?.split("@")[0] || name || "NOVA user";
    enterWorkspace(displayName, user.email || email);
    await refreshKnowledgeDocuments();
    await refreshKnowledgeStatus();
    await loadConversationHistory();
    await loadMemory();
    await loadMemoryItems();
    await loadLearningInsights();
  } catch (error) {
    authNotice.textContent = error.message;
  } finally {
    $("#authSubmit").disabled = false;
  }
});
loadAuthConfiguration();

function renderBackendConnectionSetting() {
  const field = $("#apiBaseUrlInput");
  const status = $("#apiConnectionStatus");
  if (field) field.value = API_BASE_URL;
  if (status) {
    const nativeLocalhost = location.hostname === "localhost" && !location.port;
    status.textContent = API_BASE_URL
      ? "A custom backend URL is saved on this device."
      : nativeLocalhost
        ? "No backend URL is set. The installed app needs the HTTPS URL of your NOVA API."
        : "No custom URL is set. The app will try the current website origin.";
  }
}
async function probeBackendConnection() {
  const status = $("#apiConnectionStatus");
  const testButton = $("#testApiConnection");
  if (testButton) testButton.disabled = true;
  if (status) status.textContent = "Checking NOVA API…";
  const nativeLocalhost = location.hostname === "localhost" && !location.port;
  if (!API_BASE_URL && nativeLocalhost) {
    if (status) status.textContent = "Enter your deployed HTTPS NOVA API URL first.";
    if (testButton) testButton.disabled = false;
    throw new Error("This installed app needs the HTTPS URL of your deployed NOVA API.");
  }
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 10000);
  try {
    const response = await fetch(API_BASE_URL + "/api/health", {
      method: "GET", cache: "no-store", signal: controller.signal
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok || data.status !== "ok") {
      throw new Error(data.detail || "The URL did not return a healthy NOVA API.");
    }
    if (status) {
      status.textContent = "Connected · NOVA API " + (data.version || "") +
        (data.provider_configured ? " · model provider configured" : " · model provider still needs server setup");
    }
    return data;
  } catch (error) {
    const message = error.name === "AbortError"
      ? "Connection timed out. Check the URL and server availability."
      : (error.message || "Could not reach the NOVA API.");
    if (status) status.textContent = message;
    throw new Error(message);
  } finally {
    clearTimeout(timeout);
    if (testButton) testButton.disabled = false;
  }
}
async function refreshBackendFeatures() {
  await Promise.allSettled([
    loadAuthConfiguration(),
    loadAvailableModels(),
    refreshKnowledgeStatus(),
    refreshIntegrationStatuses()
  ]);
}
$("#saveApiBaseUrl")?.addEventListener("click", async () => {
  const field = $("#apiBaseUrlInput");
  const status = $("#apiConnectionStatus");
  const button = $("#saveApiBaseUrl");
  try {
    const normalized = normalizeApiBaseUrl(field?.value || "");
    API_BASE_URL = normalized;
    try {
      if (normalized) localStorage.setItem(API_BASE_STORAGE_KEY, normalized);
      else localStorage.removeItem(API_BASE_STORAGE_KEY);
    } catch {
      throw new Error("This device could not save the backend URL. Check browser storage settings.");
    }
    renderBackendConnectionSetting();
    if (status) status.textContent = "Backend URL saved. Checking connection…";
    if (button) button.disabled = true;
    try {
      await probeBackendConnection();
      await refreshBackendFeatures();
      toast("NOVA backend connected.");
    } catch (error) {
      if (status) status.textContent = "URL saved, but connection failed: " + error.message;
      toast("Backend URL saved, but NOVA is not reachable yet.");
    }
  } catch (error) {
    if (status) status.textContent = error.message;
    toast(error.message);
  } finally {
    if (button) button.disabled = false;
  }
});
$("#testApiConnection")?.addEventListener("click", async () => {
  try {
    await probeBackendConnection();
    await refreshBackendFeatures();
    toast("NOVA API connection verified.");
  } catch (error) {
    toast(error.message);
  }
});
renderBackendConnectionSetting();

function enterWorkspace(name = "Nova Guest", email = "Demo workspace") {
  authScreen.hidden = true;
  workspace.hidden = false;
  const firstName = (name || "Nova Guest").trim().split(/\s+/)[0];
  $("#profileName").textContent = name;
  $("#profileEmail").textContent = email;
  $("#profileAvatar").textContent = firstName.charAt(0).toUpperCase() || "N";
  $("#settingsName").textContent = name;
  $("#settingsEmail").textContent = email;
  $("#settingsAvatar").textContent = firstName.charAt(0).toUpperCase() || "N";
  $("#greetingName").textContent = firstName;
  navigate("home");
}
$("#demoEnter").addEventListener("click", () => enterWorkspace());

function navigate(view) {
  const valid = ["home", "chat", "projects", "library", "control", "settings"];
  if (!valid.includes(view)) view = "home";
  currentView = view;
  $$(".view").forEach(section => section.classList.toggle("active", section.id === "view-" + view));
  $$(".nav-item[data-view]").forEach(button => button.classList.toggle("active", button.dataset.view === view));
  const titles = {home:"Overview",chat:"AI Assistant",projects:"Projects",library:"Knowledge library",control:"Control centre",settings:"Settings"};
  $("#pageTitle").textContent = titles[view];
  sidebar.classList.remove("open");
  if (view === "chat") setTimeout(() => input.focus(), 80);
  if (view === "control") loadEvaluationHistory();
  if (view === "settings") { loadMemory(); loadMemoryItems(); loadLearningInsights(); }
}
$$("[data-view]").forEach(button => button.addEventListener("click", event => {
  event.preventDefault();
  navigate(button.dataset.view);
}));
$("#menuButton").addEventListener("click", () => sidebar.classList.toggle("open"));
document.addEventListener("click", event => {
  const menu = $("#menuButton");
  if (window.innerWidth <= 760 && sidebar.classList.contains("open") &&
      !sidebar.contains(event.target) && !menu.contains(event.target)) sidebar.classList.remove("open");
});

function addMessage(text, kind) {
  const el = document.createElement("div");
  el.className = "message " + kind;
  el.textContent = text;
  messages.appendChild(el);
  el.scrollIntoView({behavior:"smooth",block:"nearest"});
  return el;
}
function setBusy(busy) {
  const button = $(".send-button");
  button.disabled = busy;
  button.textContent = busy ? "…" : "↑";
  input.disabled = busy;
  chatForm.setAttribute("aria-busy", String(busy));
}
async function sendMessage(raw) {
  const text = raw.trim();
  if (!text || $(".send-button").disabled) return;
  welcome.hidden = true;
  conversation.push({role:"user",content:text});
  addMessage(text,"user");
  input.value = "";
  input.style.height = "auto";
  setBusy(true);
  const pending = addMessage("NOVA is thinking…","system");
  try {
    const response = await fetch(API_BASE_URL + "/api/chat", {
      method:"POST",
      headers:{"Content-Type":"application/json", ...(getAccessToken() ? {Authorization:"Bearer " + getAccessToken()} : {})},
      body:JSON.stringify({messages:conversation.slice(-20), ...(selectedModel ? {model:selectedModel} : {}), mode:selectedMode, use_knowledge:Boolean($("#useKnowledge")?.checked && getAccessToken())})
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || "NOVA could not answer. Please try again.");
    if (typeof data.reply !== "string" || !data.reply.trim()) throw new Error("NOVA received an empty response.");
    pending.textContent = data.reply;
    if (data.sources?.length) pending.textContent += "\n\nSources: " + [...new Set(data.sources.map(item => item.filename).filter(Boolean))].join(", ");
    pending.className = "message assistant";
    conversation.push({role:"assistant",content:data.reply});
    renderResponseInsights(pending, data);
    await persistConversation();
  } catch (error) {
    pending.textContent = error.message || "Unable to connect to NOVA. Check the backend connection.";
    pending.className = "message system";
    conversation.pop();
  } finally {
    setBusy(false);
    input.focus();
  }
}
chatForm.addEventListener("submit", event => {
  event.preventDefault();
  sendMessage(input.value);
});
input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight,140) + "px";
});

async function persistConversation() {
  if (!getAccessToken() || !conversation.length) return;
  const firstUser = conversation.find(item => item.role === "user");
  if (!conversationTitle && firstUser) conversationTitle = firstUser.content.slice(0, 72);
  try {
    const response = await fetch(API_BASE_URL + "/api/conversations", {
      method:"POST", headers:{"Content-Type":"application/json",Authorization:"Bearer " + getAccessToken()},
      body:JSON.stringify({...(activeConversationId ? {id:activeConversationId} : {}),title:conversationTitle || "New conversation",messages:conversation.slice(-100)})
    });
    const data = await response.json().catch(()=>({}));
    if (!response.ok) throw new Error(data.detail || "Conversation could not be saved.");
    activeConversationId = data.id || activeConversationId;
    await loadConversationHistory();
  } catch (error) { toast(error.message); }
}

async function loadConversationHistory() {
  const list = $("#historyList");
  if (!list || !getAccessToken()) return;
  try {
    const response = await fetch(API_BASE_URL + "/api/conversations", {headers:{Authorization:"Bearer " + getAccessToken()}});
    const data = await response.json().catch(()=>({}));
    if (!response.ok) throw new Error(data.detail || "Could not load saved conversations.");
    list.replaceChildren();
    (data.conversations || []).forEach(item => {
      const button = document.createElement("button");
      button.type = "button"; button.className = "history-item"; button.textContent = item.title || "Untitled conversation";
      button.addEventListener("click", () => openSavedConversation(item.id));
      list.appendChild(button);
    });
    if (!(data.conversations || []).length) {
      const empty = document.createElement("p"); empty.className = "history-empty";
      empty.textContent = "Your saved conversations will appear here."; list.appendChild(empty);
    }
  } catch (error) { toast(error.message); }
}

async function openSavedConversation(id) {
  if (!getAccessToken()) return;
  try {
    const response = await fetch(API_BASE_URL + "/api/conversations/" + encodeURIComponent(id), {headers:{Authorization:"Bearer " + getAccessToken()}});
    const data = await response.json().catch(()=>({}));
    if (!response.ok) throw new Error(data.detail || "Could not open this conversation.");
    activeConversationId = data.id; conversationTitle = data.title || "";
    conversation.splice(0, conversation.length, ...(data.messages || []));
    messages.replaceChildren(); welcome.hidden = conversation.length > 0;
    conversation.forEach(item => addMessage(item.content, item.role === "assistant" ? "assistant" : "user"));
    navigate("chat");
  } catch (error) { toast(error.message); }
}

function startNewChat(prompt = "") {
  activeConversationId = null;
  conversationTitle = "";
  conversation.length = 0;
  messages.replaceChildren();
  welcome.hidden = false;
  navigate("chat");
  if (prompt) {
    input.value = prompt;
    input.focus();
  } else {
    input.value = "";
    setTimeout(() => input.focus(), 80);
  }
}
$("#newChat").addEventListener("click", () => startNewChat());
$$("[data-action='new-chat']").forEach(button => button.addEventListener("click", () => startNewChat()));
$$("[data-prompt]").forEach(button => button.addEventListener("click", () => startNewChat(button.dataset.prompt)));
$("#clearChats").addEventListener("click", async () => {
  if (!getAccessToken()) { toast("Sign in to manage saved conversations."); return; }
  if (!confirm("Delete all saved conversations? This cannot be undone.")) return;
  const response = await fetch(API_BASE_URL + "/api/conversations", {method:"DELETE",headers:{Authorization:"Bearer " + getAccessToken()}});
  if (!response.ok) { toast("Could not clear saved conversations."); return; }
  activeConversationId = null; conversationTitle = ""; conversation.length = 0; messages.replaceChildren();
  await loadConversationHistory(); toast("Saved conversations cleared.");
});
$("#signOut").addEventListener("click", async () => {
  if (getAccessToken()) { try { await fetch(API_BASE_URL + "/api/auth/logout", {method:"POST",headers:{Authorization:"Bearer " + getAccessToken()}}); } catch {} }
  clearAuthSession();
  activeConversationId = null; conversationTitle = ""; conversation.length = 0;
  $("#historyList").replaceChildren();
  if ($("#memoryEditor")) $("#memoryEditor").value = "";
  if ($("#memoryItemsList")) $("#memoryItemsList").replaceChildren();
  if ($("#learningInsights")) $("#learningInsights").replaceChildren();
  workspace.hidden = true;
  authScreen.hidden = false;
  authForm.reset();
  setAuthMode("signin");
  toast("You have exited the demo workspace.");
});
$("#helpButton").addEventListener("click", () => toast("NOVA AI is an early NovaTech product preview."));

$("#createProject").addEventListener("click", () => $("#projectDialog").showModal());
$("#emptyCreateProject").addEventListener("click", () => $("#projectDialog").showModal());
$("#projectForm").addEventListener("submit", event => {
  if (event.submitter && event.submitter.value === "cancel") return;
  event.preventDefault();
  const name = $("#projectName").value.trim();
  const description = $("#projectDescription").value.trim();
  if (!name) return;
  projects.push({name,description});
  const list = $("#projectList");
  const card = document.createElement("article");
  card.className = "project-card";
  const title = document.createElement("b");
  title.textContent = name;
  const desc = document.createElement("p");
  desc.textContent = description || "A new idea taking shape.";
  const status = document.createElement("small");
  status.textContent = "LOCAL PREVIEW · NOT SAVED";
  card.append(title,desc,status);
  list.appendChild(card);
  $("#projectName").value = "";
  $("#projectDescription").value = "";
  $("#projectDialog").close();
  toast("Demo project added to this session.");
});
async function knowledgeRequest(path, options = {}) {
  const token = getAccessToken();
  if (!token) throw new Error("Sign in to your NOVA account before using the private library.");
  const headers = {...(options.headers || {}), Authorization:"Bearer " + token};
  const response = await fetch(API_BASE_URL + path, {...options, headers});
  const data = await response.json().catch(()=>({}));
  if (!response.ok) throw new Error(data.detail || "Knowledge request failed.");
  return data;
}
function knowledgeNotice(message, error = false) {
  const el = $("#knowledgeNotice");
  if (!el) return;
  el.textContent = message;
  el.classList.toggle("error", error);
}
async function refreshKnowledgeStatus() {
  const targets = [$("#knowledgeStatus"), $("#knowledgeEngineStatus")].filter(Boolean);
  if (!targets.length) return;
  try {
    const response = await fetch(API_BASE_URL + "/api/knowledge/status");
    const status = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(status.detail || "Knowledge status unavailable.");
    const label = status.upload_enabled
      ? (status.semantic_search ? "Connected · semantic + keyword search" : "Connected · keyword search; embeddings not configured")
      : "Database setup required";
    targets.forEach(target => { target.textContent = label; });
    if (!status.upload_enabled) knowledgeNotice(status.reason || "NOVA database setup is required.", true);
    else knowledgeNotice(getAccessToken() ? "Your private library is ready." : "Sign in to access your documents.");
  } catch {
    targets.forEach(target => { target.textContent = "Backend not connected"; });
    knowledgeNotice("Connect the NOVA backend to activate document tools.", true);
  }
}
async function refreshKnowledgeDocuments() {
  const target = $("#knowledgeDocuments");
  if (!target) return;
  if (!getAccessToken()) {
    target.replaceChildren();
    const empty = document.createElement("p");
    empty.className = "muted-note";
    empty.textContent = "Sign in to view your private documents.";
    target.append(empty);
    $("#knowledgeCount").textContent = "Private library";
    return;
  }
  try {
    const rows = await knowledgeRequest("/api/knowledge/documents");
    target.replaceChildren();
    $("#knowledgeCount").textContent = rows.length + (rows.length === 1 ? " document" : " documents");
    if (!rows.length) {
      const empty = document.createElement("p");
      empty.className = "muted-note";
      empty.textContent = "Your library is empty. Upload a note or project document to begin.";
      target.append(empty);
    }
    rows.forEach(doc => {
      const card = document.createElement("article");
      card.className = "knowledge-document";
      const badge = document.createElement("span");
      badge.className = "knowledge-file-icon";
      badge.textContent = doc.filename.toLowerCase().endsWith(".pdf") ? "PDF" : "DOC";
      const info = document.createElement("div");
      const title = document.createElement("b");
      title.textContent = doc.filename;
      const meta = document.createElement("small");
      meta.textContent = (doc.status || "uploaded") + " · " + new Date(doc.created_at).toLocaleDateString();
      info.append(title, meta);
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "Delete";
      remove.addEventListener("click", async () => {
        if (!confirm("Delete " + doc.filename + " from your private library?")) return;
        try {
          await knowledgeRequest("/api/knowledge/documents/" + encodeURIComponent(doc.id), {method:"DELETE"});
          await refreshKnowledgeDocuments();
          knowledgeNotice("Document deleted.");
        } catch (error) { knowledgeNotice(error.message, true); }
      });
      card.append(badge, info, remove);
      target.append(card);
    });
  } catch (error) { knowledgeNotice(error.message, true); }
}
$("#addResource")?.addEventListener("click", () => {
  if (!getAccessToken()) { knowledgeNotice("Sign in to your NOVA account before uploading documents.", true); return; }
  $("#knowledgeFileInput").click();
});
$("#knowledgeFileInput")?.addEventListener("change", async event => {
  const file = event.target.files?.[0];
  if (!file) return;
  if (file.size > 5 * 1024 * 1024) { knowledgeNotice("This file is larger than the 5 MB limit.", true); event.target.value = ""; return; }
  $("#addResource").disabled = true;
  knowledgeNotice("Uploading and preparing " + file.name + "…");
  try {
    const form = new FormData();
    form.append("file", file);
    const result = await knowledgeRequest("/api/knowledge/upload", {method:"POST", body:form});
    knowledgeNotice(file.name + " added. " + result.chunks_created + " searchable sections created." + (result.semantic_indexed ? " Semantic index ready." : " Keyword search ready; add an embedding provider to enable meaning-based search."));
    await refreshKnowledgeDocuments();
  } catch (error) { knowledgeNotice(error.message, true); }
  finally { $("#addResource").disabled = false; event.target.value = ""; }
});
$("#knowledgeSearchForm")?.addEventListener("submit", async event => {
  event.preventDefault();
  const query = $("#knowledgeSearchInput").value.trim();
  if (!query) return;
  const results = $("#knowledgeResults");
  results.hidden = false;
  results.replaceChildren();
  const loading = document.createElement("p");
  loading.textContent = "Searching your library…";
  results.append(loading);
  try {
    const data = await knowledgeRequest("/api/knowledge/search", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({query,limit:8})});
    results.replaceChildren();
    if (!data.results?.length) {
      const empty = document.createElement("p");
      empty.textContent = "No matching sections found.";
      results.append(empty);
      return;
    }
    const modeLabel = document.createElement("small");
    modeLabel.textContent = data.search_mode === "hybrid" ? "Meaning + keyword search" : "Keyword search";
    results.append(modeLabel);
    data.results.forEach(item => {
      const card = document.createElement("article");
      card.className = "knowledge-result";
      const title = document.createElement("b");
      title.textContent = item.filename || "Document";
      const excerpt = document.createElement("p");
      excerpt.textContent = item.chunk_content || "";
      card.append(title, excerpt);
      results.append(card);
    });
  } catch (error) {
    results.replaceChildren();
    const p = document.createElement("p");
    p.textContent = error.message;
    results.append(p);
  }
});
$("#reindexKnowledge")?.addEventListener("click", async () => {
  const button = $("#reindexKnowledge");
  if (!getAccessToken()) { knowledgeNotice("Sign in before indexing your private documents.", true); return; }
  button.disabled = true;
  knowledgeNotice("Creating meaning-based indexes for existing document sections…");
  try {
    const result = await knowledgeRequest("/api/knowledge/reindex", {method:"POST"});
    knowledgeNotice(result.indexed
      ? result.indexed + " sections indexed for meaning-based search." + (result.limit_reached ? " The 500-section batch limit was reached; press again to continue." : "")
      : "All existing sections are already indexed.");
  } catch (error) {
    knowledgeNotice(error.message, true);
  } finally {
    button.disabled = false;
  }
});
$("#refreshKnowledge")?.addEventListener("click", async () => {
  await refreshKnowledgeStatus();
  await refreshKnowledgeDocuments();
});
$("#useKnowledge")?.addEventListener("change", event => {
  if (event.target.checked && !getAccessToken()) {
    event.target.checked = false;
    toast("Sign in to use your private knowledge library.");
  }
});
refreshKnowledgeStatus();


$$(".settings-tab").forEach(button => button.addEventListener("click", () => {
  $$(".settings-tab").forEach(tab => tab.classList.toggle("active", tab === button));
  $$(".settings-panel").forEach(panel => panel.classList.toggle("active", panel.id === "settings-" + button.dataset.settings));
}));
$("#themeSelect").addEventListener("change", event => {
  document.body.classList.toggle("light", event.target.value === "light");
  toast(event.target.value === "light" ? "Light theme enabled for this session." : "Dark theme enabled for this session.");
});
document.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    startNewChat();
  }
  if (event.key === "Escape") sidebar.classList.remove("open");
});
setAuthMode("signin");


const modelSelect = $("#modelSelect");
const modeSelect = $("#modeSelect");
modeSelect?.addEventListener("change", event => {
  selectedMode = event.target.value;
  toast("Response mode changed for the next message.");
});
$("#saveIntelligence")?.addEventListener("click", () => {
  if (!selectedModel) {
    toast("No approved model is available. Connect the backend first.");
    return;
  }
  selectedMode = modeSelect?.value || "general";
  $("#intelligenceStatus").textContent = "Approved model and response mode are ready for your next chat. Tool switches remain previews until integrations are connected.";
  toast("Intelligence settings applied to this session.");
});
$("#openKnowledge")?.addEventListener("click", () => navigate("library"));
if ("serviceWorker" in navigator && location.protocol.startsWith("http")) {
  window.addEventListener("load", () => navigator.serviceWorker.register("./service-worker.js").catch(() => {}));
}


// Model options come from the server allowlist, never from arbitrary client input.
async function loadAvailableModels() {
  const select = $("#modelSelect");
  if (!select) return;
  try {
    const response = await fetch(API_BASE_URL + "/api/models");
    if (!response.ok) throw new Error("Model service unavailable");
    const data = await response.json();
    select.replaceChildren();
    if (!data.models || data.models.length === 0) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "No models configured on server";
      select.append(option);
      selectedModel = "";
      return;
    }
    for (const item of data.models) {
      const option = document.createElement("option");
      option.value = item.id;
      option.textContent = item.label || item.id;
      select.append(option);
    }
    const savedModel = prefRead(prefKeys.model, "");
    select.value = data.models.some(item => item.id === savedModel) ? savedModel : (data.default || data.models[0].id);
    selectedModel = select.value;
    $("#intelligenceStatus").textContent = data.configured ? "Approved models loaded from the server." : "Model IDs loaded. Provider credentials still need server setup.";
  } catch {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "Connect NOVA backend to load models";
    select.replaceChildren(option);
    selectedModel = "";
  }
}
$("#refreshEvaluationHistory")?.addEventListener("click", loadEvaluationHistory);
$("#modelSelect")?.addEventListener("change", event => {
  selectedModel = event.target.value;
  prefWrite(prefKeys.model, selectedModel);
  toast(selectedModel ? "Approved model selected." : "No server model selected.");
});
loadAvailableModels();



/* Integration catalogue: descriptions reflect the capabilities actually shipped. */
const integrationDescriptions = {
  "Web research": "Available now: public web search, bounded safe page reading, source links and claim-level evidence checks. It does not sign in to private websites or browse your accounts.",
  "Knowledge base": "Available when the NOVA database is connected: shared core knowledge and your private document library. Private files require sign-in and row-level security.",
  "Code workspace": "Not yet connected inside NOVA. Repository access needs a dedicated, user-approved GitHub integration and scoped permissions.",
  "File tools": "Partially available through Knowledge Library uploads for supported document formats. General-purpose file management and arbitrary desktop file access are not implemented.",
  "Calendar": "Not connected yet. Calendar access requires an authorised provider connection and explicit event permissions.",
  "Voice & vision": "Not connected in this NOVA deployment. Image and audio workflows need their own processing pipeline and user-initiated permissions."
};
$$("[data-integration]").forEach(button => button.addEventListener("click", () => {
  const name = button.dataset.integration;
  $("#integrationTitle").textContent = name;
  $("#integrationDescription").textContent = integrationDescriptions[name] || "This integration is planned.";
  $("#integrationDialog").showModal();
}));

/* Schedule builder saves local drafts only; it does not run background jobs. */
const scheduleForm = $("#scheduleForm");
if (scheduleForm) {
  $("#scheduleTimezone").textContent = Intl.DateTimeFormat().resolvedOptions().timeZone || "Device time zone";
  const dateField = $("#scheduleAt");
  const localNow = new Date(Date.now() - new Date().getTimezoneOffset() * 60000);
  dateField.min = localNow.toISOString().slice(0,16);
  scheduleForm.addEventListener("submit", event => {
    event.preventDefault();
    const title = $("#scheduleTitle").value.trim();
    const at = $("#scheduleAt").value;
    const repeat = $("#scheduleRepeat").value;
    if (!title || !at) return;
    scheduleDrafts.push({title, at, repeat});
    renderScheduleDrafts();
    scheduleForm.reset();
    dateField.min = new Date(Date.now() - new Date().getTimezoneOffset() * 60000).toISOString().slice(0,16);
    toast("Schedule draft saved on this device. It will not run automatically yet.");
  });
}
function renderScheduleDrafts() {
  const target = $("#scheduleDrafts");
  if (!target) return;
  target.replaceChildren();
  if (!scheduleDrafts.length) {
    const empty = document.createElement("p");
    empty.className = "muted-note";
    empty.textContent = "No schedule drafts yet. Drafts are local previews and will not run automatically.";
    target.append(empty);
    return;
  }
  scheduleDrafts.forEach((draft, index) => {
    const card = document.createElement("article");
    card.className = "schedule-draft";
    const copy = document.createElement("div");
    const title = document.createElement("b");
    title.textContent = draft.title;
    const details = document.createElement("small");
    details.textContent = new Date(draft.at).toLocaleString() + " · " + draft.repeat + " · draft only";
    copy.append(title, details);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", "Remove schedule draft");
    remove.addEventListener("click", () => {
      scheduleDrafts.splice(index, 1);
      renderScheduleDrafts();
    });
    card.append(copy, remove);
    target.append(card);
  });
}

/* Android / desktop PWA install prompt. */
window.addEventListener("beforeinstallprompt", event => {
  event.preventDefault();
  installPromptEvent = event;
  const button = $("#installApp");
  if (button) button.hidden = false;
});
$("#installApp")?.addEventListener("click", async () => {
  if (!installPromptEvent) {
    toast("Open your browser menu and choose Add to Home screen when available.");
    return;
  }
  installPromptEvent.prompt();
  await installPromptEvent.userChoice;
  installPromptEvent = null;
  $("#installApp").hidden = true;
});
window.addEventListener("appinstalled", () => {
  $("#installApp").hidden = true;
  toast("NOVA has been installed on this device.");
});
$("#clearSessionData")?.addEventListener("click", () => {
  conversation.length = 0;
  projects.length = 0;
  scheduleDrafts.length = 0;
  messages.replaceChildren();
  $("#projectList")?.replaceChildren();
  renderScheduleDrafts();
  welcome.hidden = false;
  toast("Current demo session cleared.");
});


/* Local display preferences only; never store credentials or chat content here. */
const prefKeys = {theme:"nova.theme", compact:"nova.compact", motion:"nova.reduceMotion", mode:"nova.mode", model:"nova.model", capabilities:"nova.capabilities"};
function prefRead(key, fallback) {
  try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; }
}
function prefWrite(key, value) {
  try { localStorage.setItem(key, value); } catch {}
}
function applyPreferences() {
  const theme = prefRead(prefKeys.theme, "dark");
  const compact = prefRead(prefKeys.compact, "false") === "true";
  const reduceMotion = prefRead(prefKeys.motion, "false") === "true";
  document.body.classList.toggle("light", theme === "light");
  document.body.classList.toggle("compact", compact);
  document.body.classList.toggle("reduce-motion", reduceMotion);
  if ($("#themeSelect")) $("#themeSelect").value = theme;
  if ($("#compactMode")) $("#compactMode").checked = compact;
  if ($("#reduceMotion")) $("#reduceMotion").checked = reduceMotion;
  selectedMode = prefRead(prefKeys.mode, "general");
  if ($("#modeSelect")) $("#modeSelect").value = selectedMode;
  let capabilities = {};
  try { capabilities = JSON.parse(prefRead(prefKeys.capabilities, "{}")); } catch {}
  $$("[data-capability]").forEach(item => {
    if (Object.prototype.hasOwnProperty.call(capabilities, item.dataset.capability)) item.checked = Boolean(capabilities[item.dataset.capability]);
  });
}
applyPreferences();
$("#themeSelect")?.addEventListener("change", event => {
  prefWrite(prefKeys.theme, event.target.value);
  document.body.classList.toggle("light", event.target.value === "light");
});
$("#compactMode")?.addEventListener("change", event => {
  prefWrite(prefKeys.compact, String(event.target.checked));
  document.body.classList.toggle("compact", event.target.checked);
});
$("#reduceMotion")?.addEventListener("change", event => {
  prefWrite(prefKeys.motion, String(event.target.checked));
  document.body.classList.toggle("reduce-motion", event.target.checked);
});
modeSelect?.addEventListener("change", event => {
  selectedMode = event.target.value;
  prefWrite(prefKeys.mode, selectedMode);
});
$("#saveIntelligence")?.addEventListener("click", () => {
  const capabilities = {};
  $$("[data-capability]").forEach(item => { capabilities[item.dataset.capability] = item.checked; });
  prefWrite(prefKeys.capabilities, JSON.stringify(capabilities));
});

async function refreshIntegrationStatuses() {
  try {
    const response = await fetch(API_BASE_URL + "/api/tools");
    if (!response.ok) return;
    const data = await response.json();
    for (const tool of data.tools || []) {
      const target = document.querySelector('[data-integration-status="' + tool.id + '"]');
      if (target) target.textContent = tool.status === "connected" ? "Connected" : "Planned";
    }
  } catch {
    $$("[data-integration-status]").forEach(target => { target.textContent = "Backend offline"; });
  }
}
refreshIntegrationStatuses();


/* User-controlled multi-item memory and aggregate learning insights. */
async function memoryItemsRequest(path, method = "GET", body = undefined) {
  const token = getAccessToken();
  if (!token) throw new Error("Sign in to manage private memory items.");
  const response = await fetch(API_BASE_URL + path, {
    method,
    headers:{"Content-Type":"application/json",Authorization:"Bearer " + token},
    ...(body === undefined ? {} : {body:JSON.stringify(body)})
  });
  const data = await response.json().catch(()=>({}));
  if (!response.ok) throw new Error(data.detail || "Memory item request failed.");
  return data;
}
async function loadMemoryItems() {
  const list = $("#memoryItemsList");
  if (!list) return;
  if (!getAccessToken()) { list.textContent = "Sign in to manage private memory items."; return; }
  try {
    const data = await memoryItemsRequest("/api/memory/items?status=all&limit=50");
    list.replaceChildren();
    const items = Array.isArray(data.items) ? data.items : [];
    if (!items.length) { list.append(makeElement("p","muted-note","No memory items saved yet.")); return; }
    items.forEach(item => {
      const card = makeElement("article","memory-item-entry");
      const heading = makeElement("div","memory-item-top");
      heading.append(makeElement("strong","",item.title),makeElement("small","",item.category + " · " + item.status));
      card.append(heading,makeElement("p","memory-item-copy",item.content));
      const actions = makeElement("div","memory-item-controls");
      const toggleLabel = makeElement("label","memory-item-consent");
      const toggle = document.createElement("input");
      toggle.type = "checkbox"; toggle.checked = Boolean(item.use_in_chat); toggle.disabled = item.status !== "active";
      toggle.addEventListener("change", async () => {
        toggle.disabled = true;
        try { await memoryItemsRequest("/api/memory/items/" + encodeURIComponent(item.id),"PATCH",{use_in_chat:toggle.checked}); toast("Memory preference updated."); }
        catch(error) { toggle.checked = !toggle.checked; toast(error.message); }
        finally { toggle.disabled = item.status !== "active"; }
      });
      toggleLabel.append(toggle,document.createTextNode("Use in relevant chats"));
      actions.append(toggleLabel);
      const statusButton = makeElement("button","secondary-button",item.status === "active" ? "Archive" : "Restore");
      statusButton.type = "button";
      statusButton.addEventListener("click", async () => {
        statusButton.disabled = true;
        try { await memoryItemsRequest("/api/memory/items/" + encodeURIComponent(item.id),"PATCH",{status:item.status === "active" ? "archived" : "active"}); await loadMemoryItems(); toast("Memory item updated."); }
        catch(error) { toast(error.message); statusButton.disabled = false; }
      });
      const deleteButton = makeElement("button","secondary-button","Delete");
      deleteButton.type = "button";
      deleteButton.addEventListener("click", async () => {
        if (!confirm("Delete this saved memory item?")) return;
        deleteButton.disabled = true;
        try { await memoryItemsRequest("/api/memory/items/" + encodeURIComponent(item.id),"DELETE"); await loadMemoryItems(); toast("Memory item deleted."); }
        catch(error) { toast(error.message); deleteButton.disabled = false; }
      });
      actions.append(statusButton,deleteButton);
      card.append(actions);
      list.append(card);
    });
  } catch(error) { list.textContent = error.message; }
}
async function loadLearningInsights() {
  const panel = $("#learningInsights");
  if (!panel) return;
  if (!getAccessToken()) { panel.textContent = "Sign in to view your private learning insights."; return; }
  try {
    const response = await fetch(API_BASE_URL + "/api/learning/insights",{headers:{Authorization:"Bearer " + getAccessToken()}});
    const data = await response.json().catch(()=>({}));
    if (!response.ok) throw new Error(data.detail || "Learning insights unavailable.");
    panel.replaceChildren();
    const average = data.average_user_rating === null ? "No ratings yet" : data.average_user_rating + " / 5";
    panel.append(makeElement("div","learning-insight-stat","Average rating: " + average));
    panel.append(makeElement("div","learning-insight-stat","Rated responses: " + (data.rated_records || 0)));
    panel.append(makeElement("div","learning-insight-stat","Low ratings to review: " + (data.low_rating_count || 0)));
    const distribution = makeElement("p","muted-note","Ratings 1–5: " + Object.entries(data.rating_distribution || {}).map(([key,value])=>key+": "+value).join(" · "));
    panel.append(distribution);
    panel.append(makeElement("p","muted-note",data.model_weights_changed ? "Model weights changed." : "Analysis only — model weights were not changed."));
  } catch(error) { panel.textContent = error.message; }
}
$("#memoryItemForm")?.addEventListener("submit", async event => {
  event.preventDefault();
  const button = $("#saveMemoryItem");
  if (!getAccessToken()) { toast("Sign in to save private memory."); return; }
  button.disabled = true;
  try {
    await memoryItemsRequest("/api/memory/items","POST",{
      category:$("#memoryItemCategory").value,
      title:$("#memoryItemTitle").value.trim(),
      content:$("#memoryItemContent").value.trim(),
      use_in_chat:$("#memoryItemUseInChat").checked
    });
    $("#memoryItemTitle").value = "";
    $("#memoryItemContent").value = "";
    $("#memoryItemUseInChat").checked = false;
    await loadMemoryItems();
    toast("Memory item saved.");
  } catch(error) { toast(error.message); }
  finally { button.disabled = false; }
});
$("#refreshMemoryItems")?.addEventListener("click",loadMemoryItems);
$("#refreshLearningInsights")?.addEventListener("click",loadLearningInsights);

/* User-controlled memory: only notes explicitly saved by the account owner are used. */
async function memoryRequest(method = "GET", body = undefined) {
  const token = getAccessToken();
  if (!token) throw new Error("Sign in to manage your private NOVA memory.");
  const response = await fetch(API_BASE_URL + "/api/memory", {
    method,
    headers:{"Content-Type":"application/json",Authorization:"Bearer " + token},
    ...(body === undefined ? {} : {body:JSON.stringify(body)})
  });
  const data = await response.json().catch(()=>({}));
  if (!response.ok) throw new Error(data.detail || "Memory request failed.");
  return data;
}
async function loadMemory() {
  const editor = $("#memoryEditor");
  if (!editor || !getAccessToken()) return;
  try {
    const data = await memoryRequest();
    editor.value = data.summary || "";
    $("#memoryStatus").textContent = data.summary ? "Your saved notes are active in signed-in chats." : "No memory notes saved yet.";
  } catch (error) {
    $("#memoryStatus").textContent = error.message;
  }
}
$("#saveMemory")?.addEventListener("click", async () => {
  const editor = $("#memoryEditor");
  if (!getAccessToken()) { toast("Sign in to save private memory."); return; }
  const button = $("#saveMemory");
  button.disabled = true;
  try {
    const data = await memoryRequest("PUT", {summary:editor.value});
    editor.value = data.summary || "";
    $("#memoryStatus").textContent = "Saved. NOVA can use these notes in your signed-in chats.";
    toast("NOVA memory saved.");
  } catch (error) {
    $("#memoryStatus").textContent = error.message;
    toast(error.message);
  } finally { button.disabled = false; }
});
$("#clearMemory")?.addEventListener("click", async () => {
  if (!getAccessToken()) { toast("Sign in to manage private memory."); return; }
  if (!confirm("Clear all your saved NOVA memory notes?")) return;
  const button = $("#clearMemory");
  button.disabled = true;
  try {
    await memoryRequest("DELETE");
    $("#memoryEditor").value = "";
    $("#memoryStatus").textContent = "Memory cleared. NOVA will no longer receive these notes.";
    toast("Saved memory cleared.");
  } catch (error) { toast(error.message); }
  finally { button.disabled = false; }
});

/* NOVA response intelligence: plans, source evidence, limits and human feedback. */
function makeElement(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined && text !== null) element.textContent = String(text);
  return element;
}
function renderResponseInsights(messageElement, data) {
  const plan=data.plan||{}, evidence=Array.isArray(data.evidence)?data.evidence:[], evaluation=data.evaluation||{}, research=data.research||{};
  const assumptions=Array.isArray(plan.assumption_ledger)?plan.assumption_ledger:[];
  const tools=Array.isArray(plan.tool_plan)?plan.tool_plan:[], tasks=Array.isArray(plan.tasks)?plan.tasks:[];
  if (!tasks.length && !evidence.length && !Object.keys(evaluation).length) return;
  const panel=makeElement("section","nova-response-insights");
  const heading=makeElement("div","nova-insights-heading"), copy=makeElement("div");
  copy.append(makeElement("strong","","How NOVA worked"),makeElement("small","",(plan.complexity||"direct")==="multi_step"?"Multi-step plan · one configured model":"Direct response · one configured model"));
  heading.append(copy,makeElement("span","nova-insights-mark","✳")); panel.append(heading);
  const planDetails=makeElement("details","nova-insight-section"); planDetails.open=true;
  planDetails.append(makeElement("summary","","Work plan ("+tasks.length+" steps)"));
  const taskList=makeElement("ol","nova-task-list");
  tasks.forEach((task,index)=>{const item=makeElement("li","nova-task-item");item.append(makeElement("span","nova-step-number",String(index+1)),makeElement("span","nova-task-copy",task.description||"Planned step"));taskList.append(item);});
  planDetails.append(taskList);panel.append(planDetails);
  if(tools.length){
    const detail=makeElement("details","nova-insight-section");detail.append(makeElement("summary","","Selected tools ("+tools.length+")"));
    const list=makeElement("div","nova-tool-list");
    tools.forEach(tool=>{const item=makeElement("div","nova-tool-item"),executed=tool.execution==="executed",ready=tool.execution==="available";const label=executed?"Executed":ready?"Available":tool.execution==="no_results"?"No results":tool.execution==="skipped"?"Skipped":tool.execution==="denied"?"Permission denied":tool.execution==="failed"?"Failed":"Not connected";item.append(makeElement("span","nova-tool-name",tool.name||tool.id),makeElement("span",executed||ready?"nova-tool-status ready":"nova-tool-status pending",label));if(tool.reason)item.append(makeElement("small","nova-tool-reason",tool.reason));if(tool.result_count!==undefined)item.append(makeElement("small","nova-tool-reason",tool.result_count+" sources"));if(tool.research_question_count!==undefined)item.append(makeElement("small","nova-tool-reason",tool.research_question_count+" research searches"));list.append(item);});
    detail.append(list);panel.append(detail);
  }
  const evidenceDetail=makeElement("details","nova-insight-section");evidenceDetail.append(makeElement("summary","","Evidence ("+evidence.length+")"));
  if(evidence.length){const list=makeElement("div","nova-evidence-list");const assessments=Array.isArray(research.source_assessments)?research.source_assessments:[];evidence.forEach(row=>{const assessment=assessments.find(source=>source.evidence_id===row.evidence_id)||{};const item=makeElement("article","nova-evidence-item");item.append(makeElement("strong","",(assessment.citation_id?"["+assessment.citation_id+"] ":"")+(row.source_name||"Knowledge source")),makeElement("small","",(row.evidence_id||"Evidence")+" · "+(row.source_type||"reference")+" · "+(row.status||"recorded")));if(assessment.reliability){item.append(makeElement("small","nova-source-quality","Source signal: "+assessment.reliability.tier.replaceAll("_"," ")));if(assessment.reliability.basis)item.append(makeElement("small","nova-source-id",assessment.reliability.basis));}if(assessment.page_reading){const page=assessment.page_reading;item.append(makeElement("small","nova-source-id",page.status==="full_page_read"?"Full page read":"Snippet fallback · page not verified"));item.append(makeElement("small","nova-source-id","Publication date: "+(page.published_date||"not found")));if(page.primary_source_signal)item.append(makeElement("small","nova-source-id","Primary-source domain signal: "+(page.primary_source_signal.likely_primary_domain?"possible":"not identified")+" (not proof)"));if(Array.isArray(assessment.page_passages)&&assessment.page_passages.length){const passages=makeElement("details","nova-insight-section");passages.append(makeElement("summary","","Extracted passages ("+assessment.page_passages.length+")"));assessment.page_passages.slice(0,4).forEach(text=>passages.append(makeElement("p","nova-muted",text)));item.append(passages);}}if(row.source_id)item.append(makeElement("small","nova-source-id","Source ID: "+row.source_id));if(row.source_url&&/^https:\/\//i.test(row.source_url)){const link=makeElement("a","nova-source-link","Open source ↗");link.href=row.source_url;link.target="_blank";link.rel="noopener noreferrer";item.append(link);}if(row.permission_scope)item.append(makeElement("small","nova-source-id","Access: "+row.permission_scope.replaceAll("_"," ")));list.append(item);});evidenceDetail.append(list);}
  else evidenceDetail.append(makeElement("p","nova-muted","No sources were retrieved for this response."));
  panel.append(evidenceDetail);
  const conflicts=Array.isArray(research.conflicts)?research.conflicts:[];
  if(research.citation_audit){const audit=research.citation_audit;const status=audit.status==="citations_present"?"Citation IDs linked to the evidence list":audit.status==="no_sources_available"?"No retrieved sources to cite":audit.status==="sources_available_but_not_cited"?"Sources were retrieved but the answer did not include inline citation IDs":"Some citation IDs do not match retrieved evidence";panel.append(makeElement("p","nova-metric-line",status));if(audit.unknown_ids&&audit.unknown_ids.length)panel.append(makeElement("p","nova-muted","Unmatched citation IDs: "+audit.unknown_ids.join(", ")));}
  const claimCheck=research.claim_verification;
  if(claimCheck&&Array.isArray(claimCheck.claims)){
    const summary=claimCheck.summary||{};
    const detail=makeElement("details","nova-insight-section");
    detail.append(makeElement("summary","","Claim-level evidence checks ("+(claimCheck.claim_count||0)+")"));
    detail.append(makeElement("p","nova-metric-line",(summary.supported||0)+" supported · "+(summary.partial||0)+" partial · "+(summary.needs_review||0)+" needs review · "+(summary.insufficient_or_uncited||0)+" insufficient/uncited"));
    const list=makeElement("div","nova-assumption-list");
    claimCheck.claims.forEach(claim=>{
      const item=makeElement("article","nova-assumption-item");
      item.append(makeElement("strong","","["+(claim.status||"unchecked").replaceAll("_"," ")+"] "+(claim.claim_id||"Claim")));
      item.append(makeElement("p","",claim.text||""));
      if(claim.citation_ids?.length)item.append(makeElement("small","nova-muted","Cited evidence: "+claim.citation_ids.join(", ")));
      if(claim.reason)item.append(makeElement("small","nova-muted",claim.reason));
      (claim.matched_evidence||[]).forEach(match=>item.append(makeElement("small","nova-source-id","Matched: "+(match.citation_id||"Evidence")+" · "+(match.source_name||"Source"))));
      list.append(item);
    });
    detail.append(list);
    (claimCheck.methodology||[]).forEach(note=>detail.append(makeElement("small","nova-muted",note)));
    panel.append(detail);
  }
  if(conflicts.length){const detail=makeElement("details","nova-insight-section");detail.append(makeElement("summary","","Possible source conflicts ("+conflicts.length+")"));const list=makeElement("div","nova-assumption-list");conflicts.forEach(conflict=>{const item=makeElement("article","nova-assumption-item");item.append(makeElement("strong","","Needs review · "+(conflict.topic||"Different claims")));(conflict.claims||[]).forEach(claim=>{item.append(makeElement("p","","["+(claim.citation_id||"Source")+"] "+(claim.source_name||"Source")+": "+(claim.claim||"")));if(claim.source_url&&/^https:\/\//i.test(claim.source_url)){const link=makeElement("a","nova-source-link","Open source ↗");link.href=claim.source_url;link.target="_blank";link.rel="noopener noreferrer";item.append(link);}});item.append(makeElement("small","",conflict.note||"Check context before concluding."));list.append(item);});detail.append(list);panel.append(detail);}
  if(Array.isArray(research.methodology)&&research.methodology.length){const detail=makeElement("details","nova-insight-section");detail.append(makeElement("summary","","How source reliability is assessed"));const list=makeElement("ul","nova-task-list");research.methodology.forEach(note=>list.append(makeElement("li","nova-task-item",note)));detail.append(list);panel.append(detail);}
  const multi=research.multi_stage||{}, batches=Array.isArray(multi.question_batches)?multi.question_batches:[], unresolved=Array.isArray(multi.unresolved_questions)?multi.unresolved_questions:[];
  if(batches.length){const detail=makeElement("details","nova-insight-section");detail.append(makeElement("summary","","Research rounds and question coverage ("+batches.length+" searches)"));const list=makeElement("div","nova-assumption-list");batches.forEach(batch=>{const item=makeElement("article","nova-assumption-item");item.append(makeElement("strong","",(batch.stage==="follow_up"?"Follow-up · ":"Question · ")+(batch.question_id||"Research question")),makeElement("p","",batch.question||batch.search_query||"Research query"),makeElement("small","",(batch.result_count||0)+" results · "+(batch.status||"completed")));list.append(item);});detail.append(list);if(multi.follow_up_attempts&&multi.follow_up_attempts.length)detail.append(makeElement("p","nova-muted",multi.follow_up_attempts.length+" targeted follow-up search(es) attempted."));if(unresolved.length){const gaps=makeElement("div","nova-assumption-list");unresolved.forEach(gap=>{const item=makeElement("article","nova-assumption-item");item.append(makeElement("strong","","Unresolved · "+(gap.question_id||"Question")),makeElement("p","",gap.question||""),makeElement("small","",gap.note||""));gaps.append(item);});detail.append(gaps);}if(multi.search_budget)detail.append(makeElement("small","nova-muted","Bounded search budget: "+multi.search_budget.actual_searches+" / "+(multi.search_budget.max_initial_questions+(multi.search_budget.max_primary_source_searches||0)+multi.search_budget.max_follow_up_searches)+" maximum searches."));panel.append(detail);}
  if(research.cross_batch_comparison){const comparison=research.cross_batch_comparison,detail=makeElement("details","nova-insight-section");detail.append(makeElement("summary","","Cross-batch comparison"));const list=makeElement("div","nova-assumption-list");(comparison.batches||[]).forEach(batch=>{const item=makeElement("article","nova-assumption-item");item.append(makeElement("strong","",batch.question_id||"Research question"),makeElement("small","",(batch.evidence_count||0)+" evidence items · "+((batch.domains||[]).length)+" distinct domains"));list.append(item);});detail.append(list);if(comparison.shared_sources&&comparison.shared_sources.length)detail.append(makeElement("p","nova-muted",comparison.shared_sources.length+" source overlap(s) appeared in more than one batch; repeated sources are not independent corroboration."));if(comparison.note)detail.append(makeElement("small","nova-muted",comparison.note));panel.append(detail);}
  if(research.multi_agent_research){
    const review=research.multi_agent_research;
    const detail=makeElement("details","nova-insight-section");
    const state=review.status==="completed"?"3 specialist calls completed":review.status==="disabled_by_default"?"Disabled by default":review.status==="partial"?"Partial specialist results":review.status==="unavailable"?"Specialist service unavailable":"Not run";
    detail.append(makeElement("summary","","Specialist research · "+state));
    if(review.status==="disabled_by_default"){
      detail.append(makeElement("p","nova-muted","Optional extra model calls are disabled. No additional provider requests were made."));
    } else {
      detail.append(makeElement("p","nova-metric-line",(review.specialist_count||0)+" / "+(review.requested_specialist_count||3)+" completed · "+(review.additional_provider_calls||0)+" additional requests"));
      if(review.disagreement_detected)detail.append(makeElement("p","nova-metric-line","Disagreement detected — human review required."));
      if(review.unanimous_verdict)detail.append(makeElement("p","nova-metric-line","Unanimous preliminary verdict: "+review.unanimous_verdict));
      const list=makeElement("div","nova-assumption-list");
      (Array.isArray(review.specialists)?review.specialists:[]).forEach(specialist=>{
        const item=makeElement("article","nova-assumption-item");
        item.append(makeElement("strong","",(specialist.role||"Specialist").replaceAll("_"," ")));
        if(specialist.verdict)item.append(makeElement("small","", "Verdict: "+specialist.verdict));
        if(specialist.review)item.append(makeElement("p","",specialist.review));
        if(specialist.failure)item.append(makeElement("small","nova-muted","Review unavailable: "+specialist.failure));
        list.append(item);
      });
      detail.append(list);
      detail.append(makeElement("small","nova-muted","Separate calls to the same configured model; not independent model diversity or proof of truth. The answer is not automatically rewritten."));
      if(review.human_review_required)detail.append(makeElement("p","nova-metric-line","Check the evidence and resolve disagreements before relying on this review."));
    }
    panel.append(detail);
  }
  if(research.confidence_assessment){const confidence=research.confidence_assessment;const detail=makeElement("details","nova-insight-section");detail.append(makeElement("summary","","Research confidence: "+(confidence.level||"limited")));const list=makeElement("ul","nova-task-list");(confidence.basis||[]).forEach(note=>list.append(makeElement("li","nova-task-item",note)));(confidence.limitations||[]).forEach(note=>list.append(makeElement("li","nova-task-item",note)));detail.append(list);panel.append(detail);}
  if(assumptions.length){const detail=makeElement("details","nova-insight-section");detail.append(makeElement("summary","","Assumptions & limits ("+assumptions.length+")"));const list=makeElement("div","nova-assumption-list");assumptions.forEach(row=>{const item=makeElement("article","nova-assumption-item");item.append(makeElement("strong","",row.status||"Note"),makeElement("p","",row.statement||""));if(row.basis)item.append(makeElement("small","",row.basis));list.append(item);});detail.append(list);panel.append(detail);}
  panel.append(makeElement("p","nova-metric-line",[(evaluation.planned_task_count||tasks.length)+" tasks",(evaluation.workstream_count||0)+" roles",(evaluation.evidence_count||evidence.length)+" evidence items",(evaluation.assumption_count||assumptions.length)+" limits"].join(" · ")));
  if(evaluation.quality_score_note)panel.append(makeElement("p","nova-muted",evaluation.quality_score_note));
  const feedback=makeElement("form","nova-feedback-form");feedback.append(makeElement("strong","","Was this answer helpful?"));
  const controls=makeElement("div","nova-feedback-controls"),label=makeElement("label","nova-feedback-label","Rating"),rating=makeElement("select","nova-feedback-rating");
  rating.setAttribute("aria-label","Rate this answer");
  [["","Choose 1–5"],["5","5 · Excellent"],["4","4 · Good"],["3","3 · Okay"],["2","2 · Needs work"],["1","1 · Not helpful"]].forEach(option=>{const node=makeElement("option","",option[1]);node.value=option[0];rating.append(node);});
  label.append(rating);const note=makeElement("textarea","nova-feedback-note");note.maxLength=1000;note.rows=2;note.placeholder="Optional: what should NOVA improve?";
  const submit=makeElement("button","secondary-button nova-feedback-submit","Save rating");submit.type="submit";
  const status=makeElement("small","nova-feedback-status",data.evaluation_record_id&&getAccessToken()?"You can save a rating privately to your account.":"Sign in before chatting to save a rating to your private history.");
  if(!data.evaluation_record_id||!getAccessToken()){rating.disabled=true;note.disabled=true;submit.disabled=true;}
  controls.append(label,submit);feedback.append(controls,note,status);
  feedback.addEventListener("submit",async event=>{event.preventDefault();if(!data.evaluation_record_id||!getAccessToken())return;const score=Number(rating.value);if(!score){status.textContent="Choose a rating from 1 to 5 first.";return;}submit.disabled=true;try{const response=await fetch(API_BASE_URL+"/api/evaluations/"+encodeURIComponent(data.evaluation_record_id)+"/feedback",{method:"POST",headers:{"Content-Type":"application/json",Authorization:"Bearer "+getAccessToken()},body:JSON.stringify({rating:score,feedback:note.value.trim()})});const result=await response.json().catch(()=>({}));if(!response.ok)throw new Error(result.detail||"Your rating could not be saved.");status.textContent="Rating saved. Thank you for helping improve NOVA.";submit.textContent="Saved";}catch(error){status.textContent=error.message;submit.disabled=false;}});
  panel.append(feedback);messageElement.insertAdjacentElement("afterend",panel);
}
async function loadEvaluationHistory() {
  const target=document.querySelector("#evaluationHistoryList"),status=document.querySelector("#evaluationHistoryStatus");
  if(!target||!status)return;
  if(!getAccessToken()){target.replaceChildren(makeElement("p","nova-muted","Sign in to view your private evaluation history."));status.textContent="Private account history";return;}
  status.textContent="Loading your recent evaluations…";target.replaceChildren();
  try{
    const response=await fetch(API_BASE_URL+"/api/evaluations",{headers:{Authorization:"Bearer "+getAccessToken()}});
    const data=await response.json().catch(()=>({}));if(!response.ok)throw new Error(data.detail||"Evaluation history is not available.");
    const records=Array.isArray(data.records)?data.records:[];status.textContent=records.length+" saved responses · newest first";
    if(!records.length){target.append(makeElement("p","nova-muted","No saved evaluations yet. Send a message while signed in to create the first record."));return;}
    records.forEach(record=>{const card=makeElement("article","nova-history-card"),top=makeElement("div","nova-history-top");top.append(makeElement("strong","",record.complexity==="multi_step"?"Multi-step response":"Direct response"),makeElement("time","",record.created_at?new Date(record.created_at).toLocaleString():"Saved response"));const metrics=makeElement("p","nova-history-metrics",(record.planned_task_count||0)+" tasks · "+(record.planned_tool_count||0)+" tools · "+(record.evidence_count||0)+" evidence · "+(record.assumption_count||0)+" assumptions");card.append(top,metrics,makeElement("small","nova-muted","Model: "+(record.model||"Not recorded")));if(record.user_rating)card.append(makeElement("span","nova-history-rating","Your rating: "+record.user_rating+"/5"));if(record.user_feedback)card.append(makeElement("p","nova-muted",record.user_feedback));target.append(card);});
  }catch(error){status.textContent=error.message;target.append(makeElement("p","nova-muted","Sign in again if your session has expired."));}
}
