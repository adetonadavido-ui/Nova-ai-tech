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
const projects = [];
let authMode = "signin";
let currentView = "home";
let toastTimer;
const API_BASE_URL = (window.NOVA_API_BASE_URL || "").replace(/\/$/, "");
let selectedModel = "";
let selectedMode = "general";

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
  authNotice.textContent = "Account authentication is not connected yet. This form is a preview and does not create or verify accounts.";
  authNotice.hidden = false;
}
$("#authSwitch").addEventListener("click", () => setAuthMode(authMode === "signin" ? "signup" : "signin"));
authForm.addEventListener("submit", event => {
  event.preventDefault();
  authNotice.textContent = "Secure sign-in is not enabled yet. Use the demo workspace to explore the dashboard. No password has been sent or stored.";
  authNotice.hidden = false;
});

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
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({messages:conversation.slice(-20), ...(selectedModel ? {model:selectedModel} : {}), mode:selectedMode})
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || "NOVA could not answer. Please try again.");
    if (typeof data.reply !== "string" || !data.reply.trim()) throw new Error("NOVA received an empty response.");
    pending.textContent = data.reply;
    pending.className = "message assistant";
    conversation.push({role:"assistant",content:data.reply});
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
function startNewChat(prompt = "") {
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
$("#clearChats").addEventListener("click", () => toast("There are no saved chats in this preview."));
$("#signOut").addEventListener("click", () => {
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
$("#addResource").addEventListener("click", () => toast("Document uploads will be added after secure storage is connected."));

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
$("#scheduleInfo")?.addEventListener("click", () => toast("Scheduling will require a connected automation service and your explicit permission."));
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
    select.value = data.default || data.models[0].id;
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
$("#modelSelect")?.addEventListener("change", event => {
  selectedModel = event.target.value;
  toast(selectedModel ? "Approved model selected for this session." : "No server model selected.");
});
loadAvailableModels();

async function refreshKnowledgeStatus() {
  const target = $("#knowledgeStatus");
  if (!target) return;
  try {
    const response = await fetch(API_BASE_URL + "/api/knowledge/status");
    const data = await response.json();
    target.textContent = data.upload_enabled ? "Connected" : "Database setup required";
  } catch {
    target.textContent = "Backend not connected";
  }
}
refreshKnowledgeStatus();
