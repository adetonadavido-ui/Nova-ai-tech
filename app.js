const form = document.getElementById("chatForm");
const input = document.getElementById("messageInput");
const messages = document.getElementById("messages");
const welcome = document.getElementById("welcome");
const sidebar = document.getElementById("sidebar");
const historyEmpty = document.getElementById("historyEmpty");
const sendButton = form.querySelector(".send-button");
const conversation = [];

const API_BASE_URL = (window.NOVA_API_BASE_URL || "").replace(/\/$/, "");

function addMessage(text, kind) {
  const el = document.createElement("div");
  el.className = "message " + kind;
  el.textContent = text;
  messages.appendChild(el);
  el.scrollIntoView({ behavior: "smooth", block: "nearest" });
  return el;
}

function setBusy(busy) {
  sendButton.disabled = busy;
  sendButton.textContent = busy ? "…" : "↑";
  input.disabled = busy;
  form.setAttribute("aria-busy", String(busy));
}

async function sendMessage(text) {
  const clean = text.trim();
  if (!clean || sendButton.disabled) return;

  welcome.hidden = true;
  conversation.push({ role: "user", content: clean });
  addMessage(clean, "user");
  historyEmpty.textContent = "Current chat · not saved yet";
  input.value = "";
  input.style.height = "auto";
  setBusy(true);

  const loading = addMessage("NOVA is thinking…", "system");
  try {
    const response = await fetch(API_BASE_URL + "/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: conversation.slice(-20) })
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.detail || "NOVA could not answer right now. Please try again.");
    }
    if (typeof data.reply !== "string" || !data.reply.trim()) {
      throw new Error("NOVA received an empty response. Please try again.");
    }
    loading.textContent = data.reply;
    loading.className = "message assistant";
    conversation.push({ role: "assistant", content: data.reply });
  } catch (error) {
    loading.textContent = error.message || "Connection failed. Check that the NOVA API is running.";
    loading.className = "message system";
    // Keep the failed user message visible, but do not add a fake assistant reply to context.
    conversation.pop();
  } finally {
    setBusy(false);
    input.focus();
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  sendMessage(input.value);
});
input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 150) + "px";
});
document.querySelectorAll(".suggestion").forEach(button => {
  button.addEventListener("click", () => {
    input.value = button.dataset.prompt;
    input.focus();
  });
});
document.getElementById("newChat").addEventListener("click", () => {
  messages.replaceChildren();
  conversation.length = 0;
  welcome.hidden = false;
  historyEmpty.textContent = "Your conversations will appear here.";
  input.value = "";
  sidebar.classList.remove("open");
});
document.getElementById("menuButton").addEventListener("click", () => {
  sidebar.classList.toggle("open");
});
document.addEventListener("click", event => {
  const menu = document.getElementById("menuButton");
  if (window.innerWidth <= 700 && sidebar.classList.contains("open") &&
      !sidebar.contains(event.target) && !menu.contains(event.target)) {
    sidebar.classList.remove("open");
  }
});
