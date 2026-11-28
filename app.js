const form=document.getElementById("chatForm");
const input=document.getElementById("messageInput");
const messages=document.getElementById("messages");
const welcome=document.getElementById("welcome");
const sidebar=document.getElementById("sidebar");
const historyEmpty=document.getElementById("historyEmpty");

function addMessage(text,kind){
  const el=document.createElement("div");
  el.className="message "+kind;
  el.textContent=text;
  messages.appendChild(el);
  el.scrollIntoView({behavior:"smooth",block:"nearest"});
}
function sendMessage(text){
  const clean=text.trim();
  if(!clean)return;
  welcome.hidden=true;
  addMessage(clean,"user");
  addMessage("Thanks for trying NOVA. The interface is working, but the AI model is not connected yet. Our next step is a secure backend that can send your message to an AI model without exposing secret keys in the browser.","system");
  historyEmpty.textContent="This preview chat is not saved yet.";
  input.value="";
  input.style.height="auto";
}
form.addEventListener("submit",event=>{
  event.preventDefault();
  sendMessage(input.value);
});
input.addEventListener("input",()=>{
  input.style.height="auto";
  input.style.height=Math.min(input.scrollHeight,150)+"px";
});
document.querySelectorAll(".suggestion").forEach(button=>{
  button.addEventListener("click",()=>{
    input.value=button.dataset.prompt;
    input.focus();
  });
});
document.getElementById("newChat").addEventListener("click",()=>{
  messages.replaceChildren();
  welcome.hidden=false;
  historyEmpty.textContent="Your conversations will appear here.";
  input.value="";
  sidebar.classList.remove("open");
});
document.getElementById("menuButton").addEventListener("click",()=>{
  sidebar.classList.toggle("open");
});
document.addEventListener("click",event=>{
  const menu=document.getElementById("menuButton");
  if(window.innerWidth<=700 && sidebar.classList.contains("open") && !sidebar.contains(event.target) && !menu.contains(event.target)){
    sidebar.classList.remove("open");
  }
});