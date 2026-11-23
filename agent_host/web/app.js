"use strict";
// Plain browser JS, no build step. Everything the model or the tools return is inserted as TEXT NODES
// (never innerHTML), so it cannot inject markup into the page.

const $ = (sel) => document.querySelector(sel);
const threadEl = $("#thread"), scrollEl = $("#scroll"), input = $("#input"), sendBtn = $("#send"), stopBtn = $("#stop");

let threadId = localStorage.getItem("thread_id");
let controller = null;
let busy = false;

const LIMIT_TEXT = {
  iterations: "I stopped after several rounds of searching, so this answer may be incomplete.",
  tool_calls: "I reached the limit on tool calls, so this answer may be incomplete.",
  no_progress: "Searching again found nothing new, so I stopped.",
  timeout: "I ran out of time, so this answer is based on partial results.",
};

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function nearBottom() { return scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight < 140; }
function toEnd(force) { if (force || nearBottom()) scrollEl.scrollTop = scrollEl.scrollHeight; }

// ---------------------------------------------------------------- message building
function addUser(text) {
  const wrap = el("div", "msg user");
  wrap.append(el("div", "bubble", text));
  threadEl.append(wrap);
  toEnd(true);
}

function newAssistant() {
  const wrap = el("div", "msg assistant");
  const card = el("div", "card");
  const working = el("div", "working");
  working.append(el("span", "spin"), el("span", "", "Thinking…"));
  const answer = el("div", "answer");
  card.append(working, answer);
  wrap.append(card);
  threadEl.append(wrap);
  toEnd(true);
  return { card, working, answer, evidence: [] };
}

function stopWorking(view) { view.working?.remove(); view.working = null; }

function renderAnswer(container, text, evidence, onCite) {
  container.replaceChildren();
  for (const part of text.split(/(\[E\d+\])/g)) {
    const m = part.match(/^\[E(\d+)\]$/);
    if (m && evidence[Number(m[1]) - 1]) {
      const b = el("button", "cite", m[1]);
      b.type = "button";
      b.title = "Show source " + m[1];
      b.addEventListener("click", () => onCite(Number(m[1])));
      container.append(b);
    } else if (part) container.append(document.createTextNode(part));
  }
}

function sourceBlock(e, n) {
  const d = el("details", "source");
  d.dataset.n = String(n);
  const s = el("summary");
  s.append(el("span", "n", `[${n}]`), el("span", `tag ${e.source_type}`, e.source_type), el("span", "prov", e.provenance));
  if (e.truncated) s.append(el("span", "tag direct", "truncated"));
  d.append(s, el("pre", "excerpt", e.content.length > 2000 ? e.content.slice(0, 2000) + "\n…" : e.content));
  return d;
}

function showSources(view, evidence, citations) {
  const cited = new Set(citations.map((c) => c.n));
  if (!evidence.length) return;
  const box = el("div", "sources");
  const highlight = (n) => {
    box.querySelectorAll(".source").forEach((d) => d.classList.toggle("hl", d.dataset.n === String(n)));
    const d = box.querySelector(`.source[data-n="${n}"]`);
    if (d) { d.open = true; d.scrollIntoView({ block: "nearest", behavior: "smooth" }); }
  };
  if (cited.size) {
    box.append(el("h3", "", "Sources"));
    evidence.forEach((e, i) => { if (cited.has(i + 1)) box.append(sourceBlock(e, i + 1)); });
  }
  const rest = evidence.map((e, i) => [e, i + 1]).filter(([, n]) => !cited.has(n));
  if (rest.length) {
    const more = el("details", "trace");
    more.append(el("summary", "", `${cited.size ? "Other" : "All"} evidence reviewed (${rest.length})`));
    rest.forEach(([e, n]) => more.append(sourceBlock(e, n)));
    box.append(more);
  }
  view.card.append(box);
  renderAnswer(view.answer, view.finalText, evidence, highlight);
}

function note(view, kind, text) { view.card.append(el("div", `note ${kind}`, text)); }

function onFinal(view, ev) {
  stopWorking(view);
  threadId = ev.thread_id;
  localStorage.setItem("thread_id", threadId);
  if (ev.clarification) {
    view.answer.classList.add("question");
    view.answer.textContent = ev.clarification;
    view.card.append(el("div", "meta", "Answer in the box below to continue."));
    input.placeholder = "Reply to the question above…";
    return;
  }
  input.placeholder = "Ask a question…  (Enter to send, Shift+Enter for a new line)";
  view.finalText = ev.answer || "I could not produce an answer.";
  view.answer.textContent = view.finalText;
  view.evidence = ev.evidence;
  showSources(view, ev.evidence, ev.citations);
  if (ev.limit_hit && LIMIT_TEXT[ev.limit_hit]) note(view, "warn", LIMIT_TEXT[ev.limit_hit]);
  if (ev.evidence.some((e) => e.truncated)) note(view, "warn", "Some results were cut off at the row limit and may be incomplete.");
  if (ev.errors.length) {
    const d = el("details", "trace");
    d.append(el("summary", "", `Issues while collecting evidence (${ev.errors.length})`));
    const ul = el("ul", "calls");
    ev.errors.forEach((e) => ul.append(el("li", "", e)));
    d.append(ul);
    view.card.append(d);
  }
  const calls = ev.tool_calls_used;
  view.card.append(el("div", "meta", `${(ev.elapsed_ms / 1000).toFixed(1)} s · ${calls} tool call${calls === 1 ? "" : "s"}`));
  toEnd();
}

function setBusy(on) {
  busy = on;
  sendBtn.hidden = on;
  stopBtn.hidden = !on;
  input.disabled = on;
  if (!on) input.focus();
}

async function ask(text) {
  if (busy || !text.trim()) return;
  $("#empty")?.remove();
  addUser(text.trim());
  const view = newAssistant();
  setBusy(true);
  controller = new AbortController();
  try {
    const resp = await fetch("/v1/chat", {
      method: "POST", headers: { "Content-Type": "application/json" }, signal: controller.signal,
      body: JSON.stringify({ message: text.trim(), thread_id: threadId }),
    });
    if (!resp.ok) {
      const body = await resp.json().catch(() => ({}));
      const detail = typeof body.detail === "string" ? body.detail : `Request failed (${resp.status}).`;
      stopWorking(view); note(view, "bad", detail);
      return;
    }
    onFinal(view, await resp.json());
  } catch (err) {
    stopWorking(view);
    note(view, err.name === "AbortError" ? "warn" : "bad", err.name === "AbortError" ? "Stopped." : "Connection lost. Please try again.");
  } finally {
    controller = null;
    setBusy(false);
    toEnd();
  }
}

// ---------------------------------------------------------------- wiring
$("#composer").addEventListener("submit", (e) => { e.preventDefault(); const t = input.value; input.value = ""; autosize(); ask(t); });
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#composer").requestSubmit(); }
});
function autosize() { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 160) + "px"; }
input.addEventListener("input", autosize);
stopBtn.addEventListener("click", () => controller?.abort());
$("#examples").addEventListener("click", (e) => { const q = e.target.dataset?.q; if (q) ask(q); });
$("#new-chat").addEventListener("click", () => {
  controller?.abort();
  threadId = null;
  localStorage.removeItem("thread_id");
  location.reload();
});

// ---------------------------------------------------------------- restore a conversation after a reload
async function restore() {
  if (!threadId) return;
  const resp = await fetch(`/v1/threads/${encodeURIComponent(threadId)}`).catch(() => null);
  if (!resp || !resp.ok) { if (resp?.status === 404) { threadId = null; localStorage.removeItem("thread_id"); } return; }
  const t = await resp.json();
  if (!t.messages.length) return;
  $("#empty")?.remove();
  t.messages.forEach((m, i) => {
    if (m.role === "user") return addUser(m.content);
    const view = newAssistant();
    stopWorking(view);
    view.finalText = m.content;
    view.answer.textContent = m.content;
    if (i === t.messages.length - 1 && !t.pending_clarification) showSources(view, t.evidence, t.citations);
  });
  if (t.pending_clarification) {
    input.placeholder = "Reply to the question above…";
    const view = newAssistant();
    stopWorking(view);
    view.answer.classList.add("question");
    view.answer.textContent = t.pending_clarification;
  }
  toEnd(true);
}

// ---------------------------------------------------------------- service status
async function refreshStatus() {
  try {
    const r = await fetch("/readyz");
    const s = await r.json();
    $("#status-dot").className = "dot " + s.status;
    $("#status-text").textContent = { ready: "Ready", degraded: "Degraded", unavailable: "Unavailable" }[s.status];
    const parts = Object.entries(s.servers).map(([n, c]) => `${n}: ${c.ok ? "ok" : c.error}`);
    if (s.llm) parts.push(`language model: ${s.llm.ok ? "ok" : s.llm.error}`);
    $("#status-detail").textContent = parts.join("   ·   ");
  } catch {
    $("#status-dot").className = "dot unavailable";
    $("#status-text").textContent = "Offline";
    $("#status-detail").textContent = "Cannot reach the host.";
  }
}
$("#status").addEventListener("click", () => { const d = $("#status-detail"); d.hidden = !d.hidden; });
refreshStatus();
setInterval(refreshStatus, 30000);
restore();
