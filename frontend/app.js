"use strict";

const $ = (id) => document.getElementById(id);
const api = (path, opts) => fetch(path, opts).then(async (r) => {
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
  return body;
});

// ---- tiny markdown -> HTML (headings, bold, bullets, line breaks) ---------
function md(text) {
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const lines = esc(text).split("\n");
  let html = "", inList = false;
  for (let line of lines) {
    line = line.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/`(.+?)`/g, "<code>$1</code>");
    const h = line.match(/^(#{1,3})\s+(.*)/);
    const b = line.match(/^\s*[-*]\s+(.*)/);
    if (b) { if (!inList) { html += "<ul>"; inList = true; } html += `<li>${b[1]}</li>`; continue; }
    if (inList) { html += "</ul>"; inList = false; }
    if (h) html += `<h3>${h[2]}</h3>`;
    else if (line.trim() === "") html += "<br/>";
    else html += `<p>${line}</p>`;
  }
  if (inList) html += "</ul>";
  return html;
}

// ---- health --------------------------------------------------------------
async function refreshHealth() {
  const s = $("status");
  try {
    const h = await api("/api/health");
    const emb = h.embedder_active || h.embedder;
    if (h.generation_available) {
      s.textContent = `✓ ${emb} embeddings · ${h.model} · ${h.documents} docs / ${h.chunks} chunks`;
      s.className = "status ok";
    } else {
      s.textContent = `⚠ retrieval-only (set LLM_API_KEY) · ${emb} · ${h.documents} docs`;
      s.className = "status warn";
    }
  } catch (e) {
    s.textContent = "backend unreachable";
    s.className = "status warn";
  }
}

// ---- documents -----------------------------------------------------------
async function refreshDocs() {
  const docs = await api("/api/documents");
  const list = $("docList");
  list.innerHTML = "";
  if (!docs.length) { list.innerHTML = `<li class="meta">No documents yet.</li>`; return; }
  for (const d of docs) {
    const li = document.createElement("li");
    li.innerHTML = `
      <div>
        <div>${d.filename}</div>
        <div class="meta">${d.pages} pages · ${d.chunks} chunks</div>
      </div>
      <div style="display:flex;align-items:center;gap:10px;">
        <span class="badge-status">${d.status}</span>
        ${d.doc_id ? `<button class="del" title="Remove" data-id="${d.doc_id}">×</button>` : ""}
      </div>`;
    list.appendChild(li);
  }
  list.querySelectorAll(".del").forEach((btn) =>
    btn.addEventListener("click", async () => {
      await api(`/api/documents/${btn.dataset.id}`, { method: "DELETE" });
      await refreshDocs(); await refreshHealth();
    })
  );
}

// ---- upload --------------------------------------------------------------
$("uploadBtn").addEventListener("click", async () => {
  const input = $("fileInput");
  const msg = $("uploadMsg");
  if (!input.files.length) { msg.textContent = "Choose one or more PDF files first."; return; }
  const form = new FormData();
  for (const f of input.files) form.append("files", f);
  msg.className = "msg"; msg.textContent = "Uploading & indexing…";
  $("uploadBtn").disabled = true;
  try {
    const res = await api("/api/upload", { method: "POST", body: form });
    const ok = res.filter((r) => r.status === "indexed").length;
    msg.textContent = `Processed ${res.length} file(s): ${ok} indexed.` +
      res.filter((r) => r.status !== "indexed").map((r) => ` — ${r.filename}: ${r.status}`).join("");
    input.value = "";
    await refreshDocs(); await refreshHealth();
  } catch (e) {
    msg.className = "msg err"; msg.textContent = e.message;
  } finally {
    $("uploadBtn").disabled = false;
  }
});

$("clearBtn").addEventListener("click", async () => {
  if (!confirm("Remove all indexed documents?")) return;
  await api("/api/documents", { method: "DELETE" });
  await refreshDocs(); await refreshHealth();
  $("answerBox").classList.add("hidden");
});

// ---- render answer -------------------------------------------------------
function renderAnswer(data) {
  const box = $("answerBox");
  box.classList.remove("hidden");

  const badge = $("groundedBadge");
  if (data.grounded) { badge.textContent = "● grounded in your documents"; badge.className = "g-ok"; }
  else { badge.textContent = "● low confidence — the documents may not cover this"; badge.className = "g-warn"; }

  $("answer").innerHTML = md(data.answer || "");

  const cw = $("citationsWrap"), cList = $("citations");
  cList.innerHTML = "";
  if (data.citations && data.citations.length) {
    cw.classList.remove("hidden");
    for (const c of data.citations) {
      const li = document.createElement("li");
      li.innerHTML = `<span class="cite-src">${c.filename} — p.${c.page}</span>` +
        (c.cited_text ? `<br/><span class="cite-text">“${c.cited_text}”</span>` : "");
      cList.appendChild(li);
    }
  } else { cw.classList.add("hidden"); }

  const sw = $("sourcesWrap"), sList = $("sources");
  sList.innerHTML = "";
  if (data.sources && data.sources.length) {
    sw.classList.remove("hidden");
    for (const s of data.sources) {
      const li = document.createElement("li");
      const snippet = s.text.length > 320 ? s.text.slice(0, 320) + "…" : s.text;
      li.innerHTML = `<span class="src-head">${s.filename} — p.${s.page} (score ${s.score})</span><br/>${snippet}`;
      sList.appendChild(li);
    }
  } else { sw.classList.add("hidden"); }
}

async function runRequest(path, payload, loadingText) {
  const box = $("answerBox");
  box.classList.remove("hidden");
  $("groundedBadge").textContent = "";
  $("answer").innerHTML = `<div class="spinner">${loadingText}</div>`;
  $("citationsWrap").classList.add("hidden");
  $("sourcesWrap").classList.add("hidden");
  try {
    const data = await api(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderAnswer(data);
  } catch (e) {
    $("answer").innerHTML = `<p class="msg err">${e.message}</p>`;
  }
}

$("askBtn").addEventListener("click", () => {
  const q = $("question").value.trim();
  if (!q) return;
  runRequest("/api/ask", { question: q }, "Retrieving & reasoning over your documents…");
});

$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) $("askBtn").click();
});

$("insightsBtn").addEventListener("click", () => {
  runRequest("/api/insights", {}, "Analyzing documents for insights & next steps…");
});

// ---- init ----------------------------------------------------------------
refreshHealth();
refreshDocs();
