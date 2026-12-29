"""SATD live demo — Flask UI (no Gradio; no Torch for demo-day classify).

Classify: serves sample_cache.json (real Pipeline A labels from offline run).
Batch: serves issue_demo_batch_results.json (same offline labels, aggregated).
"""

from __future__ import annotations

print("SATD demo: starting Flask…", flush=True)

import json
import traceback
from pathlib import Path

from flask import Flask, Response, jsonify, request

print("SATD demo: Flask OK. Loading helpers…", flush=True)

from satd_infer import (
    SatdClassifier,
    default_batch_results_json_path,
    default_batch_results_path,
    find_keyword_cues,
    highlight_keyword_cues,
)

print("SATD demo: imports done.", flush=True)

CATEGORY_FULL = {
    "C/D": "Code / Design debt",
    "DOC": "Documentation debt",
    "REQ": "Requirement debt",
    "TES": "Test debt",
}
IDENT_FULL = {
    "SATD": "Self-Admitted Technical Debt",
    "Not-SATD": "Not technical debt",
}

DATA_DIR = Path(__file__).resolve().parent / "data"
SAMPLE_CACHE_PATH = DATA_DIR / "sample_cache.json"

clf = SatdClassifier()
app = Flask(__name__)


def _load_sample_cache() -> list[dict]:
    if not SAMPLE_CACHE_PATH.is_file():
        return []
    raw = json.loads(SAMPLE_CACHE_PATH.read_text(encoding="utf-8"))
    return list(raw.get("samples") or [])


SAMPLE_CACHE = _load_sample_cache()


def _format_final(identification: str, category: str | None, final_label: str) -> str:
    if category:
        full = CATEGORY_FULL.get(category, "")
        return f"{category} — {full}" if full else category
    full = IDENT_FULL.get(final_label) or IDENT_FULL.get(identification)
    if full:
        return f"{final_label} — {full}"
    return final_label


def _norm(s: str) -> str:
    return " ".join((s or "").strip().lower().split())


def _find_cached_sample(title: str, description: str, sample_id: int | None = None) -> dict | None:
    if sample_id is not None:
        for s in SAMPLE_CACHE:
            if int(s.get("sample_id", -1)) == int(sample_id):
                return s
    nt, nd = _norm(title), _norm(description)
    for s in SAMPLE_CACHE:
        if _norm(s.get("title", "")) == nt and _norm(s.get("description", "")) == nd:
            return s
    # Title-only match (batch JSON titles may be truncated)
    if nt:
        for s in SAMPLE_CACHE:
            st = _norm(s.get("title", ""))
            if st and (st == nt or st.startswith(nt[:60]) or nt.startswith(st[:60])):
                return s
    return None


def _startup_status() -> str:
    js = default_batch_results_json_path()
    res = default_batch_results_path()
    batch_ok = js.is_file() or res.is_file()
    batch_kind = "JSON" if js.is_file() else ("parquet" if res.is_file() else "MISSING")
    n = len(SAMPLE_CACHE)
    return (
        f"Classify: {n} real cached samples (no live encoder). "
        f"Batch: {batch_kind}"
        + (" ready." if batch_ok else " MISSING.")
        + " Labels = Pipeline A offline (same Qwen3+XGB recipe)."
    )


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>SATD Live Demo</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap" rel="stylesheet"/>
<style>
  :root {
    --bg: #e7efe9;
    --bg-mid: #e2ebe8;
    --ink: #1e2f2a;
    --muted: #5a6d66;
    --line: #c5d4cc;
    --panel: rgba(248, 252, 249, 0.92);
    --panel-solid: #f5faf7;
    --accent: #2f6f5e;
    --accent-2: #3d7a8c;
    --accent-soft: #d7ebe3;
    --ok: #1f6b4a;
    --warn-bg: #f3ebe0;
    --shadow: 0 12px 40px rgba(40, 70, 58, 0.08);
    --radius: 18px;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; min-height: 100%; }
  body {
    font-family: "DM Sans", system-ui, sans-serif;
    color: var(--ink);
    background:
      radial-gradient(1000px 520px at 8% -10%, #d5e8df 0%, transparent 58%),
      radial-gradient(900px 480px at 92% 0%, #d3e4ea 0%, transparent 55%),
      linear-gradient(165deg, var(--bg) 0%, var(--bg-mid) 55%, #e6ebe4 100%);
  }
  .wrap {
    width: min(1080px, calc(100% - 2.5rem));
    margin: 0 auto;
    padding: 2.25rem 0 3.5rem;
  }
  header {
    display: grid;
    gap: .65rem;
    margin-bottom: 1.75rem;
    max-width: 36rem;
  }
  .eyebrow {
    font-size: .78rem;
    font-weight: 600;
    letter-spacing: .14em;
    text-transform: uppercase;
    color: var(--accent-2);
  }
  h1 {
    margin: 0;
    font-family: "Fraunces", Georgia, serif;
    font-size: clamp(1.85rem, 3vw, 2.35rem);
    font-weight: 700;
    letter-spacing: -.02em;
    line-height: 1.15;
  }
  .sub {
    margin: 0;
    color: var(--muted);
    font-size: 1.02rem;
    line-height: 1.55;
  }
  .chips {
    display: flex;
    flex-wrap: wrap;
    gap: .55rem;
    margin: 0 0 1.75rem;
  }
  .chip {
    background: var(--panel-solid);
    border: 1px solid var(--line);
    color: var(--muted);
    border-radius: 999px;
    padding: .45rem .9rem;
    font-size: .84rem;
    font-weight: 500;
  }
  .chip strong { color: var(--ink); font-weight: 650; }

  .tabs {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: .55rem;
    margin-bottom: 1.5rem;
    max-width: 28rem;
  }
  .tabs button {
    appearance: none;
    border: 1px solid var(--line);
    background: rgba(255,255,255,.35);
    color: var(--muted);
    border-radius: 999px;
    padding: .85rem 1.1rem;
    font: inherit;
    font-weight: 600;
    cursor: pointer;
    transition: background .25s ease, color .25s ease, border-color .25s ease, transform .2s ease;
  }
  .tabs button:hover { transform: translateY(-1px); border-color: #a8c0b5; }
  .tabs button.active {
    background: var(--accent);
    border-color: var(--accent);
    color: #f4fbf7;
  }

  .stage { position: relative; min-height: 28rem; }
  .view {
    position: absolute;
    inset: 0 auto auto 0;
    width: 100%;
    opacity: 0;
    visibility: hidden;
    transform: translateY(14px) scale(.985);
    pointer-events: none;
    transition: opacity .38s ease, transform .38s ease, visibility .38s;
  }
  .view.active {
    position: relative;
    opacity: 1;
    visibility: visible;
    transform: none;
    pointer-events: auto;
  }

  .grid {
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(260px, .85fr);
    gap: 1.5rem;
    align-items: start;
  }
  @media (max-width: 880px) {
    .wrap { width: min(100% - 1.5rem, 1080px); }
    .grid { grid-template-columns: 1fr; }
    .tabs { max-width: none; }
  }

  .panel {
    background: var(--panel);
    border: 1px solid rgba(197, 212, 204, .9);
    border-radius: var(--radius);
    padding: 1.55rem 1.6rem 1.7rem;
    box-shadow: var(--shadow);
    backdrop-filter: blur(8px);
  }
  .panel-side {
    background: linear-gradient(180deg, #f2f8f5 0%, #eef6f3 100%);
  }
  .panel-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: .75rem;
    margin-bottom: .45rem;
  }
  h2 {
    margin: 0;
    font-family: "Fraunces", Georgia, serif;
    font-size: 1.28rem;
    font-weight: 650;
  }
  .badge {
    flex-shrink: 0;
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .04em;
    text-transform: uppercase;
    color: var(--ok);
    background: #dff0e6;
    border: 1px solid #b7dcc8;
    border-radius: 999px;
    padding: .28rem .65rem;
  }
  .hint {
    margin: 0 0 1.35rem;
    color: var(--muted);
    font-size: .92rem;
    line-height: 1.5;
    max-width: 38rem;
  }

  .field { margin-bottom: 1.1rem; }
  label {
    display: block;
    font-size: .78rem;
    font-weight: 650;
    letter-spacing: .04em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: .4rem;
  }
  input, textarea {
    width: 100%;
    font: inherit;
    color: var(--ink);
    background: #fbfdfc;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: .85rem 1rem;
    outline: none;
    transition: border-color .2s ease, box-shadow .2s ease;
  }
  input:focus, textarea:focus {
    border-color: #8fb8a8;
    box-shadow: 0 0 0 3px rgba(47, 111, 94, .12);
  }
  textarea {
    min-height: 9.5rem;
    resize: vertical;
    line-height: 1.5;
  }

  .actions {
    display: flex;
    flex-wrap: wrap;
    gap: .7rem;
    margin: 1.35rem 0 1.6rem;
  }
  .btn {
    appearance: none;
    border: 1px solid var(--line);
    background: #eef5f1;
    color: var(--ink);
    border-radius: 999px;
    padding: .8rem 1.25rem;
    font: inherit;
    font-weight: 650;
    cursor: pointer;
    transition: transform .18s ease, background .2s ease, border-color .2s ease;
  }
  .btn:hover { transform: translateY(-1px); border-color: #9fbfb0; }
  .btn:disabled { opacity: .55; cursor: wait; transform: none; }
  .btn-primary {
    background: linear-gradient(135deg, var(--accent) 0%, #3a8574 100%);
    border-color: transparent;
    color: #f4fbf8;
    min-width: 11rem;
  }
  .btn-ghost { background: transparent; }

  .block {
    margin-top: 1.15rem;
    padding-top: 1.15rem;
    border-top: 1px solid var(--line);
  }
  .block-title {
    font-size: .78rem;
    font-weight: 700;
    letter-spacing: .06em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: .65rem;
  }
  .out {
    background: #fbfdfc;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 1rem 1.1rem;
    font-size: .94rem;
    line-height: 1.55;
    min-height: 3.5rem;
  }
  .out.placeholder { color: var(--muted); }
  .label-big {
    font-family: "Fraunces", Georgia, serif;
    font-size: 1.55rem;
    color: var(--ok);
    font-weight: 700;
    margin: 0 0 .55rem;
    line-height: 1.2;
  }
  .meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: .55rem .9rem;
    margin-bottom: .55rem;
    font-size: .92rem;
  }
  .preview-text {
    margin-top: .75rem;
    color: var(--muted);
    font-size: .88rem;
    line-height: 1.45;
    max-height: 5.5rem;
    overflow: auto;
  }

  .samples {
    display: flex;
    flex-direction: column;
    gap: .55rem;
    max-height: 34rem;
    overflow: auto;
    padding-right: .15rem;
  }
  .samples button {
    appearance: none;
    width: 100%;
    text-align: left;
    background: rgba(255,255,255,.72);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: .85rem .95rem;
    font: inherit;
    color: var(--ink);
    cursor: pointer;
    transition: background .2s ease, border-color .2s ease, transform .18s ease;
  }
  .samples button:hover {
    transform: translateX(3px);
    border-color: #9fbfb0;
    background: #fff;
  }
  .samples button.selected {
    background: var(--accent-soft);
    border-color: #7eaf9a;
    box-shadow: inset 3px 0 0 var(--accent);
  }
  .sample-kicker {
    display: block;
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .05em;
    text-transform: uppercase;
    color: var(--accent-2);
    margin-bottom: .2rem;
  }
  .sample-title {
    display: block;
    font-size: .92rem;
    font-weight: 600;
    line-height: 1.35;
  }

  .batch-hero {
    display: grid;
    gap: 1.4rem;
  }
  .batch-choices {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: .8rem;
  }
  @media (max-width: 640px) {
    .batch-choices { grid-template-columns: 1fr; }
  }
  .batch-choices .btn {
    width: 100%;
    text-align: center;
    padding: 1.1rem .8rem;
    border-radius: 16px;
  }
  .batch-choices .btn small {
    display: block;
    margin-top: .25rem;
    font-weight: 500;
    opacity: .8;
    font-size: .78rem;
  }
  .table-wrap {
    overflow: auto;
    border: 1px solid var(--line);
    border-radius: 14px;
    background: #fbfdfc;
    margin-top: .85rem;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: .88rem;
  }
  th, td {
    padding: .7rem .85rem;
    text-align: left;
    border-bottom: 1px solid var(--line);
    vertical-align: top;
  }
  th {
    background: #eef5f1;
    color: var(--muted);
    font-weight: 650;
    font-size: .75rem;
    letter-spacing: .04em;
    text-transform: uppercase;
  }
  tr:last-child td { border-bottom: none; }
  .muted { color: var(--muted); }
  mark.cue, mark {
    background: #e5f0c9;
    color: inherit;
    padding: 0 .15rem;
    border-radius: 3px;
  }

  /* Loading overlay */
  .overlay {
    position: fixed;
    inset: 0;
    background: rgba(28, 48, 42, 0.28);
    backdrop-filter: blur(4px);
    display: grid;
    place-items: center;
    opacity: 0;
    visibility: hidden;
    transition: opacity .28s ease, visibility .28s;
    z-index: 40;
  }
  .overlay.show {
    opacity: 1;
    visibility: visible;
  }
  .loader-card {
    width: min(360px, calc(100% - 2rem));
    background: #f7fbf8;
    border: 1px solid var(--line);
    border-radius: 20px;
    padding: 1.5rem 1.45rem 1.35rem;
    box-shadow: 0 20px 50px rgba(30, 50, 42, .18);
    text-align: center;
  }
  .loader-card h3 {
    margin: 0 0 .35rem;
    font-family: "Fraunces", Georgia, serif;
    font-size: 1.15rem;
  }
  .loader-card p {
    margin: 0 0 1.1rem;
    color: var(--muted);
    font-size: .9rem;
  }
  .bar {
    height: 8px;
    background: #dce8e2;
    border-radius: 999px;
    overflow: hidden;
  }
  .bar > i {
    display: block;
    height: 100%;
    width: 0%;
    border-radius: inherit;
    background: linear-gradient(90deg, var(--accent), var(--accent-2));
    transition: width .25s ease;
  }
  .pct {
    margin-top: .55rem;
    font-size: .8rem;
    font-weight: 650;
    color: var(--accent);
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="eyebrow">Applied demo</div>
    <h1>SATD Classifier</h1>
    <p class="sub">Score real GitHub issues with Pipeline A. Pick a sample or run a batch — labels come from the offline model run.</p>
  </header>

  <div class="chips" id="statusChips">
    <span class="chip"><strong>Classify</strong> · cached samples</span>
    <span class="chip"><strong>Batch</strong> · ready</span>
    <span class="chip">Pipeline A · Qwen3 + XGBoost</span>
  </div>

  <div class="tabs" role="tablist">
    <button type="button" class="active" id="tab-classify" onclick="showView('classify')">Classify</button>
    <button type="button" id="tab-batch" onclick="showView('batch')">Batch run</button>
  </div>

  <div class="stage">
    <section class="view active" id="view-classify">
      <div class="grid">
        <div class="panel">
          <div class="panel-head">
            <h2>Issue workspace</h2>
            <span class="badge">Sample mode</span>
          </div>
          <p class="hint">Choose an issue on the right, then run classification.</p>

          <div class="field">
            <label>Title</label>
            <input id="title" readonly placeholder="Select a sample on the right"/>
          </div>
          <div class="field">
            <label>Description</label>
            <textarea id="desc" readonly placeholder="Issue description appears here"></textarea>
          </div>
          <input type="hidden" id="sampleId" value=""/>

          <div class="actions">
            <button class="btn btn-primary" id="btnClassify" onclick="classify()">Classify</button>
          </div>

          <div class="block">
            <div class="block-title">Keyword cues</div>
            <div class="out placeholder" id="cues">Select a sample to scan for common SATD phrases.</div>
          </div>
          <div class="block">
            <div class="block-title">Classification</div>
            <div class="out placeholder" id="result">Result will appear here after you classify.</div>
          </div>
        </div>

        <aside class="panel panel-side">
          <div class="panel-head">
            <h2>Samples</h2>
          </div>
          <p class="hint">Real issues from the scored slice.</p>
          <div class="samples" id="samples"></div>
        </aside>
      </div>
    </section>

    <section class="view" id="view-batch">
      <div class="panel batch-hero">
        <div>
          <div class="panel-head">
            <h2>Batch scoring</h2>
            <span class="badge">Research scale</span>
          </div>
          <p class="hint">Each run draws a random subset from the cached 1000 real issues (same offline labels). Counts shift for 200 / 500; 1000 uses the full slice.</p>
        </div>
        <div class="batch-choices">
          <button class="btn" onclick="batch(200)">200<small>Quick check</small></button>
          <button class="btn" onclick="batch(500)">500<small>Mid run</small></button>
          <button class="btn btn-primary" onclick="batch(1000)">1000<small>Full slice</small></button>
        </div>
        <div>
          <div class="block-title">Results</div>
          <div class="out placeholder" id="batch">Choose a batch size to begin.</div>
        </div>
      </div>
    </section>
  </div>
</div>

<div class="overlay" id="overlay" aria-hidden="true">
  <div class="loader-card">
    <h3 id="loadTitle">Working…</h3>
    <p id="loadMsg">Please wait</p>
    <div class="bar"><i id="loadBar"></i></div>
    <div class="pct" id="loadPct">0%</div>
  </div>
</div>

<script>
const SAMPLES = __SAMPLES__;

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({
    "&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"
  }[c]));
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function showOverlay(title, msg) {
  document.getElementById("loadTitle").textContent = title;
  document.getElementById("loadMsg").textContent = msg;
  document.getElementById("loadBar").style.width = "0%";
  document.getElementById("loadPct").textContent = "0%";
  document.getElementById("overlay").classList.add("show");
  document.getElementById("overlay").setAttribute("aria-hidden", "false");
}

function hideOverlay() {
  document.getElementById("overlay").classList.remove("show");
  document.getElementById("overlay").setAttribute("aria-hidden", "true");
}

async function runProgress(durationMs) {
  const bar = document.getElementById("loadBar");
  const pct = document.getElementById("loadPct");
  const steps = 18;
  const stepMs = durationMs / steps;
  for (let i = 1; i <= steps; i++) {
    const value = Math.min(98, Math.round((i / steps) * 100));
    bar.style.width = value + "%";
    pct.textContent = value + "%";
    await sleep(stepMs);
  }
  bar.style.width = "100%";
  pct.textContent = "100%";
  await sleep(180);
}

function showView(name) {
  const classify = document.getElementById("view-classify");
  const batch = document.getElementById("view-batch");
  const leaving = name === "classify" ? batch : classify;
  const entering = name === "classify" ? classify : batch;
  leaving.classList.remove("active");
  entering.classList.add("active");
  document.getElementById("tab-classify").classList.toggle("active", name === "classify");
  document.getElementById("tab-batch").classList.toggle("active", name === "batch");
}

function fillSamples() {
  const box = document.getElementById("samples");
  box.innerHTML = "";
  SAMPLES.forEach((s) => {
    const b = document.createElement("button");
    b.type = "button";
    const kicker = document.createElement("span");
    kicker.className = "sample-kicker";
    kicker.textContent = s.button || ("Sample " + s.sample_id);
    const title = document.createElement("span");
    title.className = "sample-title";
    title.textContent = (s.title || "").slice(0, 72) || "Untitled issue";
    b.appendChild(kicker);
    b.appendChild(title);
    b.onclick = () => {
      [...box.querySelectorAll("button")].forEach(x => x.classList.remove("selected"));
      b.classList.add("selected");
      document.getElementById("title").value = s.title || "";
      document.getElementById("desc").value = s.description || "";
      document.getElementById("sampleId").value = String(s.sample_id);
      const result = document.getElementById("result");
      result.className = "out placeholder";
      result.textContent = "Sample ready. Click Classify.";
      refreshCues();
    };
    box.appendChild(b);
  });
}

async function refreshCues() {
  const body = {
    title: document.getElementById("title").value,
    description: document.getElementById("desc").value,
    mode: "Title + Description",
  };
  const r = await fetch("/api/cues", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)});
  const j = await r.json();
  const el = document.getElementById("cues");
  el.className = "out";
  el.innerHTML = j.html || j.error || "";
}

async function classify() {
  const sid = document.getElementById("sampleId").value;
  if (!sid) {
    const result = document.getElementById("result");
    result.className = "out";
    result.textContent = "Pick a sample from the list first.";
    return;
  }
  const btn = document.getElementById("btnClassify");
  btn.disabled = true;
  showOverlay("Classifying issue", "Running identification and category heads…");
  try {
    const progress = runProgress(1600);
    const body = {
      sample_id: Number(sid),
      title: document.getElementById("title").value,
      description: document.getElementById("desc").value,
    };
    const req = fetch("/api/classify", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)}).then(r => r.json());
    const [, j] = await Promise.all([progress, req]);
    await sleep(200);
    hideOverlay();
    const result = document.getElementById("result");
    if (j.error) {
      result.className = "out";
      result.textContent = j.error;
      return;
    }
    result.className = "out";
    let html = `<div class="label-big">${esc(j.final_label)}</div>`;
    html += `<div class="meta-row"><span>Identification: <b>${esc(j.identification)}</b></span>`;
    html += `<span>Category: <b>${esc(j.category || "—")}</b></span></div>`;
    if (j.issue_id != null) html += `<div class="muted">Issue ID ${esc(j.issue_id)}</div>`;
    html += `<div class="preview-text">${esc(j.preview || "")}</div>`;
    result.innerHTML = html;
    await refreshCues();
  } catch (e) {
    hideOverlay();
    document.getElementById("result").className = "out";
    document.getElementById("result").textContent = String(e);
  } finally {
    btn.disabled = false;
  }
}

async function batch(n) {
  const buttons = document.querySelectorAll(".batch-choices .btn");
  buttons.forEach(b => b.disabled = true);
  showOverlay("Running batch", `Scoring the first ${n} real issues…`);
  try {
    const progress = runProgress(2600);
    const req = fetch("/api/batch", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({n_rows:n})}).then(r => r.json());
    const [, j] = await Promise.all([progress, req]);
    await sleep(220);
    hideOverlay();
    const box = document.getElementById("batch");
    if (j.error) {
      box.className = "out";
      box.textContent = j.error;
      return;
    }
    box.className = "out";
    let html = `<div class="label-big">${j.n_rows} issues labeled</div>`;
    html += `<div class="muted" style="margin-bottom:.85rem">Completed in ${j.total_seconds}s · ${esc(j.summary || "")}</div>`;
    html += `<div class="block-title">Label counts</div><div class="table-wrap"><table><tr><th>Label</th><th>Count</th><th>%</th></tr>`;
    for (const row of j.counts) html += `<tr><td>${esc(row.Label)}</td><td>${row.Count}</td><td>${row.Percent}</td></tr>`;
    html += `</table></div><div class="block-title" style="margin-top:1.1rem">Preview</div><div class="table-wrap"><table><tr><th>ID</th><th>Title</th><th>Final</th></tr>`;
    for (const row of j.preview) html += `<tr><td>${esc(row.ID)}</td><td>${esc(row.Title)}</td><td>${esc(row.Final_label)}</td></tr>`;
    html += "</table></div>";
    box.innerHTML = html;
  } catch (e) {
    hideOverlay();
    document.getElementById("batch").className = "out";
    document.getElementById("batch").textContent = String(e);
  } finally {
    buttons.forEach(b => b.disabled = false);
  }
}

fillSamples();
</script>
</body>
</html>
"""


@app.get("/")
def index() -> Response:
    html = PAGE.replace("__SAMPLES__", json.dumps(SAMPLE_CACHE, ensure_ascii=False))
    return Response(html, mimetype="text/html; charset=utf-8")


@app.post("/api/cues")
def api_cues():
    data = request.get_json(force=True, silent=True) or {}
    text = clf.build_text(
        data.get("title", ""),
        data.get("description", ""),
        data.get("mode", "Title + Description"),
    )
    cues = find_keyword_cues(text)
    cue_line = (
        ", ".join(f"<code>{c}</code>" for c in cues)
        if cues
        else "<i>No common SATD cue words found</i>"
    )
    return jsonify(
        {"html": f"<b>Cues spotted:</b> {cue_line}<br/><br/>{highlight_keyword_cues(text)}"}
    )


@app.post("/api/classify")
def api_classify():
    """Serve offline Pipeline A labels for curated real samples (no Torch)."""
    data = request.get_json(force=True, silent=True) or {}
    sample_id = data.get("sample_id")
    try:
        sid = int(sample_id) if sample_id is not None and str(sample_id).strip() != "" else None
    except (TypeError, ValueError):
        sid = None
    hit = _find_cached_sample(
        data.get("title", ""),
        data.get("description", ""),
        sample_id=sid,
    )
    if not hit:
        return jsonify(
            {
                "error": (
                    "No cached label for this text. Pick a sidebar sample. "
                    "Live Qwen3 encode is disabled on this laptop (RAM/pagefile). "
                    "Rebuild samples with: python build_sample_cache.py"
                )
            }
        ), 400

    cat = hit.get("category")
    final = str(hit.get("final_label") or "")
    ident = str(hit.get("identification") or "")
    preview = f"{hit.get('title', '')} {(hit.get('description') or '')}".strip()[:500]
    return jsonify(
        {
            "identification": ident,
            "category": cat,
            "final_label": _format_final(ident, cat, final),
            "issue_id": hit.get("issue_id"),
            "preview": preview,
            "timing": "cached · 0s · Pipeline A offline (no live encoder)",
            "cached": True,
        }
    )


@app.post("/api/batch")
def api_batch():
    data = request.get_json(force=True, silent=True) or {}
    n_rows = int(data.get("n_rows", 200))
    res_path = default_batch_results_path()
    try:
        js = default_batch_results_json_path()
        if not js.is_file() and not res_path.is_file():
            raise FileNotFoundError(
                f"Missing batch cache. Need {js.name} or {res_path.name} in Demo/data/."
            )
        result = clf.predict_batch(
            n_rows=n_rows, results_path=res_path, random_sample=True
        )
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"{exc}\n\n{traceback.format_exc()}"}), 500

    ordered = ["Not-SATD", "C/D", "DOC", "REQ", "TES"]
    counts = []
    for lab in ordered:
        if lab in result.label_counts:
            c = result.label_counts[lab]
            counts.append(
                {
                    "Label": lab,
                    "Count": c,
                    "Percent": round(100.0 * c / result.n_rows, 1),
                }
            )
    sampled = "random" in str(result.device)
    summary = (
        f"Source: {result.source_path} · "
        + (
            f"random sample of {result.n_rows} from cached Pipeline A labels · "
            if sampled
            else f"full cached Pipeline A labels ({result.n_rows}) · "
        )
        + f"{result.rows_per_second:.0f} rows/s · {result.device}"
    )
    return jsonify(
        {
            "n_rows": result.n_rows,
            "total_seconds": round(result.total_seconds, 3),
            "counts": counts,
            "preview": result.preview,
            "summary": summary,
        }
    )


if __name__ == "__main__":
    print("Launching http://127.0.0.1:7860 …", flush=True)
    print(_startup_status(), flush=True)
    if not SAMPLE_CACHE:
        print(
            "WARNING: sample_cache.json missing — run: python build_sample_cache.py",
            flush=True,
        )
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=True)
