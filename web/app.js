/* ResearchGraph: story, pipeline walkthrough and a live run driven by real server events. */
(() => {
  "use strict";

  // ------------------------------------------------------------------ content
  const MILESTONES = [
    {
      tag: "FOUNDATION", title: "Orchestration",
      copy: "Built on MCP when it was weeks old: a supervisor directing three tool-calling agents for arXiv search, Semantic Scholar and live PDF ingestion. When Google released ADK in mid 2025, the orchestration moved onto it.",
      better: "A cleaner tool-calling loop with session state and step limits, on the same tools and the same model.",
      timeline: ["MCP · late 2024", "Google ADK · mid 2025"],
    },
    {
      tag: "STARTING POINT", title: "Abstract-only answers",
      copy: "Answer from the abstracts that search returns.",
      better: "Fast, but shallow, and blind to figures and tables.",
    },
    {
      tag: "FULL PAPER", title: "Visual page retrieval",
      copy: "Download the paper and treat every PDF page as an image, so figures, tables and charts count as evidence.",
      better: "Answers grounded in the exact page, with citations.",
    },
    {
      tag: "PRECISION", title: "Cross-encoder reranking",
      copy: "A second pass re-scores the dense-search candidates by reading the question and each page together.",
      better: "Sharper evidence reaches the reader.",
    },
    {
      tag: "SPECIALISATION", title: "QLoRA fine-tune on a 6-dataset mix",
      copy: "A QLoRA adapter on the same vision-language model, trained on about 380K examples. Each dataset teaches one skill: figure and table QA, evidence grounding, summaries, “insufficient evidence”, claim verification.",
      better: "Better-structured, grounded answers, and honest “insufficient evidence” replies.",
    },
    {
      tag: "FINAL FORM", title: "Two-pass reader",
      copy: "Extract the evidence page by page first. Only then synthesise the answer from that evidence.",
      better: "A legible chain from retrieved page to cited claim.",
    },
  ];

  const DATASETS = [
    ["SPIQA + ArXivQA", "figure / table QA"],
    ["QASPER", "evidence grounding"],
    ["SciTLDR", "concise summaries"],
    ["PubMedQA", "insufficient evidence"],
    ["SciFact", "verification + refusal"],
  ];

  const STAGES = [
    { key: "question", label: "Question", type: "INPUT", model: "plain-language question",
      desc: "A scientific question in plain language: a paper, a topic or a claim to check.",
      demo: { model: "curated question", badge: "same", desc: "The live run below plays a curated question, so every visitor sees a comparable run." } },
    { key: "supervisor", label: "Supervisor", type: "ORCHESTRATION", model: "Qwen2.5-VL-7B · base", shared: true,
      desc: "Plans the work: which agents to call, in what order, and when there is enough evidence. It has no data tools of its own; it can only delegate. Google ADK runs the loop, with session state and step limits.",
      demo: { model: "gpt-4o-mini · LangGraph", badge: "lighter", desc: "A LangGraph supervisor on gpt-4o-mini. Same job and the same rule: no data tools of its own. Its agents reach their tools through MCP servers, like the original's first version." } },
    { key: "arxiv", label: "arXiv agent", type: "SEARCH AGENT", model: "arXiv API",
      desc: "Searches arXiv for candidate papers and preprints and reports the best matches back to the supervisor.",
      demo: { model: "arXiv API · OpenAlex fallback", badge: "same", desc: "Same role on the live arXiv API. When arXiv rate-limits, it falls back to OpenAlex's index of arXiv papers, and the run shows it." } },
    { key: "semantic", label: "Semantic Scholar agent", type: "SEARCH AGENT", model: "Semantic Scholar API",
      desc: "Finds influential work: citation counts, venues and arXiv links for papers worth reading in full.",
      demo: { model: "Semantic Scholar · OpenAlex", badge: "same", desc: "Same role. Semantic Scholar's free API is usually rate-limited, so OpenAlex answers instead, and the run shows which source responded." } },
    { key: "ingestion", label: "PDF ingestion", type: "DOCUMENT AGENT", model: "pages → images",
      desc: "Downloads the chosen papers live and renders every page as an image, so figures, tables and charts become evidence instead of lost formatting.",
      demo: { label: "PDF text ingestion", model: "pages → text · no images", badge: "lighter", desc: "Downloads the PDF live and extracts its text page by page. Figures and tables are not seen: the biggest difference from the original." } },
    { key: "dense", label: "Dense page search", type: "RETRIEVAL · STAGE 1", model: "Qdrant · HNSW",
      desc: "Every page is embedded and indexed in Qdrant. HNSW dense search returns a wide set of candidate pages quickly.",
      demo: { model: "Qdrant · text-embedding-3-small", badge: "lighter", desc: "Text chunks embedded with text-embedding-3-small and stored in Qdrant, in-process at this scale. Dense search returns the top 20 candidates." } },
    { key: "rerank", label: "Cross-encoder", type: "RETRIEVAL · STAGE 2", model: "cross-encoder reranker",
      desc: "Reads the question and each candidate together and re-scores them, so only the sharpest evidence reaches the reader. Tested against dense-only retrieval on Recall@K and Precision@K during development.",
      demo: { model: "MiniLM cross-encoder · CPU", badge: "same", desc: "ms-marco-MiniLM-L-6-v2 re-scores the 20 candidates on CPU and keeps the best 5. On this demo's own test set it lifts Recall@1 from 0.57 to 0.73." } },
    { key: "reader", label: "Two-pass reader", type: "GENERATION", model: "Qwen2.5-VL-7B + QLoRA · vLLM", shared: true,
      desc: "The same model with a QLoRA adapter, served with vLLM. Two passes: extract the evidence on each page, then synthesise a grounded answer that cites pages, or says the evidence is insufficient.",
      demo: { model: "gpt-4o-mini · no adapter", badge: "lighter", desc: "gpt-4o-mini with no fine-tune, following the same two passes: extract evidence per paper in parallel, then write the cited answer." } },
    { key: "answer", label: "Cited answer", type: "OUTPUT", model: "page-level citations",
      desc: "Every claim points at the page it came from. If the evidence isn't there, the answer says so.",
      demo: { model: "page-level citations", badge: "same", desc: "Same: every claim carries an [arXiv:ID p.N] tag that opens that page of the paper." } },
    { key: "judge", label: "Judge", type: "EVALUATION", model: "Claude Haiku + manual scoring",
      desc: "Two approaches: heuristic and manual scoring, and an LLM judge (Claude Haiku) scoring answer quality and citation faithfulness.",
      demo: { model: "gpt-4.1-mini + code check", badge: "lighter", desc: "Every live answer is judged. Code confirms each citation matches a passage retrieved in that run, then gpt-4.1-mini scores quality, faithfulness and citation accuracy against that evidence." } },
  ];

  const COMPARISON = [
    ["Supervisor", "Qwen2.5-VL-7B · base · Google ADK", "gpt-4o-mini · LangGraph + MCP", "lighter"],
    ["Paper search", "arXiv + Semantic Scholar", "arXiv + Semantic Scholar, OpenAlex fallback", "same"],
    ["PDF ingestion", "Full pages as images", "Text extraction only", "lighter"],
    ["Dense search", "Qdrant · HNSW · page embeddings", "Qdrant · text-embedding-3-small", "lighter"],
    ["Reranking", "Cross-encoder", "MiniLM cross-encoder on CPU", "same"],
    ["Reader", "Same VLM + QLoRA adapter · vLLM · two-pass", "gpt-4o-mini · no adapter · two-pass", "lighter"],
    ["Judge", "Claude Haiku + manual scoring", "gpt-4.1-mini + code citation check", "lighter"],
  ];

  // Measured on this demo with evals/run_evals.py (see evals/results.md).
  const METRICS = [
    ["0.57 <i>→</i> 0.73", "Recall@1, dense-only → reranked"],
    ["0.70 <i>→</i> 0.81", "MRR, dense-only → reranked"],
    ["~18 s", "Median time per question (12-case eval)"],
    ["~$0.002", "Average cost per question"],
  ];

  const ARROW = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8h9M8 4l4 4-4 4"/></svg>';
  const $ = (s, r = document) => r.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const badge = (k) => `<span class="badge ${k}">${k === "same" ? "SAME AS ORIGINAL" : "LIGHTER"}</span>`;
  const fmtMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms} ms`);

  // ------------------------------------------------------------------ status
  fetch("api/health").then((r) => r.json()).then((d) => {
    const s = $("#status");
    if (d.ok) { s.classList.remove("waking"); s.querySelector("span").textContent = "SYSTEM ONLINE"; }
    else s.querySelector("span").textContent = "WARMING UP";
  }).catch(() => { $("#status span").textContent = "OFFLINE"; });

  // ------------------------------------------------------------------ journey
  $("#milestones").innerHTML = MILESTONES.map((m, i) => `
    <article class="milestone${i === 0 ? " active" : ""}" data-index="${i}">
      <div class="milestone-dot"><i></i></div>
      <div class="milestone-body">
        <span class="kicker">${String(i).padStart(2, "0")} · ${m.tag}</span>
        <h3>${m.title}</h3>
        ${m.timeline ? `<div class="mini-timeline"><span>${m.timeline[0]}</span><i><b></b></i><span>${m.timeline[1]}</span></div>` : ""}
        <div class="change-grid">
          <div><small>WHAT CHANGED</small><p>${m.copy}</p></div>
          <div><small>WHAT GOT BETTER</small><p>${m.better}</p></div>
        </div>
      </div>
    </article>`).join("");
  const milestoneEls = [...document.querySelectorAll(".milestone")];
  const journeyObs = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (!e.isIntersecting) return;
    const i = Number(e.target.dataset.index);
    milestoneEls.forEach((m, j) => m.classList.toggle("active", j === i));
    $("#rail-fill").style.height = `${((i + 1) / MILESTONES.length) * 100}%`;
  }), { rootMargin: "-40% 0px -40%" });
  milestoneEls.forEach((el) => journeyObs.observe(el));

  // ------------------------------------------------------------------ pipeline
  let mode = "original";
  let active = 1;
  const graph = $("#graph");
  const place = (i) => (i < 5 ? { row: 1, col: i + 1 } : { row: 2, col: 10 - i }); // snake

  function renderGraph() {
    graph.innerHTML = STAGES.map((s, i) => {
      const d = s.demo, p = place(i);
      const state = i < active ? "done" : i === active ? "active" : "idle";
      const label = mode === "demo" && d.label ? d.label : s.label;
      const model = mode === "demo" ? d.model : s.model;
      const edgeState = i < active - 1 ? "done" : i === active - 1 ? "active" : "";
      const cls = ["node-wrap", i >= 5 ? "row2" : "", i === 4 ? "turn" : ""].join(" ");
      return `
        <div class="${cls}" style="grid-row:${p.row};grid-column:${p.col}">
          <div class="pipeline-node ${state}${s.shared ? " shared" : ""}" data-index="${i}" role="button" tabindex="0" aria-label="${esc(label)}">
            <div class="node-top"><span>${String(i + 1).padStart(2, "0")}</span>${mode === "demo" ? badge(d.badge) : ""}</div>
            <strong>${esc(label)}</strong>
            <small>${esc(model)}</small>
          </div>
          ${i < STAGES.length - 1 ? `<div class="edge ${edgeState}${i >= 5 ? " rev" : ""}"><i></i></div>` : ""}
        </div>`;
    }).join("") + '<svg class="weights-link" id="weights-link"></svg>';
    graph.querySelectorAll(".pipeline-node").forEach((n) => n.addEventListener("click", () => goToStage(Number(n.dataset.index))));
    requestAnimationFrame(drawWeightsLink);
    renderNarration();
  }

  function drawWeightsLink() {
    const svg = $("#weights-link");
    if (!svg || window.matchMedia("(max-width: 760px)").matches) return;
    const g = graph.getBoundingClientRect();
    const a = graph.querySelector('.pipeline-node[data-index="1"]').getBoundingClientRect();
    const b = graph.querySelector('.pipeline-node[data-index="7"]').getBoundingClientRect();
    const x1 = a.left - g.left + a.width * 0.5, y1 = a.bottom - g.top;
    const x2 = b.left - g.left + b.width * 0.5, y2 = b.top - g.top;
    const my = (y1 + y2) / 2;
    svg.innerHTML = `<path d="M ${x1} ${y1} C ${x1} ${my}, ${x2} ${my}, ${x2} ${y2}"/>
      <text x="${(x1 + x2) / 2 + 8}" y="${my - 4}">SAME WEIGHTS</text>`;
  }

  function renderNarration() {
    const s = STAGES[active], d = s.demo, demo = mode === "demo";
    $("#narration").innerHTML = `
      <div class="narration-index">${String(active + 1).padStart(2, "0")}</div>
      <div>
        <span class="kicker">${s.type}</span>
        <h3>${esc(demo && d.label ? d.label : s.label)}</h3>
        <code>${esc(demo ? d.model : s.model)}</code>
        <p>${esc(demo ? d.desc : s.desc)}</p>
        ${demo ? badge(d.badge) : ""}
        ${s.key === "reader" && !demo ? `<div class="datasets">${DATASETS.map(([n, k]) => `<div><b>${n}</b><span>${k}</span></div>`).join("")}</div><p class="demo-note">QLoRA · about 380K examples across 6 datasets.</p>` : ""}
      </div>`;
  }

  $("#triggers").innerHTML = STAGES.map((s, i) => `<div data-index="${i}"></div>`).join("");
  const triggerEls = [...document.querySelectorAll("#triggers div")];
  const pipeObs = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (e.isIntersecting) { active = Number(e.target.dataset.index); renderGraph(); }
  }), { rootMargin: "-38% 0px -48%" });
  triggerEls.forEach((el) => pipeObs.observe(el));

  function goToStage(i) {
    triggerEls[i].scrollIntoView({ behavior: "smooth", block: "center" });
    active = i;
    renderGraph();
  }

  document.querySelectorAll("#mode-toggle button").forEach((b) => b.addEventListener("click", () => {
    mode = b.dataset.mode;
    document.querySelectorAll("#mode-toggle button").forEach((x) => x.classList.toggle("selected", x === b));
    $("#mode-toggle i").classList.toggle("right", mode === "demo");
    renderGraph();
  }));
  window.addEventListener("resize", () => requestAnimationFrame(drawWeightsLink));
  renderGraph();

  // ------------------------------------------------------------------ comparison + metrics
  $("#comparison").insertAdjacentHTML("beforeend", COMPARISON.map(([stage, o, d, k]) =>
    `<div class="comparison-row"><span>${stage}</span><b>${o}</b><b>${d}</b>${badge(k)}</div>`).join(""));
  $("#metrics").innerHTML = METRICS.map(([v, l]) => `<div><b>${v}</b><span>${l}</span></div>`).join("");

  // ------------------------------------------------------------------ live run
  const RUN_STAGES = [
    ["plan", "Plan + delegate", "#83a9ff"], ["search", "Search", "#5976b8"], ["ingest", "Ingest PDF", "#8dbfa5"],
    ["retrieve", "Dense retrieval", "#6c8fd6"], ["rerank", "Rerank", "#a6d8bd"], ["read", "Two-pass read", "#b9a0e6"],
    ["answer", "Answer", "#e8e9e3"], ["judge", "Judge", "#d99b68"],
  ];
  const AGENT = { arxiv_agent: "arXiv agent", citation_agent: "Semantic Scholar agent", library_agent: "PDF ingestion agent", supervisor: "Supervisor", reader: "Reader" };
  const WAITING = {
    plan: "Supervisor is planning", search: "Searching the literature", ingest: "Downloading and indexing the PDF",
    retrieve: "Searching the paper's passages", rerank: "Cross-encoder is rescoring candidates", read: "Reader is extracting evidence",
    answer: "Writing the cited answer", judge: "Verifying every citation",
  };

  $("#run-stages").innerHTML = RUN_STAGES.map(([k, label], i) =>
    `<div class="run-stage" data-stage="${k}"><span>${String(i + 1).padStart(2, "0")}</span><b>${label}</b><i></i></div>`).join("");
  $("#compact-progress").innerHTML = RUN_STAGES.map(([k]) => `<i data-stage="${k}"></i>`).join("");

  let run = null;
  const idx = (key) => RUN_STAGES.findIndex(([k]) => k === key);

  function setStage(key, t) {
    if (!run) return;
    if (run.firstSeen[key] === undefined) run.firstSeen[key] = t;
    run.current = Math.max(run.current, idx(key));
    paintStages();
  }

  function paintStages() {
    RUN_STAGES.forEach(([k], i) => {
      const seen = run && run.firstSeen[k] !== undefined;
      let state = "";
      if (run && seen) state = run.finished || i < run.current ? "done" : "active";
      document.querySelectorAll(`[data-stage="${k}"]`).forEach((el) => {
        el.classList.toggle("done", state === "done");
        el.classList.toggle("active", state === "active");
      });
    });
    const w = $("#waiting span");
    if (w && run && !run.finished) w.textContent = WAITING[RUN_STAGES[run.current][0]] || "Working";
  }

  function startRun() {
    if (run && !run.finished) return;
    if (run && run.source) run.source.close();
    run = { firstSeen: {}, current: 0, finished: false, passages: {}, readerCard: null, work: { search: 0, ingest: 0, dense: 0, rerank: 0, read: 0, judge: 0 } };
    document.querySelectorAll(".run-trigger").forEach((b) => (b.innerHTML = `Running… ${ARROW}`));
    $("#live-panel").innerHTML = `
      <div class="event-feed">
        <div class="feed-header"><span>LIVE EVENT STREAM · SERVER-SENT EVENTS</span><span class="live" id="feed-state">● RUNNING</span></div>
        <div class="feed-cards" id="feed"><div class="waiting" id="waiting"><i></i><span>Connecting to the pipeline</span></div></div>
      </div>`;
    $("#live-note").textContent = "";
    paintStages();
    const src = new EventSource("api/run?id=spiqa");
    run.source = src;
    src.onmessage = (m) => { try { handle(JSON.parse(m.data)); } catch (e) { console.error(e); } };
    src.onerror = () => {
      if (run && !run.finished) finish(false, "The connection to the server dropped. Press the button to try again.");
      src.close();
    };
  }

  function addCard(html) {
    const feed = $("#feed");
    if (!feed || !html) return null;
    const nearBottom = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 200;
    const holder = document.createElement("div");
    holder.innerHTML = html.trim();
    const el = holder.firstElementChild;
    feed.insertBefore(el, $("#waiting"));
    if (nearBottom) feed.scrollTo({ top: feed.scrollHeight, behavior: "smooth" });
    return el;
  }

  function shortUrl(url) {
    try {
      const u = new URL(url);
      const key = ["search", "search_query", "query", "id_list"].find((k) => u.searchParams.get(k));
      const q = key ? `?${key}=${u.searchParams.get(key)}` : "";
      return `${u.host}${u.pathname}${q}`;
    } catch { return url; }
  }

  function apiCard(ev) {
    const m = ev.data.meta || {};
    const isArxiv = ev.data.tool === "search_arxiv";
    const attempts = (m.attempts || []).map((a) => `
      <div class="attempt ${a.ok ? "ok" : "failed"}"><b>${a.ok ? "✓" : "✕"} ${esc(a.source)}</b>
        <span>${a.ok ? "answered" : esc(a.status || "failed")}</span><em>${fmtMs(a.ms)}</em></div>`).join("");
    const results = (m.results || []).slice(0, 4).map((r) => `
      <div class="paper-result"><b>${esc(r.title)}</b>
        <span>${isArxiv ? esc(r.date || "") : `${(r.citations ?? 0).toLocaleString()} citations`}${(r.id || r.arxiv) ? ` · arXiv:${esc(r.id || r.arxiv)}` : ""}</span></div>`).join("");
    const chips = [
      m.cached ? '<span class="chip">served from 15-min cache</span>' : '<span class="chip green">live request</span>',
      m.fallback ? '<span class="chip copper">fallback used</span>' : "",
    ].join("");
    return `
      <div class="event-card api">
        <div><span class="event-type">API CALL · ${esc(AGENT[ev.agent] || ev.agent)}</span><span class="latency">${m.ms != null ? fmtMs(m.ms) : ""}</span></div>
        ${attempts}
        <code><b>GET</b> ${esc(shortUrl(m.url || ""))}</code>
        ${results || "<p>No results.</p>"}
        <div class="tagline">${chips}</div>
      </div>`;
  }

  function ingestCard(ev) {
    const m = ev.data.meta || {};
    if (m.error) return `<div class="event-card ingestion"><span class="event-type">PDF INGESTION</span><h4>Could not ingest</h4><p>${esc(ev.data.content)}</p></div>`;
    if (m.cached) {
      return `<div class="event-card ingestion"><span class="event-type">PDF INGESTION</span>
        <h4>Already indexed <code>arXiv:${esc(m.id)}</code></h4>
        <p>${esc(m.title)}</p><p>${m.pages} pages <i>→</i> ${m.chunks} chunks · ingested ${Math.round((m.age_s || 0) / 60)} min ago, reused</p></div>`;
    }
    const mb = ((m.bytes || 0) / 1e6).toFixed(1);
    return `<div class="event-card ingestion"><span class="event-type">PDF INGESTION · LIVE DOWNLOAD</span>
      <h4>Downloaded <code>arXiv:${esc(m.id)}</code></h4>
      <p>${esc(m.title)}</p>
      <p>${mb} MB in ${fmtMs(m.download_ms || 0)} <i>→</i> ${m.pages}${m.total_pages > m.pages ? ` of ${m.total_pages}` : ""} pages <i>→</i> ${m.chunks} chunks <i>→</i> embedded in ${m.embed_s}s</p>
      <div class="progress"><i></i></div></div>`;
  }

  function searchCard(ev) {
    const m = ev.data.meta || {};
    if (m.error) return "";
    (m.reranked || []).concat(m.dense || []).forEach((h) => { run.passages[h.tag] = h.text; });
    const key = (h) => h.tag + h.text.slice(0, 40);
    const finalKeys = new Set((m.reranked || []).map(key));
    const snip = (t) => esc(t.replace(/\s+/g, " ").slice(0, 70));
    const dense = (m.dense || []).map((h, i) => `
      <p class="${finalKeys.has(key(h)) ? "" : "down"}"><b>${String(i + 1).padStart(2, "0")}</b><span class="snip">p.${h.page} · ${snip(h.text)}</span><code>${h.dense.toFixed(3)}</code></p>`).join("");
    const rer = (m.reranked || []).map((h, i) => {
      const moved = h.dense_rank - (i + 1);
      const arrow = moved > 0 ? `↑ from ${h.dense_rank}` : moved < 0 ? `↓ from ${h.dense_rank}` : "—";
      return `<p class="${h.dense_rank > 5 ? "promoted" : moved > 0 ? "up" : ""}"><b>${String(i + 1).padStart(2, "0")} ${arrow}</b><span class="snip">p.${h.page} · ${snip(h.text)}</span><code>${h.rerank.toFixed(2)}</code></p>`;
    }).join("");
    const promoted = (m.reranked || []).filter((h) => h.dense_rank > 5).length;
    return `
      <div class="event-card retrieval"><span class="event-type">RETRIEVAL + RERANK · ${esc((m.papers || []).map((p) => "arXiv:" + p).join(", ") || "all papers")}</span>
        <h4>“${esc(m.query)}”</h4>
        <div class="rank-lists">
          <div><small>STAGE 1 · DENSE TOP-5 (OF ${m.candidates})</small>${dense}</div>
          <div><small>STAGE 2 · AFTER CROSS-ENCODER</small>${rer}</div>
        </div>
        <div class="rank-meta">dense ${m.dense_ms} ms · rerank ${m.rerank_ms} ms · ${promoted} passage${promoted === 1 ? "" : "s"} promoted from outside the dense top 5</div>
      </div>`;
  }

  function chip(id, page) {
    const tag = page ? `[arXiv:${id} p.${page}]` : `[arXiv:${id}]`;
    const url = page ? `https://arxiv.org/pdf/${id}#page=${page}` : `https://arxiv.org/abs/${id}`;
    const passage = page ? run.passages[tag] : null;
    const tip = passage ? esc(passage.replace(/\s+/g, " ").slice(0, 320)) + "… Open page ↗" : "Open on arXiv ↗";
    return `<a class="citation" href="${url}" target="_blank" rel="noreferrer">${esc(tag)}<span>${tip}</span></a>`;
  }

  function md(text) {
    let html = esc(text).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/\[arXiv:(\d{4}\.\d{4,5})((?:[ ,;]*p\.\s*\d+)*)\]/g, (all, id, pages) => {
      const ps = pages.match(/\d+/g) || [];
      return ps.length ? ps.map((p) => chip(id, p)).join(" ") : chip(id, null);
    });
    let out = "", list = false;
    for (const raw of html.split("\n")) {
      const line = raw.trim();
      const bullet = line.match(/^(?:[-*•]|\d+\.)\s+(.*)/);
      if (bullet) { if (!list) { out += "<ul>"; list = true; } out += `<li>${bullet[1]}</li>`; continue; }
      if (list) { out += "</ul>"; list = false; }
      if (!line) continue;
      const h = line.match(/^#{1,4}\s+(.*)/);
      out += h ? `<p><strong>${h[1]}</strong></p>` : `<p>${line}</p>`;
    }
    if (list) out += "</ul>";
    return out;
  }

  function readerStart(ev) {
    const groups = ev.data.groups || [];
    run.readerCard = addCard(`
      <div class="event-card reader"><span class="event-type">TWO-PASS READER · ${esc(run.readerModel || "gpt-4o-mini")}</span>
        <h4>Pass 1: extracting evidence from ${groups.length} source${groups.length === 1 ? "" : "s"} in parallel</h4>
        <div class="reader-groups">${groups.map((g) => `
          <div class="reader-group working" data-label="${esc(g.label)}"><i></i><span>${esc(g.label)}</span><em>${g.n} item${g.n === 1 ? "" : "s"}</em></div>`).join("")}</div>
        <div class="reader-lines"><i></i><i></i><i></i></div>
      </div>`);
  }
  function readerExtract(ev) {
    if (!run.readerCard) return;
    const row = [...run.readerCard.querySelectorAll(".reader-group")].find((r) => r.dataset.label === ev.data.label);
    if (!row) return;
    row.classList.remove("working");
    row.classList.add(ev.data.notes ? "done" : "empty");
    row.querySelector("em").textContent = ev.data.notes ? `${ev.data.tags} cited notes · ${ev.data.seconds}s` : `nothing relevant · ${ev.data.seconds}s`;
  }
  function readerSynthesis(ev) {
    if (!run.readerCard) return;
    run.readerCard.querySelector("h4").textContent = "Pass 2: synthesising the answer from the extracted notes";
    const lines = run.readerCard.querySelector(".reader-lines");
    if (lines) lines.insertAdjacentHTML("beforebegin", `<div class="reader-pass2">${ev.data.n_notes} evidence group${ev.data.n_notes === 1 ? "" : "s"} locked → writing</div>`);
  }
  function readerDone() {
    if (!run.readerCard) return;
    const lines = run.readerCard.querySelector(".reader-lines");
    if (lines) lines.remove();
    run.readerCard.querySelector("h4").textContent = "Both passes complete";
  }

  function judgeCard(ev) {
    const v = ev.data.verdict, c = ev.data.citations || { cited: [], verified: [], unverified: [] };
    const scores = v ? [["Answer quality", v.answer_quality], ["Faithfulness", v.faithfulness], ["Citation accuracy", v.citation_accuracy]] : [];
    return `
      <div class="event-card judge"><span class="event-type">JUDGE · CODE CHECK + ${esc(ev.data.model)}</span>
        ${scores.length ? `<div class="scores">${scores.map(([l, s]) => `<div><span>${l}</span><b>${s}<small>/5</small></b><i><em style="width:${s * 20}%"></em></i></div>`).join("")}</div>` : "<p>LLM judge unavailable for this run.</p>"}
        <p>${c.cited.length ? `${c.unverified.length ? "⚠" : "✓"} Citation check: <b>${c.verified.length}/${c.cited.length} tags</b> found in this run's retrieved evidence${c.unverified.length ? ` · not found: ${c.unverified.map(esc).join(", ")}` : ""}` : "The answer has no citation tags."}</p>
        ${v && v.rationale ? `<p class="judge-note">“${esc(v.rationale)}”</p>` : ""}
        ${v && v.unsupported_claims && v.unsupported_claims.length ? `<p class="judge-note">Unsupported: ${v.unsupported_claims.map(esc).join("; ")}</p>` : ""}
      </div>`;
  }

  // Where the time went: measured tool time per stage; the rest is LLM reasoning (planning, delegating, reports).
  function summaryCard(usage, end) {
    const w = run.work;
    const segs = [
      ["API calls", w.search / 1000, "#5976b8"],
      ["PDF download + embed", w.ingest / 1000, "#8dbfa5"],
      ["Dense search", w.dense / 1000, "#6c8fd6"],
      ["Cross-encoder", w.rerank / 1000, "#a6d8bd"],
      ["Reader, 2 passes", w.read, "#b9a0e6"],
      ["Judge", w.judge, "#d99b68"],
    ].filter((x) => x[1] > 0.05);
    const tools = segs.reduce((a, x) => a + x[1], 0);
    segs.unshift(["Agent reasoning (LLM)", Math.max(0, end - tools), "#83a9ff"]);
    return `
      <div class="event-card summary">
        <div><span>${end.toFixed(1)} s</span><small>TOTAL TIME</small></div>
        <div><span>${((usage.input_tokens || 0) + (usage.output_tokens || 0)).toLocaleString()}</span><small>TOKENS (AGENTS + READER)</small></div>
        <div><span>$${(usage.cost_usd || 0).toFixed(4)}</span><small>EST. COST</small></div>
        <div class="run-timeline">${segs.map(([l, d, c]) => `<i style="flex:${Math.max(d, 0.15)};background:${c}" title="${l} · ${d.toFixed(1)}s"></i>`).join("")}</div>
        <div class="timeline-legend">${segs.map(([l, d, c]) => `<span style="--c:${c}">${l} ${d.toFixed(1)}s</span>`).join("")}</div>
      </div>`;
  }

  const clip = (s, n) => esc((s || "").replace(/\*\*/g, "").replace(/\s+/g, " ").slice(0, n));

  function handle(ev) {
    const d = ev.data || {};
    switch (ev.kind) {
      case "run_start":
        run.readerModel = d.reader_model;
        setStage("plan", ev.t);
        break;
      case "delegate":
        setStage("plan", ev.t);
        addCard(`<div class="event-card delegation"><span class="event-type">DELEGATION · ${ev.t.toFixed(1)}s</span>
          <h4>Supervisor <i>→</i> ${esc(AGENT[ev.agent] || ev.agent)}</h4><p>${esc(d.task)}</p></div>`);
        break;
      case "tool_call":
        if (d.tool === "search_arxiv" || d.tool === "search_citations") setStage("search", ev.t);
        else if (d.tool === "ingest_paper") setStage("ingest", ev.t);
        else if (d.tool === "search_papers") setStage("retrieve", ev.t);
        break;
      case "tool_result":
        { const m = d.meta || {};
          if ((d.tool === "search_arxiv" || d.tool === "search_citations") && !m.cached) run.work.search += m.ms || 0;
          if (d.tool === "ingest_paper" && !m.cached) run.work.ingest += (m.download_ms || 0) + 1000 * (m.embed_s || 0);
          if (d.tool === "search_papers") { run.work.dense += m.dense_ms || 0; run.work.rerank += m.rerank_ms || 0; } }
        if (d.tool === "search_arxiv" || d.tool === "search_citations") addCard(apiCard(ev));
        else if (d.tool === "ingest_paper") addCard(ingestCard(ev));
        else if (d.tool === "search_papers") { setStage("rerank", ev.t); addCard(searchCard(ev)); }
        break;
      case "report":
        addCard(`<div class="event-card report-card"><span class="event-type">REPORT · ${esc(AGENT[ev.agent] || ev.agent)} → SUPERVISOR · ${d.seconds}s</span>
          <p>${clip(d.content, 260)}…</p></div>`);
        break;
      case "brief":
        addCard(`<div class="event-card delegation"><span class="event-type">HAND-OFF · ${ev.t.toFixed(1)}s</span>
          <h4>Supervisor <i>→</i> Reader</h4><p>${clip(d.content, 320)}</p></div>`);
        break;
      case "reader_start": run.readStart = ev.t; setStage("read", ev.t); readerStart(ev); break;
      case "reader_extract": readerExtract(ev); break;
      case "reader_synthesis": readerSynthesis(ev); break;
      case "answer":
        if (run.readStart !== undefined) run.work.read = ev.t - run.readStart;
        readerDone();
        setStage("answer", ev.t);
        addCard(`<div class="event-card answer"><span class="event-type">CITED ANSWER · HOVER A CITATION TO SEE ITS PASSAGE</span>
          <div class="answer-body">${md(d.content || "")}</div></div>`);
        break;
      case "usage": run.usage = d; break;
      case "judge_start": run.judgeStart = ev.t; setStage("judge", ev.t); break;
      case "judge": if (run.judgeStart !== undefined) run.work.judge = ev.t - run.judgeStart; addCard(judgeCard(ev)); break;
      case "busy": finish(false, d.message); break;
      case "error": addCard(`<div class="event-card error"><span class="event-type">ERROR</span><h4>The run stopped early</h4><p>${esc(d.message)}</p></div>`); break;
      case "done":
        if (run.usage) addCard(summaryCard(run.usage, d.seconds));
        finish(true);
        break;
    }
  }

  function finish(ok, message) {
    if (!run) return;
    run.finished = true;
    if (run.source) run.source.close();
    if (message) addCard(`<div class="event-card error"><span class="event-type">NOTICE</span><h4>Not this time</h4><p>${esc(message)}</p></div>`);
    const w = $("#waiting"); if (w) w.remove();
    const st = $("#feed-state"); if (st) { st.className = ok ? "complete" : "live"; st.textContent = ok ? "✓ COMPLETE" : "■ STOPPED"; }
    document.querySelectorAll(".run-trigger").forEach((b) => (b.innerHTML = `Replay run ${ARROW}`));
    paintStages();
    if (ok) $("#live-note").textContent = "Replaying runs the whole pipeline again: new API calls, new retrieval, new judgement.";
  }

  // #run-btn-2 lives inside the panel that gets replaced, so use one delegated listener for both buttons
  ["#run-btn", "#run-btn-2"].forEach((s) => { const b = $(s); if (b) b.classList.add("run-trigger"); });
  document.addEventListener("click", (e) => { if (e.target.closest(".run-trigger")) startRun(); });
})();
