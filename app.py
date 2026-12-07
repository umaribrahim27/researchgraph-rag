"""ResearchGraph: a guided, live tour of a supervisor/subagent research assistant.

Entry point for Hugging Face Spaces (and `python app.py` locally).
"""

from __future__ import annotations

import asyncio
import html
import json
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from gradio import ChatMessage
from langchain_core.messages import AIMessage, HumanMessage

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from researchgraph.agents import LLM_MODEL, SUBAGENTS, ResearchTeam  # noqa: E402
from researchgraph.judge import JUDGE_MODEL, citation_check, llm_judge  # noqa: E402
from researchgraph.runtime import start_mcp_servers  # noqa: E402
from researchgraph.store import EMBED_MODEL, RERANK_MODEL  # noqa: E402

REPO = "https://github.com/umaribrahim27/researchgraph-rag"
TITLES = {s.name: s.title for s in SUBAGENTS}
RESULTS = json.loads((ROOT / "evals/results.json").read_text()) if (ROOT / "evals/results.json").exists() else {}

# Free Gradio Spaces run on ZeroGPU hardware, which expects at least one @spaces.GPU function at startup.
# This app needs no GPU (models are called over an API), so this placeholder is never called.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        return None
except Exception:  # not on Spaces / package absent
    pass

start_mcp_servers()
TEAM = asyncio.run(ResearchTeam().setup())

EXAMPLES = [
    "Which benchmarks does the ReAct paper evaluate on, and how does it do on them?",
    "Find the most cited paper on LoRA and explain which weight matrices it adapts.",
    "Find recent papers on radar-based heart rate estimation with deep learning.",
]


# ------------------------------------------------------------------ live run rendering
def _one_line(s: str, n: int = 140) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _summarize(tool: str, content: str) -> str:
    if tool == "search_arxiv":
        ids = [l.split("]")[0][1:] for l in content.splitlines() if l.startswith("[arXiv:")]
        return f"{len(ids)} papers: " + ", ".join(ids[:5]) if ids else _one_line(content)
    if tool == "search_citations":
        lines = content.splitlines()
        n = sum("citations=" in l for l in lines)
        return f"{n} papers from {lines[0].removeprefix('Source: ')}" if n else _one_line(content)
    if tool == "search_papers":
        tags = [l.split(" (rerank")[0] for l in content.splitlines() if l.startswith("[arXiv:") and "rerank" in l]
        return f"{len(tags)} passages after reranking: " + ", ".join(tags) if tags else _one_line(content)
    if tool == "list_papers":
        return f"{content.count('[arXiv:')} papers in the library"
    return _one_line(content, 180)


def _args(args: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())


def _verdict_md(cit, v) -> tuple[str, str]:
    lines = []
    if cit.cited:
        lines.append(f"**Citation check (code, no model):** {len(cit.verified)}/{len(cit.cited)} tags found in this run's tool outputs.")
        if cit.unverified:
            lines.append("Not found: " + ", ".join(f"`{c}`" for c in cit.unverified))
    else:
        lines.append("**Citation check:** the answer has no citation tags.")
    if v is None:
        return "Judge", "\n\n".join(lines + ["LLM judge unavailable for this run."])
    lines.append(
        f"**LLM judge ({JUDGE_MODEL}), scored against the retrieved evidence only:** "
        f"answer quality {v.answer_quality}/5 · faithfulness {v.faithfulness}/5 · citation accuracy {v.citation_accuracy}/5"
    )
    lines.append(f"> {v.rationale}")
    if v.unsupported_claims:
        lines.append("Unsupported: " + "; ".join(v.unsupported_claims))
    if v.citation_problems:
        lines.append("Citation problems: " + "; ".join(v.citation_problems))
    title = f"Judge · quality {v.answer_quality}/5 · faithfulness {v.faithfulness}/5 · citations {v.citation_accuracy}/5"
    return title, "\n\n".join(lines)


async def stream_run(question: str, history: list):
    """Yields the growing list of assistant messages for one question."""
    msgs: list[ChatMessage] = [
        ChatMessage(content="Planning which agents to call…", metadata={"title": f"Supervisor ({LLM_MODEL})", "status": "pending"})
    ]
    sup, open_msg, started, outputs = msgs[0], {}, {}, []
    answer_msg, answer = None, ""
    sup_lines: list[str] = []
    yield msgs
    async for ev in TEAM.run(question, history):
        if ev.kind == "delegate":
            sup_lines.append(f"→ **{TITLES[ev.agent]}**: {ev.data['task']}")
            sup.content = "\n\n".join(sup_lines)
            m = ChatMessage(content=f"**Task from supervisor:** {ev.data['task']}\n",
                            metadata={"title": f"{TITLES[ev.agent]} · working", "status": "pending"})
            msgs.append(m)
            open_msg[ev.agent], started[ev.agent] = m, ev.t
        elif ev.kind == "tool_call" and ev.agent in open_msg:
            open_msg[ev.agent].content += f"\n- MCP call `{ev.data['tool']}({_args(ev.data['args'])})`"
        elif ev.kind == "tool_result" and ev.agent in open_msg:
            outputs.append(ev.data["content"])
            open_msg[ev.agent].content += f"\n  ↳ {_summarize(ev.data['tool'], ev.data['content'])}"
        elif ev.kind == "report" and ev.agent in open_msg:
            m = open_msg[ev.agent]
            m.content += f"\n\n**Report back to supervisor:**\n\n{ev.data['content']}"
            m.metadata = {"title": TITLES[ev.agent], "status": "done", "duration": round(ev.t - started[ev.agent], 1)}
        elif ev.kind == "answer":
            answer = ev.data["content"]
            sup.metadata = {"title": f"Supervisor ({LLM_MODEL}) · {len(sup_lines)} delegations", "status": "done"}
            sup.content = "\n\n".join(sup_lines) or "Answered directly, no agents needed."
            answer_msg = ChatMessage(content=answer)
            msgs.append(answer_msg)
        elif ev.kind == "usage" and answer_msg is not None:
            u = ev.data
            answer_msg.content += (
                f"\n\n<sub>{u['seconds']:.1f} s · {u['input_tokens'] + u['output_tokens']:,} tokens · "
                f"≈ ${u['cost_usd']:.4f} · {LLM_MODEL}</sub>"
            )
        elif ev.kind == "error":
            sup.metadata = {"title": "Supervisor · stopped", "status": "done"}
            msgs.append(ChatMessage(content=f"Something went wrong: {ev.data['message']}"))
        yield msgs
    if answer:
        jm = ChatMessage(content="Checking citations and scoring the answer against the evidence…",
                         metadata={"title": "Judge", "status": "pending"})
        msgs.append(jm)
        yield msgs
        cit = citation_check(answer, outputs)
        try:
            verdict = await asyncio.to_thread(llm_judge, question, answer, outputs)
        except Exception:
            verdict = None
        title, body = _verdict_md(cit, verdict)
        jm.content, jm.metadata = body, {"title": title, "status": "done"}
        yield msgs


def _field(m, key):
    return m.get(key) if isinstance(m, dict) else getattr(m, key, None)


def _history(chat: list) -> list:
    """Final answers only (no trace messages), as LangChain messages for follow-up questions."""
    out = []
    for m in chat:
        if (_field(m, "metadata") or {}).get("title"):
            continue
        content = _field(m, "content")
        if not isinstance(content, str):
            continue
        content = content.split("\n\n<sub>")[0]
        out.append(HumanMessage(content) if _field(m, "role") == "user" else AIMessage(content))
    return out[-4:]


async def ask(message: str, chat: list):
    message = (message or "").strip()
    if not message:
        yield "", chat
        return
    history = _history(chat)
    chat = list(chat) + [ChatMessage(role="user", content=message)]
    yield "", chat
    async for new in stream_run(message, history):
        yield "", chat + new


# ------------------------------------------------------------------ retrieval lab
async def paper_choices():
    listing = await TEAM.call_tool("list_papers")
    choices = [("All papers in the library", "")]
    for line in listing.splitlines():
        if line.startswith("[arXiv:"):
            pid = line[7:].split("]")[0]
            choices.append((_one_line(line.split("] ", 1)[1].rsplit(" (", 1)[0], 70) + f" ({pid})", pid))
    return gr.Dropdown(choices=choices, value=choices[1][1] if len(choices) > 1 else "")


def _card(h: dict, rank: int, side: str) -> str:
    move = ""
    if side == "rerank":
        d = h["dense_rank"] - rank
        cls = "up" if d > 0 else "down" if d < 0 else "same"
        label = f"▲ from #{h['dense_rank']}" if d > 0 else f"▼ from #{h['dense_rank']}" if d < 0 else "= same rank"
        move = f'<span class="move {cls}">{label}</span>'
        score = f"cross-encoder {h['rerank']:.2f}"
    else:
        score = f"cosine {h['dense']:.3f}"
    return (
        f'<div class="hit"><div class="hit-top"><b>#{rank}</b> <code>{html.escape(h["tag"])}</code> {move}'
        f'<span class="score">{score}</span></div><div class="hit-text">{html.escape(_one_line(h["text"], 330))}</div></div>'
    )


async def compare(query: str, paper: str):
    query = (query or "").strip()
    if not query:
        return "<p>Type a question first.</p>"
    data = json.loads(await TEAM.call_tool("compare_retrieval", query=query, arxiv_ids=[paper] if paper else None, k=5))
    if not data["dense"]:
        return "<p>The library is empty.</p>"
    rerank_keys = {h["tag"] + h["text"][:40] for h in data["reranked"]}
    dense_html = "".join(_card(h, i + 1, "dense") for i, h in enumerate(data["dense"]))
    rer_html = "".join(_card(h, i + 1, "rerank") for i, h in enumerate(data["reranked"]))
    dropped = sum(h["tag"] + h["text"][:40] not in rerank_keys for h in data["dense"])
    promoted = sum(h["dense_rank"] > 5 for h in data["reranked"])
    return (
        f'<div class="lab-summary">The cross-encoder pulled in <b>{promoted}</b> passage(s) that dense search ranked below 5th, '
        f"and dropped <b>{dropped}</b> of the dense top 5.</div>"
        f'<div class="lab"><div><h4>Stage 1 only: dense top-5 (Qdrant)</h4>{dense_html}</div>'
        f'<div><h4>Two-stage: dense top-20 → cross-encoder → top-5</h4>{rer_html}</div></div>'
    )


# ------------------------------------------------------------------ static content
def retrieval_table() -> str:
    r = RESULTS.get("retrieval")
    if not r:
        return "_Run `python -m evals.run_evals` to produce the retrieval numbers._"
    rows = ["| | Recall@1 | Recall@3 | Recall@5 | Precision@3 | Precision@5 | MRR |", "|---|---|---|---|---|---|---|"]
    for k, label in (("dense", "Dense only"), ("two_stage", "Dense + cross-encoder")):
        m = r[k]
        rows.append(f"| {label} | {m['recall@1']:.2f} | {m['recall@3']:.2f} | {m['recall@5']:.2f} | "
                    f"{m['precision@3']:.2f} | {m['precision@5']:.2f} | {m['mrr']:.2f} |")
    return (f"Measured on this demo: {r['n_questions']} questions over {len(r['papers'])} papers. "
            f"Reranking costs about {r['latency_ms']['two_stage'] - r['latency_ms']['dense']} ms per search on CPU.\n\n" + "\n".join(rows))


def agent_table() -> str:
    a = RESULTS.get("agent")
    if not a:
        return "_Agent eval not run yet._"
    return "\n".join([
        f"Measured on this demo: {a['n_cases']} test questions.\n",
        "| Metric | Result |", "|---|---|",
        f"| Supervisor called the agents the question needed | {a['routing_accuracy']:.0%} |",
        f"| Citation tags found in the run's tool outputs (code check) | {a['citations_verified']} |",
        f"| LLM judge: answer quality / faithfulness / citation accuracy | {a['judge_quality']} / {a['judge_faithfulness']} / {a['judge_citation_accuracy']} (out of 5) |",
        f"| Median time per question | {a['median_seconds']} s |",
        f"| Mean cost per question | ${a['mean_cost_usd']:.4f} |",
    ])


ARCH = f"""
<div class="arch">
  <div class="row"><div class="box user">Your question</div></div>
  <div class="arrow">↓</div>
  <div class="row"><div class="box sup"><b>Supervisor</b><br><small>plans, delegates, writes the cited answer<br>LangGraph · {LLM_MODEL}</small></div></div>
  <div class="arrow">↙ &nbsp; ↓ &nbsp; ↘</div>
  <div class="row three">
    <div class="col"><div class="box agent"><b>arXiv agent</b><br><small>finds papers</small></div><div class="mcp">MCP · search_arxiv</div><div class="box ext">arXiv API</div></div>
    <div class="col"><div class="box agent"><b>Citation agent</b><br><small>finds influential work</small></div><div class="mcp">MCP · search_citations</div><div class="box ext">Semantic Scholar<br><small>OpenAlex fallback</small></div></div>
    <div class="col"><div class="box agent"><b>Library agent</b><br><small>reads full papers</small></div><div class="mcp">MCP · ingest_paper · search_papers</div><div class="box ext">PDF → chunks → Qdrant<br><small>→ cross-encoder rerank</small></div></div>
  </div>
  <div class="arrow">↓</div>
  <div class="row"><div class="box judge"><b>Judge</b><br><small>code citation check + LLM judge ({JUDGE_MODEL})</small></div></div>
</div>
"""

CSS = """
.hero h1 {margin-bottom: 0}
.hero p {opacity: .85}
.arch {display:flex; flex-direction:column; align-items:center; gap:6px; margin:8px 0 4px}
.arch .row {display:flex; justify-content:center; width:100%}
.arch .three {gap:14px}
.arch .col {display:flex; flex-direction:column; align-items:center; gap:6px; flex:1; max-width:240px}
.arch .box {border:1px solid var(--border-color-primary); border-radius:10px; padding:10px 14px; text-align:center;
            background:var(--block-background-fill); width:100%; max-width:360px}
.arch .sup {border-color: var(--color-accent); border-width:2px}
.arch .agent {border-color: var(--color-accent)}
.arch .ext {opacity:.85; font-size:.9em}
.arch .mcp {font-family: var(--font-mono); font-size:.75em; opacity:.8}
.arch .arrow {opacity:.6}
.lab {display:grid; grid-template-columns:1fr 1fr; gap:16px}
@media (max-width: 800px) {.lab {grid-template-columns:1fr} .arch .three {flex-direction:column; align-items:center}}
.lab h4 {margin:4px 0 8px}
.lab-summary {margin:4px 0 12px}
.hit {border:1px solid var(--border-color-primary); border-radius:8px; padding:8px 10px; margin-bottom:8px}
.hit-top {display:flex; gap:8px; align-items:center; flex-wrap:wrap; font-size:.9em}
.hit-top .score {margin-left:auto; opacity:.7; font-family:var(--font-mono); font-size:.85em}
.hit-text {font-size:.85em; opacity:.85; margin-top:4px}
.move {font-size:.8em; padding:1px 6px; border-radius:6px; border:1px solid var(--border-color-primary)}
.move.up {color:#15803d; border-color:#15803d}
.move.down {color:#b91c1c; border-color:#b91c1c}
table td:first-child {white-space: nowrap; overflow-wrap: normal !important; word-break: normal !important; font-weight: 600}
"""

INTRO = f"""
### What this is
An open-source reimplementation of an agentic research-assistant architecture I built at a previous employer,
rebuilt from scratch on public APIs and data. Everything in this tour runs live: when you press a button,
real agents call real tools.

| | Original project | This public demo |
|---|---|---|
| Orchestration | Supervisor plus 3 specialised tool-calling subagents (arXiv, Semantic Scholar, live PDF ingestion) on MCP | **Same design.** LangGraph supervisor, 3 subagents, each with its own MCP server |
| Model | Qwen2.5-VL-7B, QLoRA fine-tuned on ~380K examples across 6 scientific QA datasets, served with vLLM | `{LLM_MODEL}` over the OpenAI API. One setting points it back at a vLLM server (step 6) |
| Retrieval | Two-stage: Qdrant HNSW, then cross-encoder reranking, evaluated against dense-only on Recall@K and Precision@K | **Same design.** Qdrant, then `{RERANK_MODEL.split('/')[-1]}` reranking, with the same evaluation measured here |
| Evaluation | Claude as LLM judge for answer quality and citation faithfulness | `{JUDGE_MODEL}` as judge, plus a code check that every citation exists in the tool outputs |

No code or data from the original project is used here. The demo keeps the architecture and the
evaluation method; it drops the fine-tuning, which needs a GPU this free hosting doesn't have.
"""

MODEL_MD = f"""
### Step 6 · The model: what was fine-tuned, and why it's not here

**In the original project**, the answering model was **Qwen2.5-VL-7B**, fine-tuned with **QLoRA** on about
**380K examples from 6 scientific QA datasets**, and served with **vLLM**.

**This demo** uses `{LLM_MODEL}` through an API. Serving a 7B vision-language model needs a GPU, and this
demo runs on free CPU hosting. It also isn't the point of the demo: the agents, tools, retrieval and
evaluation around the model are the same either way.

**Swapping the model back is one setting.** vLLM serves the same API format as OpenAI, so this app talks to
a self-hosted fine-tuned model with no code changes:

```bash
# on a GPU box: serve the base model plus a QLoRA adapter, with tool calling on
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \\
  --enable-lora --lora-modules sciqa=./qlora-adapter \\
  --enable-auto-tool-choice --tool-call-parser hermes

# then point this app at it
LLM_BASE_URL=http://gpu-box:8000/v1  LLM_MODEL=sciqa  python app.py
```

The evals in step 5 are how you'd decide whether that swap is worth it: run the same test questions
against both models and compare routing, faithfulness, citation accuracy, latency and cost.
"""


# ------------------------------------------------------------------ UI
with gr.Blocks(title="ResearchGraph · live project tour") as demo:
    gr.Markdown(
        f"# ResearchGraph\n"
        f"A research assistant built as a team of AI agents: they search arXiv and Semantic Scholar, read papers on demand, "
        f"and answer with page-level citations that are checked automatically. "
        f"**Take the tour below:** each step explains one part and lets you run it.  ·  [Source code on GitHub]({REPO})",
        elem_classes="hero",
    )
    with gr.Tabs():
        with gr.Tab("Guided tour"):
            with gr.Walkthrough(selected=0) as tour:
                with gr.Step("1 · The project", id=0):
                    gr.Markdown(INTRO, elem_classes="intro")
                    n1 = gr.Button("Next: how it fits together →", variant="primary")
                with gr.Step("2 · Architecture", id=1):
                    gr.Markdown("### Step 2 · A supervisor and three specialists")
                    gr.HTML(ARCH)
                    gr.Markdown(
                        "- **The supervisor has no data tools.** It can only delegate, so every fact in an answer comes from a specialist.\n"
                        "- **Every external action is an MCP tool call.** Each specialist talks to its own MCP server, so tools can be "
                        "reused by any MCP client and swapped without touching the agents.\n"
                        "- **Answers are checked, not trusted.** Each citation tag must match a passage the tools actually returned, "
                        "and a separate model scores the answer against that evidence."
                    )
                    with gr.Row():
                        b2 = gr.Button("← Back")
                        n2 = gr.Button("Next: watch it run →", variant="primary")
                with gr.Step("3 · Watch the agents", id=2):
                    gr.Markdown(
                        "### Step 3 · Watch the agents work\nPick a question, or type your own. Open any step to see the agent's MCP "
                        "calls and what each one returned. Questions about papers already in the library take about 10-20 s; "
                        "reading new PDFs live takes longer."
                    )
                    tour_chat = gr.Chatbot(height=520, show_label=False, layout="panel", buttons=[])
                    with gr.Row():
                        ex_btns = [gr.Button(e, size="sm") for e in EXAMPLES]
                    with gr.Row():
                        tour_box = gr.Textbox(placeholder="Or ask your own research question…", show_label=False, scale=5)
                        tour_send = gr.Button("Run", variant="primary", scale=1)
                    with gr.Row():
                        b3 = gr.Button("← Back")
                        n3 = gr.Button("Next: inside the retrieval →", variant="primary")
                with gr.Step("4 · Two-stage retrieval", id=3):
                    gr.Markdown(
                        "### Step 4 · Two-stage retrieval\n"
                        "**Stage 1** embeds the question and finds the 20 closest passages in Qdrant. It's fast, but it only "
                        "compares the question and each passage separately. **Stage 2** has a cross-encoder read the question "
                        "and each passage together and re-score them, which is slower but more precise. The best 5 go to the agent."
                    )
                    with gr.Row():
                        lab_q = gr.Textbox(value="How is the retriever trained together with the generator?", label="Question", scale=3)
                        lab_paper = gr.Dropdown(label="Paper", choices=[("All papers in the library", "")], value="", scale=2)
                        lab_go = gr.Button("Compare", variant="primary", scale=1)
                    lab_out = gr.HTML()
                    gr.Markdown(retrieval_table())
                    with gr.Row():
                        b4 = gr.Button("← Back")
                        n4 = gr.Button("Next: how answers are judged →", variant="primary")
                with gr.Step("5 · Judge & evals", id=4):
                    gr.Markdown(
                        "### Step 5 · Answers are checked, and the system is measured\n"
                        "Every answer in step 3 ended with a **Judge** step. It does two things:\n\n"
                        "1. **A code check, no model involved.** Each `[arXiv:ID p.N]` tag must match a passage the library "
                        "returned during that run. A made-up page number fails.\n"
                        f"2. **An LLM judge** (`{JUDGE_MODEL}`, a stronger model than the agent) scores answer quality, "
                        "faithfulness and citation accuracy, using only the evidence the agents retrieved. It lists problems "
                        "before it scores, and any unsupported claim caps the score.\n\n"
                        "The same checks run over a fixed set of test questions, which also verify that the supervisor sends "
                        "each question to the right specialists:"
                    )
                    gr.Markdown(agent_table())
                    gr.Markdown("Full per-question results are in the **Eval results** tab.")
                    with gr.Row():
                        b5 = gr.Button("← Back")
                        n5 = gr.Button("Next: the model →", variant="primary")
                with gr.Step("6 · The model", id=5):
                    gr.Markdown(MODEL_MD)
                    with gr.Row():
                        b6 = gr.Button("← Back")
                        n6 = gr.Button("Next: wrap-up →", variant="primary")
                with gr.Step("7 · Wrap-up", id=6):
                    gr.Markdown(
                        f"### That's the tour\n"
                        "- **Ask anything** in the next tab: a full-page version of step 3.\n"
                        f"- **Read the code** on [GitHub]({REPO}): agents, MCP servers, retrieval, judge and evals are each one short file.\n"
                        "- **What I'd add next:** tracing (Langfuse), running the evals in CI before each deploy, and a citation graph "
                        "of papers and authors.\n\n"
                        f"Stack: LangGraph · MCP (FastMCP + langchain-mcp-adapters) · Qdrant · `{EMBED_MODEL}` · "
                        f"`{RERANK_MODEL.split('/')[-1]}` (ONNX via fastembed) · `{LLM_MODEL}` · Gradio · Hugging Face Spaces"
                    )
                    b7 = gr.Button("← Back to the start")
        with gr.Tab("Ask anything"):
            chat = gr.Chatbot(height=620, show_label=False, layout="panel", buttons=[],
                              placeholder="Ask about any research topic or arXiv paper. Follow-up questions keep context.")
            with gr.Row():
                box = gr.Textbox(placeholder="e.g. What does the Self-RAG paper say about when to retrieve?", show_label=False, scale=5)
                send = gr.Button("Ask", variant="primary", scale=1)
            gr.Examples(EXAMPLES, inputs=box)
        with gr.Tab("Eval results"):
            gr.Markdown((ROOT / "evals/results.md").read_text() if (ROOT / "evals/results.md").exists() else "Not run yet.")

    # navigation
    for btn, target in [(n1, 1), (n2, 2), (n3, 3), (n4, 4), (n5, 5), (n6, 6), (b2, 0), (b3, 1), (b4, 2), (b5, 3), (b6, 4), (b7, 0)]:
        btn.click(lambda t=target: gr.Walkthrough(selected=t), outputs=tour)

    # live runs
    for b, q in zip(ex_btns, EXAMPLES):
        b.click(lambda q=q: q, outputs=tour_box).then(ask, [tour_box, tour_chat], [tour_box, tour_chat])
    tour_send.click(ask, [tour_box, tour_chat], [tour_box, tour_chat])
    tour_box.submit(ask, [tour_box, tour_chat], [tour_box, tour_chat])
    send.click(ask, [box, chat], [box, chat])
    box.submit(ask, [box, chat], [box, chat])

    # retrieval lab
    lab_go.click(compare, [lab_q, lab_paper], lab_out)
    lab_q.submit(compare, [lab_q, lab_paper], lab_out)
    n3.click(paper_choices, outputs=lab_paper)
    demo.load(paper_choices, outputs=lab_paper)

demo.queue(default_concurrency_limit=4)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="indigo"), css=CSS)  # host/port from GRADIO_SERVER_* on Spaces
