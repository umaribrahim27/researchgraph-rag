# ResearchGraph

**A public rebuild of a research assistant for scientific papers that I worked on in 2024/25, at an early-stage
start-up.** A supervisor delegates to three specialist agents that search arXiv and Semantic Scholar and read papers
live; two-stage retrieval feeds a two-pass reader; every answer carries page-level citations that are checked by code
and scored by an LLM judge.

**Live project page and demo: [umaribrahim27-researchgraph.hf.space](https://umaribrahim27-researchgraph.hf.space)** (hosted on [Hugging Face Spaces](https://huggingface.co/spaces/umaribrahim27/researchgraph))

> An open-source reimplementation of the original project's architecture, rebuilt from scratch on public APIs and data.
> No code or data from the original project is used.

## The original, and this public version

The original used **one vision-language model in two roles**: the base Qwen2.5-VL-7B planned and routed as the
supervisor, and a QLoRA-fine-tuned copy of the same weights read the evidence and wrote the answer. Orchestration was
built on MCP when it was weeks old (late 2024) and moved to Google ADK when it landed (mid 2025).

| | The original (2024/25) | This public version |
|---|---|---|
| Orchestration | Supervisor + 3 tool-calling agents (arXiv, Semantic Scholar, live PDF ingestion); MCP, then Google ADK | **Same design:** LangGraph supervisor + 3 agents, each with its own MCP server |
| Supervisor | Qwen2.5-VL-7B (base) | `gpt-4o-mini` |
| PDF ingestion | Pages as images: figures, tables and charts are evidence | Text extraction only |
| Retrieval | Qdrant HNSW, then cross-encoder reranking, tested against dense-only on Recall@K / Precision@K | **Same design and evaluation:** Qdrant + `text-embedding-3-small`, then `ms-marco-MiniLM-L-6-v2`, measured below |
| Reader | Same VLM + QLoRA adapter (~380K examples, 6 datasets: SPIQA, ArXivQA, QASPER, SciTLDR, PubMedQA, SciFact), served with vLLM; two passes | `gpt-4o-mini`, no adapter; **same two passes** |
| Evaluation | Heuristic/manual scoring + Claude Haiku as LLM judge | Code citation check + `gpt-4.1-mini` judge on every answer |

The demo drops vision and the fine-tune: serving a 7B vision-language model needs a GPU, and the demo runs on free
hosting. Because the model is called through an OpenAI-compatible API, `LLM_BASE_URL` / `READER_MODEL` point it at a
vLLM server with no code changes. The point of this version is to show how the pipeline works, not how well the
original performed.

## Architecture

```mermaid
flowchart TD
    U([Curated question]) --> S["Supervisor · gpt-4o-mini<br/>(plans, delegates, writes a brief)"]
    S -->|task| A[arXiv agent]
    S -->|task| C[Semantic Scholar agent]
    S -->|task| L[PDF ingestion agent]
    A -->|MCP| MA["arxiv server · search_arxiv"] --> XA[(arXiv API<br/>OpenAlex fallback)]
    C -->|MCP| MC["scholar server · search_citations"] --> XS[(Semantic Scholar<br/>OpenAlex fallback)]
    L -->|MCP| ML["library server · ingest_paper · search_papers"]
    ML --> P[arXiv PDF → text → chunks] --> Q[(Qdrant)]
    Q -->|dense top-20| R[cross-encoder rerank] -->|top-5 passages| ML
    S -->|brief + raw evidence| RD["Two-pass reader<br/>1: extract evidence per paper · 2: synthesise"]
    RD --> ANS([Answer with arXiv:ID p.N citations])
    ANS --> J["Judge · code citation check + gpt-4.1-mini"]
```

- **The supervisor has no data tools.** It can only delegate, and it does not write the answer: it hands a short
  brief to the reader, which works only from the raw evidence the agents collected.
- **Every external action is an MCP tool call.** The three MCP servers ([`researchgraph/mcp_servers.py`](researchgraph/mcp_servers.py))
  run as separate processes over streamable HTTP. Tools also return request metadata (URL, latency, source, ranks), which
  the agent layer strips before the model sees the result and streams to the page.
- **Two-stage retrieval.** Dense top-20 from Qdrant, then a cross-encoder rescores each (question, passage) pair
  together and keeps the best 5. The cross-encoder runs locally (ONNX via fastembed): no GPU, no API cost.
- **Two-pass reader.** Pass 1 extracts cited evidence notes per paper in parallel; pass 2 writes the answer from those
  notes only, or says the evidence is insufficient. Same design as the original's fine-tuned reader, on a general model.
- **Checked answers.** [`judge.py`](researchgraph/judge.py) verifies every `[arXiv:ID p.N]` tag against the passages
  actually retrieved in that run, then a separate, stronger model scores the answer against that same evidence.
- **Robust to flaky free APIs.** arXiv's API is tried once (3 s) and skipped for 3 minutes after a failure, with
  OpenAlex's arXiv index as fallback. Semantic Scholar's keyless API usually returns 429, so OpenAlex answers instead.
  API responses are cached for 15 minutes and the page labels cached calls as such.
- **The page** ([`web/`](web/)) tells the original project's story, walks through its pipeline, and plays a live run
  over Server-Sent Events from [`app.py`](app.py). Visitors watch a curated question; they don't type.

## Evaluation

All numbers below were measured on this demo with [`evals/run_evals.py`](evals/run_evals.py). Full output is in [`evals/results.md`](evals/results.md).

### Retrieval: dense-only vs two-stage

| | Recall@1 | Recall@3 | Recall@5 | Precision@1 | Precision@3 | Precision@5 | MRR | latency |
|---|---|---|---|---|---|---|---|---|
| Dense only (top-5) | 0.57 | 0.78 | 0.92 | 0.85 | 0.54 | 0.45 | 0.70 | 241 ms |
| Dense top-20 → cross-encoder → top-5 | 0.73 | 0.88 | 0.95 | 0.93 | 0.64 | 0.53 | 0.81 | 1026 ms |

Recall@K: the passage the question was written from is in the top K. Precision@K: share of the top K that an
LLM labeller marked relevant. The 60 questions were LLM-generated from passages of 3 papers (RAG, ReAct, Self-RAG),
which favours lexical overlap. Read the numbers as a relative comparison.

### Agent

| Metric | Result |
|---|---|
| Supervisor called every agent the question needed | 100% (12 cases) |
| Supervisor called exactly the expected agents | 75% (the rest made one extra, harmless call) |
| Key facts present in the answer | 6/6 |
| Citation tags found in the run's tool outputs (code check) | 27/27 |
| LLM judge: quality / faithfulness / citation accuracy (1-5) | 5 / 4.82 / 5 |
| Latency per question, median / mean | 18.3 s / 24.2 s |
| Cost per question, mean | $0.0021 |

The judge gives near-full marks on these 12 fairly direct questions: read that as "no failures found", not as a
measure of quality. The code citation check and the routing results are the stricter signals.

## Project layout

```text
app.py                     FastAPI server: the page, /api/run (Server-Sent Events), minimal Gradio stub for Spaces
web/                       the page: story, interactive pipeline, live run (plain HTML/CSS/JS, no build step)
researchgraph/
  agents.py                supervisor + 3 subagents + two-pass reader, live event stream
  mcp_servers.py           3 MCP servers (FastMCP): arxiv, scholar, library
  store.py                 Qdrant store + cross-encoder reranking
  sources.py               arXiv, Semantic Scholar and OpenAlex clients (fallbacks, rate limits, cache)
  judge.py                 citation check + LLM judge
  runtime.py               starts the MCP servers, runs and judges one question (used by evals)
evals/
  agent_cases.jsonl        12 test questions with expected agents and key facts
  retrieval_questions.jsonl  60 generated retrieval questions (cached for repeatable runs)
  run_evals.py             runs both evals, writes results.md / results.json
scripts/deploy_space.sh    uploads the app to the Hugging Face Space
.github/workflows/keep-alive.yml   visits the Space every 6 h so it never sleeps
```

## Run locally

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env            # add OPENAI_API_KEY
.venv/bin/python app.py         # http://127.0.0.1:7860 (the page and its live run)
.venv/bin/python -m evals.run_evals   # optional: rerun the evals (~10 min, a few cents)
```

Optional settings: `LLM_MODEL`, `LLM_BASE_URL` (any OpenAI-compatible server, e.g. vLLM), `JUDGE_MODEL`,
`EMBED_BACKEND=local` (CPU embeddings, no API), `QDRANT_URL` (a Qdrant server instead of in-process),
`READER_MODEL`, `S2_API_KEY` / `OPENALEX_API_KEY` (higher rate limits), `PRELOAD_PAPERS`, `INGEST_TTL`, `API_CACHE_TTL`.

## Limitations

- **No vision.** PDFs are read as extracted text, so figures, tables and charts are lost; the original read pages as images.
- **No fine-tune.** `gpt-4o-mini` stands in for both the supervisor and the QLoRA reader. Fine for routing and
  synthesis; less consistent on structure and "insufficient evidence" replies, weaker on dense technical detail.
- **Slow by design.** A live run takes 20 to 60 seconds: several LLM calls, live PDF downloads and polite API rate limits.
- **Free APIs.** arXiv's API and Semantic Scholar's keyless API rate-limit often; OpenAlex covers both, and the page
  shows when a fallback answered.
- **Curated questions only** on the public page (three are defined in `app.py`; the page plays one). Locally, the
  evals and `ResearchTeam.run()` take any question.
- Qdrant runs in-process (exact search) at demo scale; set `QDRANT_URL` to use a server with HNSW indexing.
- Only the first 30 pages of each PDF are read.
- The LLM judge is also an OpenAI model; the code citation check is the model-free safeguard.

## basic_idea: the first version

The repo started as a simpler LangGraph pipeline over local PDFs (intent routing, memory, Chroma). It is kept for
history in [`basic_idea/`](basic_idea/) with its own instructions, and is not part of the live demo.
