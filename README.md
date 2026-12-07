# ResearchGraph

**A research assistant built as a team of AI agents.** A supervisor delegates to three specialists that search
arXiv and Semantic Scholar and read papers live, using two-stage retrieval. Every answer has page-level
citations, which are checked by code and scored by an LLM judge.

**Live demo, as a guided tour: [huggingface.co/spaces/seecsy/researchgraph](https://huggingface.co/spaces/seecsy/researchgraph)**

> An open-source reimplementation of an agentic research-assistant architecture I built at a previous employer,
> rebuilt from scratch on public APIs and data. No code or data from the original project is used.

## Original project vs this demo

| | Original project | This public demo |
|---|---|---|
| Orchestration | Supervisor plus 3 specialised tool-calling subagents (arXiv, Semantic Scholar, live PDF ingestion) on MCP | **Same design:** LangGraph supervisor, 3 subagents, each with its own MCP server |
| Model | Qwen2.5-VL-7B, QLoRA fine-tuned on ~380K examples across 6 scientific QA datasets, served with vLLM | `gpt-4o-mini` over the OpenAI API; `LLM_BASE_URL` points it at a vLLM server instead |
| Retrieval | Qdrant HNSW, then cross-encoder reranking, evaluated against dense-only on Recall@K / Precision@K | **Same design and evaluation:** Qdrant, then `ms-marco-MiniLM-L-6-v2`, measured below |
| Evaluation | Claude as LLM judge for answer quality and citation faithfulness | `gpt-4.1-mini` judge, plus a code check of every citation |

The demo drops the fine-tuning: serving a 7B vision-language model needs a GPU, and the demo runs on free CPU
hosting. The orchestration, tools, retrieval and evals are the parts on show.

## Architecture

```mermaid
flowchart TD
    U([User question]) --> S["Supervisor<br/>(plans, delegates, writes the cited answer)"]
    S -->|task| A[arXiv agent]
    S -->|task| C[Citation agent]
    S -->|task| L[Library agent]
    A -->|MCP| MA["arxiv server<br/>search_arxiv"] --> XA[(arXiv API)]
    C -->|MCP| MC["scholar server<br/>search_citations"] --> XS[(Semantic Scholar<br/>OpenAlex fallback)]
    L -->|MCP| ML["library server<br/>ingest_paper · search_papers"]
    ML --> P[arXiv PDF → pypdf → chunks] --> Q[(Qdrant)]
    Q -->|dense top-20| R[cross-encoder rerank] -->|top-5 passages| ML
    S --> ANS([Answer with arXiv:ID p.N citations])
    ANS --> J["Judge<br/>code citation check + LLM judge"]
```

- **The supervisor has no data tools.** It can only delegate, so every claim traces back to a specialist's tool output.
- **Every external action is an MCP tool call.** The three MCP servers ([`researchgraph/mcp_servers.py`](researchgraph/mcp_servers.py))
  run as separate processes over streamable HTTP. The agents load their tools through `langchain-mcp-adapters`.
- **Two-stage retrieval.** Dense top-20 from Qdrant, then a cross-encoder rescores each (question, passage) pair
  together and keeps the best 5. The cross-encoder runs locally (ONNX via fastembed): no GPU, no API cost.
- **Checked answers.** [`judge.py`](researchgraph/judge.py) verifies every `[arXiv:ID p.N]` tag against the passages
  actually returned in that run. A separate, stronger model then scores the answer against that same evidence.
- **Robust to flaky free APIs.** arXiv calls are rate limited (≥3 s apart). Semantic Scholar's keyless API often returns 429,
  so the citation server falls back to OpenAlex and says which source answered.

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
| Citation tags found in the run's tool outputs (code check) | 38/38 |
| LLM judge: quality / faithfulness / citation accuracy (1-5) | 5 / 5 / 5 |
| Latency per question, median / mean | 17.4 s / 20.4 s |
| Cost per question, mean | $0.0014 |

The judge gave full marks on every research case. With 12 fairly direct questions, read that as "no
failures found", not as a measure of quality. The code citation check and the routing results are the
stricter signals. A harder, larger test set is the next step.

## Project layout

```text
app.py                     Gradio app: guided tour, chat, eval results (Hugging Face Spaces entry point)
researchgraph/
  agents.py                supervisor + 3 subagents (LangGraph / langchain create_agent), live event stream
  mcp_servers.py           3 MCP servers (FastMCP): arxiv, scholar, library
  store.py                 Qdrant store + cross-encoder reranking
  sources.py               arXiv, Semantic Scholar and OpenAlex clients (rate limits, retries, caching)
  judge.py                 citation check + LLM judge
  runtime.py               starts the MCP servers, runs and judges one question
evals/
  agent_cases.jsonl        12 test questions with expected agents and key facts
  retrieval_questions.jsonl  60 generated retrieval questions (cached for repeatable runs)
  run_evals.py             runs both evals, writes results.md / results.json
.github/workflows/keep-alive.yml   visits the Space every 6 h so it never sleeps
```

## Run locally

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env            # add OPENAI_API_KEY
.venv/bin/python app.py         # http://127.0.0.1:7860
.venv/bin/python -m evals.run_evals   # optional: rerun the evals (~10 min, a few cents)
```

Optional settings: `LLM_MODEL`, `LLM_BASE_URL` (any OpenAI-compatible server, e.g. vLLM), `JUDGE_MODEL`,
`EMBED_BACKEND=local` (CPU embeddings, no API), `QDRANT_URL` (a Qdrant server instead of in-process),
`S2_API_KEY` / `OPENALEX_API_KEY` (higher rate limits), `PRELOAD_PAPERS`.

## Limitations

- `gpt-4o-mini` instead of the fine-tuned model. Fine for routing and synthesis; weaker on deep technical detail.
- Qdrant runs in-process (exact search) at demo scale. Set `QDRANT_URL` to use a server with HNSW indexing.
- Only the first 30 pages of each PDF are read, and math or figures in PDFs come through as plain text.
- Keyless Semantic Scholar and OpenAlex share rate limits per IP, so a burst of questions can slow citation search.
- The LLM judge is also an OpenAI model; the code citation check is the model-free safeguard.
- The library is shared by all visitors (arXiv papers are public). It holds the 40 most recent papers.

## v1: local PDF mode

The first version of this repo, kept for history: a LangGraph pipeline over your own PDFs (intent routing, memory,
Chroma). Put PDFs in `data/`, then:

```bash
pip install -r requirements-v1.txt
python ingest.py && python main.py
```

Its workflow graph is in [`research_agent_graph.mmd`](research_agent_graph.mmd).
