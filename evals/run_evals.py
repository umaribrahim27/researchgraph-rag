"""Evaluation harness.

  python -m evals.run_evals retrieval   # dense-only vs two-stage: Recall@K, Precision@K, MRR
  python -m evals.run_evals agent       # routing, citation check, LLM judge, latency, cost
  python -m evals.run_evals             # both; writes evals/results.md and evals/results.json

Retrieval set: for the preloaded papers, an LLM writes one question per sampled chunk
(the gold passage). Precision@K uses LLM relevance labels on every passage either
system returned, so a relevant passage that is not the gold one still counts.
Questions are cached in evals/retrieval_questions.jsonl so reruns are comparable.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import statistics as st
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from langchain_openai import ChatOpenAI  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from researchgraph import sources  # noqa: E402
from researchgraph.agents import LLM_MODEL  # noqa: E402
from researchgraph.judge import JUDGE_MODEL  # noqa: E402
from researchgraph.mcp_servers import PRELOAD  # noqa: E402
from researchgraph.store import EMBED_MODEL, RERANK_MODEL, PaperStore  # noqa: E402

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "retrieval_questions.jsonl"
RESULTS_JSON = HERE / "results.json"
RESULTS_MD = HERE / "results.md"
KS = (1, 3, 5)
PER_PAPER = 20


# ----------------------------------------------------------------- retrieval
class GenQ(BaseModel):
    substantive: bool = Field(description="False if the passage is references, boilerplate, a table fragment or noise")
    question: str = Field(description="A specific question this passage answers, without quoting it verbatim")


class Labels(BaseModel):
    relevant: list[int] = Field(description="Numbers of the passages that help answer the question")


def build_store() -> PaperStore:
    store = PaperStore()
    for pid in PRELOAD:
        meta = sources.arxiv_metadata(pid) or {"title": pid}
        store.add_paper(pid, {"title": meta["title"]}, sources.arxiv_pdf_pages(pid))
        print(f"  ingested {pid}: {store.papers[pid]['chunks']} chunks")
    return store


def chunk_text(store: PaperStore, pid: str, chunk: int) -> str:
    from qdrant_client import models

    pts, _ = store.client.scroll(
        "papers",
        scroll_filter=models.Filter(must=[
            models.FieldCondition(key="paper_id", match=models.MatchValue(value=pid)),
            models.FieldCondition(key="chunk", match=models.MatchValue(value=chunk)),
        ]),
        limit=1,
    )
    return pts[0].payload["text"]


def make_questions(store: PaperStore) -> list[dict]:
    if QUESTIONS.exists():
        return [json.loads(l) for l in QUESTIONS.read_text().splitlines() if l.strip()]
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0).with_structured_output(GenQ)
    rng = random.Random(7)
    out = []
    for pid in PRELOAD:
        n = store.papers[pid]["chunks"]
        for c in rng.sample(range(n), n):
            if sum(q["paper_id"] == pid for q in out) >= PER_PAPER:
                break
            g = llm.invoke(
                "Write one specific question that this passage from a research paper answers. A reader should be "
                "able to ask it without having seen the passage (no 'this passage', no verbatim copying). "
                f"Mark substantive=false for references, author lists or noise.\n\nPASSAGE:\n{chunk_text(store, pid, c)}"
            )
            if g.substantive:
                out.append({"paper_id": pid, "chunk": c, "question": g.question})
    QUESTIONS.write_text("\n".join(json.dumps(q) for q in out) + "\n")
    return out


def eval_retrieval() -> dict:
    print("Retrieval eval: building store from preloaded papers")
    store = build_store()
    qs = make_questions(store)
    labeler = ChatOpenAI(model=JUDGE_MODEL, temperature=0).with_structured_output(Labels)
    rows = {"dense": [], "two_stage": []}
    t_dense, t_two = [], []
    for i, q in enumerate(qs, 1):
        t0 = time.perf_counter(); dense = store.dense(q["question"], 5, [q["paper_id"]]); t_dense.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); two = store.search(q["question"], 5, 20, [q["paper_id"]]); t_two.append(time.perf_counter() - t0)
        pool = {(h.paper_id, h.chunk): h.text for h in dense + two}
        keys = list(pool)
        listing = "\n\n".join(f"[{j}] {pool[k][:900]}" for j, k in enumerate(keys))
        rel = set(labeler.invoke(
            f"QUESTION: {q['question']}\n\nWhich passages contain information that helps answer it? "
            f"Return their numbers.\n\n{listing}"
        ).relevant)
        relevant = {keys[j] for j in rel if 0 <= j < len(keys)} | {(q["paper_id"], q["chunk"])}
        for name, hits in (("dense", dense), ("two_stage", two)):
            ids = [(h.paper_id, h.chunk) for h in hits]
            gold = (q["paper_id"], q["chunk"])
            rows[name].append({
                **{f"recall@{k}": float(gold in ids[:k]) for k in KS},
                **{f"precision@{k}": sum(x in relevant for x in ids[:k]) / k for k in KS},
                "mrr": next((1 / (r + 1) for r, x in enumerate(ids) if x == gold), 0.0),
            })
        print(f"  {i}/{len(qs)}", end="\r")
    summary = {
        name: {m: round(st.mean(r[m] for r in rs), 3) for m in rs[0]} for name, rs in rows.items()
    }
    summary["n_questions"] = len(qs)
    summary["papers"] = PRELOAD
    summary["latency_ms"] = {"dense": round(1000 * st.mean(t_dense)), "two_stage": round(1000 * st.mean(t_two))}
    print("\n", json.dumps(summary, indent=1))
    return summary


# ----------------------------------------------------------------- agent
def mentions(answer: str, pattern: str) -> bool:
    return re.search(pattern, answer, re.I) is not None


async def eval_agent() -> dict:
    from researchgraph.agents import ResearchTeam
    from researchgraph.runtime import run_and_judge, start_mcp_servers, wait_for_library

    cases = [json.loads(l) for l in (HERE / "agent_cases.jsonl").read_text().splitlines() if l.strip()]
    start_mcp_servers()
    team = await ResearchTeam().setup()
    await wait_for_library(team, len(PRELOAD))
    rows = []
    for c in cases:
        print(f"  {c['id']} ...", flush=True)
        r = await run_and_judge(team, c["question"])
        called, expected = set(r.agents_called), set(c["expected_agents"])
        row = {
            "id": c["id"],
            "routing_ok": bool(expected <= called and (expected or not called)),
            "routing_exact": called == expected,
            "agents": sorted(called),
            "expected": sorted(expected),
            "mentions_ok": all(mentions(r.answer, p) for p in c.get("must_mention", [])) if r.answer else False,
            "citations": len(r.citations.cited) if r.citations else 0,
            "citations_verified": len(r.citations.verified) if r.citations else 0,
            "unverified": r.citations.unverified if r.citations else [],
            "seconds": round(r.usage.get("seconds", 0), 1),
            "cost_usd": r.usage.get("cost_usd", 0),
            "error": r.error,
        }
        if r.verdict:
            row |= {"quality": r.verdict.answer_quality, "faithfulness": r.verdict.faithfulness,
                    "citation_accuracy": r.verdict.citation_accuracy, "judge_note": r.verdict.rationale}
        rows.append(row)
        print(f"    agents={row['agents']} routing_ok={row['routing_ok']} cites={row['citations_verified']}/{row['citations']} "
              f"judge={row.get('quality')}/{row.get('faithfulness')}/{row.get('citation_accuracy')} {row['seconds']}s")
    judged = [r for r in rows if "quality" in r]
    research = [r for r in judged if r["expected"]]  # exclude the out-of-scope case from quality averages
    n_cites = sum(r["citations"] for r in rows)
    summary = {
        "n_cases": len(rows),
        "routing_accuracy": round(sum(r["routing_ok"] for r in rows) / len(rows), 3),
        "routing_exact": round(sum(r["routing_exact"] for r in rows) / len(rows), 3),
        "must_mention_pass": f"{sum(r['mentions_ok'] for r in rows if c_has(r, cases))}/{sum(c_has(r, cases) for r in rows)}",
        "citations_verified": f"{sum(r['citations_verified'] for r in rows)}/{n_cites}",
        "citation_precision": round(sum(r["citations_verified"] for r in rows) / n_cites, 3) if n_cites else None,
        "judge_quality": round(st.mean(r["quality"] for r in research), 2) if research else None,
        "judge_faithfulness": round(st.mean(r["faithfulness"] for r in research), 2) if research else None,
        "judge_citation_accuracy": round(st.mean(r["citation_accuracy"] for r in research), 2) if research else None,
        "mean_seconds": round(st.mean(r["seconds"] for r in rows), 1),
        "median_seconds": round(st.median(r["seconds"] for r in rows), 1),
        "mean_cost_usd": round(st.mean(r["cost_usd"] for r in rows), 5),
        "errors": sum(bool(r["error"]) for r in rows),
        "cases": rows,
    }
    return summary


def c_has(row: dict, cases: list[dict]) -> bool:
    return any(c["id"] == row["id"] and c.get("must_mention") for c in cases)


# ----------------------------------------------------------------- report
def write_report(results: dict):
    RESULTS_JSON.write_text(json.dumps(results, indent=1))
    lines = [f"# Eval results\n\nAgent model: `{LLM_MODEL}` · judge: `{JUDGE_MODEL}` · embeddings: `{EMBED_MODEL}` · "
             f"reranker: `{RERANK_MODEL}` · run {time.strftime('%Y-%m-%d')}\n"]
    if r := results.get("retrieval"):
        lines += [
            f"## Retrieval: dense-only vs two-stage ({r['n_questions']} questions over {len(r['papers'])} papers)\n",
            "| | Recall@1 | Recall@3 | Recall@5 | Precision@1 | Precision@3 | Precision@5 | MRR | latency |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, label in (("dense", "Dense only (top-5)"), ("two_stage", "Dense top-20 → cross-encoder → top-5")):
            m = r[name]
            lines.append(f"| {label} | " + " | ".join(f"{m[k]:.2f}" for k in (
                "recall@1", "recall@3", "recall@5", "precision@1", "precision@3", "precision@5", "mrr")) +
                f" | {r['latency_ms'][name]} ms |")
        lines.append("\nRecall@K: the passage the question was written from is in the top K. Precision@K: share of "
                     "the top K that an LLM labeller marked relevant. Questions are LLM-generated from the passages, "
                     "which favours lexical overlap; treat the numbers as a relative comparison.\n")
    if a := results.get("agent"):
        lines += [
            f"## Agent ({a['n_cases']} cases)\n",
            "| Metric | Value |", "|---|---|",
            f"| Routing: required agents called | {a['routing_accuracy']:.0%} |",
            f"| Routing: exact agent set | {a['routing_exact']:.0%} |",
            f"| Key facts mentioned | {a['must_mention_pass']} |",
            f"| Citations verified against tool outputs | {a['citations_verified']} |",
            f"| LLM judge: answer quality (1-5) | {a['judge_quality']} |",
            f"| LLM judge: faithfulness (1-5) | {a['judge_faithfulness']} |",
            f"| LLM judge: citation accuracy (1-5) | {a['judge_citation_accuracy']} |",
            f"| Latency, mean / median | {a['mean_seconds']} s / {a['median_seconds']} s |",
            f"| Cost per question (mean) | ${a['mean_cost_usd']:.4f} |",
            f"| Errors | {a['errors']} |",
            "\n<details><summary>Per case</summary>\n",
            "| case | agents called | expected | cites ok | judge q/f/c | s |", "|---|---|---|---|---|---|",
        ]
        for c in a["cases"]:
            lines.append(f"| {c['id']} | {', '.join(c['agents']) or '—'} | {', '.join(c['expected']) or '—'} | "
                         f"{c['citations_verified']}/{c['citations']} | {c.get('quality','-')}/{c.get('faithfulness','-')}/"
                         f"{c.get('citation_accuracy','-')} | {c['seconds']} |")
        lines.append("\n</details>\n")
    RESULTS_MD.write_text("\n".join(lines))
    print(f"wrote {RESULTS_MD}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["retrieval", "agent"]
    results = json.loads(RESULTS_JSON.read_text()) if RESULTS_JSON.exists() else {}
    if "retrieval" in which:
        results["retrieval"] = eval_retrieval()
    if "agent" in which:
        results["agent"] = asyncio.run(eval_agent())
    write_report(results)
