"""Three MCP servers, one per specialised subagent. The agents never call an API
directly: every external action goes through an MCP tool call.

  arxiv    :8101  search_arxiv
  scholar  :8102  search_citations          (Semantic Scholar, OpenAlex fallback)
  library  :8103  ingest_paper, search_papers, list_papers, compare_retrieval

Each tool returns text for the agent. Tools also prefix one line of request metadata
(URL, latency, source, cache status, ranks) marked with META_PREFIX; the agent layer
strips it before the model sees the result and forwards it to the UI.

Run one:  python -m researchgraph.mcp_servers library
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from collections import defaultdict

import anyio
from mcp.server.fastmcp import FastMCP

from . import sources

PORTS = {"arxiv": 8101, "scholar": 8102, "library": 8103}
PRELOAD = [p for p in os.getenv("PRELOAD_PAPERS", "2005.11401,2210.03629,2310.11511").split(",") if p]
# Papers older than this are re-downloaded when asked for again, so a live run shows real ingestion.
INGEST_TTL = int(os.getenv("INGEST_TTL", "1800"))
META_PREFIX = "@@meta "
log = logging.getLogger("researchgraph.mcp")


def with_meta(meta: dict, text: str) -> str:
    return META_PREFIX + json.dumps(meta, separators=(",", ":")) + "\n" + text


def _server(name: str, instructions: str) -> FastMCP:
    return FastMCP(
        name,
        instructions=instructions,
        host="127.0.0.1",
        port=PORTS[name],
        stateless_http=True,
        json_response=True,
        log_level="WARNING",
    )


# ---------------------------------------------------------------- arXiv
arxiv = _server("arxiv", "Search arXiv preprints.")


@arxiv.tool()
async def search_arxiv(query: str, max_results: int = 5, sort: str = "relevance") -> str:
    """Search arXiv preprints. Returns arXiv id, title, date, authors and abstract excerpt.
    sort: 'relevance' (default) or 'recent' (newest submissions first)."""
    n = max(1, min(int(max_results), 8))
    res = await anyio.to_thread.run_sync(sources.arxiv_search, query, n, "recent" if sort == "recent" else "relevance")
    papers = res["papers"]
    meta = {
        "kind": "api", "source": res["source"], "fallback": res["fallback"], "url": res["url"], "ms": res["ms"],
        "cached": res["cached"], "attempts": res["attempts"],
        "results": [{"id": p["id"], "title": p["title"], "date": p["published"]} for p in papers],
    }
    if not papers:
        return with_meta(meta, "No arXiv results. Try fewer or broader keywords.")
    out = []
    for p in papers:
        authors = ", ".join(p["authors"][:3]) + (" et al." if len(p["authors"]) > 3 else "")
        out.append(f"[arXiv:{p['id']}] {p['title']} ({p['published']}; {authors})\n  {p['abstract'][:400]}...")
    return with_meta(meta, "\n".join(out))


# ---------------------------------------------------------------- Scholar
scholar = _server("scholar", "Scholarly search with citation counts.")


@scholar.tool()
async def search_citations(query: str, max_results: int = 5, sort: str = "citations") -> str:
    """Find published papers with citation counts and venues (Semantic Scholar, with OpenAlex as fallback).
    sort: 'citations' (most cited first, default) or 'relevance'."""
    n = max(1, min(int(max_results), 8))
    res = await anyio.to_thread.run_sync(
        sources.citation_search, query, n, "relevance" if sort == "relevance" else "citations"
    )
    papers = res["papers"]
    meta = {
        "kind": "api", "source": res["source"], "fallback": res["fallback"], "url": res["url"], "ms": res["ms"],
        "cached": res["cached"], "attempts": res["attempts"],
        "results": [{"title": p["title"], "year": p["year"], "citations": p["citations"], "arxiv": p["arxiv"],
                     "venue": p["venue"]} for p in papers],
    }
    label = res["source"] + (" (fallback: Semantic Scholar rate limited)" if res["fallback"] else "")
    if not papers:
        return with_meta(meta, f"No results from {label}.")
    lines = [f"Source: {label}"]
    for p in papers:
        ref = f"[arXiv:{p['arxiv']}]" if p["arxiv"] else "[no arXiv id]"
        lines.append(
            f"{p['title']} ({p['year']}, {p['venue'] or 'venue n/a'}) citations={p['citations']} {ref}\n"
            f"  {p['abstract'][:250]}"
        )
    return with_meta(meta, "\n".join(lines))


# ---------------------------------------------------------------- Library
library = _server("library", "Ingest arXiv PDFs and search their full text (two-stage retrieval).")
_store = None
_ingest_locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)


def store():
    global _store
    if _store is None:
        from .store import PaperStore

        _store = PaperStore()
    return _store


def ingest_sync(raw_id: str) -> tuple[str, dict]:
    pid = sources.arxiv_id(raw_id)
    with _ingest_locks[pid]:
        st = store()
        if st.has(pid):
            info = st.papers[pid]
            age = time.time() - info.get("added", 0)
            if age < INGEST_TTL:
                meta = {"kind": "ingest", "id": pid, "title": info["title"], "cached": True, "pages": info["pages"],
                        "chunks": info["chunks"], "age_s": round(age)}
                return f"arXiv:{pid} is already in the library ({info['title']}; {info['chunks']} chunks).", meta
            st.remove(pid)  # stale: ingest again so the run shows the real pipeline
        pdf = sources.arxiv_pdf(pid)
        meta_api = sources.arxiv_metadata(pid)
        title = (meta_api or {}).get("title") or pdf["title"] or pid
        stats = st.add_paper(pid, {"title": title, "published": (meta_api or {}).get("published", "")}, pdf["pages"])
        meta = {
            "kind": "ingest", "id": pid, "title": title, "cached": False, "url": pdf["url"],
            "bytes": pdf["bytes"], "download_ms": pdf["download_ms"], "total_pages": pdf["total_pages"],
            "pages": stats["pages"], "chunks": stats["chunks"], "embed_s": stats["embed_seconds"],
        }
        text = (
            f"Ingested arXiv:{pid} \"{title}\": {stats['pages']} pages -> {stats['chunks']} chunks, "
            f"embedded in {stats['embed_seconds']}s. Now searchable with search_papers."
        )
        return text, meta


@library.tool()
async def ingest_paper(arxiv_id: str) -> str:
    """Download an arXiv paper's PDF, chunk it, embed it and index it in the vector store.
    Required before search_papers can read that paper. Accepts ids like 2005.11401."""
    try:
        text, meta = await anyio.to_thread.run_sync(ingest_sync, arxiv_id)
        return with_meta(meta, text)
    except ValueError as e:
        return with_meta({"kind": "ingest", "error": str(e)}, f"Could not ingest: {e}")
    except Exception as e:  # download failures should not crash the agent
        return with_meta({"kind": "ingest", "error": f"{type(e).__name__}"}, f"Could not download arXiv:{arxiv_id} right now.")


def _hit(h) -> dict:
    return {"tag": h.tag, "paper": h.paper_id, "page": h.page, "dense_rank": h.dense_rank,
            "dense": round(h.dense_score, 3), "rerank": None if h.rerank_score is None else round(h.rerank_score, 2),
            "text": h.text}


@library.tool()
async def search_papers(query: str, arxiv_ids: list[str] | None = None) -> str:
    """Search the full text of ingested papers. Stage 1: dense top-20 from Qdrant. Stage 2: a cross-encoder
    reranks them and the best 5 passages are returned, each tagged [arXiv:ID p.N] for citation.
    Optionally restrict to specific arxiv_ids."""
    st = store()
    if not st.papers:
        return with_meta({"kind": "search", "error": "empty"}, "The library is empty. Ingest a paper first.")
    ids = [sources.arxiv_id(i) for i in arxiv_ids] if arxiv_ids else None
    if ids and (missing := [i for i in ids if not st.has(i)]):
        return with_meta({"kind": "search", "error": "missing"}, f"Not ingested yet: {', '.join(missing)}. Call ingest_paper first.")
    res = await anyio.to_thread.run_sync(lambda: st.search_detailed(query, paper_ids=ids))
    hits = res["reranked"]
    meta = {
        "kind": "search", "query": query, "papers": ids, "candidates": res["candidates"],
        "dense_ms": res["dense_ms"], "rerank_ms": res["rerank_ms"],
        "dense": [_hit(h) for h in res["dense"]], "reranked": [_hit(h) for h in hits],
    }
    if not hits:
        return with_meta(meta, "No matching passages.")
    return with_meta(meta, "\n\n".join(
        f"{h.tag} (rerank score {h.rerank_score:.2f}; was dense rank {h.dense_rank})\n{h.text}" for h in hits
    ))


@library.tool()
async def list_papers() -> str:
    """List the papers currently in the library."""
    st = store()
    meta = {"kind": "library", "papers": [{"id": pid, "title": m["title"], "chunks": m["chunks"]} for pid, m in st.papers.items()]}
    if not st.papers:
        return with_meta(meta, "The library is empty.")
    return with_meta(meta, "\n".join(f"[arXiv:{pid}] {m['title']} ({m['chunks']} chunks)" for pid, m in st.papers.items()))


@library.tool()
async def compare_retrieval(query: str, arxiv_ids: list[str] | None = None, k: int = 5) -> str:
    """(UI only) Dense-only top-k vs two-stage reranked top-k for the same query, as JSON."""
    st = store()
    ids = [sources.arxiv_id(i) for i in arxiv_ids] if arxiv_ids else None
    res = await anyio.to_thread.run_sync(lambda: st.search_detailed(query, k=k, paper_ids=ids))
    return json.dumps({"dense": [_hit(h) for h in res["dense"]], "reranked": [_hit(h) for h in res["reranked"]]})


def preload():
    """Warm the models and ingest a few well-known papers so retrieval questions are fast."""
    from .store import embedder, reranker

    embedder(), reranker()
    for pid in PRELOAD:
        try:
            log.warning(ingest_sync(pid)[0])
        except Exception as e:  # never block startup on a flaky download
            log.warning("preload %s failed: %s", pid, e)


SERVERS = {"arxiv": arxiv, "scholar": scholar, "library": library}

if __name__ == "__main__":
    name = sys.argv[1]
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    if name == "library":
        threading.Thread(target=preload, daemon=True).start()
    SERVERS[name].run(transport="streamable-http")
