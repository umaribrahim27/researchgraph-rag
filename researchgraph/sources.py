"""HTTP clients for the public sources: arXiv (Atom API + PDFs) and Semantic Scholar.

Both are free and keyless. arXiv asks for at most one request every 3 seconds;
Semantic Scholar's shared keyless pool returns 429 often, so calls retry with backoff.
Results are cached in memory so repeated demo queries are instant and polite.
"""

from __future__ import annotations

import io
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from functools import lru_cache

import httpx
from pypdf import PdfReader

ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_PDF = "https://arxiv.org/pdf/{}"
S2_SEARCH = "https://api.semanticscholar.org/graph/v1/paper/search"
ATOM = {"a": "http://www.w3.org/2005/Atom"}
HEADERS = {"User-Agent": "researchgraph-demo/2.0 (portfolio project; low volume)"}
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "30"))

# arXiv asks for >= 3 s between API calls; PDF downloads are spaced 1 s apart.
_throttle = {"api": [threading.Lock(), 0.0, 3.0], "pdf": [threading.Lock(), 0.0, 1.0]}


def clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def arxiv_id(raw: str) -> str:
    """Accepts '2005.11401', 'arXiv:2005.11401v3' or an arxiv.org URL."""
    m = re.search(r"(\d{4}\.\d{4,5})(v\d+)?", raw or "")
    if not m:
        raise ValueError(f"Not a modern arXiv id: {raw!r} (expected e.g. 2005.11401)")
    return m.group(1)


def _arxiv_get(url: str, kind: str = "api", **kw) -> httpx.Response:
    """GET against arxiv.org, politely spaced across threads."""
    slot = _throttle[kind]
    with slot[0]:
        wait = slot[2] - (time.monotonic() - slot[1])
        if wait > 0:
            time.sleep(wait)
        slot[1] = time.monotonic()
    r = httpx.get(url, headers=HEADERS, timeout=40, follow_redirects=True, **kw)
    r.raise_for_status()
    return r


def _parse_entries(xml: str) -> list[dict]:
    out = []
    for e in ET.fromstring(xml).findall("a:entry", ATOM):
        try:
            pid = arxiv_id(e.findtext("a:id", "", ATOM))
        except ValueError:
            continue
        out.append(
            {
                "id": pid,
                "title": clean(e.findtext("a:title", "", ATOM)),
                "published": (e.findtext("a:published", "", ATOM) or "")[:10],
                "authors": [clean(a.findtext("a:name", "", ATOM)) for a in e.findall("a:author", ATOM)],
                "abstract": clean(e.findtext("a:summary", "", ATOM)),
            }
        )
    return out


@lru_cache(maxsize=256)
def arxiv_search(query: str, max_results: int = 5, sort: str = "relevance") -> tuple[dict, ...]:
    sort_by = "submittedDate" if sort == "recent" else "relevance"
    terms = [t for t in re.findall(r"[\w\-]+", query) if len(t) > 1][:8]
    search = " AND ".join(f"all:{t}" for t in terms) or f"all:{query}"
    r = _arxiv_get(ARXIV_API, params={"search_query": search, "max_results": max_results, "sortBy": sort_by})
    return tuple(_parse_entries(r.text))


@lru_cache(maxsize=256)
def arxiv_metadata(pid: str) -> dict | None:
    r = _arxiv_get(ARXIV_API, params={"id_list": pid, "max_results": 1})
    entries = _parse_entries(r.text)
    return entries[0] if entries else None


def arxiv_pdf_pages(pid: str) -> list[tuple[int, str]]:
    """Downloads a paper's PDF and returns [(page_number, text), ...] for the first MAX_PDF_PAGES pages."""
    r = _arxiv_get(ARXIV_PDF.format(pid), kind="pdf")
    reader = PdfReader(io.BytesIO(r.content))
    return [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages[:MAX_PDF_PAGES])]


class RateLimited(RuntimeError):
    pass


def _s2(query: str, limit: int) -> list[dict]:
    headers = dict(HEADERS)
    if key := os.getenv("S2_API_KEY"):
        headers["x-api-key"] = key
    params = {"query": query, "limit": limit, "fields": "title,year,venue,citationCount,externalIds,abstract"}
    for attempt in range(3):
        r = httpx.get(S2_SEARCH, params=params, headers=headers, timeout=20)
        if r.status_code != 429:
            r.raise_for_status()
            break
        time.sleep(1.0 * 2**attempt)
    else:
        raise RateLimited("Semantic Scholar keyless API returned 429")
    return [
        {
            "title": clean(p.get("title")),
            "year": p.get("year"),
            "venue": p.get("venue") or None,
            "citations": p.get("citationCount") or 0,
            "arxiv": (p.get("externalIds") or {}).get("ArXiv"),
            "abstract": clean(p.get("abstract")),
        }
        for p in r.json().get("data") or []
    ]


def _openalex_abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    pos = sorted((i, w) for w, idxs in inv.items() for i in idxs)
    return " ".join(w for _, w in pos)


def _openalex(query: str, limit: int) -> list[dict]:
    params = {
        "search": query,
        "per_page": limit,
        "select": "title,publication_year,cited_by_count,ids,doi,primary_location,abstract_inverted_index",
    }
    if key := os.getenv("OPENALEX_API_KEY"):
        params["api_key"] = key
    r = httpx.get("https://api.openalex.org/works", params=params, headers=HEADERS, timeout=20)
    r.raise_for_status()
    out = []
    for w in r.json().get("results") or []:
        ids = " ".join(str(v) for v in (w.get("ids") or {}).values()) + " " + str(w.get("doi") or "")
        m = re.search(r"arxiv[./](\d{4}\.\d{4,5})", ids, re.I)
        src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
        out.append(
            {
                "title": clean(w.get("title")),
                "year": w.get("publication_year"),
                "venue": src,
                "citations": w.get("cited_by_count") or 0,
                "arxiv": m.group(1) if m else None,
                "abstract": clean(_openalex_abstract(w.get("abstract_inverted_index"))),
            }
        )
    return out


@lru_cache(maxsize=256)
def citation_search(query: str, max_results: int = 5, sort: str = "citations") -> tuple[str, tuple[dict, ...]]:
    """Scholarly search with citation counts. Semantic Scholar first; OpenAlex if S2 is
    rate limited or down. Returns (source_name, papers). sort='citations' re-ranks the
    20 most relevant hits by citation count; sort='relevance' keeps search order."""
    try:
        source, papers = "Semantic Scholar", _s2(query, 20)
    except (RateLimited, httpx.HTTPError):
        source, papers = "OpenAlex (fallback: Semantic Scholar rate limited)", _openalex(query, 20)
    merged: dict[str, dict] = {}
    for p in papers:  # the same work often appears twice (venue version + arXiv preprint)
        key = re.sub(r"[^a-z0-9]", "", p["title"].lower())[:80]
        if key in merged:
            m = merged[key]
            m["citations"] = max(m["citations"], p["citations"])
            m["arxiv"] = m["arxiv"] or p["arxiv"]
            m["venue"] = m["venue"] or p["venue"]
        else:
            merged[key] = dict(p)
    papers = list(merged.values())
    if sort == "citations":
        papers = sorted(papers, key=lambda p: -p["citations"])
    return source, tuple(papers[:max_results])
