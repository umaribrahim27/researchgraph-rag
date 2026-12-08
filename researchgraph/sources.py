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


def _arxiv_get(url: str, kind: str = "api", timeout: float = 40, **kw) -> httpx.Response:
    """GET against arxiv.org, politely spaced across threads."""
    slot = _throttle[kind]
    with slot[0]:
        wait = slot[2] - (time.monotonic() - slot[1])
        if wait > 0:
            time.sleep(wait)
        slot[1] = time.monotonic()
    r = httpx.get(url, headers=HEADERS, timeout=timeout, follow_redirects=True, **kw)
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


# ------------------------------------------------------------------ short-lived cache
# Repeated demo questions within CACHE_TTL reuse the API response instead of calling again.
# Callers get a `cached` flag so the UI can say so instead of implying a live call.
CACHE_TTL = int(os.getenv("API_CACHE_TTL", "900"))
_cache: dict[tuple, tuple[float, object]] = {}
_cache_lock = threading.Lock()


def _cached(key: tuple, fn):
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < CACHE_TTL:
            return hit[1], True
    value = fn()
    with _cache_lock:
        _cache[key] = (now, value)
    return value, False


def _url(base: str, params: dict) -> str:
    safe = {k: v for k, v in params.items() if k not in ("api_key",)}
    return str(httpx.URL(base, params=safe))


class _Skipped(Exception):
    pass


_arxiv_down_until = 0.0


def arxiv_search(query: str, max_results: int = 5, sort: str = "relevance") -> dict:
    """arXiv API first (one try, 8 s). It rate-limits often, so fall back to OpenAlex's index of
    arXiv works. Returns {papers, source, fallback, url, ms, attempts, cached}."""
    sort_by = "submittedDate" if sort == "recent" else "relevance"
    terms = [t for t in re.findall(r"[\w\-]+", query) if len(t) > 1][:8]
    search = " AND ".join(f"all:{t}" for t in terms) or f"all:{query}"
    params = {"search_query": search, "max_results": max_results, "sortBy": sort_by}

    def call():
        global _arxiv_down_until
        t0 = time.perf_counter()
        attempts = []
        try:
            if time.time() < _arxiv_down_until:
                raise _Skipped()
            r = _arxiv_get(ARXIV_API, params=params, timeout=3)
            papers = _parse_entries(r.text)
            attempts.append({"source": "arXiv API", "url": _url(ARXIV_API, params), "ok": True,
                             "ms": round(1000 * (time.perf_counter() - t0))})
            return {"papers": papers, "source": "arXiv API", "fallback": False, "url": _url(ARXIV_API, params),
                    "attempts": attempts, "ms": round(1000 * (time.perf_counter() - t0))}
        except (httpx.HTTPError, _Skipped) as e:
            if isinstance(e, _Skipped):
                status = "skipped: failed in the last few minutes"
            else:
                _arxiv_down_until = time.time() + 180  # circuit breaker: skip arXiv for 3 minutes
                status = "429 rate limited" if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 429 \
                    else ("timed out" if isinstance(e, httpx.TimeoutException) else type(e).__name__)
            attempts.append({"source": "arXiv API", "url": _url(ARXIV_API, params), "ok": False, "status": status,
                             "ms": round(1000 * (time.perf_counter() - t0))})
        t1 = time.perf_counter()
        works, url = _openalex(query, max_results, arxiv_only=True, recent=(sort == "recent"))
        papers = [{"id": w["arxiv"], "title": w["title"], "published": w.get("date") or str(w["year"] or ""),
                   "authors": w.get("authors", []), "abstract": w["abstract"]} for w in works if w["arxiv"]]
        attempts.append({"source": "OpenAlex (arXiv index)", "url": url, "ok": True,
                         "ms": round(1000 * (time.perf_counter() - t1))})
        return {"papers": papers, "source": "OpenAlex (arXiv index)", "fallback": True, "url": url,
                "attempts": attempts, "ms": round(1000 * (time.perf_counter() - t0))}

    out, cached = _cached(("arxiv", search, max_results, sort_by), call)
    return {**out, "cached": cached}


def arxiv_metadata(pid: str) -> dict | None:
    """Title/date from the arXiv API; None if it is slow or rate limited (callers fall back to the PDF)."""
    if time.time() < _arxiv_down_until:
        return None
    try:
        r = _arxiv_get(ARXIV_API, params={"id_list": pid, "max_results": 1}, timeout=5)
    except httpx.HTTPError:
        return None
    entries = _parse_entries(r.text)
    return entries[0] if entries else None


def arxiv_pdf(pid: str) -> dict:
    """Downloads a paper's PDF. Returns {pages: [(page_number, text)], total_pages, title, bytes, url, download_ms}
    for the first MAX_PDF_PAGES pages."""
    url = ARXIV_PDF.format(pid)
    t0 = time.perf_counter()
    r = _arxiv_get(url, kind="pdf", timeout=60)
    download_ms = round(1000 * (time.perf_counter() - t0))
    reader = PdfReader(io.BytesIO(r.content))
    pages = [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages[:MAX_PDF_PAGES])]
    title = clean((reader.metadata or {}).get("/Title") or "") if reader.metadata else ""
    if len(title) < 8 and pages:  # many PDFs have no title metadata: use the first line of page 1
        title = clean(pages[0][1].strip().split("\n")[0])[:160]
    return {"pages": pages, "total_pages": len(reader.pages), "title": title, "bytes": len(r.content),
            "url": url, "download_ms": download_ms}


def arxiv_pdf_pages(pid: str) -> list[tuple[int, str]]:
    return arxiv_pdf(pid)["pages"]


class RateLimited(RuntimeError):
    pass


def _s2(query: str, limit: int) -> tuple[list[dict], str]:
    headers = dict(HEADERS)
    key = os.getenv("S2_API_KEY")
    if key:
        headers["x-api-key"] = key
    params = {"query": query, "limit": limit, "fields": "title,year,venue,citationCount,externalIds,abstract"}
    # The keyless pool is rate limited most of the time from cloud IPs: try once, then fall back.
    attempts = 3 if key else 1
    for attempt in range(attempts):
        r = httpx.get(S2_SEARCH, params=params, headers=headers, timeout=15)
        if r.status_code != 429:
            r.raise_for_status()
            break
        if attempt < attempts - 1:
            time.sleep(1.0 * 2**attempt)
    else:
        raise RateLimited("Semantic Scholar returned 429")
    papers = [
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
    return papers, _url(S2_SEARCH, params)


def _openalex_abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    pos = sorted((i, w) for w, idxs in inv.items() for i in idxs)
    return " ".join(w for _, w in pos)


OPENALEX = "https://api.openalex.org/works"


ARXIV_OPENALEX_SOURCE = "S4306400194"  # OpenAlex's id for the arXiv repository


def _openalex(query: str, limit: int, arxiv_only: bool = False, recent: bool = False) -> tuple[list[dict], str]:
    params = {
        "search": query,
        "per_page": limit,
        "select": "title,publication_year,publication_date,cited_by_count,ids,doi,primary_location,"
                  "abstract_inverted_index,authorships,locations",
    }
    if arxiv_only:
        params["filter"] = f"locations.source.id:{ARXIV_OPENALEX_SOURCE}"
    if recent:
        params["sort"] = "publication_date:desc"
    if key := os.getenv("OPENALEX_API_KEY"):
        params["api_key"] = key
    r = httpx.get(OPENALEX, params=params, headers=HEADERS, timeout=20)
    r.raise_for_status()
    out = []
    for w in r.json().get("results") or []:
        locs = " ".join(str(l.get("landing_page_url") or "") + " " + str(l.get("pdf_url") or "") for l in w.get("locations") or [])
        ids = " ".join(str(v) for v in (w.get("ids") or {}).values()) + " " + str(w.get("doi") or "") + " " + locs
        m = re.search(r"arxiv(?:\.org/(?:abs|pdf)/|[./])(\d{4}\.\d{4,5})", ids, re.I)
        src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
        out.append(
            {
                "title": clean(w.get("title")),
                "year": w.get("publication_year"),
                "venue": src,
                "citations": w.get("cited_by_count") or 0,
                "arxiv": m.group(1) if m else None,
                "abstract": clean(_openalex_abstract(w.get("abstract_inverted_index"))),
                "date": w.get("publication_date"),
                "authors": [clean((a.get("author") or {}).get("display_name")) for a in (w.get("authorships") or [])[:6]],
            }
        )
    return out, _url(OPENALEX, params)


def citation_search(query: str, max_results: int = 5, sort: str = "citations") -> dict:
    """Scholarly search with citation counts: Semantic Scholar first, OpenAlex if S2 is rate
    limited or down. sort='citations' re-ranks the 20 most relevant hits by citation count.
    Returns {source, fallback, url, ms, cached, attempts: [...], papers}."""

    def call():
        attempts = []
        t0 = time.perf_counter()
        try:
            papers, url = _s2(query, 20)
            attempts.append({"source": "Semantic Scholar", "url": url, "ok": True,
                             "ms": round(1000 * (time.perf_counter() - t0))})
            source, fallback = "Semantic Scholar", False
        except (RateLimited, httpx.HTTPError) as e:
            status = "429 rate limited" if isinstance(e, RateLimited) else type(e).__name__
            attempts.append({"source": "Semantic Scholar", "url": _url(S2_SEARCH, {"query": query, "limit": 20}),
                             "ok": False, "status": status, "ms": round(1000 * (time.perf_counter() - t0))})
            t1 = time.perf_counter()
            papers, url = _openalex(query, 20)
            attempts.append({"source": "OpenAlex", "url": url, "ok": True, "ms": round(1000 * (time.perf_counter() - t1))})
            source, fallback = "OpenAlex", True
        return {"papers": papers, "source": source, "fallback": fallback, "url": url, "attempts": attempts,
                "ms": round(1000 * (time.perf_counter() - t0))}

    out, cached = _cached(("cite", query), call)
    merged: dict[str, dict] = {}
    for p in out["papers"]:  # the same work often appears twice (venue version + arXiv preprint)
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
    return {**out, "papers": papers[:max_results], "cached": cached}
