"""Paper store with two-stage retrieval.

Stage 1 (recall): dense retrieval in Qdrant. Chunks are embedded with OpenAI
text-embedding-3-small (fast, ~$0.001 per paper) or, with EMBED_BACKEND=local,
bge-small-en-v1.5 on CPU via fastembed (free, ~10x slower to ingest).
Stage 2 (precision): a cross-encoder (ms-marco-MiniLM-L-6-v2) rescores the
candidates jointly with the query and keeps the best few.

By default Qdrant runs in-process (local mode, exact search). Set QDRANT_URL to
use a Qdrant server, which indexes with HNSW; the code path is the same.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache

from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

EMBED_BACKEND = os.getenv("EMBED_BACKEND", "openai")
EMBED_MODEL, EMBED_DIM = (
    ("text-embedding-3-small", 1536) if EMBED_BACKEND == "openai" else ("BAAI/bge-small-en-v1.5", 384)
)
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
COLLECTION = "papers"


class _OpenAIEmbedder:
    def __init__(self):
        from langchain_openai import OpenAIEmbeddings

        self.model = OpenAIEmbeddings(model=EMBED_MODEL, chunk_size=256)

    def passages(self, texts: list[str]) -> list[list[float]]:
        return self.model.embed_documents(texts)

    def query(self, text: str) -> list[float]:
        return self.model.embed_query(text)


class _LocalEmbedder:
    # bge models want this prefix on queries (not on passages)
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(EMBED_MODEL)

    def passages(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts, batch_size=32)]

    def query(self, text: str) -> list[float]:
        return next(iter(self.model.embed([self.QUERY_PREFIX + text]))).tolist()


@lru_cache(maxsize=1)
def embedder():
    return _OpenAIEmbedder() if EMBED_BACKEND == "openai" else _LocalEmbedder()


@lru_cache(maxsize=1)
def reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(RERANK_MODEL)


@dataclass
class Hit:
    paper_id: str
    page: int
    chunk: int
    text: str
    dense_score: float
    dense_rank: int
    rerank_score: float | None = None

    @property
    def tag(self) -> str:
        return f"[arXiv:{self.paper_id} p.{self.page}]"


class PaperStore:
    """Holds every ingested paper. Shared by all visitors: arXiv papers are public,
    so a paper ingested once is ready for everyone (bounded by max_papers, LRU)."""

    def __init__(self, max_papers: int = 40):
        self.max_papers = max_papers
        self.papers: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()
        url = os.getenv("QDRANT_URL")
        self.client = QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY")) if url else QdrantClient(":memory:")
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(
                COLLECTION,
                vectors_config=models.VectorParams(size=EMBED_DIM, distance=models.Distance.COSINE),
                hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128),
            )
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

    # ---------- ingestion ----------
    def has(self, paper_id: str) -> bool:
        return paper_id in self.papers

    def add_paper(self, paper_id: str, meta: dict, pages: list[tuple[int, str]]) -> dict:
        texts, payloads = [], []
        for page, text in pages:
            for chunk in self.splitter.split_text(text):
                if len(chunk) < 80:  # drop headers/footers/page-number fragments
                    continue
                payloads.append({"paper_id": paper_id, "page": page, "chunk": len(texts), "text": chunk})
                texts.append(chunk)
        if not texts:
            raise ValueError(f"No extractable text in arXiv:{paper_id} (scanned PDF?)")
        t0 = time.perf_counter()
        vectors = embedder().passages(texts)
        points = [
            models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{paper_id}/{p['chunk']}")), vector=v, payload=p)
            for v, p in zip(vectors, payloads)
        ]
        with self._lock:
            self.client.upsert(COLLECTION, points=points)
            self.papers[paper_id] = {**meta, "pages": len(pages), "chunks": len(texts), "added": time.time()}
            while len(self.papers) > self.max_papers:
                old, _ = self.papers.popitem(last=False)
                self._delete(old)
        return {"chunks": len(texts), "pages": len(pages), "embed_seconds": round(time.perf_counter() - t0, 2)}

    def remove(self, paper_id: str):
        with self._lock:
            self.papers.pop(paper_id, None)
            self._delete(paper_id)

    def _delete(self, paper_id: str):
        self.client.delete(
            COLLECTION,
            points_selector=models.Filter(
                must=[models.FieldCondition(key="paper_id", match=models.MatchValue(value=paper_id))]
            ),
        )

    # ---------- retrieval ----------
    def dense(self, query: str, limit: int = 20, paper_ids: list[str] | None = None) -> list[Hit]:
        qv = embedder().query(query)
        flt = None
        if paper_ids:
            flt = models.Filter(must=[models.FieldCondition(key="paper_id", match=models.MatchAny(any=paper_ids))])
        res = self.client.query_points(COLLECTION, query=qv, limit=limit, query_filter=flt, with_payload=True)
        return [
            Hit(p.payload["paper_id"], p.payload["page"], p.payload["chunk"], p.payload["text"], float(p.score), i + 1)
            for i, p in enumerate(res.points)
        ]

    def search(self, query: str, k: int = 5, candidates: int = 20, paper_ids: list[str] | None = None) -> list[Hit]:
        """Two-stage: dense top-`candidates`, cross-encoder rerank, keep top-k."""
        return self.search_detailed(query, k, candidates, paper_ids)["reranked"]

    def search_detailed(self, query: str, k: int = 5, candidates: int = 20, paper_ids: list[str] | None = None) -> dict:
        """Same as search, plus the dense ranking and the time each stage took (for the UI)."""
        t0 = time.perf_counter()
        hits = self.dense(query, candidates, paper_ids)
        dense_ms = round(1000 * (time.perf_counter() - t0))
        if not hits:
            return {"dense": [], "reranked": [], "dense_ms": dense_ms, "rerank_ms": 0, "candidates": 0}
        t1 = time.perf_counter()
        scores = list(reranker().rerank(query, [h.text for h in hits]))
        rerank_ms = round(1000 * (time.perf_counter() - t1))
        for h, s in zip(hits, scores):
            h.rerank_score = float(s)
        return {
            "dense": hits[:k],
            "reranked": sorted(hits, key=lambda h: -h.rerank_score)[:k],
            "dense_ms": dense_ms,
            "rerank_ms": rerank_ms,
            "candidates": len(hits),
        }
