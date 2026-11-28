"""Retrieval methods, kept separate so each can be evaluated on its own:

    dense          Qdrant cosine search over sentence-transformer embeddings
    bm25           keyword retrieval
    hybrid         Reciprocal Rank Fusion of dense + bm25
    hybrid_rerank  hybrid candidates re-scored by a cross-encoder
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

from app.config import get_settings
from app.retrieval import bm25, models, vector_store

METHODS = ("dense", "bm25", "hybrid", "hybrid_rerank")


@dataclass
class Hit:
    chunk: dict
    score: float
    method: str


def rrf_fuse(ranked_lists: list[list[dict]], k: int) -> list[tuple[dict, float]]:
    """score(d) = Σ_lists 1 / (k + rank_d). Rank-based, so BM25 and cosine
    scores (different scales) never need normalising."""
    scores: dict[str, float] = {}
    by_id: dict[str, dict] = {}
    for lst in ranked_lists:
        for rank, chunk in enumerate(lst, start=1):
            cid = chunk["id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            by_id[cid] = chunk
    return sorted(((by_id[c], s) for c, s in scores.items()), key=lambda x: x[1], reverse=True)


def dedupe(hits: list[Hit]) -> list[Hit]:
    seen_ids, seen_text, out = set(), set(), []
    for h in hits:
        key = hashlib.md5(" ".join(h.chunk["text"].lower().split()).encode()).hexdigest()
        if h.chunk["id"] in seen_ids or key in seen_text:
            continue
        seen_ids.add(h.chunk["id"])
        seen_text.add(key)
        out.append(h)
    return out


def retrieve(query: str, top_k: int, method: str = "hybrid_rerank", document_ids=None, companies=None,
             report_years=None, fiscal_years=None) -> tuple[list[Hit], float]:
    """Returns (hits, latency_ms).
    report_years filters documents by reporting year; fiscal_years keeps only chunks
    that mention one of those years (a mention, not a guarantee that a figure for it exists)."""
    if method not in METHODS:
        raise ValueError(f"unknown retrieval method {method}")
    s = get_settings()
    pool = max(s.candidate_pool, top_k)
    t0 = time.perf_counter()

    if method == "bm25":
        hits = [Hit(c, sc, "bm25") for c, sc in bm25.search(query, pool, document_ids, companies, report_years, fiscal_years)]
    else:
        qv = models.embed([query])[0]
        dense = vector_store.search(qv, pool, document_ids, companies, report_years, fiscal_years)
        if method == "dense":
            hits = [Hit(c, sc, "dense") for c, sc in dense]
        else:
            sparse = bm25.search(query, pool, document_ids, companies, report_years, fiscal_years)
            fused = rrf_fuse([[c for c, _ in dense], [c for c, _ in sparse]], s.rrf_k)
            hits = [Hit(c, sc, "hybrid_rrf") for c, sc in fused]
            if method == "hybrid_rerank" and hits:
                cands = dedupe(hits)[:pool]
                ce = models.rerank(query, [h.chunk["text"] for h in cands])
                hits = sorted((Hit(h.chunk, sc, "hybrid_rrf+rerank") for h, sc in zip(cands, ce)),
                              key=lambda h: h.score, reverse=True)

    hits = dedupe(hits)[:top_k]
    return hits, (time.perf_counter() - t0) * 1000
