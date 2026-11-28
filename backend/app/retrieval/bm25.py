"""In-memory BM25 index over all chunks, rebuilt lazily when the corpus changes."""
from __future__ import annotations

import re
import threading

from rank_bm25 import BM25Okapi

from app.database import db

_STOP = set("""a an and are as at be by for from has have in is it its of on or that the this to was were
which with will what how did does do over their there these those than into per our we""".split())
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

_lock = threading.Lock()
_version = 0
_built_version = -1
_index: BM25Okapi | None = None
_chunks: list[dict] = []


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def invalidate() -> None:
    global _version
    with _lock:
        _version += 1


def _ensure() -> None:
    global _index, _chunks, _built_version
    with _lock:
        if _built_version == _version and _index is not None:
            return
        _chunks = db.rows(
            "SELECT c.id, c.document_id, d.name AS document_name, c.page_number, c.section, "
            "c.company, c.financial_year, c.fiscal_years, c.text FROM chunks c JOIN documents d ON d.id = c.document_id "
            "WHERE d.status = 'indexed'"
        )
        for c in _chunks:                      # same shape as the Qdrant payload
            c["fiscal_years"] = [y for y in (c["fiscal_years"] or "").split(",") if y]
        _index = BM25Okapi([tokenize(c["text"]) for c in _chunks]) if _chunks else None
        _built_version = _version


def search(query: str, limit: int, document_ids=None, companies=None, report_years=None,
           fiscal_years=None) -> list[tuple[dict, float]]:
    _ensure()
    if _index is None:
        return []
    q = tokenize(query)
    if not q:
        return []
    scores = _index.get_scores(q)
    out = []
    for chunk, score in zip(_chunks, scores):
        if score <= 0:
            continue
        if document_ids and chunk["document_id"] not in document_ids:
            continue
        if companies and chunk["company"] not in companies:
            continue
        if report_years and chunk["financial_year"] not in report_years:
            continue
        if fiscal_years and not set(fiscal_years) & set(chunk["fiscal_years"]):
            continue
        out.append((chunk, float(score)))
    out.sort(key=lambda x: x[1], reverse=True)
    return out[:limit]
