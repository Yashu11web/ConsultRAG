"""Qdrant wrapper. Embedded (on-disk) mode by default; set QDRANT_URL for a server."""
from __future__ import annotations

import atexit
import threading
import uuid

from qdrant_client import QdrantClient, models

from app.config import get_settings
from app.retrieval.models import embedding_dim

_lock = threading.Lock()
_client: QdrantClient | None = None


def client() -> QdrantClient:
    global _client
    with _lock:
        if _client is None:
            s = get_settings()
            _client = QdrantClient(url=s.qdrant_url) if s.qdrant_url else QdrantClient(path=str(s.qdrant_path))
            if not _client.collection_exists(s.qdrant_collection):
                _client.create_collection(
                    s.qdrant_collection,
                    vectors_config=models.VectorParams(size=embedding_dim(), distance=models.Distance.COSINE),
                )
    return _client


def reset_client() -> None:
    """Used by tests that switch data directories."""
    global _client
    with _lock:
        if _client is not None:
            _client.close()
        _client = None


atexit.register(reset_client)


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def upsert(chunks: list[dict], vectors) -> None:
    pts = [
        models.PointStruct(id=_point_id(c["id"]), vector=v.tolist(), payload=c)
        for c, v in zip(chunks, vectors)
    ]
    client().upsert(get_settings().qdrant_collection, points=pts, wait=True)


def _filter(document_ids: list[str] | None, companies: list[str] | None, report_years: list[str] | None,
            fiscal_years: list[str] | None = None):
    """report_years: document-level reporting year (payload `financial_year`).
    fiscal_years: chunk must MENTION at least one of these years (payload `fiscal_years`, a list)."""
    must = []
    if document_ids:
        must.append(models.FieldCondition(key="document_id", match=models.MatchAny(any=document_ids)))
    if companies:
        must.append(models.FieldCondition(key="company", match=models.MatchAny(any=companies)))
    if report_years:
        must.append(models.FieldCondition(key="financial_year", match=models.MatchAny(any=report_years)))
    if fiscal_years:
        must.append(models.FieldCondition(key="fiscal_years", match=models.MatchAny(any=fiscal_years)))
    return models.Filter(must=must) if must else None


def search(vector, limit: int, document_ids=None, companies=None, report_years=None,
           fiscal_years=None) -> list[tuple[dict, float]]:
    res = client().query_points(
        get_settings().qdrant_collection,
        query=vector.tolist(),
        limit=limit,
        query_filter=_filter(document_ids, companies, report_years, fiscal_years),
        with_payload=True,
    )
    return [(p.payload, float(p.score)) for p in res.points]


def delete_document(document_id: str) -> None:
    client().delete(
        get_settings().qdrant_collection,
        points_selector=models.FilterSelector(filter=_filter([document_id], None, None)),
        wait=True,
    )


def count() -> int:
    return client().count(get_settings().qdrant_collection, exact=True).count


def set_document_payload(document_id: str, payload: dict) -> None:
    client().set_payload(
        get_settings().qdrant_collection,
        payload=payload,
        points=models.FilterSelector(filter=_filter([document_id], None, None)),
        wait=True,
    )


def set_chunk_payload(chunk_id: str, payload: dict) -> None:
    client().set_payload(get_settings().qdrant_collection, payload=payload,
                         points=[_point_id(chunk_id)], wait=True)
