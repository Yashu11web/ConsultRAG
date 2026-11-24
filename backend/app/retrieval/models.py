"""Lazily-loaded, process-wide embedding and reranking models."""
from __future__ import annotations

import threading

import numpy as np

from app.config import get_settings

_lock = threading.Lock()
_embedder = None
_reranker = None


def _get_embedder():
    global _embedder
    with _lock:
        if _embedder is None:
            from sentence_transformers import SentenceTransformer
            _embedder = SentenceTransformer(get_settings().embedding_model)
    return _embedder


def _get_reranker():
    global _reranker
    with _lock:
        if _reranker is None:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder(get_settings().reranker_model)
    return _reranker


def embed(texts: list[str]) -> np.ndarray:
    """L2-normalised embeddings, so cosine similarity == dot product."""
    return _get_embedder().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)


def embedding_dim() -> int:
    m = _get_embedder()
    fn = getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension
    return fn()


def rerank(query: str, texts: list[str]) -> list[float]:
    if not texts:
        return []
    return [float(s) for s in _get_reranker().predict([(query, t) for t in texts], show_progress_bar=False)]


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b.T
