"""Retrieval: dense search followed by an optional cross-encoder rerank.

Accuracy pipeline:
  1. Dense retrieval pulls TOP_K candidate chunks by cosine similarity.
  2. A cross-encoder reranker (if enabled/available) rescopes those candidates
     by jointly encoding (query, chunk) — much more precise than the bi-encoder
     used for the first-stage recall — and we keep the TOP_N best.

The reranker is optional: if the model can't be loaded, we log and fall back to
the dense ordering, so retrieval degrades gracefully rather than failing.
"""
from __future__ import annotations

import logging

from .config import settings
from .vectorstore import store

log = logging.getLogger("retrieval")

_reranker = None
_reranker_tried = False


def _get_reranker():
    global _reranker, _reranker_tried
    if _reranker_tried:
        return _reranker
    _reranker_tried = True
    if not settings.use_reranker:
        return None
    try:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(settings.reranker_model)
        log.info("Reranker loaded: %s", settings.reranker_model)
    except Exception as exc:  # pragma: no cover - depends on environment
        log.warning("Reranker unavailable (%s); using dense ranking only.", exc)
        _reranker = None
    return _reranker


def retrieve(query: str, top_n: int | None = None, filename: str | None = None) -> list[dict]:
    top_n = top_n or settings.top_n
    candidates = store.search(query, top_k=settings.top_k, filename=filename)
    if not candidates:
        return []

    reranker = _get_reranker()
    if reranker is not None and len(candidates) > 1:
        pairs = [(query, c["text"]) for c in candidates]
        try:
            scores = reranker.predict(pairs)
            for c, s in zip(candidates, scores):
                c["rerank_score"] = float(s)
            candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
        except Exception as exc:  # pragma: no cover
            log.warning("Rerank failed (%s); keeping dense order.", exc)

    return candidates[:top_n]
