"""Pluggable embedding backends.

The provider is chosen with the EMBEDDING_PROVIDER env var:

  local  -> sentence-transformers (recommended default; downloads a small model
            on first use, then runs fully offline, no API key needed)
  hash   -> a pure-numpy hashing embedder. Zero extra dependencies and always
            available, so retrieval works even before you `pip install` the
            heavier ML stack. Lower quality — use only as a fallback/demo.
  voyage -> Voyage AI hosted embeddings (high-quality retrieval embeddings)
  openai -> OpenAI hosted embeddings

If EMBEDDING_PROVIDER=local but sentence-transformers isn't installed, we log a
warning and transparently fall back to `hash` so the app still runs.
"""
from __future__ import annotations

import hashlib
import logging
import re

import numpy as np

from .config import settings

log = logging.getLogger("embeddings")


class Embedder:
    dim: int
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


def _l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


# --------------------------------------------------------------------------- #
# Hashing embedder — dependency-free fallback
# --------------------------------------------------------------------------- #
_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder(Embedder):
    """Bag-of-words hashed into a fixed-dim vector with sublinear TF weighting.

    Not semantic, but keyword overlap is enough to make the demo work with zero
    downloads. Deterministic and query-independent.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash-{dim}"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in _TOKEN.findall(text.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
            # sublinear scaling dampens very frequent tokens
            np.log1p(out[i], out=out[i])
        return _l2_normalize(out)


# --------------------------------------------------------------------------- #
# sentence-transformers (local)
# --------------------------------------------------------------------------- #
class LocalEmbedder(Embedder):
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.name = f"local:{model_name}"

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return vecs.astype(np.float32)


# --------------------------------------------------------------------------- #
# Hosted providers
# --------------------------------------------------------------------------- #
class VoyageEmbedder(Embedder):
    def __init__(self, model_name: str, api_key: str):
        import voyageai

        self.client = voyageai.Client(api_key=api_key)
        self.model_name = model_name
        self.name = f"voyage:{model_name}"
        self.dim = len(self.embed(["dimension probe"])[0])

    def embed(self, texts: list[str]) -> np.ndarray:
        res = self.client.embed(texts, model=self.model_name)
        return _l2_normalize(np.array(res.embeddings, dtype=np.float32))


class OpenAIEmbedder(Embedder):
    def __init__(self, model_name: str, api_key: str):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name
        self.name = f"openai:{model_name}"
        self.dim = len(self.embed(["dimension probe"])[0])

    def embed(self, texts: list[str]) -> np.ndarray:
        res = self.client.embeddings.create(model=self.model_name, input=texts)
        return _l2_normalize(np.array([d.embedding for d in res.data], dtype=np.float32))


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    """Build (once) and return the configured embedder, with graceful fallback."""
    global _embedder
    if _embedder is not None:
        return _embedder

    provider = settings.embedding_provider
    try:
        if provider == "local":
            _embedder = LocalEmbedder(settings.embedding_model)
        elif provider == "voyage":
            if not settings.voyage_api_key:
                raise RuntimeError("VOYAGE_API_KEY not set")
            _embedder = VoyageEmbedder(settings.voyage_model, settings.voyage_api_key)
        elif provider == "openai":
            if not settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY not set")
            _embedder = OpenAIEmbedder(settings.openai_embedding_model, settings.openai_api_key)
        elif provider == "hash":
            _embedder = HashingEmbedder()
        else:
            raise RuntimeError(f"Unknown EMBEDDING_PROVIDER={provider!r}")
    except Exception as exc:  # pragma: no cover - depends on environment
        log.warning(
            "Embedding provider %r unavailable (%s). Falling back to 'hash'. "
            "Install sentence-transformers or set a valid provider for better quality.",
            provider,
            exc,
        )
        _embedder = HashingEmbedder()

    log.info("Using embedder: %s (dim=%d)", _embedder.name, _embedder.dim)
    return _embedder


def current_embedder_name() -> str | None:
    """The active embedder's name if one has been built, else None (no eager load)."""
    return _embedder.name if _embedder is not None else None
