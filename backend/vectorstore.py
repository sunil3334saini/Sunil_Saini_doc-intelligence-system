"""In-memory vector store with on-disk persistence.

For 1–50 PDFs (a few thousand chunks at most) a brute-force NumPy cosine search
is well under a millisecond and far simpler/more transparent than standing up a
vector database. Embeddings are L2-normalized, so cosine similarity is a single
matrix-vector dot product. See the README for what changes at 10k+ documents.
"""
from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass

import numpy as np

from .chunking import Chunk
from .config import settings
from .embeddings import get_embedder

_STORE_NPZ = settings.data_dir / "vectors.npz"
_META_JSON = settings.data_dir / "meta.json"


@dataclass
class DocRecord:
    doc_id: str
    filename: str
    content_hash: str
    pages: int
    chunks: int
    status: str


class VectorStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._vectors: np.ndarray | None = None            # (N, dim) float32
        self._chunks: list[dict] = []                      # aligned with rows
        self._docs: dict[str, DocRecord] = {}
        self._embedder_name: str | None = None
        self._load()

    # ---- persistence ----------------------------------------------------- #
    def _load(self) -> None:
        if _META_JSON.exists():
            meta = json.loads(_META_JSON.read_text(encoding="utf-8"))
            self._chunks = meta.get("chunks", [])
            self._docs = {k: DocRecord(**v) for k, v in meta.get("docs", {}).items()}
            self._embedder_name = meta.get("embedder")
        if _STORE_NPZ.exists():
            with np.load(_STORE_NPZ) as npz:
                self._vectors = npz["vectors"] if "vectors" in npz else None

    def _save(self) -> None:
        meta = {
            "embedder": self._embedder_name,
            "chunks": self._chunks,
            "docs": {k: asdict(v) for k, v in self._docs.items()},
        }
        _META_JSON.write_text(json.dumps(meta), encoding="utf-8")
        if self._vectors is not None and len(self._vectors):
            np.savez_compressed(_STORE_NPZ, vectors=self._vectors)
        elif _STORE_NPZ.exists():
            _STORE_NPZ.unlink()

    # ---- queries --------------------------------------------------------- #
    def has_hash(self, content_hash: str) -> DocRecord | None:
        for rec in self._docs.values():
            if rec.content_hash == content_hash:
                return rec
        return None

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    def documents(self) -> list[DocRecord]:
        return list(self._docs.values())

    def sample(self, limit: int, filename: str | None = None) -> list[dict]:
        """Evenly-spaced sample of chunks across the corpus (for insights)."""
        pool = [c for c in self._chunks if not filename or c["filename"] == filename]
        if len(pool) <= limit:
            return [dict(c) for c in pool]
        step = len(pool) / limit
        return [dict(pool[int(i * step)]) for i in range(limit)]

    # ---- mutations ------------------------------------------------------- #
    def add(self, doc: DocRecord, chunks: list[Chunk]) -> None:
        embedder = get_embedder()
        with self._lock:
            # If the embedding space changed (different provider/model), the old
            # vectors are incompatible — rebuild is required. We guard by name.
            if self._embedder_name and self._embedder_name != embedder.name and self._vectors is not None:
                raise RuntimeError(
                    f"Store was built with embedder {self._embedder_name!r} but current is "
                    f"{embedder.name!r}. Clear the store (DELETE /api/documents) and re-upload."
                )
            self._embedder_name = embedder.name

            if chunks:
                vecs = embedder.embed([c.text for c in chunks])
                self._vectors = vecs if self._vectors is None else np.vstack([self._vectors, vecs])
                for c in chunks:
                    self._chunks.append(
                        {
                            "chunk_id": c.chunk_id,
                            "doc_id": c.doc_id,
                            "filename": c.filename,
                            "page": c.page,
                            "index": c.index,
                            "text": c.text,
                        }
                    )
            self._docs[doc.doc_id] = doc
            self._save()

    def clear(self) -> None:
        with self._lock:
            self._vectors = None
            self._chunks = []
            self._docs = {}
            self._embedder_name = None
            self._save()

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self._docs:
                return False
            keep = [i for i, c in enumerate(self._chunks) if c["doc_id"] != doc_id]
            self._chunks = [self._chunks[i] for i in keep]
            self._vectors = self._vectors[keep] if self._vectors is not None and keep else (
                None if not keep else self._vectors
            )
            if not keep:
                self._vectors = None
            del self._docs[doc_id]
            self._save()
            return True

    # ---- search ---------------------------------------------------------- #
    def search(self, query: str, top_k: int, filename: str | None = None) -> list[dict]:
        if self._vectors is None or not len(self._chunks):
            return []
        embedder = get_embedder()
        q = embedder.embed_query(query).astype(np.float32)
        sims = self._vectors @ q  # cosine (all vectors are normalized)

        idxs = np.argsort(-sims)
        results: list[dict] = []
        for i in idxs:
            chunk = self._chunks[int(i)]
            if filename and chunk["filename"] != filename:
                continue
            r = dict(chunk)
            r["score"] = float(sims[int(i)])
            results.append(r)
            if len(results) >= top_k:
                break
        return results


store = VectorStore()
