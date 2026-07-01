"""FastAPI application: wires the RAG pipeline to HTTP endpoints and serves the UI.

Endpoints (all under /api):
  GET    /api/health            service + corpus status
  POST   /api/upload            upload 1..50 PDFs (multipart)
  GET    /api/documents         list ingested documents
  DELETE /api/documents         clear the whole corpus
  DELETE /api/documents/{id}    remove one document
  POST   /api/search            retrieval only (no LLM; works without a key)
  POST   /api/ask               retrieve + generate a cited answer
  POST   /api/insights          bonus: key insights + suggested next steps
"""
from __future__ import annotations

import hashlib
import logging
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from .chunking import chunk_document
from .config import settings
from .embeddings import current_embedder_name
from .generation import GenerationUnavailable, answer_question, generate_insights
from .ingestion import parse_pdf
from .retrieval import retrieve
from .schemas import (
    AskRequest,
    AskResponse,
    Citation,
    DocumentInfo,
    InsightsRequest,
    SearchRequest,
    Source,
)
from .vectorstore import DocRecord, store

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

app = FastAPI(title="Document Intelligence", version="1.0.0")

_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def _to_sources(chunks: list[dict]) -> list[Source]:
    return [
        Source(
            chunk_id=c["chunk_id"],
            filename=c["filename"],
            page=c["page"],
            score=round(float(c.get("rerank_score", c.get("score", 0.0))), 4),
            text=c["text"],
        )
        for c in chunks
    ]


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "documents": len(store.documents()),
        "chunks": store.num_chunks,
        "embedder": settings.embedding_provider,
        "embedder_active": current_embedder_name(),  # resolved name once built (may differ if fallback)
        "generation_available": settings.has_generation(),
        "model": settings.llm_model if settings.has_generation() else None,
        "reranker_enabled": settings.use_reranker,
    }


@app.post("/api/upload", response_model=list[DocumentInfo])
async def upload(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "No files provided.")
    existing = len(store.documents())
    if existing + len(files) > settings.max_files:
        raise HTTPException(
            400,
            f"Corpus limit is {settings.max_files} documents "
            f"({existing} already stored, {len(files)} more requested).",
        )

    results: list[DocumentInfo] = []
    for upl in files:
        name = upl.filename or "unnamed.pdf"
        data = await upl.read()

        if not name.lower().endswith(".pdf"):
            results.append(DocumentInfo(doc_id="", filename=name, pages=0, chunks=0,
                                        status="skipped: not a PDF"))
            continue
        if len(data) > settings.max_file_mb * 1024 * 1024:
            results.append(DocumentInfo(doc_id="", filename=name, pages=0, chunks=0,
                                        status=f"skipped: exceeds {settings.max_file_mb} MB"))
            continue

        content_hash = hashlib.sha256(data).hexdigest()
        dup = store.has_hash(content_hash)
        if dup:
            results.append(DocumentInfo(doc_id=dup.doc_id, filename=name, pages=dup.pages,
                                        chunks=dup.chunks, status="skipped: duplicate"))
            continue

        try:
            parsed = parse_pdf(data, name)
        except Exception as exc:
            log.exception("Failed to parse %s", name)
            results.append(DocumentInfo(doc_id="", filename=name, pages=0, chunks=0,
                                        status=f"error: could not parse PDF ({exc})"))
            continue

        if parsed.is_empty:
            # Empty or scanned/image-only PDF — nothing to index.
            doc_id = uuid.uuid4().hex[:12]
            rec = DocRecord(doc_id=doc_id, filename=name, content_hash=content_hash,
                            pages=len(parsed.pages), chunks=0,
                            status="no extractable text (empty or scanned image PDF)")
            store.add(rec, [])
            results.append(DocumentInfo(**rec.__dict__))
            continue

        doc_id = uuid.uuid4().hex[:12]
        chunks = chunk_document(parsed, doc_id)
        rec = DocRecord(doc_id=doc_id, filename=name, content_hash=content_hash,
                        pages=len(parsed.pages), chunks=len(chunks), status="indexed")
        try:
            store.add(rec, chunks)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        results.append(DocumentInfo(**rec.__dict__))

    return results


@app.get("/api/documents", response_model=list[DocumentInfo])
def documents():
    return [DocumentInfo(**d.__dict__) for d in store.documents()]


@app.delete("/api/documents")
def clear_documents():
    store.clear()
    return {"status": "cleared"}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    if not store.delete_document(doc_id):
        raise HTTPException(404, "Document not found.")
    return {"status": "deleted", "doc_id": doc_id}


@app.post("/api/search")
def search(req: SearchRequest):
    if store.num_chunks == 0:
        raise HTTPException(400, "No documents indexed yet. Upload PDFs first.")
    chunks = retrieve(req.query, top_n=req.top_n)
    return {"sources": [s.model_dump() for s in _to_sources(chunks)]}


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if store.num_chunks == 0:
        raise HTTPException(400, "No documents indexed yet. Upload PDFs first.")

    chunks = retrieve(req.question, top_n=req.top_n)
    sources = _to_sources(chunks)
    best = max((c.get("rerank_score", c.get("score", 0.0)) for c in chunks), default=0.0)
    grounded = best >= settings.relevance_threshold if chunks else False

    if not settings.has_generation():
        # Retrieval-only mode: still useful without an LLM key.
        return AskResponse(
            answer=(
                "Answer generation is disabled because no LLM API key is set "
                "(set LLM_API_KEY — the default provider is Groq's free tier). "
                "Below are the most relevant passages retrieved from your documents."
            ),
            citations=[],
            sources=sources,
            grounded=grounded,
        )

    try:
        answer, cites = answer_question(req.question, chunks)
    except GenerationUnavailable as exc:
        raise HTTPException(503, str(exc))
    except Exception as exc:
        log.exception("Generation failed")
        raise HTTPException(502, f"Answer generation failed: {exc}")

    return AskResponse(
        answer=answer,
        citations=[Citation(**c) for c in cites],
        sources=sources,
        grounded=grounded,
    )


@app.post("/api/insights", response_model=AskResponse)
def insights(req: InsightsRequest):
    if store.num_chunks == 0:
        raise HTTPException(400, "No documents indexed yet. Upload PDFs first.")
    if not settings.has_generation():
        raise HTTPException(503, "Insights require an LLM API key (set LLM_API_KEY).")

    chunks = store.sample(limit=settings.top_k, filename=req.filename)
    if not chunks:
        raise HTTPException(404, "No content found for the requested scope.")
    try:
        answer, cites = generate_insights(chunks)
    except GenerationUnavailable as exc:
        raise HTTPException(503, str(exc))
    except Exception as exc:
        log.exception("Insights failed")
        raise HTTPException(502, f"Insights generation failed: {exc}")

    return AskResponse(
        answer=answer,
        citations=[Citation(**c) for c in cites],
        sources=_to_sources(chunks),
        grounded=True,
    )


# Serve the frontend (registered last so /api/* routes take precedence).
if _FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")
