"""Pydantic request/response models for the API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_n: int | None = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_n: int | None = None


class InsightsRequest(BaseModel):
    filename: str | None = None  # optional: scope insights to one document


class Citation(BaseModel):
    filename: str
    page: int
    chunk_id: str
    cited_text: str
    score: float


class Source(BaseModel):
    chunk_id: str
    filename: str
    page: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    sources: list[Source]
    grounded: bool  # False when retrieval found nothing relevant


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    pages: int
    chunks: int
    status: str
