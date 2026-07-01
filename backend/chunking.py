"""Chunking strategy.

Approach (accuracy-oriented):
  * Concatenate a document's pages into one stream while remembering where each
    page starts, so we can map any character offset back to a page number.
  * Split on paragraph/sentence boundaries and greedily pack text into chunks of
    ~CHUNK_SIZE_CHARS characters with CHUNK_OVERLAP_CHARS of overlap between
    neighbours. Overlap preserves context that would otherwise be cut across a
    boundary — a common cause of "the answer was split in half" retrieval misses.

Character-based sizing keeps chunking dependency-free and deterministic;
~1800 chars ≈ ~450 tokens, a good balance between precision and context.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .config import settings
from .ingestion import ParsedDocument

# Split into paragraphs first, then sentences — so a chunk boundary lands on a
# natural break whenever possible.
_PARA = re.compile(r"\n\s*\n")
_SENT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    index: int
    text: str


def _segments(text: str) -> list[str]:
    segs: list[str] = []
    for para in _PARA.split(text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= settings.chunk_size_chars:
            segs.append(para)
        else:
            # Paragraph too big → break into sentences.
            for sent in _SENT.split(para):
                sent = sent.strip()
                if sent:
                    segs.append(sent)
    return segs


def _page_at(offset: int, page_starts: list[tuple[int, int]]) -> int:
    """Return the page number that contains character `offset`."""
    page = page_starts[0][1] if page_starts else 1
    for start, num in page_starts:
        if offset >= start:
            page = num
        else:
            break
    return page


def chunk_document(doc: ParsedDocument, doc_id: str) -> list[Chunk]:
    # Build a single stream and record each page's starting offset.
    parts: list[str] = []
    page_starts: list[tuple[int, int]] = []
    cursor = 0
    for page in doc.pages:
        if not page.text:
            continue
        page_starts.append((cursor, page.number))
        parts.append(page.text)
        cursor += len(page.text) + 2  # +2 for the "\n\n" join below
    full_text = "\n\n".join(parts)
    if not full_text.strip():
        return []

    size = settings.chunk_size_chars
    overlap = settings.chunk_overlap_chars

    chunks: list[Chunk] = []
    buf = ""
    buf_start = 0
    running = 0  # char offset of the *start* of the current segment in full_text

    def flush(start_offset: int):
        nonlocal buf
        text = buf.strip()
        if text:
            idx = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}:{idx}",
                    doc_id=doc_id,
                    filename=doc.filename,
                    page=_page_at(start_offset, page_starts),
                    index=idx,
                    text=text,
                )
            )
        buf = ""

    for seg in _segments(full_text):
        if buf and len(buf) + len(seg) + 1 > size:
            flush(buf_start)
            # Carry an overlap tail into the next buffer for context continuity.
            tail = buf[-overlap:] if overlap > 0 else ""
            buf = (tail + " " + seg).strip()
            buf_start = max(running - len(tail), 0)
        else:
            if not buf:
                buf_start = running
            buf = (buf + " " + seg).strip() if buf else seg
        running += len(seg) + 1

    flush(buf_start)
    return chunks
