"""PDF ingestion: extract text page-by-page and normalize it.

We keep per-page text so that, after chunking, every chunk can be traced back
to the exact page number it came from — which powers accurate citations.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass
class Page:
    number: int  # 1-indexed
    text: str


@dataclass
class ParsedDocument:
    filename: str
    pages: list[Page]

    @property
    def total_text_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)

    @property
    def is_empty(self) -> bool:
        """True when no meaningful text was extracted (e.g. scanned/image PDF)."""
        return self.total_text_chars < 20


_WS = re.compile(r"[ \t ]+")
_NL = re.compile(r"\n{3,}")


def _clean(text: str) -> str:
    text = text.replace("\r", "\n")
    text = _WS.sub(" ", text)
    text = _NL.sub("\n\n", text)
    return text.strip()


def parse_pdf(data: bytes, filename: str) -> ParsedDocument:
    """Parse PDF bytes into a ParsedDocument. Never raises on a bad page."""
    reader = PdfReader(_bytes_io(data))
    pages: list[Page] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""
        pages.append(Page(number=i, text=_clean(raw)))
    return ParsedDocument(filename=filename, pages=pages)


def _bytes_io(data: bytes):
    import io

    return io.BytesIO(data)
