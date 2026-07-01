"""End-to-end smoke test of the retrieval pipeline (no API key required).

Runs ingestion -> chunking -> embedding (hash) -> vector store -> retrieval and
asserts the right passages come back. Uses a temp data dir and the dependency-
free hashing embedder so it runs anywhere.

    python scripts/smoke_test.py
"""
from __future__ import annotations

import os
import sys
import tempfile

# Configure BEFORE importing backend (config reads env at import time).
os.environ["EMBEDDING_PROVIDER"] = "hash"
os.environ["USE_RERANKER"] = "false"
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="docint_smoke_")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.chunking import chunk_document  # noqa: E402
from backend.ingestion import Page, ParsedDocument  # noqa: E402
from backend.retrieval import retrieve  # noqa: E402
from backend.vectorstore import DocRecord, store  # noqa: E402

failures = 0


def check(name: str, cond: bool):
    global failures
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        failures += 1


DOC_A = ParsedDocument(
    filename="returns.pdf",
    pages=[
        Page(1, "ACME accepts returns of unused items within 30 days for a full refund. "
                "Refunds are issued to the original payment method within 5-7 business days."),
        Page(2, "Opened electronics may be returned within 14 days with a 15% restocking fee. "
                "Gift cards and final sale items are non-returnable."),
    ],
)
DOC_B = ParsedDocument(
    filename="pricing.pdf",
    pages=[
        Page(1, "The Starter plan costs $29 per month and includes 3 seats. "
                "The Growth plan costs $99 per month and includes API access."),
    ],
)

store.clear()
for i, doc in enumerate((DOC_A, DOC_B)):
    doc_id = f"doc{i}"
    chunks = chunk_document(doc, doc_id)
    check(f"chunking produced chunks for {doc.filename}", len(chunks) > 0)
    # page tracking sanity
    check(f"chunks carry page numbers for {doc.filename}", all(c.page >= 1 for c in chunks))
    rec = DocRecord(doc_id=doc_id, filename=doc.filename, content_hash=f"h{i}",
                    pages=len(doc.pages), chunks=len(chunks), status="indexed")
    store.add(rec, chunks)

check("store has 2 documents", len(store.documents()) == 2)
check("store has chunks", store.num_chunks > 0)

# Retrieval relevance
r1 = retrieve("how many days do I have to return an item?", top_n=3)
check("returns query retrieves from returns.pdf", r1 and r1[0]["filename"] == "returns.pdf")

r2 = retrieve("how much does the growth plan cost?", top_n=3)
check("pricing query retrieves from pricing.pdf", r2 and r2[0]["filename"] == "pricing.pdf")

# Empty-PDF handling
empty = ParsedDocument(filename="scan.pdf", pages=[Page(1, "")])
check("empty PDF detected", empty.is_empty)
check("empty PDF yields 0 chunks", len(chunk_document(empty, "e")) == 0)

# Deletion
store.delete_document("doc0")
check("deletion removes document", len(store.documents()) == 1)
r3 = retrieve("returns policy", top_n=3)
check("deleted doc no longer retrieved", all(c["filename"] != "returns.pdf" for c in r3))

store.clear()
print("\n" + ("ALL PASSED" if failures == 0 else f"{failures} FAILURE(S)"))
sys.exit(1 if failures else 0)
