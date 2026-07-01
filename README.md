# 📄 Document Intelligence

A mini document-intelligence system: upload PDFs, ask natural-language questions,
and get answers with **citations** back to the source documents — plus a bonus
"insights & next steps" feature. Browser UI, no terminal required.

Answer generation uses a **free, OpenAI-compatible LLM** (defaults to
[Groq](https://console.groq.com/keys) — a free API key, no credit card, serving
Llama 3.3 70B). Point it at Google Gemini, OpenRouter, or a local Ollama by
changing two env vars — no code changes.

**Optimization target: _accuracy_** (see [the tradeoff](#the-required-tradeoff-accuracy-over-latency)).

---

## Architecture

```
Browser UI (upload / ask / insights)
        │  HTTP (JSON + multipart)
        ▼
┌──────────────────────────── FastAPI (backend/) ────────────────────────────┐
│                                                                             │
│  UPLOAD                          ASK / SEARCH / INSIGHTS                     │
│  ─────                           ──────────────────────                     │
│  ingestion.py   parse PDF        retrieval.py                               │
│     │  (pypdf, per-page text)       │  1. dense search  (vectorstore.py)    │
│     ▼                               │       cosine over NumPy matrix        │
│  chunking.py    ~1800-char          │  2. cross-encoder rerank (optional)   │
│     │  overlapping chunks,          ▼                                        │
│     │  page numbers preserved    generation.py                              │
│     ▼                               │  free LLM (Groq/Gemini/…) via the     │
│  embeddings.py  embed chunks        │  OpenAI-compatible protocol; chunks   │
│     │  (local ST / hash / API)      │  shown as numbered sources [1],[2]…   │
│     ▼                               ▼  → answer + [n] citations → file+page │
│  vectorstore.py  in-memory + persisted (data/vectors.npz + meta.json)       │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Pipeline stages** (each is its own module, so any piece is swappable):

| Stage | Module | What it does |
|---|---|---|
| Document ingestion | `ingestion.py` | `pypdf` extracts text **per page**; empty/scanned PDFs are detected. |
| Chunking | `chunking.py` | Splits on paragraph/sentence boundaries, packs into ~1800-char chunks with 250-char overlap; every chunk keeps its **page number**. |
| Embeddings | `embeddings.py` | Pluggable: local `sentence-transformers` (default), a zero-dep **hashing fallback**, or Voyage/OpenAI. |
| Retrieval | `retrieval.py` + `vectorstore.py` | Cosine top-K over a NumPy matrix, then an optional **cross-encoder rerank** to top-N. |
| Answer generation | `generation.py` | Free OpenAI-compatible LLM; chunks passed as numbered sources; answer with `[n]` **citations** mapped to file + page. |

---

## Quickstart

Requires Python 3.10+.

```bash
# 1. Install (core — app boots immediately, retrieval uses the hashing embedder)
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. (Recommended, for accuracy) add local semantic embeddings + reranker
pip install -r requirements-embeddings.txt

# 3. Get a FREE LLM key (Groq: https://console.groq.com/keys) — needed only for answers
cp .env.example .env      # then edit .env and set LLM_API_KEY
#   or: export LLM_API_KEY=gsk_...          (Windows: $env:LLM_API_KEY="gsk_...")

# 4. Run
uvicorn backend.main:app --reload --port 8000
```

Open **http://localhost:8000**, upload PDFs, and ask away.
(Or just run `./run.sh` / `.\run.ps1`, which does steps 1–2 and 4.)

**Use a different free provider** — set these in `.env` (see `.env.example` for exact values):
Gemini, OpenRouter free models, or a local Ollama all work via the same OpenAI-compatible client.

**Try it with sample PDFs:** `pip install reportlab && python scripts/make_samples.py`
creates two PDFs in `samples/` (a returns policy and a SaaS pricing sheet).

**Verify the pipeline (no key needed):** `python scripts/smoke_test.py`.

> **No LLM key?** Upload + retrieval + `/api/search` still work; `/api/ask`
> returns the most relevant passages with a note. Set `LLM_API_KEY` to enable generated answers.

---

## API

| Method | Path | Body | Purpose |
|---|---|---|---|
| `GET` | `/api/health` | — | Status: corpus size, embedder, whether generation is enabled. |
| `POST` | `/api/upload` | multipart `files[]` | Upload 1–50 PDFs; returns per-file status. |
| `GET` | `/api/documents` | — | List ingested documents. |
| `DELETE` | `/api/documents` | — | Clear the corpus. |
| `DELETE` | `/api/documents/{id}` | — | Remove one document. |
| `POST` | `/api/search` | `{query}` | Retrieval only (no LLM). |
| `POST` | `/api/ask` | `{question}` | Retrieve + generate a cited answer. |
| `POST` | `/api/insights` | `{filename?}` | Bonus: key insights + suggested next steps. |

`/api/ask` returns `{ answer, citations[], sources[], grounded }`. The answer
contains inline `[n]` markers; each citation resolves `[n]` to `filename` + `page`,
and `sources[]` carries the full passage text so every citation is traceable.

---

## Key design decisions

- **Provider-agnostic generation via the OpenAI-compatible protocol.** `generation.py`
  talks to a chat-completions endpoint, so the free default (Groq/Llama 3.3 70B)
  can be swapped for Gemini, OpenRouter, Together, or a local Ollama purely through
  `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`. No vendor lock-in.
- **Numbered-source `[n]` citations.** Retrieved chunks are given to the model as
  `[1] file — p.X …`, and it's instructed to cite claims with the matching numbers.
  We parse those markers and map them to file + page, and always return the source
  passages, so answers are traceable. (A proprietary API with a native citation
  feature would give exact character spans; this pattern is provider-independent and
  works with any free model.)
- **In-memory NumPy vector store.** For 1–50 PDFs (a few thousand chunks) a
  brute-force cosine scan is sub-millisecond and needs zero infrastructure. It's
  persisted to `data/` so the corpus survives restarts. A real vector DB would be
  premature complexity at this scale.
- **Retrieve-then-rerank.** A fast bi-encoder recalls 12 candidates; a
  cross-encoder reranks to the best 6. The cross-encoder is far more precise
  because it reads the (query, chunk) pair jointly — a cheap, large accuracy win.
- **Pluggable, gracefully-degrading embeddings.** Default is local
  `sentence-transformers` (accurate, no API key, offline after first download).
  If it isn't installed, the app **auto-falls-back** to a pure-NumPy hashing
  embedder so nothing hard-fails — you just get keyword-level retrieval until you
  install the ML stack.
- **Everything is configurable via env** (chunk size, top-k, model, provider),
  so the same code runs as a light demo or an accuracy-tuned deployment.

## The required tradeoff: **accuracy over latency**

For a document Q&A tool, a wrong or uncited answer is worse than useless — it's
misleading. Users will wait a few seconds for a correct, attributable answer.
So I spent the budget on accuracy:

- **Overlapping chunks** so answers that straddle a boundary aren't split.
- **Two-stage retrieval** (dense recall → cross-encoder rerank) for precision.
- **A capable free model** (Llama 3.3 70B on Groq by default) at **low temperature**
  for faithful, deterministic answers.
- **A strict, grounded prompt**: answer *only* from the numbered sources, cite each
  claim, and say "not found in the documents" rather than guess.
- **Citations + full source passages** so every claim is verifiable.

Where I traded away latency: the rerank model adds a pass, a 70B model is slower
than a tiny one, and I don't stream tokens. All are deliberate. (Retrieval — the
bigger accuracy lever — is independent of which LLM you plug in.)

## Tradeoffs I made

- **NumPy store, not a vector DB** → trivial to run, but linear scan and single-node
  only (fine ≤ ~50 docs, not for 10k+).
- **Cross-encoder rerank** → better precision, extra ~100–300 ms per query.
- **`[n]` citations, not native spans** → provider-independent and works with any
  free model, but no exact character span (we return the full source passage instead).
- **Character-based chunking** → simple, dependency-free, deterministic, but not
  token-exact and layout-unaware (tables/columns can be flattened by `pypdf`).
- **Local embeddings** → private and free, but the first run downloads a model and
  needs the torch stack.

## Edge cases handled

- **Empty / scanned (image-only) PDFs** — detected at ingest and flagged
  (`no extractable text`) instead of silently indexing nothing.
- **Irrelevant queries** — the grounded prompt makes the model reply "not found in
  the documents"; the UI shows a low-confidence badge when retrieval scores are weak.
- **No documents yet** — `/api/ask` returns a clear 400.
- **Missing LLM key** — retrieval still works; generation returns a clear message.
- **Duplicate uploads** — de-duplicated by content hash.
- **Non-PDF / oversized files** — skipped with a per-file reason, not a hard failure.
- **Corrupt pages** — page extraction failures are caught per page.

## What would break at scale (10k+ documents)

- **The vector store.** A brute-force NumPy scan over millions of chunks and a
  full in-memory matrix won't hold. → Move to an ANN index / vector DB
  (FAISS/HNSW, pgvector, Qdrant, etc.) with on-disk indexes and metadata filters.
- **Single-process, in-memory state.** No concurrency isolation or horizontal
  scaling. → Externalize the store; make the API stateless behind a load balancer.
- **Re-embedding on provider change** requires a full rebuild (guarded today by an
  embedder-name check). → Version embeddings and support background re-indexing.
- **Ingestion is synchronous.** 50 PDFs is fine; thousands would block the request.
  → Move parsing/embedding to a background queue with progress tracking.
- **Retrieval quality across a huge, mixed corpus** degrades without metadata
  filtering (by document/section/date) and hybrid (dense + BM25) search.

## What I'd improve with more time

- **Hybrid retrieval** (BM25 + dense) with score fusion — better on exact terms,
  IDs, and rare keywords.
- **Better PDF parsing** (`pdfplumber`/layout-aware or OCR for scanned docs) and
  table extraction.
- **Streaming answers** for perceived latency without sacrificing accuracy.
- **Evaluation harness** — a small labeled Q&A set to measure retrieval hit-rate
  and answer faithfulness, so tuning is data-driven rather than by feel.
- **Optional native-citation backend** — plug in a provider that returns exact
  cited spans when available, keeping the free `[n]` path as the default.
- **Auth + multi-user isolation** and rate limiting for a real deployment.

---

## Project layout

```
backend/
  config.py       env-driven settings
  ingestion.py    PDF -> per-page text
  chunking.py     overlapping chunks w/ page tracking
  embeddings.py   pluggable embedders (+ hashing fallback)
  vectorstore.py  in-memory cosine store + persistence
  retrieval.py    dense search + cross-encoder rerank
  generation.py   free OpenAI-compatible LLM + [n] citations
  main.py         FastAPI routes + static hosting
  schemas.py      request/response models
frontend/         plain HTML/CSS/JS UI
scripts/          sample-PDF generator + smoke test
```
