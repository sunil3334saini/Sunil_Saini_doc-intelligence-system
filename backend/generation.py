"""Answer generation with a free, OpenAI-compatible LLM (Groq by default).

We optimize for ACCURACY. Because free open models don't expose a native
citation feature (unlike some proprietary APIs), we use the standard RAG
citation pattern instead:

  * Retrieved chunks are presented to the model as numbered sources: [1], [2], …
  * A strict system prompt tells the model to answer ONLY from those sources,
    to cite each claim inline with the matching bracketed number, and to say
    "not found in the documents" rather than use outside knowledge.
  * We parse the [n] markers out of the answer and map each back to its chunk's
    filename + page. The exact source text is always returned in `sources`, so
    every citation is fully traceable to the passage it came from.

Provider is chosen entirely by env (LLM_BASE_URL / LLM_MODEL / LLM_API_KEY) via
the OpenAI-compatible protocol — see config.py.
"""
from __future__ import annotations

import re

from .config import settings

_SYSTEM = (
    "You are a meticulous document analyst. Answer the user's question using ONLY "
    "the numbered sources provided. Follow these rules:\n"
    "1. Ground every factual statement in the sources and cite it inline with the "
    "matching bracketed source number(s), e.g. [1] or [2, 3].\n"
    "2. If the sources do not contain the answer, reply that you could not find it "
    "in the provided documents — do NOT use outside knowledge and do NOT guess.\n"
    "3. Be concise and lead with the direct answer, then supporting detail.\n"
    "4. If the sources conflict, say so and present both."
)

_INSIGHTS_SYSTEM = (
    "You are a document analyst. Based ONLY on the numbered source excerpts, produce:\n"
    "1. **Key insights** — 3 to 6 of the most important, non-obvious takeaways.\n"
    "2. **Suggested next steps** — 3 to 5 concrete actions or follow-up questions "
    "the reader could pursue.\n"
    "Use markdown headings and bullet points. Cite claims inline with the matching "
    "bracketed source number(s), e.g. [1] or [2, 3]."
)

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class GenerationUnavailable(RuntimeError):
    """Raised when no LLM API key is configured."""


def _client():
    if not settings.llm_api_key:
        raise GenerationUnavailable(
            "No LLM API key set. Retrieval/search works without it, but answer "
            "generation needs a free key — set LLM_API_KEY (default provider: Groq)."
        )
    from openai import OpenAI

    return OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)


def _format_sources(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(f'[{i}] {c["filename"]} — p.{c["page"]}\n{c["text"]}')
    return "\n\n".join(parts)


def _extract_citations(answer: str, chunks: list[dict]) -> list[dict]:
    citations: list[dict] = []
    seen: set[int] = set()
    for match in _CITE.finditer(answer):
        for num in re.split(r"\s*,\s*", match.group(1)):
            idx = int(num) - 1
            if 0 <= idx < len(chunks) and idx not in seen:
                seen.add(idx)
                c = chunks[idx]
                citations.append(
                    {
                        "filename": c["filename"],
                        "page": c["page"],
                        "chunk_id": c["chunk_id"],
                        "cited_text": "",  # [n]-style references don't carry an exact span
                        "score": float(c.get("score", 0.0)),
                    }
                )
    return citations


def _complete(system: str, user: str) -> str:
    client = _client()
    resp = client.chat.completions.create(
        model=settings.llm_model,
        temperature=0.2,  # low temperature for faithful, deterministic answers
        max_tokens=settings.max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def answer_question(question: str, chunks: list[dict]) -> tuple[str, list[dict]]:
    user = f"Sources:\n\n{_format_sources(chunks)}\n\nQuestion: {question}"
    answer = _complete(_SYSTEM, user)
    return answer, _extract_citations(answer, chunks)


def generate_insights(chunks: list[dict]) -> tuple[str, list[dict]]:
    user = (
        f"Document excerpts:\n\n{_format_sources(chunks)}\n\n"
        "Produce key insights and suggested next steps based only on these excerpts."
    )
    answer = _complete(_INSIGHTS_SYSTEM, user)
    return answer, _extract_citations(answer, chunks)
