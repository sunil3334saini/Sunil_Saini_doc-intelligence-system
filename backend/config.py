"""Central configuration, loaded from environment variables (.env supported).

Everything is tunable via env vars so the same code can run in a fully local,
zero-API-key retrieval mode or with hosted embeddings + LLM generation.
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional
    pass


def _get_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    # --- Generation (free LLM via an OpenAI-compatible API) ---
    # Default provider is Groq (free API key, no credit card): it serves open
    # models like Llama 3.3 70B over the OpenAI chat-completions protocol. Because
    # we only depend on that protocol, you can repoint at any compatible endpoint
    # (Google Gemini, OpenRouter, Together, a local Ollama, ...) by changing
    # LLM_BASE_URL / LLM_MODEL / LLM_API_KEY — no code changes.
    llm_api_key: str | None = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    llm_model: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    max_tokens: int = int(os.getenv("MAX_TOKENS", "1024"))

    # --- Embeddings ---
    # "local"  -> sentence-transformers (recommended; no API key)
    # "hash"   -> pure-numpy hashing embedder (zero extra deps, lower quality)
    # "voyage" -> Voyage AI  (needs VOYAGE_API_KEY)
    # "openai" -> OpenAI     (needs OPENAI_API_KEY)
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "local").lower()
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    voyage_api_key: str | None = os.getenv("VOYAGE_API_KEY")
    voyage_model: str = os.getenv("VOYAGE_MODEL", "voyage-3")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    # --- Chunking (accuracy-tuned: generous chunks with overlap) ---
    chunk_size_chars: int = int(os.getenv("CHUNK_SIZE_CHARS", "1800"))
    chunk_overlap_chars: int = int(os.getenv("CHUNK_OVERLAP_CHARS", "250"))

    # --- Retrieval ---
    top_k: int = int(os.getenv("TOP_K", "12"))          # dense candidates
    top_n: int = int(os.getenv("TOP_N", "6"))           # passed to the LLM
    use_reranker: bool = _get_bool("USE_RERANKER", True)
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    # Below this best-cosine score we warn the model the context may be irrelevant.
    relevance_threshold: float = float(os.getenv("RELEVANCE_THRESHOLD", "0.2"))

    # --- Limits ---
    max_files: int = int(os.getenv("MAX_FILES", "50"))
    max_file_mb: int = int(os.getenv("MAX_FILE_MB", "40"))

    # --- Storage ---
    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))

    def has_generation(self) -> bool:
        return bool(self.llm_api_key)


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)
