"""Application settings, loaded from environment variables (or a .env file).

Nothing secret is hardcoded. With no LLM_PROVIDER configured the app runs in
"extractive" mode: every agent still runs, but analysis/verification use
deterministic, non-LLM methods and the UI labels this clearly.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_DIR / ".env", extra="ignore")

    # --- storage ---
    data_dir: Path = BACKEND_DIR / "data"
    qdrant_url: str | None = None          # e.g. http://localhost:6333 ; unset = embedded local Qdrant
    qdrant_collection: str = "consultrag_chunks"

    # --- models ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    # --- LLM provider: "anthropic" | "openai" | "" (extractive mode) ---
    llm_provider: str = ""
    llm_model: str = ""
    llm_api_key: str = ""
    llm_base_url: str = ""                 # optional override (OpenAI-compatible servers)
    llm_timeout_s: float = 60.0
    llm_max_tokens: int = 2000

    # --- ingestion ---
    max_upload_mb: int = 25
    chunk_size_words: int = 180
    chunk_overlap_words: int = 40

    # --- retrieval / agents ---
    default_top_k: int = 6
    candidate_pool: int = 30               # per-retriever candidates before fusion/rerank
    rrf_k: int = 60
    max_verification_retries: int = 1
    verifier_support_threshold: float = 0.35
    research_timeout_s: float = 300.0

    cors_origins: str = "http://localhost:3000"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "consultrag.db"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_provider and self.llm_api_key and self.llm_model)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.upload_dir.mkdir(parents=True, exist_ok=True)
    return s
