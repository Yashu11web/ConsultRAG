"""Application settings, loaded from environment variables (or a .env file).

Nothing secret is hardcoded. Two execution modes:
  deterministic  rule-based agents, no model calls (called "extractive" before v1.1)
  llm            agents call the configured LLM; deterministic checks still run
With no LLM_PROVIDER only deterministic mode is available. With a provider, LLM mode
is the default and each research request may still choose deterministic mode.

LLM providers:
  ollama              needs LLM_MODEL; no API key (local server, LLM_BASE_URL optional)
  anthropic / openai  need LLM_MODEL and LLM_API_KEY
An unsupported or incomplete provider configuration is a startup error — it never
silently falls back to extractive mode.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent

LOCAL_LLM_PROVIDERS = ("ollama",)                  # no API key
HOSTED_LLM_PROVIDERS = ("anthropic", "openai")      # API key required
SUPPORTED_LLM_PROVIDERS = LOCAL_LLM_PROVIDERS + HOSTED_LLM_PROVIDERS


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_DIR / ".env", extra="ignore")

    # --- storage ---
    data_dir: Path = BACKEND_DIR / "data"
    qdrant_url: str | None = None          # e.g. http://localhost:6333 ; unset = embedded local Qdrant
    qdrant_collection: str = "consultrag_chunks"

    # --- models ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    # --- LLM provider: "ollama" | "anthropic" | "openai" | "" (extractive mode) ---
    llm_provider: str = ""
    llm_model: str = ""
    llm_api_key: str = ""                  # anthropic/openai only; ignored for ollama
    llm_base_url: str = ""                 # optional; ollama default http://localhost:11434
    llm_timeout_s: float = 60.0
    llm_max_tokens: int = 2000
    # Ollama tuning (ignored by hosted providers)
    llm_num_ctx: int = 8192                # context window; Ollama's small default silently truncates prompts
    llm_temperature: float = 0.2
    llm_think: bool = False                # reasoning models (qwen3): False = no hidden thinking tokens, ~9x faster
    # Local inference is CPU/RAM bound: at most this many LLM calls run at once (others wait).
    max_concurrent_llm_calls: int = 1

    # --- ingestion ---
    max_upload_mb: int = 25
    chunk_size_words: int = 180
    chunk_overlap_words: int = 40

    # --- retrieval / agents ---
    default_top_k: int = 6
    candidate_pool: int = 30               # per-retriever candidates before fusion/rerank
    rrf_k: int = 60
    max_research_tasks: int = 24           # planner cap; tasks beyond it are reported as skipped, never dropped silently
    max_parallel_researchers: int = 4      # batch size = max researchers running at once
    max_verification_retries: int = 1
    analyst_evidence_per_task: int = 5     # LLM analyst prompt: passages per task
    analyst_evidence_chars: int = 700      # ... and characters per passage (bounded local context)
    verifier_llm_scope: str = "llm_claims"  # LLM critique on: "llm_claims" (default) | "all" claims
    researcher_llm_rounds: int = 1         # LLM mode: evidence-review rounds per task (0 = baseline retrieval only)
    researcher_extra_passages: int = 4     # max passages LLM-requested tools may add beyond top-k
    verifier_support_threshold: float = 0.35
    research_timeout_s: float = 1800.0     # ceiling per run; local-LLM runs take minutes on a laptop CPU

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

    @field_validator("llm_provider")
    @classmethod
    def _normalise_provider(cls, v: str) -> str:
        return (v or "").strip().lower()

    @model_validator(mode="after")
    def _check_llm_config(self):
        p = self.llm_provider
        if not p:
            return self                                    # extractive mode
        if p not in SUPPORTED_LLM_PROVIDERS:
            raise ValueError(f"Unsupported LLM_PROVIDER '{p}'. Use one of: {', '.join(SUPPORTED_LLM_PROVIDERS)} "
                             "— or leave it empty for extractive mode.")
        if not self.llm_model.strip():
            raise ValueError(f"LLM_PROVIDER={p} requires LLM_MODEL (e.g. qwen3:4b for ollama).")
        if p in HOSTED_LLM_PROVIDERS and not self.llm_api_key:
            raise ValueError(f"LLM_PROVIDER={p} requires LLM_API_KEY. For a local model without a key use "
                             "LLM_PROVIDER=ollama.")
        return self

    @property
    def llm_enabled(self) -> bool:
        p = self.llm_provider
        if p in LOCAL_LLM_PROVIDERS:
            return bool(self.llm_model)                    # no key needed
        if p in HOSTED_LLM_PROVIDERS:
            return bool(self.llm_model and self.llm_api_key)
        return False


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.upload_dir.mkdir(parents=True, exist_ok=True)
    return s
