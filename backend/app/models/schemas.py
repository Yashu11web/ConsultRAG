"""Typed contracts between agents and for the API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------- retrieval
class Evidence(BaseModel):
    evidence_id: str                      # e.g. "E3" — stable within one run
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    text: str
    company: str | None = None
    financial_year: str | None = None
    section: str | None = None
    retrieval_method: str                 # dense | bm25 | hybrid_rrf | hybrid_rrf+rerank
    score: float
    task_id: str | None = None


# ---------------------------------------------------------------- planner
class ResearchTask(BaseModel):
    task_id: str
    query: str
    topic: str
    company: str | None = None
    financial_year: str | None = None


class ResearchPlan(BaseModel):
    companies: list[str] = Field(default_factory=list)
    financial_years: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    is_comparison: bool = False
    tasks: list[ResearchTask]


# ---------------------------------------------------------------- analyst
class Metric(BaseModel):
    company: str | None
    metric: str
    financial_year: str
    value: float
    unit: str = ""
    evidence_id: str


class Claim(BaseModel):
    claim_id: str
    text: str
    kind: Literal["fact", "computed", "interpretation"]
    topic: str
    company: str | None = None
    task_id: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    # For computed claims: {"op": "growth_pct", "from": x, "to": y, "result": r}
    calc: dict | None = None


class Analysis(BaseModel):
    claims: list[Claim]
    metrics: list[Metric] = Field(default_factory=list)


# ---------------------------------------------------------------- verifier
class ClaimCheck(BaseModel):
    claim_id: str
    supported: bool
    method: str                           # which check decided it
    score: float | None = None
    reason: str


class Verification(BaseModel):
    verdict: Literal["PASS", "FAIL"]
    checked: int
    supported: int
    flagged: int
    checks: list[ClaimCheck]
    retry_task_ids: list[str] = Field(default_factory=list)
    attempt: int = 0


# ---------------------------------------------------------------- API
class ResearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    document_ids: list[str] | None = None
    companies: list[str] | None = None
    financial_years: list[str] | None = None
    top_k: int = Field(default=6, ge=1, le=30)
    retrieval: Literal["dense", "bm25", "hybrid", "hybrid_rerank"] = "hybrid_rerank"


class DocumentMetaUpdate(BaseModel):
    company: str | None = None
    financial_year: str | None = None
