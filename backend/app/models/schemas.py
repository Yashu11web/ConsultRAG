"""Typed contracts between agents and for the API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.agents.common import normalize_fy_list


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
    retrieval_method: str                 # dense | bm25 | hybrid_rrf | hybrid_rrf+rerank | page_lookup
    score: float
    task_id: str | None = None
    retrieved_by: str | None = None       # "baseline" (deterministic) or the LLM-requested tool call
    retrieval_query: str | None = None


# ---------------------------------------------------------------- planner
class ResearchTask(BaseModel):
    task_id: str
    query: str
    topic: str
    company: str | None = None
    # Target fiscal years of the figures this task looks for (canonical "FY2024").
    # Used as a chunk-level "mentions this year" filter for financial tasks.
    financial_years: list[str] = Field(default_factory=list)
    evidence_types: list[str] = Field(default_factory=list)   # e.g. financial_metrics, risk_factors
    documents: list[str] = Field(default_factory=list)        # documents in scope for this task (names)
    filters: dict = Field(default_factory=dict)               # metadata filters the researcher will apply


class SkippedTask(BaseModel):
    company: str | None
    topic: str
    reason: str


class ResearchPlan(BaseModel):
    objective: str = ""
    query_type: Literal["factual", "comparative", "analytical"] = "factual"
    planner_source: Literal["llm", "rule", "rule_fallback"] = "rule"   # who produced the plan
    planner_note: str = ""                                              # e.g. why the LLM plan was rejected
    companies: list[str] = Field(default_factory=list)
    financial_years: list[str] = Field(default_factory=list)   # figure-level target years
    year_source: Literal["user", "query", "none"] = "none"
    report_years: list[str] = Field(default_factory=list)      # document-level reporting-year filter
    topics: list[str] = Field(default_factory=list)
    is_comparison: bool = False
    tasks: list[ResearchTask]
    skipped_tasks: list[SkippedTask] = Field(default_factory=list)
    unresolved_companies: list[str] = Field(default_factory=list)
    task_limit: int | None = None


# ---------------------------------------------------------------- analyst
class Metric(BaseModel):
    company: str | None
    metric: str
    financial_year: str
    value: float
    unit: str = ""                         # unit text as written, e.g. "USD million", "%", "MW"
    evidence_id: str
    # structured unit information (filled by app.agents.financials.parse_unit)
    unit_kind: Literal["currency", "percent", "quantity", "unknown"] = "unknown"
    currency: str | None = None            # ISO-like code: USD, INR, EUR, GBP …
    scale: str | None = None               # thousand | lakh | million | crore | billion
    basis: Literal["consolidated", "standalone"] | None = None
    document_id: str | None = None
    document_name: str | None = None
    page_number: int | None = None


class DataIssue(BaseModel):
    """Missing, conflicting or non-comparable financial evidence, reported to the reader."""
    kind: Literal["missing_year", "no_figures", "conflict", "incompatible_units", "not_comparable",
                  "no_evidence", "skipped_task", "unknown_company"]
    company: str | None = None
    metric: str | None = None
    financial_year: str | None = None
    detail: str
    evidence_ids: list[str] = Field(default_factory=list)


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
    origin: Literal["rule", "llm"] = "rule"     # rule = deterministic code; llm = written by the model


class Analysis(BaseModel):
    claims: list[Claim]
    metrics: list[Metric] = Field(default_factory=list)
    issues: list[DataIssue] = Field(default_factory=list)
    source: Literal["rule", "llm", "rule_fallback"] = "rule"
    note: str = ""


# ---------------------------------------------------------------- verifier
class ClaimCheck(BaseModel):
    claim_id: str
    supported: bool
    method: str                           # which check decided it
    score: float | None = None
    reason: str
    llm_verdict: Literal["supported", "unsupported", "insufficient"] | None = None   # LLM critique, if run
    llm_reason: str | None = None


class Verification(BaseModel):
    verdict: Literal["PASS", "FAIL"]
    checked: int
    supported: int
    flagged: int
    checks: list[ClaimCheck]
    retry_task_ids: list[str] = Field(default_factory=list)
    attempt: int = 0
    llm_critique: dict | None = None      # {"status": ok|failed|skipped, "checked": n, "downgraded": n, "note": str}


# ---------------------------------------------------------------- API
class ResearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    document_ids: list[str] | None = None
    companies: list[str] | None = None
    financial_years: list[str] | None = None   # figure years to analyse, e.g. ["FY2024", "2023-24"]
    report_years: list[str] | None = None      # restrict to documents whose reporting year is listed
    top_k: int = Field(default=6, ge=1, le=30)
    retrieval: Literal["dense", "bm25", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    # Execution mode for this run; None = server default (LLM mode when a provider is configured)
    mode: Literal["deterministic", "llm"] | None = None

    @field_validator("financial_years", "report_years")
    @classmethod
    def _canonical_years(cls, v):
        """'2024', 'FY24', '2023-24' → 'FY2024'; unparseable values are a 422, not silently ignored."""
        return normalize_fy_list(v) or None if v else None


class DocumentMetaUpdate(BaseModel):
    company: str | None = None
    financial_year: str | None = None          # the document's REPORTING year (e.g. FY2025 annual report)


# ---------------------------------------------------------------- LLM output contracts
# Small, bounded schemas: they are sent to Ollama as JSON Schema (`format`) so a local
# model's decoding is constrained, then validated again here.
EVIDENCE_TYPES = Literal["financial_metrics", "narrative", "risk_factors", "strategy", "operations",
                         "market_context"]


class LLMPlanTask(BaseModel):
    company: str | None = None
    topic: str = Field(max_length=60)
    query: str = Field(max_length=300)
    evidence_types: list[EVIDENCE_TYPES] = Field(default_factory=list, max_length=3)


class LLMPlan(BaseModel):
    objective: str = Field(max_length=300)
    query_type: Literal["factual", "comparative", "analytical"]
    # Generous sanity bounds only — the real, configurable limit is MAX_RESEARCH_TASKS,
    # applied later with skipped tasks reported (a tight bound here would silently cap plans).
    companies: list[str] = Field(default_factory=list, max_length=50)
    financial_years: list[str] = Field(default_factory=list, max_length=20)
    topics: list[str] = Field(default_factory=list, max_length=50)
    tasks: list[LLMPlanTask] = Field(min_length=1, max_length=100)


class LLMMetric(BaseModel):
    company: str | None = None
    metric: str = Field(max_length=80)
    financial_year: str = Field(max_length=20)
    value: float
    unit: str = Field(default="", max_length=40)
    basis: Literal["consolidated", "standalone"] | None = None
    evidence_id: str = Field(max_length=20)


class LLMFinding(BaseModel):
    kind: Literal["fact", "interpretation"]
    topic: str = Field(max_length=60)
    company: str | None = None
    text: str = Field(max_length=400)
    evidence_ids: list[str] = Field(min_length=1, max_length=4)


class LLMAnalysis(BaseModel):
    metrics: list[LLMMetric] = Field(default_factory=list, max_length=20)
    findings: list[LLMFinding] = Field(default_factory=list, max_length=16)


class LLMCritiqueItem(BaseModel):
    claim_id: str = Field(max_length=12)
    verdict: Literal["supported", "unsupported", "insufficient"]
    reason: str = Field(default="", max_length=200)


class LLMCritique(BaseModel):
    results: list[LLMCritiqueItem] = Field(default_factory=list, max_length=60)


class LLMSection(BaseModel):
    text: str = Field(max_length=1500)
    claim_ids: list[str] = Field(default_factory=list, max_length=12)


class LLMCompanySection(LLMSection):
    company: str = Field(max_length=120)


class LLMReport(BaseModel):
    executive_summary: LLMSection
    company_comparison: list[LLMCompanySection] = Field(min_length=1, max_length=12)
    revenue_profitability: LLMSection
    risk_analysis: LLMSection
    growth_strategies: LLMSection | None = None
    key_insights: list[LLMSection] = Field(default_factory=list, max_length=6)
    recommendations: list[LLMSection] = Field(default_factory=list, max_length=6)
