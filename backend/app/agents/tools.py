"""Controlled retrieval tools for the LLM-assisted researcher.

The LLM never executes anything itself. It *proposes* tool calls as JSON
(`ToolCall`); this module validates each proposal and, if valid, runs a plain
Python retrieval function over the existing Qdrant + BM25 indexes.

Safety properties
  * fixed tool catalogue — no SQL, no filesystem, no arbitrary code
  * strict argument validation (lengths, k ≤ MAX_K, canonical years, known documents)
  * the task's scope is always enforced: company, user-selected documents and
    report years cannot be widened by the model
  * every call is recorded with its outcome (executed / rejected + reason)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from app.agents.common import normalize_fy
from app.database import db
from app.retrieval.hybrid import Hit, retrieve

MAX_K = 10
MIN_K = 3
TOOL_NAMES = ("dense_search", "bm25_search", "hybrid_search", "search_by_company",
              "search_by_financial_year", "retrieve_document_page")

TOOL_CATALOGUE = """Tools (all searches stay inside this task's company/document scope):
- hybrid_search(query, k, rerank=true): keyword + vector search, optionally cross-encoder reranked. Best default.
- dense_search(query, k): vector (semantic) search only.
- bm25_search(query, k): keyword search only — good for exact terms, metric names, numbers.
- search_by_company(company, query, k): hybrid search restricted to one library company.
- search_by_financial_year(years, query, k): hybrid search over passages that mention these years, e.g. ["FY2024"].
- retrieve_document_page(document, page): all text of one page of a document in scope (use a document name shown in the evidence)."""


class ToolCall(BaseModel):
    """One proposed action. Flat on purpose: small models fill flat objects reliably."""
    tool: Literal["dense_search", "bm25_search", "hybrid_search", "search_by_company",
                  "search_by_financial_year", "retrieve_document_page"]
    query: str | None = Field(default=None, max_length=300)
    k: int | None = Field(default=None, ge=1, le=MAX_K)
    rerank: bool | None = None
    company: str | None = Field(default=None, max_length=120)
    years: list[str] | None = Field(default=None, max_length=6)
    document: str | None = Field(default=None, max_length=200)
    page: int | None = Field(default=None, ge=1, le=10000)

    def label(self) -> str:
        parts = [f"{k}={v!r}" for k, v in self.model_dump(exclude={"tool"}).items() if v not in (None, [])]
        return f"{self.tool}({', '.join(parts)})"


@dataclass
class ToolScope:
    company: str | None                      # task company (None = all companies allowed by the run)
    allowed_companies: list[str]             # companies the run may touch
    document_ids: list[str] | None           # user document filter
    report_years: list[str] | None           # user report-year filter
    documents: dict[str, dict] = field(default_factory=dict)   # name/id -> {"id","name","pages"} in scope
    default_k: int = 6


@dataclass
class ToolResult:
    call: ToolCall
    status: Literal["executed", "rejected"]
    hits: list[Hit] = field(default_factory=list)
    error: str | None = None
    latency_ms: float = 0.0


def build_scope(company: str | None, allowed_companies: list[str], document_ids, report_years,
                default_k: int) -> ToolScope:
    rows = db.rows("SELECT id, name, company, financial_year, pages FROM documents WHERE status='indexed'")
    docs = {}
    for r in rows:
        if document_ids and r["id"] not in document_ids:
            continue
        if report_years and r["financial_year"] not in report_years:
            continue
        if company and r["company"] != company:
            continue
        if not company and allowed_companies and r["company"] and r["company"] not in allowed_companies:
            continue
        info = {"id": r["id"], "name": r["name"], "pages": r["pages"]}
        docs[r["id"]] = docs[r["name"].lower()] = info
    return ToolScope(company, allowed_companies, document_ids, report_years, docs, default_k)


def _reject(call: ToolCall, reason: str) -> ToolResult:
    return ToolResult(call, "rejected", error=reason)


def run_tool(call: ToolCall, scope: ToolScope) -> ToolResult:
    """Validate a proposed call against the scope, then execute it in Python."""
    import time
    k = min(max(call.k or scope.default_k, MIN_K), MAX_K)      # small models ask for k=1 too often
    companies = [scope.company] if scope.company else (scope.allowed_companies or None)
    common = {"document_ids": scope.document_ids, "report_years": scope.report_years}
    t0 = time.perf_counter()

    if call.tool == "retrieve_document_page":
        if not call.document or not call.page:
            return _reject(call, "document and page are required")
        doc = scope.documents.get(call.document.strip().lower()) or scope.documents.get(call.document.strip())
        if doc is None:
            return _reject(call, f"document '{call.document}' is not in this task's scope")
        if call.page > (doc["pages"] or 0):
            return _reject(call, f"page {call.page} out of range (document has {doc['pages']} pages)")
        rows = db.rows("SELECT c.*, d.name AS document_name FROM chunks c JOIN documents d ON d.id=c.document_id "
                       "WHERE c.document_id=? AND c.page_number=? ORDER BY c.id", (doc["id"], call.page))
        hits = []
        for r in rows:
            r["fiscal_years"] = [y for y in (r.get("fiscal_years") or "").split(",") if y]
            hits.append(Hit(r, 1.0, "page_lookup"))
        return ToolResult(call, "executed", hits[:MAX_K], latency_ms=(time.perf_counter() - t0) * 1000)

    query = (call.query or "").strip()
    if len(query) < 2:
        return _reject(call, "query is required")

    if call.tool == "search_by_company":
        from app.agents.planner import resolve_company
        # in a company-scoped task the task's company is the only valid target, so it is the default
        name = call.company or scope.company
        target = resolve_company(name, scope.allowed_companies) if name else None
        if target is None:
            return _reject(call, f"company '{call.company}' is not in the library scope")
        if scope.company and target != scope.company:
            return _reject(call, f"this task is restricted to {scope.company}")
        hits, ms = retrieve(query, k, "hybrid_rerank", companies=[target], **common)
        return ToolResult(call, "executed", hits, latency_ms=ms)

    if call.tool == "search_by_financial_year":
        years = [y for y in (normalize_fy(str(v)) for v in (call.years or [])) if y]
        if not years or len(years) != len(call.years or []):
            return _reject(call, f"years must be fiscal years such as FY2024 (got {call.years})")
        hits, ms = retrieve(query, k, "hybrid_rerank", companies=companies, fiscal_years=years, **common)
        return ToolResult(call, "executed", hits, latency_ms=ms)

    method = {"dense_search": "dense", "bm25_search": "bm25",
              "hybrid_search": "hybrid" if call.rerank is False else "hybrid_rerank"}[call.tool]
    hits, ms = retrieve(query, k, method, companies=companies, **common)
    return ToolResult(call, "executed", hits, latency_ms=ms)
