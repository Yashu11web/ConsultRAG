"""Agent 2 — Research / Retrieval.

Runs one research task: hybrid retrieval with metadata filters, returning
structured, citable evidence. Several instances run in parallel (LangGraph Send).

Year handling — two different things, never conflated:
  report_years     document-level: the year an annual report reports on (user filter,
                   always applied, including on retries)
  task.financial_years   figure-level target years. For financial tasks the agent keeps only
                   chunks that MENTION one of those years; for qualitative topics (risks,
                   strategy…) years are added to the query text instead, because narrative
                   passages rarely state a year. A mention does not guarantee the figure is
                   there — the analyst filters extracted metrics by year and reports gaps.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.agents.common import detect_topics
from app.models.schemas import Evidence, ResearchTask
from app.retrieval.hybrid import retrieve


@dataclass
class SearchInfo:
    latency_ms: float
    fiscal_year_filter: list[str] | None
    report_year_filter: list[str] | None


def is_financial(task: ResearchTask) -> bool:
    return task.topic == "financial performance" or "financial performance" in detect_topics(task.topic)


def research(task: ResearchTask, top_k: int, method: str, document_ids=None, report_years=None,
             retry: bool = False, original_query: str = "",
             companies: list[str] | None = None) -> tuple[list[Evidence], SearchInfo]:
    """On a retry the agent widens the search: original question appended, double
    top-k, and the fiscal-year chunk filter dropped (the report-year filter is kept —
    it is the user's explicit document scope)."""
    query = f"{task.query} {original_query}".strip() if retry else task.query
    fy_filter = None
    if task.financial_years:
        if is_financial(task) and not retry:
            fy_filter = task.financial_years
        else:
            query = f"{query} {' '.join(task.financial_years)}"
    k = top_k * 2 if retry else top_k
    hits, latency = retrieve(
        query, k, method,
        document_ids=document_ids,
        companies=[task.company] if task.company else (companies or None),
        report_years=report_years or None,
        fiscal_years=fy_filter,
    )
    prefix = f"{task.task_id}{'r' if retry else ''}."
    evidence = [
        Evidence(
            evidence_id=f"{prefix}{i}",
            chunk_id=h.chunk["id"],
            document_id=h.chunk["document_id"],
            document_name=h.chunk["document_name"],
            page_number=h.chunk["page_number"],
            text=h.chunk["text"],
            company=h.chunk.get("company"),
            financial_year=h.chunk.get("financial_year"),
            section=h.chunk.get("section"),
            retrieval_method=h.method,
            score=round(h.score, 4),
            task_id=task.task_id,
        )
        for i, h in enumerate(hits, start=1)
    ]
    return evidence, SearchInfo(latency, fy_filter, report_years or None)
