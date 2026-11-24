"""Agent 2 — Research / Retrieval.

Runs one research task: hybrid retrieval with metadata filters, returning
structured, citable evidence. Several instances run in parallel (LangGraph Send).
"""
from __future__ import annotations

from app.models.schemas import Evidence, ResearchTask
from app.retrieval.hybrid import retrieve


def research(task: ResearchTask, top_k: int, method: str, document_ids=None, years=None,
             retry: bool = False, original_query: str = "",
             companies: list[str] | None = None) -> tuple[list[Evidence], float]:
    """On a retry the agent widens the search: original question appended,
    double top-k, and no year filter."""
    query = f"{task.query} {original_query}".strip() if retry else task.query
    k = top_k * 2 if retry else top_k
    hits, latency = retrieve(
        query, k, method,
        document_ids=document_ids,
        companies=[task.company] if task.company else (companies or None),
        years=None if retry else (years or None),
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
    return evidence, latency
