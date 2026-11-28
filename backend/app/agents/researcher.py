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
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from app.agents.common import detect_topics
from app.agents.tools import TOOL_CATALOGUE, ToolCall, build_scope, run_tool
from app.models.schemas import Evidence, ResearchTask
from app.retrieval.hybrid import Hit, retrieve
from app.services.llm import LLMError, LLMProvider, Usage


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
    evidence = [_evidence(h, f"{prefix}{i}", task, "baseline", query) for i, h in enumerate(hits, start=1)]
    return evidence, SearchInfo(latency, fy_filter, report_years or None)


def _evidence(h: Hit, eid: str, task: ResearchTask, retrieved_by: str, query: str | None) -> Evidence:
    return Evidence(
        evidence_id=eid, chunk_id=h.chunk["id"], document_id=h.chunk["document_id"],
        document_name=h.chunk["document_name"], page_number=h.chunk["page_number"], text=h.chunk["text"],
        company=h.chunk.get("company"), financial_year=h.chunk.get("financial_year"),
        section=h.chunk.get("section"), retrieval_method=h.method, score=round(h.score, 4),
        task_id=task.task_id, retrieved_by=retrieved_by, retrieval_query=query)


# ------------------------------------------------------------------ LLM-assisted research
class ChecklistItem(BaseModel):
    item: str = Field(max_length=120)          # one thing the task needs
    found: bool                                # is it stated in the passages shown?


class ResearchStep(BaseModel):
    """What the LLM may decide after looking at the evidence so far. The model lists what
    the task needs and whether each item is present; the verdict is derived from that
    checklist in Python (a bare yes/no judgement proved too lenient for a 4B model)."""
    checklist: list[ChecklistItem] = Field(default_factory=list, max_length=5)
    assessment: Literal["sufficient", "missing"] = "missing"
    missing: str = Field(default="", max_length=240)
    actions: list[ToolCall] = Field(default_factory=list, max_length=3)

    def verdict(self) -> str:
        if self.checklist:
            return "missing" if any(not c.found for c in self.checklist) else "sufficient"
        return self.assessment


RESEARCHER_SYSTEM = """You are a research agent gathering evidence for ONE research task.
1. checklist: split the task into 2-5 concrete items it needs (e.g. each metric, risk or plan named
   in the task query). For each, found=true ONLY if a passage shown actually states it.
2. If any item is not found: put the missing items in "missing" and request up to 3 tool calls
   that could find them (short, specific queries).
3. If every item is found: no actions.
Only use the tools listed. Do not answer the research question yourself."""


def _snippets(evidence: list[Evidence], limit: int = 6, chars: int = 600) -> str:
    # long enough that a stated fact is not cut off (220 chars caused false "not found")
    out = []
    for e in evidence[:limit]:
        text = " ".join(e.text.split())[:chars]
        out.append(f'<evidence id="{e.evidence_id}" doc="{e.document_name}" page="{e.page_number}">{text}</evidence>')
    return "\n".join(out) or "(no passages found)"


def research_llm(llm: LLMProvider, usage: Usage | None, task: ResearchTask, top_k: int, method: str,
                 document_ids=None, report_years=None, retry: bool = False, original_query: str = "",
                 companies: list[str] | None = None, allowed_companies: list[str] | None = None,
                 max_rounds: int = 1, extra: int = 4) -> tuple[list[Evidence], SearchInfo, list[dict]]:
    """Deterministic baseline retrieval first (so LLM mode never retrieves less), then up to
    `max_rounds` rounds in which the LLM inspects the evidence and requests tool calls that
    Python validates and executes. Returns (evidence, search info, trace)."""
    evidence, info = research(task, top_k, method, document_ids, report_years, retry, original_query, companies)
    if max_rounds <= 0:
        return evidence, info, []
    scope = build_scope(task.company, allowed_companies or companies or [], document_ids, report_years, top_k)
    seen = {e.chunk_id for e in evidence}
    cap = top_k + extra
    prefix = f"{task.task_id}{'r' if retry else ''}."
    trace: list[dict] = []
    docs = sorted({d["name"] for d in scope.documents.values()})
    for rnd in range(1, max_rounds + 1):
        user = (f"Task {task.task_id}: {task.topic} — company: {task.company or 'any in scope'}\n"
                f"Task query: {task.query}\n"
                + (f"Target financial years: {task.financial_years}\n" if task.financial_years else "")
                + f"Expected evidence: {task.evidence_types or ['narrative']}\n"
                f"Documents in scope: {docs}\n\n{TOOL_CATALOGUE}\n\nPassages so far:\n{_snippets(evidence)}")
        try:
            step = ResearchStep.model_validate(llm.complete_json(RESEARCHER_SYSTEM, user, usage,
                                                                 schema=ResearchStep.model_json_schema()))
        except (LLMError, ValidationError) as exc:
            trace.append({"round": rnd, "error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}",
                          "actions": []})
            break
        verdict = step.verdict()
        missing = step.missing.strip()
        missing = "" if missing in ("[]", "none", "None") else missing
        rec = {"round": rnd, "assessment": verdict, "missing": missing, "actions": [],
               "checklist": [c.model_dump() for c in step.checklist]}
        trace.append(rec)
        if verdict == "sufficient" or not step.actions:
            break
        for call in step.actions[:3]:
            res = run_tool(call, scope)
            added = 0
            for h in res.hits:
                if len(evidence) >= cap:
                    break
                if h.chunk["id"] in seen:
                    continue
                seen.add(h.chunk["id"])
                evidence.append(_evidence(h, f"{prefix}{len(evidence) + 1}", task, call.label(), call.query))
                added += 1
            rec["actions"].append({"call": call.label(), "tool": call.tool, "proposed_by": "llm",
                                   "executed_by": "python", "status": res.status, "error": res.error,
                                   "hits": len(res.hits), "new_passages": added,
                                   "latency_ms": round(res.latency_ms, 1)})
        if len(evidence) >= cap:
            break
    return evidence, info, trace
