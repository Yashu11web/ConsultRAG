"""Phase 3 — controlled retrieval tools and the LLM-assisted researcher (scripted LLM)."""
import json

import pytest
from pydantic import ValidationError

from app.agents import researcher
from app.agents.tools import MAX_K, ToolCall, build_scope, run_tool
from app.models.schemas import ResearchRequest, ResearchTask
from app.services import llm as llm_mod
from app.services import research

COS = ["Northwind Retail Group", "Aurora Logistics Ltd", "Cobalt Energy Corp"]


def scope(company="Aurora Logistics Ltd", **kw):
    return build_scope(company, COS, kw.get("document_ids"), kw.get("report_years"), 5)


# ------------------------------------------------------------------ tools
@pytest.mark.parametrize("tool", ["dense_search", "bm25_search", "hybrid_search"])
def test_search_tools_respect_task_company(library, tool):
    r = run_tool(ToolCall(tool=tool, query="principal risks fuel"), scope())
    assert r.status == "executed" and r.hits
    assert all(h.chunk["company"] == "Aurora Logistics Ltd" for h in r.hits)


def test_company_tool_cannot_widen_scope(library):
    r = run_tool(ToolCall(tool="search_by_company", company="Cobalt Energy Corp", query="risks"), scope())
    assert r.status == "rejected" and "restricted to Aurora" in r.error
    r = run_tool(ToolCall(tool="search_by_company", company="Globex", query="risks"), scope(None))
    assert r.status == "rejected" and "not in the library" in r.error
    r = run_tool(ToolCall(tool="search_by_company", company="aurora logistics ltd.", query="risks"), scope(None))
    assert r.status == "executed" and all(h.chunk["company"] == "Aurora Logistics Ltd" for h in r.hits)


def test_company_tool_defaults_to_task_company(library):
    r = run_tool(ToolCall(tool="search_by_company", query="driver shortages", k=1), scope())
    assert r.status == "executed" and len(r.hits) >= 1
    assert all(h.chunk["company"] == "Aurora Logistics Ltd" for h in r.hits)


def test_year_tool_validates_years(library):
    ok = run_tool(ToolCall(tool="search_by_financial_year", years=["2023-24"], query="net income"), scope())
    assert ok.status == "executed" and all("FY2024" in h.chunk["fiscal_years"] for h in ok.hits)
    bad = run_tool(ToolCall(tool="search_by_financial_year", years=["recently"], query="net income"), scope())
    assert bad.status == "rejected"


def test_page_tool_validates_document_and_page(library):
    name = "aurora_logistics_annual_report_2025.pdf"
    ok = run_tool(ToolCall(tool="retrieve_document_page", document=name, page=4), scope())
    assert ok.status == "executed" and ok.hits and all(h.chunk["page_number"] == 4 for h in ok.hits)
    assert run_tool(ToolCall(tool="retrieve_document_page", document=name, page=99), scope()).status == "rejected"
    other = run_tool(ToolCall(tool="retrieve_document_page", document="cobalt_energy_annual_report_2025.pdf",
                              page=1), scope())
    assert other.status == "rejected" and "not in this task's scope" in other.error


def test_tool_call_validation_limits():
    with pytest.raises(ValidationError):
        ToolCall(tool="run_sql", query="DROP TABLE documents")
    with pytest.raises(ValidationError):
        ToolCall(tool="dense_search", query="x", k=MAX_K + 1)
    with pytest.raises(ValidationError):
        ToolCall(tool="dense_search", query="x" * 301)


def test_report_year_scope_is_enforced(library):
    r = run_tool(ToolCall(tool="hybrid_search", query="risks"), scope(report_years=["FY2019"]))
    assert r.status == "executed" and r.hits == []


# ------------------------------------------------------------------ research loop
class Scripted:
    name, model = "scripted", "scripted"

    def __init__(self, *steps):
        self.steps, self.calls = list(steps), []

    def complete_json(self, system, user, usage=None, schema=None):
        self.calls.append(user)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


TASK = ResearchTask(task_id="T1", query="Aurora Logistics principal risks", topic="risks",
                    company="Aurora Logistics Ltd", evidence_types=["risk_factors"])


def test_sufficient_evidence_means_no_tool_calls(library):
    llm = Scripted({"assessment": "sufficient", "missing": "", "actions": []})
    ev, _, trace = researcher.research_llm(llm, None, TASK, 3, "hybrid_rerank", allowed_companies=COS)
    assert len(ev) == 3 and all(e.retrieved_by == "baseline" for e in ev)
    assert trace == [{"round": 1, "assessment": "sufficient", "missing": "", "actions": [], "checklist": []}]
    assert "<evidence" in llm.calls[0] and "Tools" in llm.calls[0]


def test_requested_tools_add_labelled_evidence(library):
    llm = Scripted({"assessment": "missing", "missing": "fleet figures",
                    "actions": [{"tool": "search_by_financial_year", "years": ["FY2024"], "query": "fleet utilisation"},
                                {"tool": "search_by_company", "company": "Cobalt Energy Corp", "query": "x"},
                                {"tool": "retrieve_document_page", "document": "aurora_logistics_annual_report_2025.pdf",
                                 "page": 3}]})
    ev, _, trace = researcher.research_llm(llm, None, TASK, 2, "hybrid_rerank", allowed_companies=COS, extra=4)
    acts = trace[0]["actions"]
    assert [a["status"] for a in acts] == ["executed", "rejected", "executed"]
    assert all(a["proposed_by"] == "llm" and a["executed_by"] == "python" for a in acts)
    added = [e for e in ev if e.retrieved_by != "baseline"]
    assert added and all(e.retrieved_by.startswith(("search_by_financial_year", "retrieve_document_page")) for e in added)
    assert len(ev) <= 2 + 4 and len({e.chunk_id for e in ev}) == len(ev)
    assert all(e.company == "Aurora Logistics Ltd" for e in ev)


def test_checklist_overrides_lenient_verdict(library):
    llm = Scripted({"checklist": [{"item": "driver shortage", "found": True},
                                  {"item": "fleet electrification plan", "found": False}],
                    "assessment": "sufficient", "missing": "electrification",
                    "actions": [{"tool": "hybrid_search", "query": "electrify urban delivery fleet"}]})
    ev, _, trace = researcher.research_llm(llm, None, TASK, 1, "hybrid_rerank", allowed_companies=COS)
    assert trace[0]["assessment"] == "missing" and trace[0]["actions"][0]["status"] == "executed"


def test_rounds_are_bounded(library):
    step = {"assessment": "missing", "missing": "more", "actions": [{"tool": "hybrid_search", "query": "risk"}]}
    llm = Scripted(step, step, step, step)
    _, _, trace = researcher.research_llm(llm, None, TASK, 2, "hybrid_rerank", allowed_companies=COS,
                                          max_rounds=2, extra=10)
    assert len(trace) <= 2 and len(llm.calls) <= 2


def test_bad_llm_output_keeps_baseline(library):
    llm = Scripted({"assessment": "maybe"})
    ev, _, trace = researcher.research_llm(llm, None, TASK, 3, "hybrid_rerank", allowed_companies=COS)
    assert len(ev) == 3 and "ValidationError" in trace[0]["error"]
    llm = Scripted(llm_mod.LLMError("timeout"))
    ev, _, trace = researcher.research_llm(llm, None, TASK, 3, "hybrid_rerank", allowed_companies=COS)
    assert len(ev) == 3 and "timeout" in trace[0]["error"]


def test_workflow_records_llm_research_events(library):
    class P(llm_mod.LLMProvider):
        name = "scripted"

        def complete(self, system, user):
            if system.startswith("You are a research agent"):
                out = {"assessment": "missing", "missing": "risk detail",
                       "actions": [{"tool": "bm25_search", "query": "diesel fuel price"}]}
            elif system.startswith("You are the planning agent"):
                out = {"objective": "o", "query_type": "factual", "tasks": [
                    {"company": "Aurora Logistics Ltd", "topic": "risks", "query": "Aurora principal risks fuel"}]}
            else:
                out = {"claims": [], "metrics": [], "results": [], "recommendations": []}
            return json.dumps(out), 3, 2
    llm_mod.set_llm_override(P("s", "", "", 1, 1))
    try:
        rid = research.run_sync(ResearchRequest(query="What are Aurora Logistics' risks?"))
    finally:
        llm_mod.set_llm_override(None)
    evs = research.events(rid)
    info = [e for e in evs if e["agent"] == "researcher:T1" and e["status"] == "info"]
    assert info and "requested 1 tool call(s); Python executed 1" in info[0]["message"]
    done = [e for e in evs if e["agent"] == "researcher:T1" and e["status"] == "completed"][0]
    assert done["data"]["baseline_passages"] >= 1 and "llm_tool_passages" in done["data"]
