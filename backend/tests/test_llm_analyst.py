"""Phase 4 — LLM-assisted analyst: model writes findings and spots prose figures; Python
verifies every figure against its passage and does all arithmetic (scripted LLM)."""
import json

from app.agents import analyst
from app.models.schemas import Evidence, LLMAnalysis, ResearchPlan, ResearchRequest, ResearchTask
from app.services import llm as llm_mod
from app.services import research

ROW = "Highlights. Revenue (USD million): FY2024 1,402.8, FY2025 1,588.1."
PROSE = "Free cash flow reached USD 96.4 million. Wage inflation partly offset gains."


def ev(eid, text, company="Northwind Retail Group", task="T1", page=2):
    return Evidence(evidence_id=eid, chunk_id="c" + eid, document_id="d1", document_name="nw.pdf", page_number=page,
                    text=text, company=company, retrieval_method="hybrid_rrf", score=1.0, task_id=task)


PLAN = ResearchPlan(companies=["Northwind Retail Group"], tasks=[
    ResearchTask(task_id="T1", query="q", topic="financial performance", company="Northwind Retail Group"),
    ResearchTask(task_id="T2", query="q", topic="risks", company="Northwind Retail Group")])
EVID = [ev("T1.1", ROW), ev("T1.2", PROSE), ev("T2.1", "Wage inflation is a principal risk.", task="T2", page=4)]


class Scripted:
    name, model = "scripted", "scripted"

    def __init__(self, payload):
        self.payload, self.calls = payload, []

    def complete_json(self, system, user, usage=None, schema=None):
        self.calls.append({"user": user, "schema": schema})
        return self.payload


def run(payload, plan=PLAN, evidence=EVID):
    s = Scripted(payload)
    return analyst.analyze_llm(s, None, "How is Northwind doing?", plan, evidence), s


def test_prose_figures_are_verified_and_arithmetic_stays_in_python():
    a, s = run({"metrics": [
        {"company": "Northwind Retail Group", "metric": "Free cash flow", "financial_year": "FY2025", "value": 96.4,
         "unit": "USD million", "evidence_id": "T1.2"},
        {"company": "Northwind Retail Group", "metric": "Gross margin", "financial_year": "FY2025", "value": 41.0,
         "unit": "%", "evidence_id": "T1.2"}],                                 # 41.0 is NOT in the passage
        "findings": []})
    assert s.calls[0]["schema"] == LLMAnalysis.model_json_schema()
    assert "Revenue FY2025 = 1588.1" in s.calls[0]["user"]                    # already-extracted figures shown
    names = {(m.metric, m.value) for m in a.metrics}
    assert ("Free cash flow", 96.4) in names and ("Gross margin", 41.0) not in names
    assert any("41 does not appear" in i.detail for i in a.issues)
    growth = [c for c in a.claims if c.kind == "computed"]
    assert growth and all(c.origin == "rule" for c in growth)
    assert growth[0].calc == {"op": "growth_pct", "from": 1402.8, "to": 1588.1, "result": 13.2}


def test_findings_are_cited_and_attributed():
    a, _ = run({"metrics": [], "findings": [
        {"kind": "fact", "topic": "risks", "company": "Northwind Retail Group",
         "text": "Wage inflation is a principal risk.", "evidence_ids": ["T2.1"]},
        {"kind": "interpretation", "topic": "financial performance", "company": None,
         "text": "Growth suggests resilient demand.", "evidence_ids": ["T1.1", "T9.9"]},
        {"kind": "fact", "topic": "risks", "company": None, "text": "Invented.", "evidence_ids": ["T7.1"]}]})
    llm = [c for c in a.claims if c.origin == "llm"]
    assert [c.kind for c in llm] == ["fact", "interpretation"]
    assert llm[0].task_id == "T2" and llm[1].evidence_ids == ["T1.1"]       # unknown id stripped
    assert any("dropped" in i.detail for i in a.issues)                       # uncited finding reported
    assert a.source == "llm"


def test_conflicting_llm_figure_is_reported_not_used():
    conflict = ev("T1.3", "Revenue reached USD 1,600.0 million in FY2025.", page=7)
    a, _ = run({"metrics": [{"company": "Northwind Retail Group", "metric": "Revenue", "financial_year": "FY2025",
                             "value": 1600.0, "unit": "USD million", "evidence_id": "T1.3"}], "findings": []},
               evidence=EVID + [conflict])
    assert any(i.kind == "conflict" and i.financial_year == "FY2025" for i in a.issues)
    assert not any(m.metric == "Revenue" and m.financial_year == "FY2025" for m in a.metrics)


def test_llm_figure_in_other_currency_is_not_combined():
    inr = ev("T1.3", "Revenue was INR 13,000 crore in FY2023.", page=8)
    a, _ = run({"metrics": [{"company": "Northwind Retail Group", "metric": "Revenue", "financial_year": "FY2023",
                             "value": 13000, "unit": "INR crore", "evidence_id": "T1.3"}], "findings": []},
               evidence=EVID + [inr])
    assert any(i.kind == "incompatible_units" for i in a.issues)
    assert not any(c.kind == "computed" and "Revenue" in c.text for c in a.claims)


def test_workflow_falls_back_to_deterministic_analysis(library):
    class P(llm_mod.LLMProvider):
        name = "scripted"

        def complete(self, system, user):
            if system.startswith("You are the planning agent"):
                out = {"objective": "o", "query_type": "factual", "tasks": [
                    {"company": "Northwind Retail Group", "topic": "financial performance", "query": "Northwind revenue"}]}
            elif system.startswith("You are the business analyst"):
                out = {"findings": [{"kind": "guess", "text": "x"}]}                 # invalid
            else:
                out = {"assessment": "sufficient", "results": [], "recommendations": []}
            return json.dumps(out), 1, 1
    llm_mod.set_llm_override(P("s", "", "", 1, 1))
    try:
        rid = research.run_sync(ResearchRequest(query="Northwind revenue"))
    finally:
        llm_mod.set_llm_override(None)
    evs = [e for e in research.events(rid) if e["agent"] == "analyst"]
    assert any("LLM analysis was unusable" in e["message"] for e in evs)
    done = [e for e in evs if e["status"] == "completed"][0]
    assert done["data"]["source"] == "rule_fallback" and research.get_run(rid)["status"] == "completed"
