"""Phase 2 — LLM planner: validation, guardrails, fallback (scripted provider; no server)."""
import json

import pytest
from pydantic import ValidationError

from app.agents import planner
from app.models.schemas import LLMPlan, ResearchRequest
from app.services import llm as llm_mod
from app.services import research

COS = ["Northwind Retail Group", "Aurora Logistics Ltd", "Cobalt Energy Corp"]


class Scripted:
    """complete_json returns a fixed payload and records the call."""
    name, model = "scripted", "scripted"

    def __init__(self, payload):
        self.payload, self.calls = payload, []

    def complete_json(self, system, user, usage=None, schema=None):
        self.calls.append({"system": system, "user": user, "schema": schema})
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


def plan_payload(**kw):
    base = {"objective": "Compare revenue and risks", "query_type": "comparative",
            "companies": ["Northwind Retail Group", "Aurora Logistics Ltd."], "financial_years": [],
            "topics": ["revenue growth", "risks"],
            "tasks": [{"company": "Northwind Retail Group", "topic": "revenue growth", "query": "Northwind revenue",
                       "evidence_types": ["financial_metrics"]},
                      {"company": "Aurora Logistics Ltd.", "topic": "Revenue Growth", "query": "Aurora revenue"},
                      {"company": "Aurora Logistics Ltd", "topic": "risks", "query": "Aurora principal risks"},
                      {"company": "Northwind Retail Group", "topic": "risks", "query": "Northwind risks"}]}
    base.update(kw)
    return base


def test_llm_plan_is_validated_and_normalised():
    p = Scripted(plan_payload())
    plan = planner.plan_llm(p, None, "Compare Northwind and Aurora revenue and risks", COS, ["FY2025"])
    assert p.calls[0]["schema"] == LLMPlan.model_json_schema()          # schema-constrained output
    assert plan.planner_source == "llm" and plan.query_type == "comparative" and plan.is_comparison
    assert {t.topic for t in plan.tasks} == {"financial performance", "risks"}   # canonical topics
    final = planner.finalize_plan(plan, COS, 24)
    pairs = {(t.company, t.topic) for t in final.tasks}
    assert pairs == {(c, t) for c in COS[:2] for t in ("financial performance", "risks")}   # deduped, resolved
    assert all(t.evidence_types for t in final.tasks)


def test_llm_cannot_add_companies_the_question_does_not_name():
    payload = plan_payload(tasks=plan_payload()["tasks"] + [
        {"company": "Cobalt Energy Corp", "topic": "risks", "query": "Cobalt risks"}],
        companies=COS)
    plan = planner.plan_llm(Scripted(payload), None, "Compare Northwind and Aurora risks", COS, ["FY2025"])
    final = planner.finalize_plan(plan, COS, 24)
    assert "Cobalt Energy Corp" not in {t.company for t in final.tasks}
    assert "Cobalt Energy Corp" in plan.planner_note


def test_question_years_override_llm_years():
    plan = planner.plan_llm(Scripted(plan_payload(financial_years=["FY2019"])), None,
                            "Northwind revenue in FY2024", COS, ["FY2025"], ["FY2023", "FY2024", "FY2025"])
    assert plan.financial_years == ["FY2024"]


def test_llm_years_used_only_if_present_in_library():
    plan = planner.plan_llm(Scripted(plan_payload(financial_years=["2023-24", "FY2031"])), None,
                            "How has Northwind revenue developed recently?", COS, ["FY2025"],
                            ["FY2023", "FY2024", "FY2025"])
    assert plan.financial_years == ["FY2024"] and "inferred by the LLM" in plan.planner_note


@pytest.mark.parametrize("payload", [
    {"objective": "x"},                                                   # missing fields
    {"objective": "x", "query_type": "poetic", "tasks": [{"topic": "a", "query": "b"}]},   # bad enum
    plan_payload(tasks=[{"company": None, "topic": "risks", "query": "   "}]),               # no usable task
])
def test_malformed_plans_raise(payload):
    with pytest.raises((ValidationError, ValueError)):
        planner.plan_llm(Scripted(payload), None, "Northwind risks", COS, ["FY2025"])


def test_attach_scope_lists_documents_and_filters():
    plan = planner.finalize_plan(planner.plan_extractive("Northwind risks", COS, ["FY2025"]), COS, 24,
                                 user_years=["FY2024"])
    docs = [{"name": "nw.pdf", "company": "Northwind Retail Group"}, {"name": "au.pdf", "company": "Aurora Logistics Ltd"}]
    scoped = planner.attach_scope(plan, docs, {"report_years": ["FY2025"]})
    t = scoped.tasks[0]
    assert t.documents == ["nw.pdf"]
    assert t.filters == {"company": "Northwind Retail Group", "report_years": ["FY2025"], "fiscal_years": ["FY2024"]}


# ------------------------------------------------------------------ inside the workflow
@pytest.fixture
def scripted_llm():
    holder = {}

    def install(planner_payload):
        class P(llm_mod.LLMProvider):
            name = "scripted"

            def complete(self, system, user):
                if system.startswith("You are the planning agent"):
                    out = planner_payload
                    if isinstance(out, Exception):
                        raise out
                else:                     # other agents: minimal valid outputs for this test
                    out = {"claims": [], "metrics": [], "results": [], "recommendations": []}
                return json.dumps(out), 10, 5
        p = P("scripted", "", "", 1, 1)
        holder["p"] = p
        llm_mod.set_llm_override(p)
        return p
    yield install
    llm_mod.set_llm_override(None)


def test_workflow_uses_llm_plan(library, scripted_llm):
    scripted_llm(plan_payload())
    rid = research.run_sync(ResearchRequest(query="Compare Northwind and Aurora revenue and risks"))
    ev = [e for e in research.events(rid) if e["agent"] == "planner" and e["status"] == "completed"][0]
    assert ev["message"].startswith("LLM planner: comparative question → 4 research task(s)")
    assert ev["data"]["planner_source"] == "llm"
    assert all(t["documents"] and t["filters"]["company"] for t in ev["data"]["tasks"])


def test_workflow_falls_back_visibly_when_llm_plan_is_unusable(library, scripted_llm):
    scripted_llm({"objective": "x"})                                     # invalid plan
    rid = research.run_sync(ResearchRequest(query="Compare Northwind and Aurora risks"))
    evs = [e for e in research.events(rid) if e["agent"] == "planner"]
    assert any("LLM plan was unusable" in e["message"] for e in evs)
    done = [e for e in evs if e["status"] == "completed"][0]
    assert done["data"]["planner_source"] == "rule_fallback" and "ValidationError" in done["data"]["planner_note"]
    assert research.get_run(rid)["status"] == "completed"


def test_workflow_falls_back_when_provider_errors(library, scripted_llm):
    scripted_llm(llm_mod.LLMError("Ollama did not respond within 180s"))
    rid = research.run_sync(ResearchRequest(query="Northwind risks"))
    done = [e for e in research.events(rid) if e["agent"] == "planner" and e["status"] == "completed"][0]
    assert done["data"]["planner_source"] == "rule_fallback" and "did not respond" in done["data"]["planner_note"]


def test_company_less_task_is_assigned_to_named_company():
    payload = {"objective": "risks", "query_type": "factual", "companies": [], "topics": ["risks"],
               "tasks": [{"company": None, "topic": "risks", "query": "principal risks"}]}
    plan = planner.finalize_plan(planner.plan_llm(Scripted(payload), None, "What are Cobalt Energy's principal risks?",
                                                  COS, ["FY2025"]), COS, 24)
    assert [(t.company, t.topic) for t in plan.tasks] == [("Cobalt Energy Corp", "risks")]
    assert "Cobalt Energy Corp" in plan.tasks[0].query and "principal risks" in plan.tasks[0].query


def test_market_context_task_may_stay_global():
    payload = {"objective": "x", "query_type": "analytical", "tasks": [
        {"company": None, "topic": "sector trends", "query": "logistics sector margin trends",
         "evidence_types": ["market_context"]},
        {"company": "Aurora Logistics Ltd", "topic": "risks", "query": "Aurora fuel price risk exposure"}]}
    plan = planner.finalize_plan(planner.plan_llm(Scripted(payload), None, "How exposed is Aurora to sector trends?",
                                                  COS, ["FY2025"]), COS, 24)
    assert (None, "sector trends") in {(t.company, t.topic) for t in plan.tasks}


def test_short_queries_are_expanded():
    assert planner._search_query("risks", "risks", "Aurora Logistics Ltd").startswith("Aurora Logistics Ltd risks principal")
