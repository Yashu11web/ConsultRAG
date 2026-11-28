"""Financial-year filtering, multi-company planning, task limits, batching, metadata filters."""
import threading
import time

import pytest

from app.agents import planner
from app.agents.common import fiscal_years_in, normalize_fy, normalize_fy_list
from app.database import db
from app.models.schemas import ResearchPlan, ResearchRequest, ResearchTask
from app.retrieval.hybrid import METHODS, retrieve
from app.services import research

COS = ["Northwind Retail Group", "Aurora Logistics Ltd", "Cobalt Energy Corp"]


# ------------------------------------------------------------------ year parsing
@pytest.mark.parametrize("raw,fy", [("2024", "FY2024"), ("FY2024", "FY2024"), ("FY 2024", "FY2024"),
                                    ("FY24", "FY2024"), ("2023-24", "FY2024"), ("FY2023-24", "FY2024"),
                                    ("2023-25", None), ("next year", None)])
def test_normalize_fy(raw, fy):
    assert normalize_fy(raw) == fy


def test_fiscal_years_in_text():
    assert fiscal_years_in("Revenue: FY2023 1,240.5, FY2024 1,402.8; 2,120 MW in 2022-23") == \
        ["FY2023", "FY2024"]


def test_bad_year_in_request_is_rejected():
    with pytest.raises(ValueError):
        normalize_fy_list(["FY2024", "soon"])
    assert ResearchRequest(query="abc", financial_years=["2023-24", "FY2025"]).financial_years == ["FY2024", "FY2025"]


# ------------------------------------------------------------------ metadata: report year vs figure years
def test_chunks_store_mentioned_fiscal_years_separately_from_report_year(library):
    doc = library["northwind_retail_annual_report_2025.pdf"]
    rows = {r["page_number"]: r for r in db.rows("SELECT * FROM chunks WHERE document_id=?", (doc["id"],))}
    assert all(r["financial_year"] == "FY2025" for r in rows.values())          # reporting year
    assert {"FY2023", "FY2024", "FY2025"} <= set(rows[2]["fiscal_years"].split(","))  # figure years on p.2
    assert "FY2023" not in rows[4]["fiscal_years"].split(",")                   # risks page has no FY2023


@pytest.mark.parametrize("method", METHODS)
def test_fiscal_year_filter_applies_to_every_retriever(library, method):
    hits, _ = retrieve("revenue net income financial highlights", 10, method, fiscal_years=["FY2023"])
    assert hits
    assert all("FY2023" in h.chunk["fiscal_years"] for h in hits)


def test_report_year_filter_is_document_level(library):
    assert retrieve("revenue", 5, "hybrid", report_years=["FY2025"])[0]
    assert retrieve("revenue", 5, "hybrid", report_years=["FY2019"])[0] == []


def test_combined_company_and_year_filters(library):
    hits, _ = retrieve("revenue", 5, "hybrid_rerank", companies=["Cobalt Energy Corp"], fiscal_years=["FY2024"])
    assert hits and all(h.chunk["company"] == "Cobalt Energy Corp" and "FY2024" in h.chunk["fiscal_years"]
                        for h in hits)


def test_backfill_upgrades_old_libraries(library):
    from app.ingestion.service import backfill_metadata
    doc = library["aurora_logistics_annual_report_2025.pdf"]
    with db.get_conn() as c:     # simulate a library indexed by the previous version
        c.execute("UPDATE documents SET financial_year='2025' WHERE id=?", (doc["id"],))
        c.execute("UPDATE chunks SET financial_year='2025', fiscal_years=NULL WHERE document_id=?", (doc["id"],))
    assert backfill_metadata() == 5
    assert db.row("SELECT financial_year FROM documents WHERE id=?", (doc["id"],))["financial_year"] == "FY2025"
    hits, _ = retrieve("net income", 5, "dense", document_ids=[doc["id"]], fiscal_years=["FY2023"])
    assert hits                                                   # Qdrant payload updated as well


# ------------------------------------------------------------------ planner
def test_planner_years_from_question():
    assert planner.query_years("Northwind revenue in FY2024 vs 2022-23", ["FY2025"]) == ["FY2023", "FY2024"]
    # "last two years" counts back from the latest REPORT year in the library
    assert planner.query_years("revenue over the last two years", ["FY2024", "FY2025"]) == ["FY2024", "FY2025"]
    assert planner.query_years("revenue trend", ["FY2025"]) == []


def test_multi_company_plan_covers_every_company_topic_pair():
    draft = planner.plan_extractive("Compare Northwind, Aurora and Cobalt on financial performance, risks "
                                    "and strategy in FY2024", COS, ["FY2025"])
    plan = planner.finalize_plan(draft, COS, max_tasks=24)
    assert {(t.company, t.topic) for t in plan.tasks} == {
        (c, t) for c in COS for t in ("financial performance", "risks", "strategy")}
    assert all(t.financial_years == ["FY2024"] for t in plan.tasks) and plan.year_source == "query"
    assert [t.task_id for t in plan.tasks] == [f"T{i}" for i in range(1, 10)]


def test_task_limit_reports_skipped_tasks_instead_of_dropping():
    draft = planner.plan_extractive("Compare Northwind, Aurora and Cobalt on financial performance and risks",
                                    COS, ["FY2025"])
    plan = planner.finalize_plan(draft, COS, max_tasks=4)
    assert len(plan.tasks) == 4 and len(plan.skipped_tasks) == 2
    # topic-major ordering: every company gets the first topic before any gets the second
    assert {t.company for t in plan.tasks if t.topic == "financial performance"} == set(COS)
    assert all("MAX_RESEARCH_TASKS=4" in s.reason for s in plan.skipped_tasks)
    assert len(plan.tasks) + len(plan.skipped_tasks) == 6


def test_unknown_company_is_not_turned_into_unrestricted_task():
    draft = ResearchPlan(companies=["Northwind", "Globex Corp"], topics=["risks"], tasks=[
        ResearchTask(task_id="A", query="northwind risks", topic="risks", company="northwind retail"),
        ResearchTask(task_id="B", query="globex risks", topic="risks", company="Globex Corp")])
    plan = planner.finalize_plan(draft, COS, max_tasks=10)
    assert [(t.company, t.topic) for t in plan.tasks] == [("Northwind Retail Group", "risks")]
    assert plan.unresolved_companies == ["Globex Corp"]
    assert plan.skipped_tasks[0].company == "Globex Corp" and "not found" in plan.skipped_tasks[0].reason


def test_user_selected_years_override_question_years():
    draft = planner.plan_extractive("Northwind revenue in FY2023", COS, ["FY2025"])
    plan = planner.finalize_plan(draft, COS, 10, user_years=["FY2025"])
    assert plan.financial_years == ["FY2025"] and plan.year_source == "user"


def test_llm_planner_has_no_hard_coded_ten_task_cap():
    tasks = [{"task_id": f"X{i}", "query": f"q{i}", "topic": f"topic {i}", "company": "Northwind Retail Group"}
             for i in range(14)]

    class P:
        def complete_json(self, system, user, usage=None, schema=None):
            return {"objective": "deep dive", "query_type": "analytical",
                    "companies": ["Northwind Retail Group"], "topics": [t["topic"] for t in tasks],
                    "tasks": tasks, "financial_years": ["2023-24"]}
    draft = planner.plan_llm(P(), None, "deep dive", COS, ["FY2025"])
    plan = planner.finalize_plan(draft, COS, max_tasks=12)
    assert len(plan.tasks) == 12 and len(plan.skipped_tasks) == 2
    assert plan.financial_years == ["FY2024"]


# ------------------------------------------------------------------ end-to-end runs
def _events(rid):
    return research.events(rid)


def test_year_filtered_run(library):
    rid = research.run_sync(ResearchRequest(query="How did Northwind revenue develop in FY2024?"))
    rep = research.get_run(rid)["report"]
    assert rep["methodology"]["year_scope"]["financial_years"] == ["FY2024"]
    assert {m["financial_year"] for m in rep["metrics_table"]} == {"FY2024"}
    fin = [e for e in _events(rid) if e["agent"].startswith("researcher:") and e["status"] == "completed"]
    assert any((e["data"] or {}).get("fiscal_year_filter") == ["FY2024"] for e in fin)
    assert all("FY2024" in ev["text"] for ev in rep["evidence"] if ev["task_id"] == "T1")


def test_missing_requested_year_is_reported(library):
    rid = research.run_sync(ResearchRequest(query="Northwind revenue", financial_years=["FY2021", "FY2025"]))
    rep = research.get_run(rid)["report"]
    missing = [i for i in rep["data_issues"] if i["kind"] == "missing_year"]
    assert missing and all("FY2021" in i["financial_year"] for i in missing)
    assert {m["financial_year"] for m in rep["metrics_table"]} == {"FY2025"}


def test_task_limit_end_to_end(library, monkeypatch):
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "max_research_tasks", 3)
    rid = research.run_sync(ResearchRequest(
        query="Compare Northwind, Aurora and Cobalt financial performance and risks"))
    run = research.get_run(rid)
    assert run["status"] == "completed", run["error"]
    cov = run["report"]["coverage"]
    assert len(cov) == 6 and sum(c["status"] == "skipped" for c in cov) == 3
    assert any("Coverage is incomplete" in l for l in run["report"]["limitations"])
    assert any("NOT researched" in e["message"] for e in _events(rid))


def test_batching_bounds_concurrency(library, monkeypatch):
    from app.agents import researcher
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "max_parallel_researchers", 2)
    real, lock, state = researcher.research, threading.Lock(), {"now": 0, "max": 0}

    def slow(*a, **k):
        with lock:
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])
        time.sleep(0.15)
        try:
            return real(*a, **k)
        finally:
            with lock:
                state["now"] -= 1
    monkeypatch.setattr(researcher, "research", slow)
    rid = research.run_sync(ResearchRequest(
        query="Compare Northwind, Aurora and Cobalt financial performance and risks"))
    assert research.get_run(rid)["status"] == "completed"
    batches = [e for e in _events(rid) if e["agent"] == "dispatcher"]
    assert len(batches) == 3 and [len(b["data"]["task_ids"]) for b in batches] == [2, 2, 2]
    assert state["max"] == 2                      # parallel, but never more than the batch size


def test_unknown_requested_company_fails_clearly(library):
    rid = research.run_sync(ResearchRequest(query="principal risks", companies=["Globex Corp"]))
    run = research.get_run(rid)
    assert run["status"] == "failed" and "Globex Corp" in run["error"]


def test_partially_unknown_companies_are_reported(library):
    rid = research.run_sync(ResearchRequest(query="principal risks",
                                            companies=["Cobalt Energy Corp", "Globex Corp"]))
    rep = research.get_run(rid)["report"]
    assert any(i["kind"] == "unknown_company" and i["company"] == "Globex Corp" for i in rep["data_issues"])
    assert all(e["company"] == "Cobalt Energy Corp" for e in rep["evidence"])


def test_document_filter_scopes_planner_and_retrieval(library):
    doc = library["cobalt_energy_annual_report_2025.pdf"]
    rid = research.run_sync(ResearchRequest(query="Compare the companies' principal risks",
                                            document_ids=[doc["id"]]))
    rep = research.get_run(rid)["report"]
    assert rep["methodology"]["companies"] == ["Cobalt Energy Corp"]
    assert {e["document_id"] for e in rep["evidence"]} == {doc["id"]}
