"""LangGraph orchestration of the five agents.

    START → planner ──Send×N──▶ researcher (parallel) → analyst → verifier
                                      ▲                              │
                                      └──── Send (retry tasks) ◀─────┤ FAIL & attempts left
                                                                     ▼
                                                                 reporter → END

`evidence` uses an `operator.add` reducer, so parallel researchers append to one
list without overwriting each other. Every node writes progress events to SQLite,
which the UI streams over SSE. No chain-of-thought is recorded — only actions,
counts and outcomes.
"""
from __future__ import annotations

import operator
import threading
import time
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.agents import analyst, planner, reporter, researcher, verifier
from app.config import get_settings
from app.database import db
from app.models.schemas import Analysis, Evidence, ResearchPlan, ResearchTask, Verification
from app.services.llm import Usage, get_llm


class ResearchState(TypedDict, total=False):
    run_id: str
    query: str
    config: dict                     # top_k, retrieval, document_ids, companies, financial_years
    mode: str                        # llm | extractive
    plan: dict
    evidence: Annotated[list[dict], operator.add]
    retrieval_ms: Annotated[list[float], operator.add]
    analysis: dict
    verification: dict
    attempt: int
    report: dict


class ResearcherInput(TypedDict):
    run_id: str
    query: str
    config: dict
    task: dict
    retry: bool


# per-run token accounting (parallel nodes share one thread-safe Usage)
_usage: dict[str, Usage] = {}
_usage_lock = threading.Lock()


def usage_for(run_id: str) -> Usage:
    with _usage_lock:
        return _usage.setdefault(run_id, Usage())


def pop_usage(run_id: str) -> Usage:
    with _usage_lock:
        return _usage.pop(run_id, Usage())


def _library(config: dict) -> tuple[list[str], list[str]]:
    sql = "SELECT DISTINCT company, financial_year FROM documents WHERE status='indexed'"
    params: tuple = ()
    if config.get("document_ids"):
        ids = config["document_ids"]
        sql += f" AND id IN ({','.join('?' * len(ids))})"
        params = tuple(ids)
    rs = db.rows(sql, params)
    companies = sorted({r["company"] for r in rs if r["company"]})
    years = sorted({r["financial_year"] for r in rs if r["financial_year"]})
    if config.get("companies"):
        companies = [c for c in companies if c in config["companies"]] or list(config["companies"])
    return companies, years


# ------------------------------------------------------------------ nodes
def planner_node(state: ResearchState) -> dict:
    run_id, query = state["run_id"], state["query"]
    db.add_event(run_id, "planner", "running", "Analysing the question and planning research tasks")
    companies, years = _library(state["config"])
    llm = get_llm()
    if llm:
        plan = planner.plan_llm(llm, usage_for(run_id), query, companies, years)
    else:
        plan = planner.plan_extractive(query, companies, years)
    db.add_event(run_id, "planner", "completed",
                 f"Created {len(plan.tasks)} research task(s)"
                 + (f" across {len(plan.companies)} companies" if plan.companies else ""),
                 {"tasks": [t.model_dump() for t in plan.tasks], "topics": plan.topics,
                  "companies": plan.companies, "is_comparison": plan.is_comparison})
    return {"plan": plan.model_dump(), "attempt": 0}


def fan_out(state: ResearchState) -> list[Send]:
    plan = ResearchPlan.model_validate(state["plan"])
    return [Send("researcher", {"run_id": state["run_id"], "query": state["query"], "config": state["config"],
                                "task": t.model_dump(), "retry": False}) for t in plan.tasks]


def researcher_node(inp: ResearcherInput) -> dict:
    task = ResearchTask.model_validate(inp["task"])
    cfg, run_id = inp["config"], inp["run_id"]
    label = f"researcher:{task.task_id}"
    db.add_event(run_id, label, "running",
                 f"{'Retrying with a wider search' if inp['retry'] else 'Searching'}: "
                 f"{task.company or 'all companies'} — {task.topic}")
    ev, ms = researcher.research(task, cfg["top_k"], cfg["retrieval"], cfg.get("document_ids"),
                                 cfg.get("financial_years"), retry=inp["retry"], original_query=inp["query"],
                                 companies=cfg.get("companies"))
    db.add_event(run_id, label, "completed",
                 f"Found {len(ev)} passage(s) from {len({e.document_id for e in ev})} document(s) "
                 f"in {ms:.0f} ms",
                 {"evidence_ids": [e.evidence_id for e in ev], "retrieval_ms": round(ms, 1),
                  "pages": sorted({f"{e.document_name} p.{e.page_number}" for e in ev})})
    return {"evidence": [e.model_dump() for e in ev], "retrieval_ms": [ms]}


def analyst_node(state: ResearchState) -> dict:
    run_id = state["run_id"]
    plan = ResearchPlan.model_validate(state["plan"])
    evidence = [Evidence.model_validate(e) for e in state.get("evidence", [])]
    db.add_event(run_id, "analyst", "running", f"Analysing {len(evidence)} evidence passages")
    llm = get_llm()
    if llm:
        feedback = ""
        if state.get("verification"):
            v = Verification.model_validate(state["verification"])
            feedback = "\n".join(f"{c.claim_id}: {c.reason}" for c in v.checks if not c.supported)
        a = analyst.analyze_llm(llm, usage_for(run_id), state["query"], plan, evidence, feedback)
    else:
        a = analyst.analyze_extractive(plan, evidence)
    kinds = {k: sum(c.kind == k for c in a.claims) for k in ("fact", "computed", "interpretation")}
    db.add_event(run_id, "analyst", "completed",
                 f"Produced {len(a.claims)} claims ({kinds['fact']} facts, {kinds['computed']} calculations, "
                 f"{kinds['interpretation']} interpretations) and {len(a.metrics)} metrics", kinds)
    return {"analysis": a.model_dump()}


def verifier_node(state: ResearchState) -> dict:
    run_id, attempt = state["run_id"], state.get("attempt", 0)
    plan = ResearchPlan.model_validate(state["plan"])
    a = Analysis.model_validate(state["analysis"])
    evidence = [Evidence.model_validate(e) for e in state.get("evidence", [])]
    db.add_event(run_id, "verifier", "running", f"Checking {len(a.claims)} claims against cited evidence")
    llm = get_llm()
    v = verifier.verify(a, evidence, [t.task_id for t in plan.tasks], attempt, llm,
                        usage_for(run_id) if llm else None)
    will_retry = v.verdict == "FAIL" and attempt < get_settings().max_verification_retries and v.retry_task_ids
    msg = f"{v.verdict}: {v.supported}/{v.checked} claims supported"
    if will_retry:
        msg += f" — sending tasks {', '.join(v.retry_task_ids)} back for more research"
    db.add_event(run_id, "verifier", "completed" if v.verdict == "PASS" else "info", msg,
                 {"verdict": v.verdict, "flagged": [c.model_dump() for c in v.checks if not c.supported],
                  "retry_task_ids": v.retry_task_ids if will_retry else []})
    return {"verification": v.model_dump(), "attempt": attempt + 1}


def route_after_verify(state: ResearchState):
    v = Verification.model_validate(state["verification"])
    if v.verdict == "FAIL" and v.attempt < get_settings().max_verification_retries and v.retry_task_ids:
        plan = ResearchPlan.model_validate(state["plan"])
        tasks = [t for t in plan.tasks if t.task_id in v.retry_task_ids]
        return [Send("researcher", {"run_id": state["run_id"], "query": state["query"], "config": state["config"],
                                    "task": t.model_dump(), "retry": True}) for t in tasks]
    return "reporter"


def reporter_node(state: ResearchState) -> dict:
    run_id = state["run_id"]
    db.add_event(run_id, "reporter", "running", "Writing the report from verified claims")
    llm = get_llm()
    r = reporter.build_report(
        state["query"], ResearchPlan.model_validate(state["plan"]), Analysis.model_validate(state["analysis"]),
        Verification.model_validate(state["verification"]),
        [Evidence.model_validate(e) for e in state.get("evidence", [])],
        state["mode"], state["config"]["retrieval"], llm, usage_for(run_id) if llm else None)
    db.add_event(run_id, "reporter", "completed",
                 f"Report ready: {sum(len(v) for v in r['findings'].values())} findings, "
                 f"{len(r['references'])} references")
    return {"report": r}


def build_graph():
    g = StateGraph(ResearchState)
    g.add_node("planner", planner_node)
    g.add_node("researcher", researcher_node)
    g.add_node("analyst", analyst_node)
    g.add_node("verifier", verifier_node)
    g.add_node("reporter", reporter_node)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out, ["researcher"])
    g.add_edge("researcher", "analyst")
    g.add_edge("analyst", "verifier")
    g.add_conditional_edges("verifier", route_after_verify, ["researcher", "reporter"])
    g.add_edge("reporter", END)
    return g.compile()


_graph = None


def graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_graph(run_id: str, query: str, config: dict, mode: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    final = graph().invoke({"run_id": run_id, "query": query, "config": config, "mode": mode,
                            "evidence": [], "retrieval_ms": []},
                           {"recursion_limit": 40})
    final["latency_ms"] = (time.perf_counter() - t0) * 1000
    return final
