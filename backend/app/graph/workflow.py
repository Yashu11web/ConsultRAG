"""LangGraph orchestration of the five agents.

    START → planner → dispatcher ──Send×≤B──▶ researcher (parallel) ─┐
                         ▲   │ queue empty                              │
                         │   └──────────────▶ analyst → verifier        │
                         └──────────── next batch ◀─────────────────────┘
                         ▲                              │ FAIL & attempts left: queue retry tasks
                         └──────────────────────────────┤
                                                        ▼ PASS / budget spent
                                                    reporter → END

The dispatcher sends research tasks in batches of MAX_PARALLEL_RESEARCHERS (B)
using LangGraph `Send`, so at most B researchers run at once however many tasks
the planner produced; `max_concurrency` on the invoke config enforces the same bound.

`evidence` uses an `operator.add` reducer, so parallel researchers append to one
list without overwriting each other. Every node writes progress events to SQLite,
which the UI streams over SSE. No chain-of-thought is recorded — only actions,
counts and outcomes.
"""
from __future__ import annotations

import math
import operator
import threading
import time
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import ValidationError

from app.agents import analyst, planner, reporter, researcher, verifier
from app.agents.common import fy_int
from app.config import get_settings
from app.database import db
from app.models.schemas import Analysis, Evidence, ResearchPlan, ResearchTask, Verification
from app.services.llm import LLMError, Usage, get_llm


class ResearchState(TypedDict, total=False):
    run_id: str
    query: str
    config: dict                     # top_k, retrieval, document_ids, companies, financial_years
    mode: str                        # llm | extractive
    plan: dict
    evidence: Annotated[list[dict], operator.add]
    retrieval_ms: Annotated[list[float], operator.add]
    research_log: Annotated[list[dict], operator.add]
    analysis: dict
    verification: dict
    attempt: int
    report: dict
    queue: list[dict]                # research items waiting: {"task": ..., "retry": bool}
    in_flight: list[dict]            # the batch being sent right now
    batch: int


class ResearcherInput(TypedDict):
    run_id: str
    query: str
    config: dict
    task: dict
    retry: bool
    batch: int


# per-run token accounting (parallel nodes share one thread-safe Usage)
_usage: dict[str, Usage] = {}
_usage_lock = threading.Lock()


def usage_for(run_id: str) -> Usage:
    with _usage_lock:
        return _usage.setdefault(run_id, Usage())


# per-run circuit breaker: once the provider is unreachable or timing out, later stages skip
# the LLM at once instead of each waiting for a timeout
_broken: dict[str, str] = {}


_modes: dict[str, str] = {}          # run_id -> execution mode chosen for that run


def llm_for(run_id: str):
    """The LLM for this run, or None in deterministic mode / after the circuit breaker tripped."""
    if run_id in _broken or _modes.get(run_id, "llm") != "llm":
        return None
    return get_llm()


def note_llm_failure(run_id: str, reason: str) -> None:
    if run_id not in _broken and any(k in reason for k in ("Cannot connect", "did not respond", "ConnectError")):
        _broken[run_id] = reason
        db.add_event(run_id, "system", "info", "LLM provider unreachable — remaining stages use deterministic "
                     "methods for this run", {"reason": reason[:300]})


def pop_usage(run_id: str) -> Usage:
    _broken.pop(run_id, None)
    _modes.pop(run_id, None)
    with _usage_lock:
        return _usage.pop(run_id, Usage())


def _library(config: dict) -> tuple[list[str], list[str], list[str]]:
    """(companies, reporting years, unknown requested companies) within the user's document scope."""
    sql = "SELECT DISTINCT company, financial_year FROM documents WHERE status='indexed'"
    params: tuple = ()
    if config.get("document_ids"):
        ids = config["document_ids"]
        sql += f" AND id IN ({','.join('?' * len(ids))})"
        params = tuple(ids)
    rs = db.rows(sql, params)
    if config.get("report_years"):
        rs = [r for r in rs if r["financial_year"] in config["report_years"]]
    companies = sorted({r["company"] for r in rs if r["company"]})
    years = sorted({r["financial_year"] for r in rs if r["financial_year"]}, key=fy_int)
    unknown: list[str] = []
    if config.get("companies"):
        unknown = [c for c in config["companies"] if c not in companies]
        companies = [c for c in companies if c in config["companies"]]
        if not companies:
            raise ValueError(f"None of the selected companies are in the selected documents: {unknown}")
    return companies, years, unknown


def _scope_docs(config: dict) -> list[dict]:
    rows = db.rows("SELECT id, name, company, financial_year FROM documents WHERE status='indexed'")
    if config.get("document_ids"):
        rows = [r for r in rows if r["id"] in config["document_ids"]]
    if config.get("report_years"):
        rows = [r for r in rows if r["financial_year"] in config["report_years"]]
    return rows


def _mentioned_years(report_years: list[str]) -> list[str]:
    """Years mentioned in indexed passages up to the latest report year (no outlook targets)."""
    latest = max((fy_int(y) for y in report_years), default=None)
    seen = set()
    for r in db.rows("SELECT DISTINCT fiscal_years FROM chunks WHERE fiscal_years IS NOT NULL AND fiscal_years != ''"):
        seen.update(r["fiscal_years"].split(","))
    return sorted((y for y in seen if latest is None or fy_int(y) <= latest), key=fy_int)


def _item(state, task: dict, retry: bool, batch: int) -> dict:
    return {"run_id": state["run_id"], "query": state["query"], "config": state["config"],
            "task": task, "retry": retry, "batch": batch}


# ------------------------------------------------------------------ nodes
def planner_node(state: ResearchState) -> dict:
    run_id, query = state["run_id"], state["query"]
    db.add_event(run_id, "planner", "running", "Analysing the question and planning research tasks")
    cfg = state["config"]
    s = get_settings()
    companies, years, unknown = _library(cfg)
    llm = llm_for(run_id)
    if llm:
        try:
            draft = planner.plan_llm(llm, usage_for(run_id), query, companies, years, _mentioned_years(years))
        except (LLMError, ValidationError, ValueError) as exc:
            reason = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
            note_llm_failure(run_id, reason)
            db.add_event(run_id, "planner", "info",
                         "LLM plan was unusable — using the rule-based planner instead", {"reason": reason})
            draft = planner.plan_extractive(query, companies, years).model_copy(
                update={"planner_source": "rule_fallback", "planner_note": reason})
    else:
        draft = planner.plan_extractive(query, companies, years)
    plan = planner.finalize_plan(draft, companies, s.max_research_tasks, cfg.get("financial_years"),
                                 cfg.get("report_years"), unknown)
    plan = planner.attach_scope(plan, _scope_docs(cfg), cfg)
    if not plan.tasks:
        reasons = "; ".join(f"{t.company or 'all'} / {t.topic}: {t.reason}" for t in plan.skipped_tasks)
        raise ValueError(f"No research task could be run. {reasons}")
    batches = math.ceil(len(plan.tasks) / s.max_parallel_researchers)
    who = {"llm": "LLM planner", "rule": "Rule-based planner", "rule_fallback": "Rule-based planner (LLM fallback)"}
    msg = (f"{who[plan.planner_source]}: {plan.query_type} question → {len(plan.tasks)} research task(s)"
           + (f" across {len(plan.companies)} companies" if plan.companies else "")
           + f" in {batches} batch(es) of up to {s.max_parallel_researchers}")
    if plan.financial_years:
        msg += f"; target years {', '.join(plan.financial_years)} ({plan.year_source})"
    db.add_event(run_id, "planner", "completed", msg,
                 {"planner_source": plan.planner_source, "planner_note": plan.planner_note,
                  "objective": plan.objective, "query_type": plan.query_type,
                  "tasks": [t.model_dump() for t in plan.tasks], "topics": plan.topics,
                  "companies": plan.companies, "is_comparison": plan.is_comparison,
                  "financial_years": plan.financial_years, "year_source": plan.year_source,
                  "report_years": plan.report_years, "batches": batches,
                  "skipped_tasks": [t.model_dump() for t in plan.skipped_tasks],
                  "unresolved_companies": plan.unresolved_companies})
    if plan.skipped_tasks:
        db.add_event(run_id, "planner", "info",
                     f"{len(plan.skipped_tasks)} requested task(s) NOT researched — reported as incomplete coverage",
                     {"skipped_tasks": [t.model_dump() for t in plan.skipped_tasks]})
    queue = [{"task": t.model_dump(), "retry": False} for t in plan.tasks]
    return {"plan": plan.model_dump(), "attempt": 0, "queue": queue, "in_flight": [], "batch": 0}


def dispatcher_node(state: ResearchState) -> dict:
    """Takes the next batch off the queue. Runs once after the planner, once after each
    completed batch of researchers, and again when the verifier queues retries."""
    size = get_settings().max_parallel_researchers
    queue = state.get("queue", [])
    batch, rest = queue[:size], queue[size:]
    n = state.get("batch", 0) + (1 if batch else 0)
    if batch:
        db.add_event(state["run_id"], "dispatcher", "info",
                     f"Batch {n}: dispatching {len(batch)} research task(s) in parallel"
                     f"{f', {len(rest)} queued' if rest else ''}",
                     {"batch": n, "task_ids": [b["task"]["task_id"] for b in batch], "queued": len(rest)})
    return {"queue": rest, "in_flight": batch, "batch": n}


def route_dispatch(state: ResearchState):
    batch = state.get("in_flight", [])
    if batch:
        return [Send("researcher", _item(state, b["task"], b["retry"], state["batch"])) for b in batch]
    return "analyst"


def researcher_node(inp: ResearcherInput) -> dict:
    """One research worker. A failure here fails only this task: it is reported in the
    coverage table and the run continues with the other tasks' evidence."""
    try:
        return _research(inp)
    except Exception as exc:                       # noqa: BLE001 — isolate worker failures
        task_id = inp["task"].get("task_id")
        reason = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}"
        db.add_event(inp["run_id"], f"researcher:{task_id}", "failed", f"Research task failed — {reason}")
        return {"evidence": [], "retrieval_ms": [],
                "research_log": [{"task_id": task_id, "retry": inp["retry"], "source": "failed", "error": reason}]}


def _research(inp: ResearcherInput) -> dict:
    task = ResearchTask.model_validate(inp["task"])
    cfg, run_id = inp["config"], inp["run_id"]
    label = f"researcher:{task.task_id}"
    db.add_event(run_id, label, "running",
                 f"{'Retrying with a wider search' if inp['retry'] else 'Searching'}: "
                 f"{task.company or 'all companies'} — {task.topic} (batch {inp.get('batch', 1)})")
    s = get_settings()
    llm = llm_for(run_id)
    trace: list[dict] = []
    if llm and s.researcher_llm_rounds > 0:
        allowed = cfg.get("companies") or sorted({r["company"] for r in db.rows(
            "SELECT DISTINCT company FROM documents WHERE status='indexed' AND company IS NOT NULL")})
        ev, info, trace = researcher.research_llm(
            llm, usage_for(run_id), task, cfg["top_k"], cfg["retrieval"], cfg.get("document_ids"),
            cfg.get("report_years"), retry=inp["retry"], original_query=inp["query"], companies=cfg.get("companies"),
            allowed_companies=allowed, max_rounds=s.researcher_llm_rounds, extra=s.researcher_extra_passages)
        for r in trace:                       # one event per LLM decision, with what Python then executed
            if r.get("error"):
                note_llm_failure(run_id, r["error"])
                msg = f"LLM review failed ({r['error']}) — kept baseline evidence"
            elif not r["actions"]:
                msg = f"LLM review round {r['round']}: evidence judged {r['assessment']}"
            else:
                done = sum(a["status"] == "executed" for a in r["actions"])
                msg = (f"LLM review round {r['round']}: missing '{r['missing'] or '—'}' → requested "
                       f"{len(r['actions'])} tool call(s); Python executed {done}, added "
                       f"{sum(a['new_passages'] for a in r['actions'])} passage(s)")
            db.add_event(run_id, label, "info", msg, {"llm_trace": r})
    else:
        ev, info = researcher.research(task, cfg["top_k"], cfg["retrieval"], cfg.get("document_ids"),
                                       cfg.get("report_years"), retry=inp["retry"], original_query=inp["query"],
                                       companies=cfg.get("companies"))
    filters = []
    if info.fiscal_year_filter:
        filters.append(f"chunks mentioning {', '.join(info.fiscal_year_filter)}")
    if info.report_year_filter:
        filters.append(f"reports for {', '.join(info.report_year_filter)}")
    db.add_event(run_id, label, "completed",
                 f"Found {len(ev)} passage(s) from {len({e.document_id for e in ev})} document(s) "
                 f"in {info.latency_ms:.0f} ms" + (f" [filters: {'; '.join(filters)}]" if filters else ""),
                 {"evidence_ids": [e.evidence_id for e in ev], "retrieval_ms": round(info.latency_ms, 1),
                  "fiscal_year_filter": info.fiscal_year_filter, "report_year_filter": info.report_year_filter,
                  "pages": sorted({f"{e.document_name} p.{e.page_number}" for e in ev}),
                  "baseline_passages": sum(e.retrieved_by == "baseline" for e in ev),
                  "llm_tool_passages": sum(e.retrieved_by not in (None, "baseline") for e in ev),
                  "llm_trace": trace})
    src = "rule" if not (llm and s.researcher_llm_rounds > 0) else \
        ("rule_fallback" if trace and trace[0].get("error") else "llm")
    return {"evidence": [e.model_dump() for e in ev], "retrieval_ms": [info.latency_ms],
            "research_log": [{"task_id": task.task_id, "retry": inp["retry"], "source": src}]}


def analyst_node(state: ResearchState) -> dict:
    run_id = state["run_id"]
    plan = ResearchPlan.model_validate(state["plan"])
    evidence = [Evidence.model_validate(e) for e in state.get("evidence", [])]
    db.add_event(run_id, "analyst", "running", f"Analysing {len(evidence)} evidence passages")
    llm = llm_for(run_id)
    if llm:
        feedback = ""
        if state.get("verification") and state.get("analysis"):
            v = Verification.model_validate(state["verification"])
            text = {c["claim_id"]: c["text"] for c in state["analysis"]["claims"]}
            feedback = "\n".join(f'- "{text.get(c.claim_id, c.claim_id)[:160]}" — {c.reason}'
                                 for c in v.checks if not c.supported)
        s = get_settings()
        try:
            a = analyst.analyze_llm(llm, usage_for(run_id), state["query"], plan, evidence, feedback,
                                    s.analyst_evidence_per_task, s.analyst_evidence_chars)
        except (LLMError, ValidationError) as exc:
            reason = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
            note_llm_failure(run_id, reason)
            db.add_event(run_id, "analyst", "info", "LLM analysis was unusable — using deterministic analysis",
                         {"reason": reason})
            a = analyst.analyze_extractive(plan, evidence).model_copy(update={"source": "rule_fallback",
                                                                               "note": reason})
    else:
        a = analyst.analyze_extractive(plan, evidence)
    kinds = {k: sum(c.kind == k for c in a.claims) for k in ("fact", "computed", "interpretation")}
    by_llm = sum(c.origin == "llm" for c in a.claims)
    who = {"llm": "LLM analyst", "rule": "Rule-based analyst", "rule_fallback": "Rule-based analyst (LLM fallback)"}
    db.add_event(run_id, "analyst", "completed",
                 f"{who[a.source]}: {len(a.claims)} claims ({kinds['fact']} facts, {kinds['computed']} calculations, "
                 f"{kinds['interpretation']} interpretations) and {len(a.metrics)} metrics"
                 + (f"; {len(a.issues)} data issue(s) reported" if a.issues else "")
                 + (f" — {by_llm} written by the LLM, calculations by Python" if a.source == "llm" else ""),
                 {**kinds, "source": a.source, "note": a.note, "llm_claims": by_llm,
                  "issues": [i.model_dump() for i in a.issues]})
    return {"analysis": a.model_dump()}


def verifier_node(state: ResearchState) -> dict:
    run_id, attempt = state["run_id"], state.get("attempt", 0)
    plan = ResearchPlan.model_validate(state["plan"])
    a = Analysis.model_validate(state["analysis"])
    evidence = [Evidence.model_validate(e) for e in state.get("evidence", [])]
    db.add_event(run_id, "verifier", "running", f"Checking {len(a.claims)} claims against cited evidence")
    llm = llm_for(run_id)
    v = verifier.verify(a, evidence, [t.task_id for t in plan.tasks], attempt, llm,
                        usage_for(run_id) if llm else None, get_settings().verifier_llm_scope)
    will_retry = v.verdict == "FAIL" and attempt < get_settings().max_verification_retries and v.retry_task_ids
    msg = f"{v.verdict}: {v.supported}/{v.checked} claims supported"
    if v.llm_critique and v.llm_critique["status"] == "failed":
        note_llm_failure(run_id, v.llm_critique["note"])
    if v.llm_critique:
        c = v.llm_critique
        msg += {"ok": f" (deterministic checks + LLM critique of {c['checked']} claim(s), {c['downgraded']} downgraded)",
                "skipped": " (deterministic checks; LLM critique skipped)",
                "failed": " (deterministic checks only — LLM critique failed)"}[c["status"]]
    else:
        msg += " (deterministic checks)"
    if will_retry:
        msg += f" — sending tasks {', '.join(v.retry_task_ids)} back for more research"
    db.add_event(run_id, "verifier", "completed" if v.verdict == "PASS" else "info", msg,
                 {"verdict": v.verdict, "flagged": [c.model_dump() for c in v.checks if not c.supported],
                  "llm_critique": v.llm_critique,
                  "retry_task_ids": v.retry_task_ids if will_retry else []})
    queue = [{"task": t.model_dump(), "retry": True} for t in plan.tasks if t.task_id in v.retry_task_ids] \
        if will_retry else []
    return {"verification": v.model_dump(), "attempt": attempt + 1, "queue": queue}


def route_after_verify(state: ResearchState):
    return "dispatcher" if state.get("queue") else "reporter"


def reporter_node(state: ResearchState) -> dict:
    run_id = state["run_id"]
    db.add_event(run_id, "reporter", "running", "Writing the report from verified claims")
    llm = llm_for(run_id)
    plan = ResearchPlan.model_validate(state["plan"])
    a = Analysis.model_validate(state["analysis"])
    v = Verification.model_validate(state["verification"])
    failed = {x["task_id"]: x.get("error", "") for x in state.get("research_log", []) if x["source"] == "failed"}
    r = reporter.build_report(
        state["query"], plan, a, v, [Evidence.model_validate(e) for e in state.get("evidence", [])],
        state["mode"], state["config"]["retrieval"], llm, usage_for(run_id) if llm else None, failed)
    if r["narrative"]["source"] == "template_fallback":
        note_llm_failure(run_id, r["narrative"]["note"])
    r["execution"] = ex = execution_summary(state, plan, a, v, r)
    if state["mode"] == "llm" and ex["fallbacks"]:
        r["limitations"].insert(0, "LLM mode, but these stages fell back to deterministic methods: "
                                   + ", ".join(ex["fallbacks"]) + " (see Agent Monitor events).")
    who = {"llm": "LLM-written sections (guarded)", "template": "template sections",
           "template_fallback": "template sections (LLM fallback)"}[r["narrative"]["source"]]
    db.add_event(run_id, "reporter", "completed",
                 f"Report ready with {who}: {sum(len(x) for x in r['findings'].values())} verified findings, "
                 f"{len(r['references'])} references"
                 + (f"; {len(r['narrative']['rejected'])} LLM section(s) rejected by the guard"
                    if r["narrative"]["rejected"] else ""),
                 {"narrative_source": r["narrative"]["source"], "rejected": r["narrative"]["rejected"]})
    return {"report": r}


def execution_summary(state, plan: ResearchPlan, a: Analysis, v: Verification, r: dict) -> dict:
    """Which stages actually used the LLM in this run — shown on the report, never assumed."""
    log = [x for x in state.get("research_log", []) if not x["retry"]]
    llm_tasks = sum(x["source"] == "llm" for x in log)
    log = [x for x in log if x["source"] != "failed"] or log
    research = "rule" if all(x["source"] in ("rule", "failed") for x in log) else (
        "llm" if llm_tasks == len(log) else ("rule_fallback" if llm_tasks == 0 else "partial"))
    crit = v.llm_critique["status"] if v.llm_critique else None
    stages = {
        "planner": plan.planner_source,
        "researcher": research,
        "analyst": a.source,
        "verifier": {None: "rule", "ok": "rule+llm", "skipped": "rule", "failed": "rule_fallback"}[crit],
        "reporter": {"llm": "llm", "template": "rule", "template_fallback": "rule_fallback"}[r["narrative"]["source"]],
    }
    return {"mode": state["mode"], "llm": (state["config"].get("llm") if isinstance(state["config"], dict) else None),
            "stages": stages, "research_tasks_with_llm": f"{llm_tasks}/{len(log)}",
            "llm_unavailable_reason": _broken.get(state["run_id"]),
            "fallbacks": [k for k, x in stages.items() if x in ("rule_fallback", "partial")]}


def build_graph():
    g = StateGraph(ResearchState)
    g.add_node("planner", planner_node)
    g.add_node("dispatcher", dispatcher_node)
    g.add_node("researcher", researcher_node)
    g.add_node("analyst", analyst_node)
    g.add_node("verifier", verifier_node)
    g.add_node("reporter", reporter_node)
    g.add_edge(START, "planner")
    g.add_edge("planner", "dispatcher")
    g.add_conditional_edges("dispatcher", route_dispatch, ["researcher", "analyst"])
    g.add_edge("researcher", "dispatcher")
    g.add_edge("analyst", "verifier")
    g.add_conditional_edges("verifier", route_after_verify, ["dispatcher", "reporter"])
    g.add_edge("reporter", END)
    return g.compile()


_graph = None


def graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_graph(run_id: str, query: str, config: dict, mode: str) -> dict[str, Any]:
    s = get_settings()
    _modes[run_id] = mode
    t0 = time.perf_counter()
    batches = math.ceil(s.max_research_tasks / s.max_parallel_researchers)
    final = graph().invoke({"run_id": run_id, "query": query, "config": config, "mode": mode,
                            "evidence": [], "retrieval_ms": [], "research_log": []},
                           {"recursion_limit": 12 + 2 * (batches + 1) * (s.max_verification_retries + 1) + 6,
                            "max_concurrency": s.max_parallel_researchers})
    final["latency_ms"] = (time.perf_counter() - t0) * 1000
    return final
