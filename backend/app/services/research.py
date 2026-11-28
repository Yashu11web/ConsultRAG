"""Runs research jobs in background threads and persists results."""
from __future__ import annotations

import json
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

from app.config import get_settings
from app.database import db
from app.graph import workflow
from app.models.schemas import ResearchRequest
from app.services import llm as llm_mod
from app.services.llm import LLMError, get_llm

log = logging.getLogger("consultrag.research")
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="research")


class ModeUnavailable(ValueError):
    """LLM mode requested but no LLM provider is configured."""


def current_mode() -> str:
    """Default mode for new runs: 'llm' when a provider is configured, else 'deterministic'."""
    return "llm" if (llm_mod._override is not None or get_settings().llm_enabled) else "deterministic"


def _config(req: ResearchRequest) -> dict:
    # years arrive canonical ("FY2024") — ResearchRequest validates and normalises them
    return {"top_k": req.top_k, "retrieval": req.retrieval, "document_ids": req.document_ids or None,
            "companies": req.companies or None, "financial_years": req.financial_years or None,
            "report_years": req.report_years or None}


def _resolve_mode(req: ResearchRequest) -> str:
    if req.mode == "llm" and current_mode() != "llm":
        raise ModeUnavailable("LLM mode requested but no LLM provider is configured "
                              "(set LLM_PROVIDER=ollama and LLM_MODEL in the backend .env).")
    return req.mode or current_mode()


def _preflight(mode: str) -> tuple[dict | None, str | None]:
    """LLM mode: which provider/model the run will use, or why it cannot start. A live health
    check runs for local providers (Ollama); hosted providers are not called here."""
    if mode != "llm":
        return None, None
    try:
        provider = get_llm()
    except LLMError as exc:
        return None, f"LLM mode: provider misconfigured — {exc}"
    info = {"provider": provider.name, "model": provider.model}
    if llm_mod._override is None:
        h = provider.health()
        if h.get("checked") and not (h.get("reachable") and h.get("model_available")):
            return info, f"LLM mode: model not usable — {h.get('error')}"
    return info, None


def _create(req: ResearchRequest, origin: str) -> tuple[str, dict, str, str | None]:
    run_id = "run_" + uuid.uuid4().hex[:10]
    config = _config(req)
    mode = _resolve_mode(req)
    llm_info, problem = _preflight(mode)
    config["llm"] = llm_info
    db.execute("INSERT INTO research_runs (id, query, status, mode, config, created_at, origin) "
               "VALUES (?,?,?,?,?,?,?)",
               (run_id, req.query, "running", mode, json.dumps(config), db.now_iso(), origin))
    db.add_event(run_id, "system", "info",
                 (f"Run started in local LLM mode ({llm_info['provider']} · {llm_info['model']})"
                  if mode == "llm" and llm_info else
                  "Run started in LLM mode" if mode == "llm" else
                  "Run started in deterministic mode (rule-based agents, no model calls)"),
                 {"execution_mode": mode, "llm": llm_info})
    if problem:                       # fail before any agent runs — no agent events are written
        _fail(run_id, problem)
    return run_id, config, mode, problem


def start(req: ResearchRequest) -> str:
    run_id, config, mode, problem = _create(req, "user")
    if not problem:
        threading.Thread(target=_supervise, args=(run_id, req.query, config, mode), daemon=True).start()
    return run_id


def run_sync(req: ResearchRequest, origin: str = "user") -> str:
    """Used by tests and the evaluation lab."""
    run_id, config, mode, problem = _create(req, origin)
    if not problem:
        _execute(run_id, req.query, config, mode)
    return run_id


def _supervise(run_id, query, config, mode):
    fut = _pool.submit(_execute, run_id, query, config, mode)
    try:
        fut.result(timeout=get_settings().research_timeout_s)
    except FutureTimeout:
        _fail(run_id, f"Timed out after {get_settings().research_timeout_s:.0f}s")


def _fail(run_id, msg):
    db.execute("UPDATE research_runs SET status='failed', error=?, finished_at=? WHERE id=? AND status='running'",
               (msg[:1000], db.now_iso(), run_id))
    db.add_event(run_id, "system", "failed", msg[:300])


def _execute(run_id, query, config, mode):
    try:
        final = workflow.run_graph(run_id, query, config, mode)
        usage = workflow.pop_usage(run_id)
        report = final["report"]
        report["stats"] = {
            "latency_ms": round(final["latency_ms"], 1),
            "retrieval_ms": [round(x, 1) for x in final.get("retrieval_ms", [])],
            "evidence_count": len(final.get("evidence", [])),
            "tokens": {"input": usage.input_tokens, "output": usage.output_tokens,
                       "total": usage.total, "llm_calls": usage.calls},
        }
        report["evidence"] = final.get("evidence", [])
        report["claims_all"] = final["analysis"]["claims"]
        db.execute("UPDATE research_runs SET status='completed', report=?, verification=?, latency_ms=?, tokens=?, "
                   "finished_at=? WHERE id=? AND status='running'",
                   (json.dumps(report), json.dumps(final["verification"]), final["latency_ms"], usage.total,
                    db.now_iso(), run_id))
        db.add_event(run_id, "system", "completed", f"Run finished in {final['latency_ms'] / 1000:.1f}s")
    except Exception as exc:  # surfaced to the UI
        log.exception("research run %s failed", run_id)
        spent = workflow.pop_usage(run_id)
        _fail(run_id, f"{type(exc).__name__}: {exc}")
        db.execute("UPDATE research_runs SET tokens=? WHERE id=?", (spent.total, run_id))   # cost of a failed run


def get_run(run_id: str) -> dict | None:
    r = db.row("SELECT * FROM research_runs WHERE id=?", (run_id,))
    if not r:
        return None
    for k in ("config", "report", "verification"):
        r[k] = json.loads(r[k]) if r.get(k) else None
    return r


def events(run_id: str, after_id: int = 0) -> list[dict]:
    out = db.rows("SELECT * FROM run_events WHERE run_id=? AND id>? ORDER BY id", (run_id, after_id))
    for e in out:
        e["data"] = json.loads(e["data"]) if e["data"] else None
    return out
