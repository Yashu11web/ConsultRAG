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
from app.services.llm import get_llm

log = logging.getLogger("consultrag.research")
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="research")


def current_mode() -> str:
    return "llm" if get_llm() is not None else "extractive"


def _norm_years(years):
    return [y.upper().replace("FY", "").strip() for y in years] if years else None


def start(req: ResearchRequest) -> str:
    run_id = "run_" + uuid.uuid4().hex[:10]
    config = {"top_k": req.top_k, "retrieval": req.retrieval, "document_ids": req.document_ids or None,
              "companies": req.companies or None, "financial_years": _norm_years(req.financial_years)}
    mode = current_mode()
    db.execute("INSERT INTO research_runs (id, query, status, mode, config, created_at) VALUES (?,?,?,?,?,?)",
               (run_id, req.query, "running", mode, json.dumps(config), db.now_iso()))
    db.add_event(run_id, "system", "info",
                 "Run started in " + ("LLM mode" if mode == "llm" else
                                      "extractive demo mode (no LLM configured — no generated text)"))
    threading.Thread(target=_supervise, args=(run_id, req.query, config, mode), daemon=True).start()
    return run_id


def run_sync(req: ResearchRequest, origin: str = "user") -> str:
    """Used by tests and the evaluation lab."""
    run_id = "run_" + uuid.uuid4().hex[:10]
    config = {"top_k": req.top_k, "retrieval": req.retrieval, "document_ids": req.document_ids or None,
              "companies": req.companies or None, "financial_years": _norm_years(req.financial_years)}
    mode = current_mode()
    db.execute("INSERT INTO research_runs (id, query, status, mode, config, created_at, origin) "
               "VALUES (?,?,?,?,?,?,?)", (run_id, req.query, "running", mode, json.dumps(config), db.now_iso(), origin))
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
        workflow.pop_usage(run_id)
        _fail(run_id, f"{type(exc).__name__}: {exc}")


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
