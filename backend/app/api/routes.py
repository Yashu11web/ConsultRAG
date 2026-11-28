"""REST + SSE API. The frontend never sees API keys — only the mode in use."""
from __future__ import annotations

import asyncio
from typing import Literal
import json

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from app.config import get_settings
from app.database import db
from app.evaluation import runner
from app.ingestion import service as ingestion
from app.ingestion.pdf import PDFError
from app.models.schemas import DocumentMetaUpdate, ResearchRequest
from app.retrieval import vector_store
from app.agents.reporter import to_markdown, to_pdf
from app.services import research
from app.services.llm import llm_status

router = APIRouter(prefix="/api")


# ------------------------------------------------------------------ health / settings
@router.get("/health")
def health():
    """Liveness + dependencies: database and vector store must answer (503 otherwise).
    The LLM is reported, not required — deterministic mode works without it."""
    checks = {}
    try:
        db.row("SELECT 1 AS ok")
        checks["database"] = "ok"
    except Exception as exc:                     # noqa: BLE001
        checks["database"] = f"error: {type(exc).__name__}"
    try:
        vector_store.count()
        checks["vector_store"] = "ok"
    except Exception as exc:                     # noqa: BLE001
        checks["vector_store"] = f"error: {type(exc).__name__}"
    ok = all(v == "ok" for v in checks.values())
    body = {"status": "ok" if ok else "degraded", "mode": research.current_mode(), "checks": checks}
    if not ok:
        raise HTTPException(503, body)
    return body


@router.get("/llm/status")
def llm_status_view():
    """Configured provider/model and live health (Ollama). Never includes the API key."""
    return llm_status()


@router.get("/settings")
def settings_view():
    s = get_settings()
    mode = research.current_mode()
    return {
        "mode": mode,
        "mode_description": ("Default for new runs: local LLM mode — agents call the configured model, with "
                             "deterministic checks still applied. Deterministic mode can be chosen per run."
                             if mode == "llm" else
                             "Deterministic mode: rule-based planning, extraction, arithmetic, verification and "
                             "template reports — no model is called. Configure LLM_PROVIDER to enable LLM mode."),
        "modes_available": ["deterministic", "llm"] if mode == "llm" else ["deterministic"],
        "llm_provider": s.llm_provider or None,
        "llm_model": s.llm_model or None,
        "llm_key_configured": bool(s.llm_api_key),          # never the key itself
        "embedding_model": s.embedding_model,
        "reranker_model": s.reranker_model,
        "vector_store": "qdrant (server)" if s.qdrant_url else "qdrant (embedded, local disk)",
        "chunk_size_words": s.chunk_size_words,
        "chunk_overlap_words": s.chunk_overlap_words,
        "default_top_k": s.default_top_k,
        "rrf_k": s.rrf_k,
        "max_verification_retries": s.max_verification_retries,
        "max_concurrent_llm_calls": s.max_concurrent_llm_calls,
        "researcher_llm_rounds": s.researcher_llm_rounds,
        "verifier_llm_scope": s.verifier_llm_scope,
        "llm_think": s.llm_think,
        "llm_num_ctx": s.llm_num_ctx,
        "llm_timeout_s": s.llm_timeout_s,
        "research_timeout_s": s.research_timeout_s,
        "max_research_tasks": s.max_research_tasks,
        "max_parallel_researchers": s.max_parallel_researchers,
        "verifier_support_threshold": s.verifier_support_threshold,
        "max_upload_mb": s.max_upload_mb,
    }


# ------------------------------------------------------------------ documents
@router.post("/documents", status_code=201)
async def upload(file: UploadFile = File(...), company: str | None = Form(None),
                 financial_year: str | None = Form(None)):
    limit = get_settings().max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File exceeds {get_settings().max_upload_mb} MB limit")
    try:
        return await asyncio.to_thread(ingestion.ingest, file.filename or "upload.pdf", data,
                                       (company or "").strip() or None, (financial_year or "").strip() or None)
    except ingestion.DuplicateDocument as d:
        raise HTTPException(409, f"Already uploaded as '{d.existing['name']}' ({d.existing['id']})")
    except ValueError as e:                     # PDFError and invalid metadata (e.g. year)
        raise HTTPException(422, str(e))


@router.get("/documents")
def list_documents():
    return db.rows("SELECT * FROM documents ORDER BY uploaded_at DESC")


@router.get("/documents/{doc_id}")
def get_document(doc_id: str):
    d = db.row("SELECT * FROM documents WHERE id=?", (doc_id,))
    if not d:
        raise HTTPException(404, "Document not found")
    d["sections"] = db.rows("SELECT section, COUNT(*) AS chunks, MIN(page_number) AS first_page FROM chunks "
                            "WHERE document_id=? GROUP BY section ORDER BY first_page", (doc_id,))
    return d


@router.get("/documents/{doc_id}/chunks")
def document_chunks(doc_id: str, page: int | None = None):
    sql, params = "SELECT * FROM chunks WHERE document_id=?", [doc_id]
    if page is not None:
        sql += " AND page_number=?"
        params.append(page)
    return db.rows(sql + " ORDER BY id", tuple(params))


@router.patch("/documents/{doc_id}")
def patch_document(doc_id: str, body: DocumentMetaUpdate):
    try:
        d = ingestion.update_metadata(doc_id, body.company, body.financial_year)
    except ValueError as e:
        raise HTTPException(422, str(e))
    if not d:
        raise HTTPException(404, "Document not found")
    return d


@router.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str):
    if not ingestion.delete_document(doc_id):
        raise HTTPException(404, "Document not found")
    return Response(status_code=204)


@router.get("/documents/{doc_id}/file")
def document_file(doc_id: str):
    d = db.row("SELECT name FROM documents WHERE id=?", (doc_id,))
    path = get_settings().upload_dir / f"{doc_id}.pdf"
    if not d or not path.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(path, media_type="application/pdf",
                        headers={"Content-Disposition": f'inline; filename="{d["name"]}"'})


@router.get("/library/years")
def library_years():
    """Two different year lists, kept apart on purpose:
    report_years  — the year each indexed document reports on (document metadata)
    fiscal_years  — years mentioned in indexed passages, up to the latest report year
                    (future targets such as "FY2028" in an outlook are excluded)."""
    reports = sorted({r["financial_year"] for r in db.rows(
        "SELECT DISTINCT financial_year FROM documents WHERE status='indexed' AND financial_year IS NOT NULL")},
        key=lambda y: int(y[2:]) if y[2:].isdigit() else 0)
    latest = max((int(y[2:]) for y in reports if y[2:].isdigit()), default=None)
    mentioned = set()
    for r in db.rows("SELECT c.fiscal_years FROM chunks c JOIN documents d ON d.id=c.document_id "
                     "WHERE d.status='indexed' AND c.fiscal_years IS NOT NULL AND c.fiscal_years != ''"):
        mentioned.update(r["fiscal_years"].split(","))
    fiscal = sorted((y for y in mentioned if latest is None or int(y[2:]) <= latest), key=lambda y: int(y[2:]))
    return {"report_years": reports, "fiscal_years": fiscal}


# ------------------------------------------------------------------ research
@router.post("/research", status_code=202)
def start_research(req: ResearchRequest):
    if not db.row("SELECT id FROM documents WHERE status='indexed' LIMIT 1"):
        raise HTTPException(400, "Upload at least one document before running research.")
    try:
        return {"run_id": research.start(req)}
    except research.ModeUnavailable as e:
        raise HTTPException(400, str(e))


@router.get("/research/{run_id}")
def get_research(run_id: str):
    r = research.get_run(run_id)
    if not r:
        raise HTTPException(404, "Run not found")
    r["events"] = research.events(run_id)
    return r


@router.get("/research/{run_id}/events")
async def stream_events(run_id: str):
    if not research.get_run(run_id):
        raise HTTPException(404, "Run not found")

    async def gen():
        last, idle = 0, 0
        while True:
            evs = await asyncio.to_thread(research.events, run_id, last)
            for e in evs:
                last = e["id"]
                yield f"id: {e['id']}\nevent: agent\ndata: {json.dumps(e)}\n\n"
            run = await asyncio.to_thread(research.get_run, run_id)
            if run["status"] != "running" and not evs:
                yield f"event: done\ndata: {json.dumps({'status': run['status']})}\n\n"
                return
            idle = 0 if evs else idle + 1
            if idle and idle % 30 == 0:
                yield ": keep-alive\n\n"
            await asyncio.sleep(0.4)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/research/{run_id}/export")
def export(run_id: str, format: str = Query("md", pattern="^(md|pdf|json)$")):
    r = research.get_run(run_id)
    if not r or not r.get("report"):
        raise HTTPException(404, "Report not available")
    rep = r["report"]
    if format == "md":
        return Response(to_markdown(rep), media_type="text/markdown",
                        headers={"Content-Disposition": f'attachment; filename="{run_id}.md"'})
    if format == "pdf":
        return Response(to_pdf(rep), media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{run_id}.pdf"'})
    return rep


@router.get("/history")
def history(limit: int = 50):
    out = db.rows("SELECT id, query, status, mode, latency_ms, tokens, created_at, finished_at, error, "
                  "verification FROM research_runs WHERE origin='user' ORDER BY created_at DESC LIMIT ?", (limit,))
    for r in out:
        v = json.loads(r.pop("verification")) if r.get("verification") else None
        r["verdict"] = v["verdict"] if v else None
        r["supported"] = v["supported"] if v else None
        r["checked"] = v["checked"] if v else None
    return out


@router.delete("/history/{run_id}", status_code=204)
def delete_run(run_id: str):
    db.execute("DELETE FROM research_runs WHERE id=?", (run_id,))
    return Response(status_code=204)


# ------------------------------------------------------------------ dashboard
@router.get("/stats")
def stats():
    docs = db.row("SELECT COUNT(*) n, COALESCE(SUM(pages),0) pages, COALESCE(SUM(chunks),0) chunks, "
                  "COUNT(DISTINCT company) companies FROM documents WHERE status='indexed'")
    runs = db.row("SELECT COUNT(*) n, AVG(latency_ms) avg_ms, COALESCE(SUM(tokens),0) tokens, "
                  "SUM(status='completed') completed, SUM(status='failed') failed FROM research_runs WHERE origin='user'")
    ver = db.rows("SELECT verification FROM research_runs WHERE verification IS NOT NULL AND origin='user'")
    checked = supported = 0
    for v in ver:
        vv = json.loads(v["verification"])
        checked += vv["checked"]; supported += vv["supported"]
    by_company = db.rows("SELECT COALESCE(company,'Unassigned') company, COUNT(*) docs, SUM(chunks) chunks "
                         "FROM documents WHERE status='indexed' GROUP BY company ORDER BY docs DESC")
    per_day = db.rows("SELECT substr(created_at,1,10) day, COUNT(*) runs FROM research_runs "
                      "WHERE origin='user' GROUP BY day ORDER BY day DESC LIMIT 14")
    recent = history(5)
    try:
        vectors = vector_store.count()
    except Exception:
        vectors = None
    return {
        "documents": docs["n"], "pages": docs["pages"], "chunks": docs["chunks"], "companies": docs["companies"],
        "vectors": vectors,
        "runs": runs["n"], "runs_completed": runs["completed"] or 0, "runs_failed": runs["failed"] or 0,
        "avg_latency_ms": round(runs["avg_ms"], 1) if runs["avg_ms"] else None,
        "tokens": runs["tokens"],
        "claims_checked": checked, "claims_supported": supported,
        "support_rate": round(supported / checked, 3) if checked else None,
        "by_company": by_company, "runs_per_day": list(reversed(per_day)), "recent_runs": recent,
        "mode": research.current_mode(),
    }


# ------------------------------------------------------------------ evaluation
class EvalRequest(BaseModel):
    dataset: str = "consultrag_eval.json"
    top_k: int = Field(default=3, ge=1, le=20)
    include_pipeline: bool = True
    modes: list[Literal["deterministic", "llm"]] | None = None     # pipelines to evaluate (default deterministic)
    question_ids: list[str] | None = None


@router.get("/evaluation/datasets")
def eval_datasets():
    return runner.list_datasets()


@router.post("/evaluation/run")
async def eval_run(req: EvalRequest):
    try:
        if req.modes and "llm" in req.modes and research.current_mode() != "llm":
            raise HTTPException(400, "LLM pipeline evaluation requested but no LLM provider is configured")
        return await asyncio.to_thread(runner.run_evaluation, req.dataset, req.top_k, req.include_pipeline,
                                       req.modes, req.question_ids)
    except FileNotFoundError:
        raise HTTPException(404, "Dataset not found")
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.get("/evaluation/results")
def eval_results():
    return runner.list_results()
