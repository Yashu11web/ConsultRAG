"""FastAPI entry point: `uvicorn app.main:app --reload --port 8000` (from backend/)."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import get_settings
from app.database import db

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
log = logging.getLogger("consultrag")


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    from app.ingestion.service import backfill_metadata
    backfill_metadata()          # upgrade libraries indexed before per-chunk fiscal years existed
    # runs interrupted by a restart can never finish — mark them
    db.execute("UPDATE research_runs SET status='failed', error='Interrupted by server restart' "
               "WHERE status='running'")
    log.info("ConsultRAG ready (data dir: %s, mode: %s)", get_settings().data_dir,
             "llm" if get_settings().llm_enabled else "deterministic")
    yield


app = FastAPI(title="ConsultRAG API", version="1.0.0", lifespan=lifespan,
              description="Multi-agent RAG research and business-intelligence platform")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in get_settings().cors_origins.split(",") if o.strip()],
    allow_methods=["*"], allow_headers=["*"],
)


@app.middleware("http")
async def access_log(request: Request, call_next):
    t0 = time.perf_counter()
    resp = await call_next(request)
    if not request.url.path.endswith("/events"):
        log.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, resp.status_code,
                 (time.perf_counter() - t0) * 1000)
    return resp


app.include_router(router)
