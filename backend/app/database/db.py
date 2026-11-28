"""SQLite persistence: documents, chunks, research runs, agent events, evaluations.

Plain sqlite3 on purpose — the schema is small and explicit SQL is easier to
explain than an ORM. One connection per call keeps it thread-safe for the
parallel research workers.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone

from app.config import get_settings

_init_lock = threading.Lock()
_initialized_for: str | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL,
    pages INTEGER DEFAULT 0,
    chunks INTEGER DEFAULT 0,
    company TEXT,
    financial_year TEXT,
    status TEXT NOT NULL,          -- processing | indexed | failed
    error TEXT,
    uploaded_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    section TEXT,
    company TEXT,
    financial_year TEXT,           -- reporting year of the parent document
    fiscal_years TEXT,             -- comma-separated fiscal years MENTIONED in this chunk
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
CREATE TABLE IF NOT EXISTS research_runs (
    id TEXT PRIMARY KEY,
    query TEXT NOT NULL,
    status TEXT NOT NULL,          -- running | completed | failed
    mode TEXT NOT NULL,            -- llm | extractive
    origin TEXT NOT NULL DEFAULT 'user',   -- user | evaluation
    config TEXT NOT NULL,
    report TEXT,
    verification TEXT,
    error TEXT,
    latency_ms REAL,
    tokens INTEGER,
    created_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS run_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES research_runs(id) ON DELETE CASCADE,
    ts TEXT NOT NULL,
    agent TEXT NOT NULL,
    status TEXT NOT NULL,          -- pending | running | completed | failed | info
    message TEXT NOT NULL,
    data TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_run ON run_events(run_id);
CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    dataset TEXT NOT NULL,
    results TEXT NOT NULL
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    path = get_settings().db_path
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db() -> None:
    global _initialized_for
    path = str(get_settings().db_path)
    with _init_lock:
        if _initialized_for == path:
            return
        conn = _connect()
        conn.executescript(SCHEMA)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(research_runs)")}
        if "origin" not in cols:      # migrate databases created before the column existed
            conn.execute("ALTER TABLE research_runs ADD COLUMN origin TEXT NOT NULL DEFAULT 'user'")
        if "fiscal_years" not in {r[1] for r in conn.execute("PRAGMA table_info(chunks)")}:
            conn.execute("ALTER TABLE chunks ADD COLUMN fiscal_years TEXT")   # backfilled by ingestion
        conn.commit()
        conn.close()
        _initialized_for = path


@contextmanager
def get_conn():
    init_db()
    conn = _connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def rows(sql: str, params: tuple = ()) -> list[dict]:
    with get_conn() as c:
        return [dict(r) for r in c.execute(sql, params).fetchall()]


def row(sql: str, params: tuple = ()) -> dict | None:
    r = rows(sql, params)
    return r[0] if r else None


def execute(sql: str, params: tuple = ()) -> None:
    with get_conn() as c:
        c.execute(sql, params)


def add_event(run_id: str, agent: str, status: str, message: str, data: dict | None = None) -> None:
    execute(
        "INSERT INTO run_events (run_id, ts, agent, status, message, data) VALUES (?,?,?,?,?,?)",
        (run_id, now_iso(), agent, status, message, json.dumps(data) if data else None),
    )
