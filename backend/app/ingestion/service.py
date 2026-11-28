"""Document ingestion: validate → extract → chunk → metadata → embed → store."""
from __future__ import annotations

import hashlib
import logging
import re
import uuid

from app.agents.common import fiscal_years_in, normalize_fy
from app.config import get_settings
from app.database import db
from app.ingestion.pdf import PDFError, chunk_pages, extract_pages, validate_pdf_bytes
from app.retrieval import bm25, models, vector_store

log = logging.getLogger("consultrag.ingestion")

_COMPANY_LINE = re.compile(r"\b(Inc\.?|Ltd\.?|Limited|Corp\.?|Corporation|Group|plc|Holdings|LLC)\b")
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class DuplicateDocument(Exception):
    def __init__(self, existing: dict):
        self.existing = existing


def _guess_company(first_page: str) -> str | None:
    for line in first_page.split("\n")[:8]:
        if _COMPANY_LINE.search(line) and len(line) < 80:
            return line.strip()
    return None


def _canonical_year(value: str | None) -> str | None:
    """User-supplied reporting year -> 'FY2025'. Raises ValueError for unparseable input."""
    if value is None or not str(value).strip():
        return None
    fy = normalize_fy(str(value))
    if not fy:
        raise ValueError(f"Unrecognised financial year '{value}'. Use e.g. FY2025, 2025 or 2024-25.")
    return fy


def detect_report_year(first_page: str) -> str | None:
    """Reporting year of the document = the latest year mentioned on its first page.
    (An FY2025 annual report usually also contains FY2023/FY2024 comparatives —
    those are figure years, tracked per chunk in `fiscal_years`.)"""
    years = fiscal_years_in(first_page)
    return years[-1] if years else None


def ingest(filename: str, data: bytes, company: str | None = None, financial_year: str | None = None) -> dict:
    s = get_settings()
    financial_year = _canonical_year(financial_year)
    if not filename.lower().endswith(".pdf"):
        raise PDFError("Only .pdf files are accepted.")
    validate_pdf_bytes(data)

    sha = hashlib.sha256(data).hexdigest()
    existing = db.row("SELECT * FROM documents WHERE sha256 = ?", (sha,))
    if existing:
        raise DuplicateDocument(existing)

    doc_id = "doc_" + uuid.uuid4().hex[:10]
    safe = _SAFE_NAME.sub("_", filename)[:120]
    path = s.upload_dir / f"{doc_id}.pdf"
    db.execute(
        "INSERT INTO documents (id, name, sha256, size_bytes, status, uploaded_at, company, financial_year) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (doc_id, safe, sha, len(data), "processing", db.now_iso(), company, financial_year),
    )
    try:
        path.write_bytes(data)
        pages = extract_pages(data)
        company = company or _guess_company(pages[0].text)
        if not financial_year:
            financial_year = detect_report_year(pages[0].text)

        chunks = chunk_pages(pages)
        records = [
            {
                "id": f"{doc_id}_c{i:04d}",
                "document_id": doc_id,
                "document_name": safe,
                "page_number": c.page_number,
                "section": c.section,
                "company": company,
                "financial_year": financial_year,
                "fiscal_years": fiscal_years_in(c.text),
                "text": c.text,
            }
            for i, c in enumerate(chunks)
        ]
        vectors = models.embed([r["text"] for r in records])
        vector_store.upsert(records, vectors)
        with db.get_conn() as conn:
            conn.executemany(
                "INSERT INTO chunks (id, document_id, page_number, section, company, financial_year, fiscal_years, "
                "text) VALUES (:id, :document_id, :page_number, :section, :company, :financial_year, :fy, :text)",
                [{**r, "fy": ",".join(r["fiscal_years"])} for r in records],
            )
            conn.execute(
                "UPDATE documents SET status='indexed', pages=?, chunks=?, company=?, financial_year=? WHERE id=?",
                (len(pages), len(records), company, financial_year, doc_id),
            )
        bm25.invalidate()
        log.info("indexed %s: %d pages, %d chunks", safe, len(pages), len(records))
    except Exception as exc:
        db.execute("UPDATE documents SET status='failed', error=? WHERE id=?", (str(exc)[:500], doc_id))
        vector_store.delete_document(doc_id)
        path.unlink(missing_ok=True)
        log.warning("ingestion failed for %s: %s", safe, exc)
        raise
    return db.row("SELECT * FROM documents WHERE id = ?", (doc_id,))


def update_metadata(doc_id: str, company: str | None, financial_year: str | None) -> dict | None:
    """Re-tag a document; chunk metadata (SQLite + Qdrant payloads) follows."""
    doc = db.row("SELECT * FROM documents WHERE id = ?", (doc_id,))
    if not doc:
        return None
    company = company if company is not None else doc["company"]
    financial_year = _canonical_year(financial_year) if financial_year is not None else doc["financial_year"]
    with db.get_conn() as conn:
        conn.execute("UPDATE documents SET company=?, financial_year=? WHERE id=?", (company, financial_year, doc_id))
        conn.execute("UPDATE chunks SET company=?, financial_year=? WHERE document_id=?", (company, financial_year, doc_id))
    vector_store.set_document_payload(doc_id, {"company": company, "financial_year": financial_year})
    bm25.invalidate()
    return db.row("SELECT * FROM documents WHERE id = ?", (doc_id,))


def delete_document(doc_id: str) -> bool:
    doc = db.row("SELECT id FROM documents WHERE id = ?", (doc_id,))
    if not doc:
        return False
    vector_store.delete_document(doc_id)
    db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))   # chunks cascade
    (get_settings().upload_dir / f"{doc_id}.pdf").unlink(missing_ok=True)
    bm25.invalidate()
    return True


def backfill_metadata() -> int:
    """Upgrade libraries indexed before per-chunk fiscal years existed: canonicalise
    reporting years ("2025" -> "FY2025") and compute `fiscal_years` for every chunk,
    in SQLite and in the Qdrant payloads. Returns the number of chunks updated."""
    for d in db.rows("SELECT id, financial_year FROM documents WHERE financial_year IS NOT NULL"):
        fy = normalize_fy(d["financial_year"])
        if fy and fy != d["financial_year"]:
            with db.get_conn() as conn:
                conn.execute("UPDATE documents SET financial_year=? WHERE id=?", (fy, d["id"]))
                conn.execute("UPDATE chunks SET financial_year=?, fiscal_years=NULL WHERE document_id=?",
                             (fy, d["id"]))
    todo = db.rows("SELECT id, financial_year, text FROM chunks WHERE fiscal_years IS NULL")
    for c in todo:
        years = fiscal_years_in(c["text"])
        db.execute("UPDATE chunks SET fiscal_years=? WHERE id=?", (",".join(years), c["id"]))
        vector_store.set_chunk_payload(c["id"], {"fiscal_years": years, "financial_year": c["financial_year"]})
    if todo:
        bm25.invalidate()
        log.info("backfilled fiscal-year metadata for %d chunks", len(todo))
    return len(todo)
