"""Document ingestion: validate → extract → chunk → metadata → embed → store."""
from __future__ import annotations

import hashlib
import logging
import re
import uuid

from app.config import get_settings
from app.database import db
from app.ingestion.pdf import PDFError, chunk_pages, detect_years, extract_pages, validate_pdf_bytes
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


def ingest(filename: str, data: bytes, company: str | None = None, financial_year: str | None = None) -> dict:
    s = get_settings()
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
            years = detect_years(pages[0].text)
            financial_year = years[-1] if years else None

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
                "text": c.text,
            }
            for i, c in enumerate(chunks)
        ]
        vectors = models.embed([r["text"] for r in records])
        vector_store.upsert(records, vectors)
        with db.get_conn() as conn:
            conn.executemany(
                "INSERT INTO chunks (id, document_id, page_number, section, company, financial_year, text) "
                "VALUES (:id, :document_id, :page_number, :section, :company, :financial_year, :text)",
                records,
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
    financial_year = financial_year if financial_year is not None else doc["financial_year"]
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
