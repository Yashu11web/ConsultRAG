# Document ingestion

Code: `backend/app/ingestion/pdf.py`, `backend/app/ingestion/service.py`.

```mermaid
flowchart LR
    U[Upload .pdf] --> V[validate: header, size, not empty]
    V --> D{SHA-256 duplicate?}
    D -- yes --> X[409 already uploaded]
    D -- no --> P[PyMuPDF page text]
    P --> C[clean: soft hyphens, line-break hyphens, whitespace]
    C --> K[chunk: 180-word windows, 40 overlap, never across pages]
    K --> M[metadata: company, report year, section, fiscal years mentioned]
    M --> E[embed MiniLM] --> Q[(Qdrant)]
    M --> S[(SQLite chunks)]
```

| Step | Behaviour |
|---|---|
| Validation | `%PDF` header, `MAX_UPLOAD_MB` (25), not empty. Encrypted PDFs and PDFs with no extractable text (scans) are rejected with a clear 422 — there is no OCR. |
| Duplicates | SHA-256 of the bytes; a re-upload returns 409 with the existing document's id. |
| Chunking | Word windows that never cross a page boundary, so every chunk cites exactly one page. The most recent heading-like line becomes the chunk's `section`. |
| Company | First-page line containing Inc/Ltd/Group/Corp/plc/… (editable in the UI). |
| Report year | Latest year mentioned on page 1, stored as `FY2025` (editable). This is the year the **document** reports on. |
| Fiscal years | Every year each **chunk** mentions (`FY2023`, `2022-23` → `FY2023`, `FY24` → `FY2024`), stored per chunk in SQLite and as a Qdrant payload list. |
| Failure | A failed ingestion marks the document `failed`, deletes its vectors and file, and reports the reason. |
| Upgrade | `backfill_metadata()` runs at startup and adds fiscal years and canonical report years to libraries indexed by older versions. |

**Why two kinds of year?** An FY2025 annual report contains FY2023–FY2025 figures. Filtering documents by report year can't answer "revenue in FY2024", so retrieval filters chunks by the years they *mention*, and the analyst filters extracted figures by *their own* year. See [ADR-0003](adr/0003-report-year-vs-figure-years.md).
