# ADR-0003 — Separate document report year from figure years
**Context.** An FY2025 annual report contains FY2023–FY2025 figures. v1.0 stored one year per document and filtered by it, so "FY2024 revenue" excluded the FY2025 report, which holds the FY2024 comparatives. Planner-extracted years were not passed to retrieval at all.
**Decision.** Three levels:
* the document's **report year** (an optional user filter);
* the **fiscal years each chunk mentions** (a list payload in Qdrant and a column in SQLite, used to filter financial tasks);
* each extracted **metric's own year** (the analyst keeps only target years and reports missing ones).

Years are canonical `FY<end year>`; `2023-24` → `FY2024`.

**Alternatives.** Document-year filter only (wrong answers). No filtering (every year mixed into calculations).
**Consequences.** A chunk that mentions a year may still lack the figure, so the analyst checks again and reports `missing_year`. Narrative topics (risks, strategy) are not year-filtered at retrieval.
