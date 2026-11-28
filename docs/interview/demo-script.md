# Demo script (8–10 minutes)

**Before the demo:** `ollama serve` running with `qwen3:4b` pulled; backend and frontend started; sample PDFs loaded (`python scripts/load_sample_documents.py`). Start one LLM-mode run ~15 minutes before the demo so a finished LLM report is ready (it takes minutes on a laptop).

1. **Overview (30 s):** real statistics from the database; the sidebar shows "Local LLM mode · qwen3:4b" and a green "ready" health dot.
2. **Settings (45 s):** LLM provider health card (reachable, model available, version), concurrency 1, thinking off, context 8192. Point out that the API key is never sent to the browser.
3. **Documents (1 min):** upload a PDF; show detected company and report year; explain report year vs the per-chunk fiscal years.
4. **Research Studio, deterministic (1.5 min):** choose Deterministic mode and ask "Compare Northwind, Aurora and Cobalt financial performance and risks". It finishes in seconds. Show the coverage card, the metrics table with basis/unit/page, computed growth (Python) and template sections. Click a citation to open the PDF page.
5. **The pre-run LLM report (3 min):**
   * The execution chips show which stages were LLM.
   * The "LLM-written · checked" badges.
   * The executive summary's citations, which were repaired automatically.
   * The "USD 9 million" diesel sensitivity found by the LLM analyst, which the deterministic mode missed.
   * The flagged and rejected items, if any.
6. **Agent Monitor (1.5 min):**
   * The planner source and query type.
   * A researcher's LLM review: the checklist ✓/✗, then "LLM requested → retrieve_document_page(…) — Python executed (+1 passage)".
   * The verifier line "deterministic checks + LLM critique of N claims".
7. **Evaluation Lab (1 min):** retrieval strategies table; explain ground truth vs self-check vs LLM-as-judge labels; dense vs hybrid + rerank.
8. **Close (30 s):** one sentence on the design rule: *the LLM proposes, Python verifies and computes.*

**Fallback if Ollama misbehaves live:** switch the run to Deterministic mode. The UI shows why LLM mode is unavailable, which itself demonstrates the health check and the no-silent-fallback rule.
