# ConsultRAG

**A multi-agent RAG platform for business and financial research.** Upload annual reports and industry studies, ask a consulting-style question, and five cooperating agents plan the research, retrieve evidence in parallel, analyse it, verify every claim against its source passage, and write a cited report you can export to PDF or Markdown.

![Python](https://img.shields.io/badge/Python-3.12+-3776AB) ![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688) ![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C) ![Next.js](https://img.shields.io/badge/Next.js-15-000000) ![Qdrant](https://img.shields.io/badge/Qdrant-vector%20DB-DC244C) ![Tests](https://img.shields.io/badge/tests-82%20passing-2ea44f) ![License](https://img.shields.io/badge/license-MIT-blue)

> **What it does in one example.** *"Compare Northwind and Aurora's financial performance and risks over the last three years."*
> The planner splits this into 4 tasks (2 companies × 2 topics). Four researchers run at the same time with hybrid retrieval. The analyst pulls out revenue and net income for each year, works out growth rates, and states which company did better, keeping facts, calculations and interpretations as separate kinds of claim. The verifier checks that every number appears in the passage it cites and recomputes every percentage. The report shows only the claims that passed, and each one links to its PDF page.

| Research Studio | Evidence explorer | Evaluation Lab |
|---|---|---|
| ![Research Studio](docs/screenshots/research.png) | ![Citation opens source passage](docs/screenshots/citation.png) | ![Evaluation Lab](docs/screenshots/evaluation.png) |

---

## Contents
- [Features](#features)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [LLM mode vs extractive demo mode](#llm-mode-vs-extractive-demo-mode)
- [Evaluation](#evaluation)
- [API](#api)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)

## Features

| Area | What you get |
|---|---|
| **Document library** | PDF upload (drag and drop), SHA-256 duplicate detection, page-aware extraction (PyMuPDF), section detection, automatic company and year detection with manual editing, delete, and an in-app PDF viewer |
| **Hybrid retrieval** | Dense search (Sentence-Transformers + Qdrant) and BM25, fused with Reciprocal Rank Fusion, then re-scored by a cross-encoder. Filters by document, company and year. Near-duplicate passages are removed |
| **Five agents (LangGraph)** | Planner, parallel Researchers (`Send` fan-out), Business Analyst, Verifier/Critic with a bounded retry loop, and Report Generator |
| **Verification** | Checks that each citation exists, that every number in a claim appears in its evidence, recomputes growth rates, checks comparison direction, and tests support by verbatim or semantic match. An optional LLM judge runs on top |
| **Research Studio** | Live agent pipeline over SSE, the report, an evidence explorer where every `[T1.2]` citation opens the source passage and the PDF at that page, and Markdown/PDF export |
| **Agent Monitor** | Planner decomposition, per-task retrieval results, retries, verifier decisions, and an event timeline. It records actions and outcomes only, never hidden reasoning |
| **Evaluation Lab** | Recall@K, MRR, latency (mean and p95), citation accuracy, gold-fact accuracy (independent), verifier pass rate (self-check) and tokens for basic vector RAG, BM25, hybrid, hybrid with rerank, and the full multi-agent pipeline |
| **Overview / History / Settings** | Statistics computed from real data, run history with verdicts, and read-only configuration. API keys are never sent to the browser |
| **UX** | Dark/light theme, responsive layout with a mobile drawer, and loading, empty and error states throughout |

## Architecture

### System

```mermaid
flowchart LR
    U[Browser<br/>Next.js App Router] -->|/api/* rewrite| N[Next.js server]
    N -->|REST + SSE| A[FastAPI]
    A --> G[LangGraph workflow]
    A --> I[Ingestion<br/>PyMuPDF → chunks]
    I --> E[Sentence-Transformers<br/>all-MiniLM-L6-v2]
    E --> Q[(Qdrant<br/>vectors + payload)]
    I --> S[(SQLite<br/>docs · chunks · runs · events · evals)]
    G --> R[Hybrid retriever<br/>dense + BM25 → RRF → cross-encoder]
    R --> Q
    R --> S
    G -. optional .-> L[LLM provider<br/>Anthropic / OpenAI-compatible]
    G --> S
```

The browser only ever talks to the Next.js server, which proxies `/api/*` to FastAPI. The LLM key lives only in the backend `.env`.

### Agent graph

```mermaid
flowchart TD
    START((start)) --> P[Planner<br/>companies · years · topics → tasks<br/>task limit, coverage, company validation]
    P --> D{Dispatcher<br/>next batch of ≤ B tasks}
    D -->|Send × ≤B| R1[Researcher T1]
    D -->|Send × ≤B| R2[Researcher T2]
    D -->|Send × ≤B| R3[Researcher …]
    R1 & R2 & R3 -->|batch done| D
    D -->|queue empty| AN[Business Analyst<br/>facts · calculations · interpretations<br/>units · years · conflicts]
    AN --> V{Verifier}
    V -->|FAIL and retries left:<br/>queue flagged tasks, wider search| D
    V -->|PASS or budget spent| REP[Report Generator<br/>verified claims · coverage · data issues]
    REP --> END((end))
```

* **Parallelism:** the planner's conditional edge returns one `Send("researcher", task)` per task. `evidence` is an `Annotated[list, operator.add]` channel, so parallel researchers append to it without overwriting each other.
* **Batching:** a `dispatcher` node takes up to `MAX_PARALLEL_RESEARCHERS` tasks off the queue and fans them out with `Send`; when that batch finishes, it sends the next one. `max_concurrency` on the graph config enforces the same bound.
* **Task limit:** the planner may produce at most `MAX_RESEARCH_TASKS` tasks. Anything beyond that, and any task naming a company that isn't in the library, is listed in the report's **Research coverage** card as *skipped* — never dropped silently, and never turned into an unfiltered search.
* **Retry loop:** if any claim fails, the verifier queues only the tasks behind the flagged claims, and the dispatcher sends them back to the researchers. Each retry adds the original question to the query, doubles top-K, drops the fiscal-year chunk filter (the report-year filter is kept), and uses evidence ids like `T1r.3`. The retry budget is set by `MAX_VERIFICATION_RETRIES`.

### Years: reporting year vs figure years

An FY2025 annual report usually contains FY2023–FY2025 figures, so ConsultRAG keeps two kinds of year apart:

| | Where it lives | How it is used |
|---|---|---|
| **Report year** (`FY2025`) | Document metadata, detected from page 1 or edited in Documents | Optional document filter ("Report year of documents") |
| **Figure years** (`FY2023`, `FY2024`…) | Each chunk stores the years it *mentions*; each extracted metric has its own year | Chosen in Research Studio or read from the question ("in FY2024", "2023-24", "last three years"). Financial tasks search only chunks mentioning those years; the analyst then keeps only figures for those years and lists any missing year as a data issue |

A chunk mentioning a year does not guarantee that it holds a figure for that year, which is why the analyst checks again and reports gaps. Years are stored as `FY<end year>`; `2023-24`, `FY24` and `2024` are all accepted.
* **Observability:** every node writes structured events (`agent`, `status`, `message`, `data`) to SQLite, and the UI streams them over SSE.

### Retrieval pipeline

```mermaid
flowchart LR
    q[task query] --> D["Dense: embed → Qdrant top-30<br/>with metadata filter"]
    q --> B["BM25 top-30<br/>same filter"]
    D --> F["RRF fusion<br/>score = Σ 1/(60 + rank)"]
    B --> F
    F --> X[dedupe by id + text hash]
    X --> C["Cross-encoder rerank<br/>ms-marco-MiniLM-L6-v2"]
    C --> K["top-K evidence<br/>doc · page · section · score"]
```

### Claim lifecycle

```mermaid
sequenceDiagram
    participant An as Analyst
    participant Ve as Verifier
    participant Re as Reporter
    An->>Ve: C3 computed "Revenue +28.0% (1,240.5 → 1,588.1)" cites [T3.1]
    Ve->>Ve: inputs 1,240.5 and 1,588.1 present in T3.1? ✓
    Ve->>Ve: recompute (1588.1-1240.5)/1240.5 = 28.02% ✓
    An->>Ve: C9 fact "revenue of 9,999.9" cites [T1.1]
    Ve->>Ve: 9,999.9 not in T1.1 ✗ → FAIL, retry task T1
    Ve->>Re: verdict + per-claim checks
    Re->>Re: findings = supported claims · flagged claims listed separately
```

## Quick start

### Prerequisites
Python 3.12+ (tested on 3.13) and Node.js 20+ (tested on 22). On first run about 200 MB of embedding and reranker models are downloaded from Hugging Face.

### 1. Backend
```bash
cd backend
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only torch, smaller
pip install -r requirements-dev.txt
cp ../.env.example ../.env                                 # optional: add an LLM key
uvicorn app.main:app --reload --port 8000
```
Qdrant runs **embedded** (on local disk in `backend/data/qdrant`), so you don't need a separate service for local development.

### 2. Frontend
```bash
cd frontend
npm install
npm run dev                      # http://localhost:3000
```
If the API isn't on `localhost:8000`, set `BACKEND_URL`.

### 3. Load the sample library
```bash
python scripts/generate_sample_documents.py   # builds 4 fictional PDFs (already included)
python scripts/load_sample_documents.py       # uploads them through the API
```
The samples describe three fictional companies (Northwind Retail Group, Aurora Logistics Ltd, Cobalt Energy Corp) with three years of figures, plus a sector outlook report. **All numbers are invented.**

### Docker Compose
```bash
cp .env.example .env
docker compose up --build        # qdrant :6333 · api :8000 · web :3000
python scripts/load_sample_documents.py
```
In Compose the backend uses the Qdrant server (`QDRANT_URL=http://qdrant:6333`).

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | *(empty)* | `ollama` (local, no key), `anthropic`, or `openai` (any OpenAI-compatible API). Leave empty for extractive mode. Any other value is a startup error |
| `LLM_MODEL` / `LLM_API_KEY` | *(empty)* | Model id (required when a provider is set) and key (required for `anthropic`/`openai`, unused for `ollama`). Read only by the backend |
| `LLM_BASE_URL` | *(empty)* | Optional endpoint override. Ollama default: `http://localhost:11434` |
| `LLM_TIMEOUT_S` / `LLM_MAX_TOKENS` | `60` / `2000` | Per-call timeout; output cap (Ollama `options.num_predict`) |
| `QDRANT_URL` | *(empty → embedded)* | Qdrant server URL |
| `DATA_DIR` | `backend/data` | SQLite database, uploaded PDFs, embedded Qdrant |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Dense embedder |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L6-v2` | Cross-encoder |
| `CHUNK_SIZE_WORDS` / `CHUNK_OVERLAP_WORDS` | `180` / `40` | Chunking. Chunks never cross page boundaries |
| `DEFAULT_TOP_K` | `6` | Passages per research task |
| `MAX_RESEARCH_TASKS` | `24` | Planner cap. Tasks beyond it are reported as skipped |
| `MAX_PARALLEL_RESEARCHERS` | `4` | Batch size: researchers running at once |
| `MAX_VERIFICATION_RETRIES` | `1` | Verifier → researcher loops |
| `VERIFIER_SUPPORT_THRESHOLD` | `0.35` | Minimum cosine similarity for semantic support |
| `MAX_UPLOAD_MB` | `25` | Upload size limit |
| `RESEARCH_TIMEOUT_S` | `300` | A run is marked failed after this |
| `CORS_ORIGINS` | `http://localhost:3000` | Comma-separated |
| `BACKEND_URL` *(frontend)* | `http://localhost:8000` | Where the Next.js server proxies `/api/*` |

## LLM mode vs extractive demo mode

The app is fully usable **without an API key**, and the UI always says which mode a run used.

| Agent | LLM mode | Extractive demo mode (no key) |
|---|---|---|
| Planner | LLM decomposition, with guardrails (only known companies, at most 10 tasks) | Matches companies against the library; topics come from a keyword map |
| Researchers | Identical hybrid retrieval in both modes | Identical |
| Analyst | LLM writes structured claims (`fact` / `computed` / `interpretation`) as JSON | Parses metric rows, computes growth arithmetically, quotes sentences verbatim |
| Verifier | Deterministic checks **plus** an LLM judge that can only downgrade a claim | Deterministic checks only |
| Reporter | LLM recommendations grounded in verified claim ids | Rule-based recommendation templates, labelled as such |

Demo mode never pretends to be an LLM. Reports carry `mode: extractive`, recommendations are marked *rule-based*, and the token count is 0.

### LLM providers

| Provider | Endpoint | Needs | Notes |
|---|---|---|---|
| `ollama` | `POST {LLM_BASE_URL or http://localhost:11434}/api/chat` | `LLM_MODEL` | Local; no key and no `Authorization` header. JSON calls use Ollama's native `"format": "json"`; `LLM_MAX_TOKENS` → `options.num_predict`; tokens from `prompt_eval_count` / `eval_count`. A reasoning model's `thinking` field is never used or logged |
| `anthropic` | `/v1/messages` | `LLM_MODEL`, `LLM_API_KEY` | |
| `openai` | `/chat/completions` (any OpenAI-compatible server) | `LLM_MODEL`, `LLM_API_KEY` | |

```bash
# local model, no key
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:4b
LLM_BASE_URL=http://localhost:11434
```
Connection failures, HTTP errors and malformed responses become `LLMError`, and the run is marked failed with that message.

Ollama options: `LLM_THINK` (default `false`, so qwen3 writes no hidden reasoning tokens), `LLM_NUM_CTX` (default 8192; Ollama's small default silently truncates long prompts), `LLM_TEMPERATURE` (0.2), and `MAX_CONCURRENT_LLM_CALLS` (default 1: one local inference at a time, while retrieval stays parallel). Agents pass a JSON Schema to `complete_json(..., schema=)`, and Ollama constrains decoding to it. With qwen3, the generic `"format": "json"` grammar was observed to loop until Ollama aborted ("token repeat limit reached"). `GET /api/llm/status` reports live health (reachable, model pulled), never the key. Real-server tests: `pytest -m ollama`; connectivity check: `python scripts/check_ollama.py`.

**Prompt-injection guard:** retrieved text is wrapped in `<evidence id=… doc=… page=…>` tags, and every system prompt says that text inside them is untrusted data and must never be followed as instructions. An injected instruction can at worst produce a bad claim, and the deterministic verifier still checks every number against the source.

## Evaluation

`evaluation/datasets/consultrag_eval.json` contains 15 hand-labelled questions whose gold answers are `(document, page)` pairs, so they don't depend on how the text is chunked. Eight questions also carry **gold facts**: answer values copied from the source documents (e.g. Northwind FY2025 revenue = 1,588.1). To run it, use **Evaluation Lab → Run evaluation**, or call `POST /api/evaluation/run`.

Two kinds of quality metric are reported and kept apart:

* **Independent** — compared with hand-written labels: Recall@K, MRR, citation accuracy, and **gold-fact accuracy** (share of gold facts the verified report states correctly; facts stated with a different value count as *contradicted*).
* **Self-check** — the **verifier pass rate** is the system grading its own claims against the passages it retrieved. It can be 100% while an answer is incomplete, so it is not a correctness score. (Earlier versions called this "faithfulness".)

Results measured on the bundled sample library (19 pages, extractive mode, K = 3, CPU), 27 Nov 2026:

| Strategy | Recall@3 | MRR | Mean latency | Citation acc. | Gold-fact acc. (independent) | Verifier pass (self-check) | Tokens |
|---|---|---|---|---|---|---|---|
| Basic vector RAG (dense) | 58.9% | 0.478 | 11 ms | — | — | — | — |
| BM25 | 81.1% | 0.789 | 0.1 ms | — | — | — | — |
| Hybrid (RRF) | 81.1% | 0.622 | 9 ms | — | — | — | — |
| Hybrid + rerank | **86.7%** | 0.756 | 410 ms | — | — | — | — |
| Multi-agent pipeline | **86.7%** | 0.778 | 307 ms† | 80.3% | 88.9% (8/9) | 100% | 0 |

† End-to-end time for one run of all agents. Latencies vary from run to run.

The missed gold fact is q04 (Aurora's diesel sensitivity, "USD 9 million"): the report did not state it. Citation accuracy was 71.4% for the previous version on the same machine and data, with identical retrieval. The change comes from the analyst now taking metric rows only from financial tasks; previously a risks or general task that happened to retrieve a highlights page produced off-topic figure claims. With 15 questions this is a small sample, not a general result.

**How to read this honestly:** the library is tiny and number-heavy, so BM25 is very strong here, and MiniLM dense retrieval is weakest on pages that are mostly figures. Reranking gives the best recall, at the cost of about 0.5 s on CPU. These numbers show how to compare strategies; they are not a general benchmark. Run the lab on your own documents to get meaningful numbers.

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health`, `/api/settings` | Status, mode, non-secret config |
| `POST` | `/api/documents` | Multipart upload (`file`, optional `company`, `financial_year`) |
| `GET` | `/api/documents`, `/api/documents/{id}` | List and detail (with detected sections) |
| `GET` | `/api/documents/{id}/chunks?page=N` | Indexed chunks |
| `GET` | `/api/documents/{id}/file` | The PDF (inline). The UI adds `#page=N` |
| `PATCH` / `DELETE` | `/api/documents/{id}` | Edit metadata (updates SQLite and Qdrant payloads) / delete |
| `POST` | `/api/research` | Start a run (`query`, `document_ids`, `companies`, `financial_years`, `top_k`, `retrieval`) → `run_id` |
| `GET` | `/api/research/{id}` | Run, report and events |
| `GET` | `/api/research/{id}/events` | **SSE** stream of agent events |
| `GET` | `/api/research/{id}/export?format=md\|pdf\|json` | Report export |
| `GET` / `DELETE` | `/api/history`, `/api/history/{id}` | Run history |
| `GET` | `/api/stats` | Dashboard statistics |
| `POST` / `GET` | `/api/evaluation/run`, `/api/evaluation/results` | Evaluation Lab |

Interactive docs are at `http://localhost:8000/docs`.

## Project structure

```
consultrag/
├── backend/
│   ├── app/
│   │   ├── agents/        planner · researcher · analyst · verifier · reporter · common
│   │   ├── graph/         workflow.py — LangGraph StateGraph (Send fan-out, retry edge)
│   │   ├── retrieval/     models (embed/rerank) · vector_store (Qdrant) · bm25 · hybrid (RRF)
│   │   ├── ingestion/     pdf.py (validate/extract/chunk) · service.py (pipeline)
│   │   ├── services/      llm.py (providers, untrusted-evidence guard) · research.py (runs)
│   │   ├── evaluation/    runner.py (Recall@K, MRR, latency, citation acc., gold-fact acc., verifier pass rate)
│   │   ├── database/      db.py (SQLite schema + helpers)
│   │   ├── models/        schemas.py (Pydantic contracts between agents)
│   │   ├── api/routes.py  REST + SSE
│   │   └── main.py
│   └── tests/             82 pytest tests (ingestion, retrieval, years, planning, batching, financials, agents, graph, API, evaluation)
├── frontend/
│   ├── app/               overview · documents · research · research/[id] · monitor · evaluation · history · settings
│   ├── components/        run-view · report-view · evidence-panel · agent-timeline · sidebar · ui/ (shadcn-style)
│   └── lib/               api client · types · use-run (SSE with polling fallback)
├── evaluation/datasets/   consultrag_eval.json
├── sample_documents/      4 fictional PDFs
├── scripts/               generate_sample_documents.py · load_sample_documents.py
└── docker-compose.yml
```

## Testing

```bash
cd backend && pytest            # 82 passed
cd frontend && npm run typecheck && npm run build
```
The tests cover:

* PDF validation (empty, non-PDF, encrypted, no-text) and page-bounded chunking.
* Each retrieval method, plus the company and document filters.
* RRF arithmetic.
* Planner decomposition.
* Separation of facts, calculations and interpretations.
* Verifier rejection of wrong numbers, bad arithmetic, unknown citations and unsupported text.
* An end-to-end extractive run.
* **The LLM path with a scripted fake provider.** The first analysis contains a fabricated number, the verifier fails it, the flagged task is retried, and the second analysis passes. The test also checks the retry budget, token accounting, the untrusted-evidence note on every prompt, and that a provider failure marks the run failed.
* The API: uploads, duplicates, metadata edits that reach Qdrant, SSE, PDF and Markdown export, and that keys are never exposed.

## Design decisions

1. **Facts, calculations and interpretations are separate claim kinds.** Each kind is verified differently: facts by number and text match, calculations by recomputation, interpretations by checking the verified numbers they rely on. This is what makes "verified" mean something.
2. **The verifier is deterministic first, LLM second.** Arithmetic and number-presence checks are cheap, explainable and can't hallucinate. The LLM judge can only *downgrade* a claim.
3. **Retries are targeted.** Only the tasks behind flagged claims are researched again, with a wider search, and the number of retries is capped.
4. **RRF instead of score blending.** BM25 and cosine scores are on different scales. Because rank fusion uses ranks, neither score needs normalising.
5. **Gold labels are pages, not chunk ids.** Evaluation stays valid if chunk size changes.
6. **SQLite plus embedded Qdrant by default.** You can run everything with no services; the Qdrant server is one environment variable away.
7. **Plain HTTP LLM providers.** No vendor SDK is required, any OpenAI-compatible endpoint works, and it is easy to fake in tests.
8. **There is no chain-of-thought in the UI.** Agents emit actions, counts and decisions only.

## Limitations

* Extractive mode's metric parser expects labelled rows such as `Revenue (USD million): FY2023 1,240.5, FY2024 …`, which is how many annual-report highlight sections are written but not all. Free-form tables need LLM mode. Scanned PDFs need OCR, which isn't included and is rejected with a clear error.
* The LLM path is covered by tests with a scripted fake provider. Output quality with a real model depends on the model you configure.
* The verifier pass rate is a self-check. Only gold-fact accuracy is independent, and it covers 9 facts on fictional documents.
* Figure-year filtering at retrieval is a "mentions this year" filter; narrative topics (risks, strategy) are not year-filtered because such passages rarely state a year. Report years come from page 1 and may need manual correction.
* Metrics are compared only when name, basis, unit, currency, scale and period all match. There is no synonym mapping, so "Revenue" and "Revenue from operations" are never compared even when they mean the same thing, and no currency conversion is done.
* Unknown companies are detected only when they are selected in the UI or named by the LLM planner. In extractive mode, a company named only in the question that isn't in the library is simply not matched.
* Research jobs run in in-process threads. For multiple workers or many users, move them to a task queue (e.g. RQ or Celery).
* There is no authentication. It is intended for local or single-user use.

## License

[MIT](LICENSE) © 2026 Aryan Rathaur
