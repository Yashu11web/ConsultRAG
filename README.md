# ConsultRAG

**A multi-agent RAG research assistant for business documents that runs fully local.** Upload annual reports and industry studies and ask a consulting-style question. A LangGraph workflow then:

1. plans research tasks per company and topic;
2. retrieves evidence with hybrid search;
3. separates reported facts from Python-computed figures and interpretations;
4. verifies every claim against its cited page;
5. writes a cited report you can export to PDF or Markdown.

It runs in **two execution modes**, chosen per run: a **deterministic** pipeline with no model at all, and a **local-LLM** pipeline (Ollama + `qwen3:4b`). In LLM mode the model plans, reviews evidence, writes findings, critiques and writes the report, while Python keeps control of retrieval, arithmetic and verification.

![Python](https://img.shields.io/badge/Python-3.12+-3776AB) ![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688) ![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C) ![Ollama](https://img.shields.io/badge/Ollama-qwen3%3A4b-000000) ![Next.js](https://img.shields.io/badge/Next.js-15-000000) ![Qdrant](https://img.shields.io/badge/Qdrant-vector%20DB-DC244C) ![License](https://img.shields.io/badge/license-MIT-blue)

| Report written by the local LLM (cited, checked) | Agent Monitor: LLM decisions vs Python execution | Settings: live model health |
|---|---|---|
| ![LLM report](docs/screenshots/llm-report.png) | ![Agent Monitor](docs/screenshots/agent-monitor.png) | ![Settings](docs/screenshots/settings-llm-health.png) |

> **Project history.** Version 1.0, the deterministic RAG, is preserved at tag [`v1.0-deterministic-rag`](../../tree/v1.0-deterministic-rag). This branch adds the local-LLM roles one commit per stage; see [project evolution](docs/architecture/project-evolution.md).

## Contents
- [Two execution modes](#two-execution-modes)
- [Architecture](#architecture)
- [Quick start (Windows)](#quick-start-windows)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [Testing](#testing)
- [API](#api)
- [Project structure](#project-structure)
- [Documentation](#documentation)
- [Limitations](#limitations)

## Two execution modes

| Role | Deterministic mode (no model, no key) | Local LLM mode (Ollama, `qwen3:4b`) |
|---|---|---|
| **Planner** | company name matching + topic keyword map | LLM decomposition (objective, query type, companies, years, topics, tasks, expected evidence), schema-validated; Python resolves companies, never adds ones the question doesn't name, caps tasks and reports skipped ones |
| **Researcher** | hybrid retrieval (dense + BM25 → RRF → cross-encoder) | same baseline retrieval, then the LLM reviews the evidence with a checklist and requests ≤3 **controlled tool calls**, which Python validates and executes inside the task's scope |
| **Analyst** | metric rows, units/currency/basis, Python growth arithmetic, verbatim sentences | same quantitative core, plus LLM-written cited findings and figures stated in prose (each figure must appear in its passage). **All arithmetic stays in Python** |
| **Verifier** | citations, numbers, arithmetic, comparisons, conflicts, verbatim/semantic support | same rules, plus an LLM critique of LLM-written claims that can only **downgrade** |
| **Reporter** | template sections from verified claims | LLM-written sections; any section citing nothing verified, or using a number found in no verified claim, is replaced by its template |
| **Run time** (2-core dev machine) | ~1–2 s | ~12–24 min (a laptop with more cores is faster) |

Every run records its mode and model, and every report states which stages actually used the LLM (`planner: LLM · researcher: LLM · analyst: LLM · verifier: rules + LLM critique · reporter: LLM`). Fallbacks are shown, never hidden.

## Architecture

```mermaid
flowchart LR
    B[Next.js UI] -->|/api/* proxy| A[FastAPI]
    A --> G[LangGraph workflow]
    A --> I[Ingestion: PyMuPDF → page chunks → metadata]
    I --> Q[(Qdrant vectors)]
    I --> S[(SQLite: docs · chunks · runs · events · evals)]
    G --> R[Hybrid retrieval + controlled tools]
    R --> Q
    R --> S
    G -. LLM mode .-> O[Ollama /api/chat · qwen3:4b]
```

```mermaid
flowchart TD
    START((start)) --> P[Supervisor / Planner]
    P --> D{Dispatcher: next batch}
    D -->|Send × ≤ MAX_PARALLEL_RESEARCHERS| W[Research workers]
    W -->|batch done| D
    D -->|queue empty| A[Analyst]
    A --> V{Verifier}
    V -->|FAIL + retries left: flagged tasks| D
    V -->|PASS / budget spent| R[Report generator]
    R --> END((end))
```

* **Parallelism:** `Send` fan-out in bounded batches; parallel results merge through `operator.add` reducers. LLM calls pass through a separate gate, `MAX_CONCURRENT_LLM_CALLS`, default 1. This was measured: on the dev machine, neither parallel LLM calls nor parallel retrieval batches were faster.
* **Reliability:**
  * A preflight health check (an unusable model fails the run before any agent runs).
  * Per-stage fallbacks with events.
  * A circuit breaker after connection or timeout errors.
  * Worker failures isolated to their task.
  * A bounded verifier retry.
* **Safety:**
  * Documents are untrusted: evidence is wrapped in `<evidence>` tags with a system note.
  * The model can only *propose* tool calls, from a fixed, validated list.
  * Every number in a report traces to a verified claim.
  * Keys never reach the browser.

Details: [system architecture](docs/architecture/system-architecture.md) · [workflow](docs/architecture/multi-agent-workflow.md) · [RAG pipeline](docs/architecture/rag-pipeline.md) · [LLM integration](docs/architecture/llm-integration.md).

## Quick start (Windows)

Prerequisites: Python 3.12, Node.js 20+, and [Ollama](https://ollama.com) (only for LLM mode).

```powershell
# 0. Local model (LLM mode only)
ollama pull qwen3:4b
ollama list                      # qwen3:4b should be listed; the Ollama app serves http://localhost:11434

# 1. Backend
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1     # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
copy ..\.env.example ..\.env     # then edit .env (see Configuration)
uvicorn app.main:app --port 8000

# 2. Frontend (second terminal)
cd frontend
npm ci
npm run dev                      # http://localhost:3000

# 3. Sample library (third terminal, project root, backend venv active)
python scripts\load_sample_documents.py

# 4. Check the model connection (optional)
python scripts\check_ollama.py --model qwen3:4b
```

On macOS/Linux, use `source .venv/bin/activate`, `cp` and `/`. Docker is optional: `docker compose up --build` uses a Qdrant server and reaches Ollama on the host through `host.docker.internal` (see [troubleshooting](docs/interview/troubleshooting.md)).

**Using it:**

![Research Studio mode selector](docs/screenshots/research-studio-modes.png)

1. **Research Studio:** pick *Deterministic* or *Local LLM*, ask a question, and watch the agents live. Click any `[T1.2]` citation to open the PDF page.
2. **Agent Monitor:** see what the planner decided and which tool calls the LLM requested and Python executed.
3. **Evaluation Lab:** compare retrieval strategies and both pipelines.

## Configuration

`.env` in the project root (read only by the backend). Leave `LLM_PROVIDER` empty for deterministic-only.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | *(empty)* | `ollama` (local, no key), `anthropic`, or `openai` (any OpenAI-compatible API). An unsupported value, or a missing model/key, stops the backend with a clear error |
| `LLM_MODEL` / `LLM_API_KEY` | *(empty)* | e.g. `qwen3:4b`; the key is for hosted providers only |
| `LLM_BASE_URL` | `http://localhost:11434` for Ollama | endpoint override |
| `LLM_TIMEOUT_S` / `LLM_MAX_TOKENS` | `60` / `2000` | per-call timeout (use 180–900 for a 4B model on CPU) / `num_predict` |
| `LLM_THINK` / `LLM_NUM_CTX` / `LLM_TEMPERATURE` | `false` / `8192` / `0.2` | qwen3 thinking off (~9× faster in testing); explicit context window; sampling |
| `MAX_CONCURRENT_LLM_CALLS` | `1` | LLM calls at once (retrieval stays parallel) |
| `RESEARCHER_LLM_ROUNDS` | `1` | LLM evidence-review rounds per task (0 = retrieval only) |
| `ANALYST_EVIDENCE_PER_TASK` / `_CHARS` | `5` / `700` | bound the LLM analyst's prompt |
| `VERIFIER_LLM_SCOPE` | `llm_claims` | LLM critique on LLM-written claims, or `all` |
| `MAX_RESEARCH_TASKS` / `MAX_PARALLEL_RESEARCHERS` | `24` / `4` | planner cap (extra tasks reported as skipped) / research batch size |
| `MAX_VERIFICATION_RETRIES` | `1` | verifier → researcher loops |
| `RESEARCH_TIMEOUT_S` | `1800` | whole-run ceiling |
| `QDRANT_URL`, `DATA_DIR` | embedded, `backend/data` | storage |
| `EMBEDDING_MODEL`, `RERANKER_MODEL` | MiniLM-L6-v2, ms-marco-MiniLM-L6-v2 | retrieval models |
| `DOCKER_LLM_BASE_URL` | `http://host.docker.internal:11434` | Compose only: how the container reaches Ollama on the host |

## Evaluation

15 hand-labelled questions over the 4 bundled fictional PDFs (`evaluation/datasets/consultrag_eval.json`). Gold labels are pages, and 8 questions also have gold answer facts. Each metric is labelled by the kind of evidence it represents:

* **ground truth** (compared with labels);
* **automated check** (the system's own rules);
* **self-check** (the final verifier verdict);
* **LLM-as-judge estimate**;
* **measured**.

No manually verified results are included.

**Retrieval and deterministic pipeline: all 15 questions, K = 3, 2-core CPU**

| Strategy | Recall@3 | Precision@3 | MRR | Latency | Citation acc. | Gold-fact acc. | Rule checks (automated) | Verifier (self-check) | Tokens | API cost |
|---|---|---|---|---|---|---|---|---|---|---|
| Basic dense RAG | 58.9% | 24.4% | 0.478 | 6.7 ms | — | — | — | — | — | — |
| BM25 | 81.1% | 35.6% | 0.789 | 0.1 ms | — | — | — | — | — | — |
| Hybrid (RRF) | 81.1% | 35.6% | 0.622 | 6.1 ms | — | — | — | — | — | — |
| Hybrid + rerank | 86.7% | 37.8% | 0.756 | 373 ms | — | — | — | — | — | — |
| Multi-agent, deterministic | 86.7%* | 41.1%* | 0.778 | 281 ms | 80.3% | 88.9% (8/9) | 100% | 100% | 0 | $0 |

\* Pipelines are scored over all the evidence a run gathered (several tasks × K), so they are not directly comparable with single-query top-K.

**Deterministic vs local-LLM pipeline** (the 8 questions with gold facts; qwen3:4b, 2-core CPU)

| Pipeline (n = 8) | Recall* | Precision* | MRR | Citation acc. | Gold-fact acc. (ground truth) | Rule checks | Verifier (self-check) | LLM critique support (LLM-as-judge) | Mean latency (p95) | Tokens / run | API cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Multi-agent, deterministic | 93.8% | 35.4% | 0.833 | 81.2% | 88.9% (8/9, 1 absent) | 100% | 100% | — | 0.28 s (0.46 s) | 0 | $0 |
| Multi-agent, local LLM (qwen3:4b) | 93.8% | 33.8% | 0.938 | 89.6% | **100% (9/9)** | 100% | 100% | 100% | 252 s (400 s) | 3,816 | $0 |

Stages actually used in the 8 LLM runs: planner, researcher and analyst were LLM in 8/8. The verifier was rules plus LLM critique in 8/8. The reporter was LLM in 7/8, with 1 run falling back to the template. There were 0 failed runs.

The fact the deterministic pipeline misses is q04's "USD 9 million", which is stated in prose. The LLM analyst finds it, and the verifier confirms it in the cited passage.

This comparison covers 9 gold facts and 8 questions, from one run each (run `eval_7275f436`, 2026-11-28), so a single fact moves gold-fact accuracy by 11 points.

Reproduce: `cd backend && python -m app.evaluation.cli --modes deterministic llm --questions q01,q02,q04,q05,q06,q07,q13,q14`.

**How to read this honestly.**
* The library is tiny and number-heavy, so BM25 is strong and dense retrieval weak.
* The verifier pass rate is the system grading itself and does not measure correctness.
* LLM results come from one 4B model on a weak CPU, on a few questions.
* These numbers show *how* to compare strategies; they are not a benchmark.

## Testing

```powershell
cd backend
pytest                                   # unit + integration (no Ollama needed)
pytest -m ollama -v                      # real Ollama: provider, planner, researcher (skipped if none running)
$env:OLLAMA_E2E="1"; pytest -m ollama_e2e -v -s   # full real multi-agent run (slow)
cd ..\frontend
npm ci; npm run typecheck; npm run lint; npm run build
```

The tests cover:
* ingestion and year metadata, retrieval methods and filters, RRF;
* the Ollama provider (mocked HTTP: payload, no auth header, schema format, usage, thinking never returned, errors, runner-crash retry);
* LLM planner guardrails; tool validation and scope; the researcher loop bounds;
* the analyst's figure verification and Python-only arithmetic;
* the verifier critique (downgrade only); the report guard and citation repair;
* per-run modes, preflight, the circuit breaker, worker failure isolation;
* evaluation metric labelling; health checks; the API.

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | database + vector store checks (503 if degraded) |
| `GET` | `/api/llm/status` | configured provider/model, live Ollama health, default mode (never the key) |
| `GET` | `/api/settings` | non-secret configuration, available modes |
| `POST` | `/api/documents` | upload (`file`, optional `company`, `financial_year` = report year) |
| `GET` / `PATCH` / `DELETE` | `/api/documents[/{id}]` | list, detail, edit metadata, delete |
| `GET` | `/api/documents/{id}/file`, `/chunks?page=N` | the PDF, indexed chunks |
| `GET` | `/api/library/years` | report years vs fiscal years mentioned |
| `POST` | `/api/research` | start a run: `query`, `mode` (`deterministic`/`llm`), `document_ids`, `companies`, `financial_years`, `report_years`, `top_k`, `retrieval` |
| `GET` | `/api/research/{id}`, `/events` (SSE), `/export?format=md\|pdf\|json` | run + report, live events, exports |
| `GET` / `DELETE` | `/api/history[/{id}]` | run history |
| `POST` / `GET` | `/api/evaluation/run`, `/results` | evaluation (`modes`, `question_ids`, `top_k`) |

## Project structure

```
backend/app/
  agents/      planner · researcher · tools (controlled retrieval) · analyst · financials · verifier · reporter
  graph/       workflow.py — LangGraph StateGraph, dispatcher, Send fan-out, retries, circuit breaker
  retrieval/   embeddings, Qdrant, BM25, hybrid (RRF + rerank)
  ingestion/   PDF validation, page-bounded chunking, metadata, backfill
  services/    llm.py (Ollama / Anthropic / OpenAI providers, gate, health) · research.py (runs, preflight)
  evaluation/  runner.py · cli.py
  api/         routes.py (REST + SSE)
backend/tests/ unit, integration, real-Ollama (-m ollama), full e2e (-m ollama_e2e)
frontend/      Next.js App Router UI
scripts/       generate/load sample documents · check_ollama.py · benchmark_concurrency.py
docs/          architecture/ (+ ADRs) · interview/ · glossary.md · screenshots/
evaluation/    datasets/ · results/
```

## Documentation
* [Project evolution](docs/architecture/project-evolution.md): v1.0 → local-LLM multi-agent, stage by stage
* [System architecture](docs/architecture/system-architecture.md) · [Document ingestion](docs/architecture/document-ingestion.md) · [RAG pipeline](docs/architecture/rag-pipeline.md) · [Multi-agent workflow](docs/architecture/multi-agent-workflow.md) · [LLM integration](docs/architecture/llm-integration.md)
* [Architecture Decision Records](docs/architecture/adr/README.md) · [Glossary](docs/glossary.md)
* Interview prep: [project explanation](docs/interview/project-explanation.md) · [technical Q&A](docs/interview/technical-questions.md) · [system design](docs/interview/system-design.md) · [demo script](docs/interview/demo-script.md) · [troubleshooting](docs/interview/troubleshooting.md)

## Limitations
* **Speed:** LLM mode is slow on a CPU (minutes per run; the analyst call dominates). Quality is that of a 4B model: it sometimes falls back to rule-based stages or omits optional report sections, and reports say so.
* **Metric parsing:** in deterministic mode it expects labelled rows (`Revenue (USD million): FY2023 …`); LLM mode adds figures stated in prose. There's no OCR.
* **Comparability:** strict; there is no synonym mapping between metric definitions and no currency conversion.
* **Evaluation:** small and self-labelled; LLM results come from few questions on one machine.
* **Operations:**
  * no authentication;
  * single-process background threads, not a job queue;
  * Docker images were not built in the development environment (`docker compose config` validated only).

## License
[MIT](LICENSE) © 2026 Aryan Rathaur
