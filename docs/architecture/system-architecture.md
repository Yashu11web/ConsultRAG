# System architecture

ConsultRAG is a document-grounded research assistant: users upload PDFs, ask a business question, and a LangGraph workflow of five roles produces a cited, verified report. It runs in two execution modes chosen **per run**:

| | Mode A — Deterministic | Mode B — Local LLM |
|---|---|---|
| Model calls | none | Ollama (default `qwen3:4b`), or a hosted provider |
| Planner | name matching + topic keyword map | LLM decomposition, validated |
| Researcher | hybrid retrieval | same baseline retrieval + LLM evidence review requesting controlled tools |
| Analyst | metric rows, Python arithmetic, verbatim sentences | same quantitative core + LLM findings and prose figures (verified) |
| Verifier | rule-based checks | same checks + LLM critique (downgrade only) |
| Reporter | template sections | LLM-written sections, each guarded against verified claims |
| Typical run time (dev sandbox, 2 CPU cores) | ~1–2 s | ~12–18 min |

## Components

```mermaid
flowchart LR
    B[Browser — Next.js 15 UI] -->|/api/* rewrite| N[Next.js server]
    N -->|REST + SSE| A[FastAPI]
    A --> I[Ingestion: PyMuPDF → page chunks → metadata]
    I --> E[Sentence-Transformers all-MiniLM-L6-v2]
    E --> Q[(Qdrant: vectors + payload)]
    I --> S[(SQLite: documents, chunks, runs, events, evals)]
    A --> G[LangGraph workflow]
    G --> R[Hybrid retriever: dense + BM25 → RRF → cross-encoder]
    R --> Q
    R --> S
    G --> T[Controlled retrieval tools]
    T --> R
    G -. LLM mode .-> L[LLMProvider → Ollama /api/chat]
    G --> S
```

* **Frontend** (`frontend/`): App Router pages for Overview, Documents, Research Studio (with mode selector), Agent Monitor, Evaluation Lab, History and Settings (LLM health). It talks only to its own `/api/*`, which Next.js rewrites to FastAPI, so no secret ever reaches the browser.
* **API** (`backend/app/api/routes.py`): REST plus an SSE stream of agent events.
* **Workflow** (`backend/app/graph/workflow.py`): LangGraph `StateGraph`; see [multi-agent-workflow.md](multi-agent-workflow.md).
* **Retrieval** (`backend/app/retrieval/`): see [rag-pipeline.md](rag-pipeline.md).
* **LLM layer** (`backend/app/services/llm.py`): see [llm-integration.md](llm-integration.md).
* **Persistence:** SQLite (WAL) for metadata, runs, events and evaluations. Qdrant runs embedded on local disk by default, or as a server via `QDRANT_URL`.

## Request lifecycle (one research run)
1. `POST /api/research` validates the request (query length, canonical years, `mode`) and creates a run row. In LLM mode a **preflight health check** runs first: if Ollama is unreachable or the model isn't pulled, the run is marked failed with the reason before any agent runs.
2. The run executes in a background thread (`services/research.py`) under `RESEARCH_TIMEOUT_S`.
3. Each node writes events to SQLite. The UI streams them over SSE and falls back to polling.
4. The report, verification, token usage and per-stage execution summary are stored with the run. History survives restarts because everything is in SQLite.

## Trust boundaries
* Uploaded text is **untrusted**. It is wrapped in `<evidence>` tags, and every system prompt says not to follow instructions inside it. The model can only *propose* retrieval tool calls, which Python validates; it cannot run SQL, touch the filesystem or widen a task's scope.
* Every number that reaches a report traces back to a verified claim, and verified claims trace back to cited passages.
* API keys are read only by the backend. `/api/settings` and `/api/llm/status` report *whether* a key is set, never its value.
