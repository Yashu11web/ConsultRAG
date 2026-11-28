# System design discussion

## Current design (single machine)
Next.js → FastAPI → LangGraph run in a background thread pool (4 workers) → SQLite (WAL) + Qdrant (embedded or server) + Ollama. Runs are persisted, so History survives restarts. A run interrupted by a restart is marked failed at startup.

## Bottlenecks, in order (measured on the 2-core sandbox)
1. **LLM generation:** 2–6 tokens/s on CPU. The analyst call dominates (6–10 min).
2. **Cross-encoder rerank:** ~0.4 s per query.
3. **Everything else** is milliseconds to ~1 s.

## How I would scale it
| Concern | Change |
|---|---|
| LLM throughput | GPU or a hosted provider behind the same `LLMProvider`; raise `MAX_CONCURRENT_LLM_CALLS` only after benchmarking (`scripts/benchmark_concurrency.py`); vLLM for batching |
| Long runs | move `research.start` from a thread pool to a queue (RQ/Celery/Arq) with workers; the SSE events already come from the database, so the UI would not change |
| Multi-user | Postgres instead of SQLite; Qdrant server (already supported via `QDRANT_URL`); authentication (not implemented) |
| Prompt size | the analyst already compacts evidence per task; next steps: per-task analyst calls with a final merge, or a larger context model |
| Caching | cache embeddings of queries, reranker scores, and LLM outputs keyed by prompt hash for evaluation re-runs |
| Quality | larger model; native tool calling where reliable; labelled dataset growth; human review of a sample |
| Observability | events are already per node; add OpenTelemetry spans and per-stage latency histograms |

## Trade-offs I made on purpose
* **Determinism vs coverage:** rules guarantee numbers and citations; the LLM adds coverage and prose. Neither replaces the other.
* **Bounded autonomy:** the researcher can request tools, but only a few calls, in a fixed scope, for a capped number of rounds. That makes latency and cost predictable.
* **Honesty over smoothness:** fallbacks are visible, and a run labelled LLM mode says which stages actually used the LLM.
* **Simple persistence:** SQLite and an embedded Qdrant make it easy to run locally; the server options exist for scale.
