# ADR-0007 — One LLM call at a time, parallel retrieval batches
**Context.** Target hardware: a 16 GB laptop running qwen3:4b on CPU/iGPU. LangGraph `Send` fans research tasks out in parallel.
**Decision.** Keep `Send` fan-out with `MAX_PARALLEL_RESEARCHERS` (default 4) for retrieval, and gate every LLM call through `MAX_CONCURRENT_LLM_CALLS` (default 1).
**Evidence** (`scripts/benchmark_concurrency.py`, 2-core dev sandbox): 9 deterministic tasks took 1.00 s serial vs 1.14–1.19 s in batches of 4/9; 4 Ollama calls took 7.7 s at concurrency 1 vs 9.2 s at 2 (the server processed requests one at a time). Parallelism gave **no speed-up on that machine**. It is kept configurable because results depend on cores and Ollama settings (`OLLAMA_NUM_PARALLEL`).
**Consequences.** No claim is made that parallel LLM execution is faster. Users can benchmark their own machine.
