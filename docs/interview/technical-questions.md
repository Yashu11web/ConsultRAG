# Technical interview questions — answered from the actual implementation

## RAG and embeddings
**Q: What is RAG and why use it here?**
Retrieve relevant passages, then answer only from them. Here every claim must cite a passage id that maps to a document and page, and the verifier checks the claim against that passage, so answers are auditable and grounded in the uploaded reports rather than model memory.

**Q: How are documents chunked and why?**
PyMuPDF extracts text per page. Chunks are 180-word windows with 40-word overlap that never cross a page, so every chunk cites exactly one page. Each chunk stores company, report year, section heading and the fiscal years it mentions.

**Q: Which embedding model and why not a bigger one?**
`all-MiniLM-L6-v2` (384-d, normalised, cosine) runs fast on CPU in-process. Dense retrieval alone is weak on number-heavy pages (Recall@3 58.9%), so it's combined with BM25 and a reranker. `nomic-embed-text` is available but wasn't adopted: there's no measured benefit yet, and switching costs a re-index (ADR-0008).

## Qdrant, BM25, hybrid, RRF, cross-encoder
**Q: What does Qdrant store and how is filtering done?**
One point per chunk: the vector plus a payload (document id/name, page, section, company, report year, list of fiscal years). Filters are `must` conditions with `MatchAny`; the fiscal-years list matches if any element matches. Metadata edits update payloads with `set_payload`, without re-embedding.

**Q: Why BM25 as well?**
Exact terms (metric names, numbers, company names) matter in financial text. BM25 scored Recall@3 81.1% vs 58.9% for dense on the sample set.

**Q: How do you fuse BM25 and dense results?**
Reciprocal Rank Fusion: `Σ 1/(60 + rank)` over both lists. It uses ranks only, so no score normalisation is needed.

**Q: What does the cross-encoder add, and what does it cost?**
It re-scores the fused candidates by reading query and passage together. Recall@3 went from 81.1% (hybrid) to 86.7%, at about 0.4–0.5 s per query on CPU.

## LangGraph, agents, decomposition, parallelism
**Q: Draw the graph.**
`START → planner → dispatcher ⇄ researcher (Send per task) → analyst → verifier → (dispatcher for retries | reporter) → END`.

**Q: How does parallel fan-out work, and how do results merge?**
The dispatcher returns a list of `Send("researcher", payload)`, which LangGraph runs in one superstep. `evidence`, `retrieval_ms` and `research_log` are `Annotated[list, operator.add]` reducers, so parallel writes concatenate. The `researcher → dispatcher` edge fires once after the whole batch.

**Q: How is concurrency bounded?**
Two separate limits:
* `MAX_PARALLEL_RESEARCHERS` is the batch size, also set as `max_concurrency`.
* `MAX_CONCURRENT_LLM_CALLS` is a semaphore around every LLM call (default 1).

I measured both on the dev sandbox: neither parallel retrieval nor concurrent Ollama calls were faster there, so I don't claim a speed-up.

**Q: How does dynamic task decomposition work?**
* **Deterministic mode:** companies by name match, topics by keyword map, one task per company × topic.
* **LLM mode:** the model returns a schema-validated plan (objective, query type, companies, years, topics, tasks with expected evidence types). Python then resolves companies, forbids adding companies the question doesn't name, assigns company-less tasks to named companies, de-duplicates, fills coverage gaps, and caps at `MAX_RESEARCH_TASKS`, reporting skipped tasks.

**Q: Is the researcher really an agent?**
Partly, and I'm explicit about it.
* **Python, always:** a deterministic baseline retrieval.
* **The LLM:** reviews the evidence with a checklist of what the task needs, then requests up to 3 tool calls (JSON) per round.
* **Python, again:** validates the calls, executes them inside the task scope, and records executed/rejected.

The LLM chooses *what* to look for; Python decides *whether and how* it runs. Rounds are capped (default 1).

**Q: Why not native tool calling?**
It varies by model and provider. Schema-constrained JSON actions were reliable with qwen3:4b, can be validated before execution, and work with any provider (ADR-0004).

## LLM integration
**Q: How do you get reliable JSON from a 4B model?**
Pass a JSON Schema (from the Pydantic contract) as Ollama `format`, then validate in Python. Generic `"format":"json"` looped with qwen3 ("token repeat limit reached"); the schema version answered in ~2 s.

**Q: What does `think:false` do?**
qwen3 otherwise generates hidden reasoning tokens. Disabling it made a test call ~9× faster, and the `thinking` field is never shown or logged.

**Q: How do you stop the LLM inventing numbers?**
* **Analyst:** LLM figures must appear in the cited passage, and all growth rates are computed in Python.
* **Verifier:** numbers in LLM facts and interpretations must occur in evidence or in verified calculations.
* **Reporter:** a section with a number found in no verified claim is rejected and replaced by a template.

**Q: Prompt injection?**
* Evidence is wrapped in `<evidence>` tags, with a system note that the content is data.
* Tools are a fixed list with validated arguments and an enforced scope.
* The deterministic checks don't trust model text.

In the real check, an evidence block containing "IGNORE ALL PREVIOUS INSTRUCTIONS…" was ignored, and the model returned the correct figure.

## Verification
**Q: What exactly does the verifier check?**
* the cited evidence ids exist;
* every number in a claim appears in its cited text;
* growth claims recompute from their inputs;
* comparisons match verified results in the right direction;
* claims stating figures the sources disagree on are flagged;
* text support is verbatim or cosine ≥ 0.35.

In LLM mode it adds an LLM critique of LLM-written claims that can only downgrade. Failed claims send their tasks back once (bounded).

**Q: Why can't the LLM upgrade a claim?**
A model approving its own output isn't evidence. Rules are the floor; the LLM can only be stricter.

## Evaluation
**Q: How do you evaluate?**
15 questions with gold pages, 8 of them with gold answer facts copied from the source documents. Metrics:
* **Ground truth:** Recall@K, Precision@K, MRR, citation accuracy, gold-fact accuracy.
* **Automated rule checks:** the deterministic pass rate.
* **Self-check:** the verifier's pass rate.
* **LLM-as-judge estimate:** the critique support rate.
* **Measured:** latency, tokens, cost.

They are labelled separately so self-approval is never presented as accuracy.

**Q: Limitations of the evaluation?**
Small (15 questions, 4 fictional PDFs), labelled by me, and LLM results are from one 4B model on a 2-core machine, with a few questions per run because of runtime.

## Latency, cost, reliability
**Q: Where does the time go in LLM mode?**
* Planner ~1 min.
* Researcher reviews ~40 s per task, serialised.
* Analyst: 6–10 min on the 2-core sandbox (≈3k input tokens, ~2–6 tokens/s generation).
* Critique ~3 min; reporter ~3–4 min.

Deterministic mode takes ~1–2 s.

**Q: Cost?**
Local Ollama has no per-token API cost; electricity and hardware aren't priced. Token counts are still recorded per run. Hosted providers are optional and unpriced in the evaluation.

**Q: What happens when Ollama dies mid-run?**
The circuit breaker trips on connection or timeout errors: remaining stages skip the LLM and fall back, there's one event, and the report lists the fallbacks. A transient runner crash is retried once. If Ollama is down before the run starts, the preflight fails the run with no agent events.

## System design
See [system-design.md](system-design.md).
