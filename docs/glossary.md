# Glossary

| Term | Meaning in ConsultRAG |
|---|---|
| **RAG (Retrieval-Augmented Generation)** | Answering from retrieved document passages instead of model memory. Here every claim cites a passage and page. |
| **Chunk** | A ≤180-word window of one PDF page (40-word overlap). The unit that is embedded, retrieved and cited. |
| **Embedding** | A vector representing text meaning. `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), normalised, compared by cosine similarity. |
| **Qdrant** | Vector database storing chunk embeddings and their payload (document, company, page, report year, fiscal years). Embedded on local disk by default; a server via `QDRANT_URL`. |
| **Payload filter** | Qdrant `must` conditions (`MatchAny`) restricting search to documents, companies, report years or mentioned fiscal years. |
| **BM25** | Keyword ranking (term frequency × inverse document frequency, length-normalised). `rank_bm25.BM25Okapi` over all chunks, in memory. |
| **Dense retrieval** | Embedding (semantic) search; good at paraphrase, weak at exact numbers. |
| **Hybrid retrieval** | Dense + BM25 combined. |
| **RRF (Reciprocal Rank Fusion)** | `score(d) = Σ 1/(k + rank)`, with k = 60. Fuses ranked lists without comparing raw scores. |
| **Cross-encoder / reranker** | `cross-encoder/ms-marco-MiniLM-L6-v2` reads query and passage together and re-scores the fused candidates; more accurate than embeddings, slower (~0.4 s per query on CPU). |
| **Top-K** | Passages kept per task (default 6; the evaluation uses K = 3). |
| **Recall@K** | Share of gold pages found among the top-K passages. |
| **Precision@K** | Share of returned passages that are on a gold page. |
| **MRR (Mean Reciprocal Rank)** | Average of 1/rank of the first gold page. |
| **Citation accuracy** | Share of verified report claims citing at least one gold page. |
| **Gold-fact accuracy** | Share of hand-labelled answer facts the report states correctly (ground truth). |
| **Verifier pass rate** | Share of claims the system's own verifier accepts. A self-check, not correctness. |
| **LLM-as-a-judge** | Using a model to grade outputs. Here: the critique's support rate, reported as an estimate. |
| **LLM (Large Language Model)** | Generative model; here `qwen3:4b` via Ollama, or optionally a hosted API. |
| **Ollama** | Local model server: `POST /api/chat`, `/api/show`, `/api/version`. |
| **qwen3:4b** | 4-billion-parameter Qwen3 model, quantised by Ollama; supports "thinking", which is turned off (`think:false`). |
| **Thinking tokens** | Hidden reasoning some models generate. Discarded, never shown; disabled by default for speed. |
| **num_ctx / num_predict** | Ollama context window (8192) and output cap (`LLM_MAX_TOKENS`). |
| **Structured output / JSON Schema `format`** | Ollama constrains decoding to a schema derived from a Pydantic model. |
| **Pydantic** | Python data validation; every API request and every LLM output contract is a Pydantic model. |
| **LangGraph** | Library for stateful agent graphs: `StateGraph`, nodes, edges, conditional edges, reducers, `Send`. |
| **`Send`** | LangGraph primitive that dispatches a node with its own payload; several `Send`s in one step run in parallel. |
| **Reducer** | How a state field merges concurrent writes; `operator.add` concatenates lists from parallel workers. |
| **Superstep** | One LangGraph step in which all triggered nodes run; a node fed by many parallel workers runs once in the next step. |
| **Dispatcher** | ConsultRAG node that sends research tasks in batches of `MAX_PARALLEL_RESEARCHERS`. |
| **Supervisor / Planner** | Turns the question into tasks (company × topic) with years, filters and expected evidence. |
| **Research worker** | Runs one task: baseline retrieval, then (LLM mode) evidence review and controlled tool calls. |
| **Controlled tool** | Python retrieval function the LLM may request by name with validated arguments; it cannot leave the task's scope. |
| **Analyst** | Turns evidence into claims: *fact*, *computed* (Python arithmetic), *interpretation*. |
| **Verifier / Critic** | Checks claims against cited evidence; can send tasks back for a bounded retry. |
| **Reporter** | Writes the report from verified claims only. |
| **Claim origin** | `rule` (deterministic code) or `llm` (written by the model, then verified). |
| **Report year vs fiscal year** | The year a document reports on vs the years its figures refer to (ADR-0003). |
| **Consolidated / standalone** | Group-level vs parent-company figures; never compared with each other. |
| **Circuit breaker** | After an LLM connection/timeout failure, the rest of the run skips the LLM. |
| **Execution mode** | `deterministic` (no model calls) or `llm`, chosen per run. |
| **SSE (Server-Sent Events)** | One-way HTTP stream the UI uses for live agent events. |
| **Prompt injection** | Instructions hidden in documents; mitigated by `<evidence>` wrapping, an untrusted-content system note, tool validation and deterministic checks. |
| **ADR** | Architecture Decision Record: a decision, its alternatives and consequences (`docs/architecture/adr/`). |
