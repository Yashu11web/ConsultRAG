# ADR-0008 — Keep the Sentence-Transformers MiniLM embeddings
**Context.** `nomic-embed-text` is available in the user's Ollama. The project uses `all-MiniLM-L6-v2` (384-d) in-process.
**Decision.** Keep MiniLM. Switching would re-embed the library and add an HTTP round trip per query and per chunk at ingestion, and nothing has been measured that shows it would improve the evaluation set. The retrieval evaluation (Recall@K/MRR on 15 gold-labelled questions) is the place to test it if desired.
**Alternatives.** nomic-embed-text via Ollama `/api/embed` (768-d, needs re-indexing and a new collection).
**Consequences.** Dense retrieval stays weak on number-heavy pages (Recall@3 58.9% on the sample set). Hybrid retrieval with BM25 and reranking compensates.
