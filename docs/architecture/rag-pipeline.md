# RAG pipeline (retrieval)

Code: `backend/app/retrieval/` (`models.py`, `vector_store.py`, `bm25.py`, `hybrid.py`).

```mermaid
flowchart LR
    q[task query] --> D[Dense: MiniLM embedding → Qdrant cosine, top-30 + payload filter]
    q --> B[BM25 (rank_bm25) top-30 + same filter]
    D --> F["RRF: score = Σ 1/(60 + rank)"]
    B --> F
    F --> X[dedupe by chunk id + text hash]
    X --> C[cross-encoder ms-marco-MiniLM-L6-v2 rerank]
    C --> K[top-K evidence: doc · page · section · score]
```

| Method (`retrieval=`) | What runs |
|---|---|
| `dense` | embedding search in Qdrant |
| `bm25` | keyword search over all indexed chunks (in-memory index, rebuilt lazily when documents change) |
| `hybrid` | both, fused with Reciprocal Rank Fusion (k = 60) |
| `hybrid_rerank` (default) | hybrid candidates re-scored by a cross-encoder |

**Filters** (applied identically in Qdrant and BM25): document ids, company, report year (document level), fiscal years mentioned (chunk level).

**Why RRF?** Cosine similarities and BM25 scores are on different scales. RRF uses only ranks, so the two lists need no normalisation, and a passage ranked well by both rises to the top.

**Why rerank?** A cross-encoder reads the query and passage together and is more accurate than the two-tower embedding. It costs about 0.4–0.5 s per query on a CPU, so it is applied only to the fused candidate pool.

## Measured (sample library, 15 hand-labelled questions, K = 3, 2-core CPU)
See the Evaluation section of the README for the current table. In summary: dense retrieval alone is weakest on these number-heavy pages, BM25 is strong, and hybrid + rerank gives the best recall at about 0.4 s per query.

## In LLM mode
The same functions are exposed to the LLM researcher as validated **tools** (`agents/tools.py`). The model chooses *what* to search, and Python decides *how* and enforces the scope. See [llm-integration.md](llm-integration.md).
