# Explaining ConsultRAG

## 30-second version
ConsultRAG is a multi-agent RAG research assistant for business documents. You upload annual reports, ask something like "compare Northwind and Aurora's financial performance and risks", and a LangGraph workflow plans research tasks per company and topic, retrieves evidence with hybrid search (BM25 + embeddings, RRF fusion, cross-encoder rerank), separates reported facts from Python-computed figures and interpretations, verifies every claim against its cited page, and writes a cited report you can export. It runs in two modes: fully deterministic with no model, or with a local LLM (qwen3:4b on Ollama), where the LLM plans, reviews evidence, writes findings, critiques and writes the report, while Python keeps control of retrieval, arithmetic and verification.

## 2-minute version (structure)
1. **Problem:** reading reports page by page is slow; plain LLM answers are unverifiable.
2. **v1.0:** deterministic pipeline (rule planner, hybrid retrieval, Python analysis, rule-based verifier, template report), with page-level citations and an evaluation lab.
3. **What I found:** year filtering was wrong (report year ≠ figure year), planning was keyword-limited, and prose figures were missed (the "USD 9 million" gold fact).
4. **v2:** an Ollama provider, then one LLM role at a time. Each role is schema-constrained, validated, and has a deterministic fallback.
5. **Guarantees:**
   * The LLM never does arithmetic.
   * Every number in the report traces to a verified claim.
   * The LLM critique can only downgrade.
   * Tool calls are validated and scoped.
   * Each report states which stages used the LLM.
6. **Evidence:** a full real qwen3:4b run (all stages LLM, 24/24 claims verified) and an evaluation that separates ground truth from self-checks.

## What I would say I built (and what I didn't)
* **Built:**
  * PDF ingestion with page-bounded chunks and year metadata;
  * hybrid retrieval;
  * a LangGraph workflow with `Send` fan-out, batching and a bounded retry;
  * five agent roles in two modes;
  * a guarded LLM layer;
  * evaluation with gold labels;
  * a Next.js UI with live agent events.
* **Not claimed:** state-of-the-art accuracy. The evaluation set is 15 questions over 4 fictional PDFs, and LLM results come from a 4B model on CPU.

## Honest numbers to quote
* Retrieval Recall@3 on the sample set: dense 58.9%, BM25 81.1%, hybrid 81.1%, hybrid + rerank 86.7%.
* Full LLM run (2-core sandbox): ~18 min and ~12.6k tokens. Deterministic run: ~1–2 s.
* Deterministic vs LLM pipeline on 8 questions (9 gold facts): gold-fact accuracy 88.9% → 100%, citation accuracy 81.2% → 89.6%, run time 0.28 s → ~4 min (2-core CPU). Small sample, one run each.
* Concurrency: measured no speed-up from parallel LLM calls on that machine, so LLM calls are serialised (default 1).
