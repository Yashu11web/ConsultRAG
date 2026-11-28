# ConsultRAG — project evolution

How ConsultRAG grew from a deterministic, document-grounded RAG system into a local-LLM multi-agent research platform. Every stage below is in Git; each claim here refers to code that exists and was tested.

| Git ref | Content |
|---|---|
| tag `v1.0-deterministic-rag` (`58c91d8`) | Version 1.0: deterministic multi-agent RAG |
| branch `feature/local-llm-upgrade` | Version 2: one commit per stage below |

## 1. Problem statement
Analysts answer questions such as *"Compare Northwind and Aurora's financial performance and risks over the last three years"* by reading annual reports page by page. ConsultRAG answers from an uploaded PDF library. It plans the research, gathers evidence per company and topic, separates reported facts from calculations and interpretation, checks every claim against its cited page, and writes a report a reader can audit.

## 2. Version 1.0 — deterministic document-based RAG
| Role | v1.0 implementation |
|---|---|
| Planner | rule-based: company name matching, topic keyword map, comparison regex → one task per company × topic |
| Researcher | retrieval only: hybrid dense (MiniLM + Qdrant) + BM25, RRF fusion, cross-encoder rerank |
| Analyst | deterministic: parses labelled metric rows, computes growth in Python, quotes keyword-ranked sentences verbatim |
| Verifier | deterministic: citation exists, numbers present in cited text, arithmetic recomputed, verbatim/semantic support |
| Reporter | template-based summary, findings lists, rule-based recommendations; Markdown/PDF export |
| Orchestration | LangGraph with `Send` fan-out and a bounded verifier→researcher retry |

v1.0 also had an *optional* hosted-LLM path (Anthropic / OpenAI-compatible) that was only tested with a scripted fake, plus a "extractive demo mode" label when no key was configured.

## 3. Limitations found in v1.0
From the code audit and the evaluation (not hypothetical):
* **Years:** planner-extracted years never reached retrieval; the only year filter was the document's report year, so "FY2024" questions could exclude the FY2025 report that contains the FY2024 figures; year formats were inconsistent ("2024" vs "FY2024").
* **Task scaling:** the LLM planner silently cut plans to 10 tasks; tasks naming unknown companies became unrestricted searches; all tasks ran at once.
* **Financial robustness:** units were plain text; no currency/scale/consolidated-standalone handling; conflicting figures and missing years were invisible.
* **Deterministic planning:** questions outside the topic keyword map collapse into one "general" task.
* **Deterministic analysis:** figures written in prose and qualitative synthesis are missed. In the evaluation, the gold fact "USD 9 million" (Aurora's diesel sensitivity, q04) was never stated, because the keyword sentence picker didn't select it.
* **Evaluation labelling:** the verifier's own pass rate was shown next to independent metrics as "faithfulness".

## 4. Motivation for an LLM — and for keeping the rules
An LLM can decompose open questions, read figures in any layout, and synthesise. It also invents numbers, varies between runs, and breaks output formats. The design therefore gives the LLM **roles** (plan, review evidence, write findings, critique, write the report) while Python keeps **control**: retrieval execution, arithmetic, comparability rules, verification, and the final say on every number. A **local** model (Ollama + qwen3:4b) was chosen so the project needs no paid API and documents never leave the machine.

## 5. Version 2 — stage by stage (`feature/local-llm-upgrade`)

### 5.1 `feat: integrate local Ollama provider`
* `OllamaProvider` on `/api/chat`: no key, no Authorization header, configurable endpoint and timeout, `max_tokens → num_predict`, token usage, actionable errors, `thinking` never surfaced.
* **Finding:** generic `"format": "json"` looped with qwen3 ("token repeat limit reached"), so `complete_json(..., schema=)` sends a JSON Schema instead (ADR-0002). `think:false` made a test call ~9× faster (13.6 s → 1.5 s).
* Concurrency gate `MAX_CONCURRENT_LLM_CALLS` (default 1); explicit `num_ctx`; live health endpoint; provider validation at startup.

### 5.2 `fix: resolve financial-year and task scaling issues`
Report year vs per-chunk fiscal years vs metric years (ADR-0003); configurable `MAX_RESEARCH_TASKS` with skipped tasks reported in a coverage table; unknown companies validated; batched `Send` dispatch; structured metrics with currency/scale/basis; conflict and missing-year reporting; evaluation split into ground truth vs self-check.

### 5.3 `feat: add LLM-powered research planner`
Schema-validated plan with objective, query type, companies, years, topics, tasks and expected evidence types. Real qwen3 runs exposed two weaknesses, both now guarded: a task with *no* company for "Cobalt Energy's principal risks", and topic names used as search queries. Guardrails: resolve companies, never add unnamed companies, assign company-less tasks, deterministic years win, de-duplicate, cap with skipped tasks, fall back to the rule planner (visible).

### 5.4 `feat: implement adaptive research retrieval`
Controlled tools (`dense_search`, `bm25_search`, `hybrid_search`, `search_by_company`, `search_by_financial_year`, `retrieve_document_page`) with validated arguments and enforced scope. The LLM reviews baseline evidence through a checklist and requests ≤3 tool calls; Python executes them. **Finding:** a yes/no "sufficient?" was too lenient, a 220-character snippet hid facts, and the model asked for `k=1`. Fixed by a Python-derived checklist verdict, 600-character snippets and `k ≥ 3`. Real run: the model found the missing "fleet electrification plan", requested page 5, and Python fetched it.

### 5.5 `feat: add LLM-assisted evidence analysis`
A shared deterministic quantitative core in both modes. The LLM adds cited findings and prose figures, and each figure must appear in its passage. All growth is computed in Python (ADR-0005). Real run: 10 LLM findings, 24/24 claims verified, including the "USD 9 million" fact v1.0 missed. Cost: ~375 s for one analyst call on a 2-core CPU, so `RESEARCH_TIMEOUT_S` was raised to 1800.

### 5.6 `feat: add claim verification and report generation`
Verifier: deterministic checks + number checks on LLM interpretations + conflict flags + LLM critique (downgrade only). Reporter: same section structure in both modes; LLM sections guarded (cite verified claims; numbers only from verified claims; missing citations repaired, invented numbers rejected). A per-run circuit breaker and `report.execution` record which stages really used the LLM. **Validated end to end:** all five stages on qwen3:4b, 1,094 s, 12,576 tokens, 24/24 verified.

### 5.7 `feat: improve multi-agent workflow`
Per-run mode (`deterministic | llm`); preflight health check (no agent events if the model is unusable); worker failures isolated to their task; stored mode renamed `deterministic`. Concurrency was **measured**, not assumed: on the 2-core sandbox, neither parallel retrieval batches nor concurrent Ollama calls were faster (ADR-0007).

### 5.8 `feat: complete frontend LLM mode integration`
Mode selector in Research Studio (disabled with the reason when the model is unusable); LLM health card in Settings; sidebar mode/model/health; per-run mode badge and live elapsed time; execution-stage chips; LLM-written vs template sections; claim origin; critique verdicts; LLM tool-call traces in the Agent Monitor; evidence provenance.

### 5.9 `test: extend RAG and agent evaluation`
Precision@K; deterministic vs LLM multi-agent pipelines; total latency, tokens, API cost; every metric labelled ground truth / automated deterministic / self-check / LLM-as-judge / measured; reproducible CLI (`python -m app.evaluation.cli`). The measured result (`eval_7275f436`) covered 8 questions with 9 gold facts. Gold-fact accuracy was 88.9% for the deterministic pipeline and 100% for the LLM pipeline. Citation accuracy was 81.2% vs 89.6%. Mean run time was 0.28 s vs 252 s, and the LLM runs used ~3.8k tokens each. This is a small sample, so it is indicative only.

### 5.10 `docs: document ConsultRAG architecture and evolution`
This document, the architecture set, ADRs, glossary and interview preparation.

## 6. Final architecture
See [system-architecture.md](system-architecture.md) and [multi-agent-workflow.md](multi-agent-workflow.md). In one sentence: a LangGraph supervisor plans tasks, a dispatcher fans them out in bounded batches with `Send`, research workers retrieve with hybrid search (and, in LLM mode, review evidence and request validated tools), an analyst combines deterministic arithmetic with LLM findings, a verifier checks every claim (rules first, LLM critique second), and a reporter writes a guarded, cited report. Every LLM contribution is validated, attributed and recorded.

## 7. Deterministic stages vs genuinely LLM-powered roles
| Always deterministic (both modes) | LLM-powered in Mode B |
|---|---|
| PDF parsing, chunking, metadata, embeddings | planning (decomposition, query type, evidence types) |
| retrieval execution (dense, BM25, RRF, rerank, filters) | evidence review and choice of extra retrievals |
| metric extraction from rows, unit/currency/basis handling | findings and interpretations; figures stated in prose |
| all arithmetic and cross-company comparability | critique of LLM-written claims (downgrade only) |
| citation, number, arithmetic, conflict checks | report prose (sections, insights, recommendations) |
| coverage, data-issue reporting, exports | — |
