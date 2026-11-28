# LLM integration

Code: `backend/app/services/llm.py`, `backend/app/agents/*`, `backend/app/models/schemas.py` (LLM contracts).

## Provider layer
`LLMProvider` with three HTTP implementations (no vendor SDKs): `OllamaProvider` (default, local, no key), `AnthropicProvider`, `OpenAICompatibleProvider`.

`complete_json(system, user, usage, schema=None)` is the only call the agents use:
1. Appends the untrusted-evidence note to the system prompt, exactly once.
2. Waits for a slot in the `MAX_CONCURRENT_LLM_CALLS` gate.
3. Calls the provider. Ollama receives `"format": <JSON Schema>`, which constrains decoding to the agent's Pydantic contract.
4. Records token usage (`prompt_eval_count` / `eval_count`).
5. Parses the JSON in Python, and the agent validates it with Pydantic.

Ollama request: `POST {LLM_BASE_URL}/api/chat` with `stream:false`, `think:false` (qwen3; about 9× faster in testing), and `options.num_ctx` (8192; Ollama's small default silently truncates), `num_predict` and `temperature`. No Authorization header is sent. The `thinking` field is never read, returned or logged, and inline `<think>` blocks are stripped. Errors become `LLMError` with an actionable message. Output cut off at `num_predict` (`done_reason: "length"`) is an explicit error.

**Why a JSON Schema and not `"format": "json"`?** With qwen3:4b at low temperature, the generic JSON grammar looped on whitespace until Ollama aborted ("token repeat limit reached"). Schema-constrained output answered the same prompt in 2 s ([ADR-0002](adr/0002-schema-constrained-output.md)).

## What each role does in LLM mode — and what stays deterministic

| Role | LLM does | Python does (always) |
|---|---|---|
| Planner (`plan_llm`) | reads question + library summary → objective, query type, companies, years, topics, tasks, evidence types | validates schema; resolves companies; drops companies the question doesn't name; assigns company-less tasks; question years win; de-duplicates; task cap with skipped tasks reported; falls back to rule planner |
| Researcher (`research_llm`) | reviews baseline evidence with a checklist of what the task needs; requests ≤3 tool calls per round | runs baseline hybrid retrieval first; validates and executes tools within the task scope; derives the verdict from the checklist; caps rounds and passages |
| Analyst (`analyze_llm`) | writes facts/interpretations with citations; spots figures stated in prose | extracts metric rows; checks every LLM figure appears in its passage; builds comparable series; **computes all growth rates**; compares only compatible units/currencies/bases/periods; reports gaps and conflicts |
| Verifier | critiques LLM-written claims (supported / unsupported / insufficient + one-line reason) | citation, number, arithmetic, comparison, conflict and verbatim/semantic checks; LLM can only downgrade |
| Reporter (`llm_narrative`) | writes executive summary, company comparison, revenue/profitability, risks, strategies, insights, recommendations from verified claims | every section must cite verified claims; numbers found in no verified claim reject the section (missing citations are repaired); rejected/failed sections → templates |

### Controlled tools (`agents/tools.py`)
`dense_search`, `bm25_search`, `hybrid_search`, `search_by_company`, `search_by_financial_year`, `retrieve_document_page`.
The model fills a flat `ToolCall` JSON. Python checks:
* the tool name against a fixed list;
* argument lengths;
* `k` within [3, 10];
* that years parse;
* that the document is in the task's scope and the page exists;
* that a company can't be widened beyond the task.

Each call is logged as `executed` or `rejected (reason)`. Native function calling was not used: structured JSON actions were reliable with qwen3:4b under schema constraints, and they work the same across providers ([ADR-0004](adr/0004-json-actions-not-native-tool-calling.md)).

## Observed behaviour of qwen3:4b (dev sandbox, 2 CPU cores, 7 GB RAM)
* **Full comparison run:** all five stages ran on the LLM, taking 1,094 s and 12,576 tokens, and 24/24 claims passed verification. A first attempt hit an Ollama runner crash during the reporter call; it fell back to templates and said so, and the provider now retries that case once.
* **Analyst:** one call took ~375 s for about 3,200 input and 700 output tokens. It found Aurora's "USD 9 million" diesel sensitivity, which the deterministic sentence picker missed.
* **Researcher:** a yes/no "is this sufficient?" was too lenient (it judged a 1-passage set sufficient). A checklist with the verdict computed in Python fixed it in testing.
* **Planner:** it sometimes left a named company off a task, and sometimes used the topic name as the search query. Both are now guarded.

## Hosted providers
Set `LLM_PROVIDER=anthropic|openai` with `LLM_MODEL` and `LLM_API_KEY`. They ignore `schema` (prompt + Python validation only) and are not called by the health check. They are optional. Nothing in the project requires a paid API.
