# Multi-agent workflow (LangGraph)

Code: `backend/app/graph/workflow.py`. One `StateGraph`, six nodes, conditional routing, `Send`-based fan-out.

```mermaid
flowchart TD
    START((start)) --> P[Supervisor / Planner]
    P --> D{Dispatcher<br/>next batch ≤ MAX_PARALLEL_RESEARCHERS}
    D -->|Send per task| R1[Research worker T1]
    D -->|Send per task| R2[Research worker T2]
    D -->|Send per task| Rn[Research worker …]
    R1 & R2 & Rn -->|batch finished| D
    D -->|queue empty| A[Analyst]
    A --> V{Verifier}
    V -->|FAIL and retries left:<br/>queue flagged tasks| D
    V -->|PASS or budget spent| W[Report Generator]
    W --> END((end))
```

## State and reducers
`ResearchState` is a `TypedDict`. Lists written by **parallel** workers use `Annotated[list, operator.add]` reducers, so each worker appends without overwriting the others:
* `evidence` — passages with citations and provenance
* `retrieval_ms` — per-task retrieval latency
* `research_log` — per task: `source` (llm / rule / rule_fallback / failed) and any error

Single-writer fields (`plan`, `queue`, `in_flight`, `analysis`, `verification`, `attempt`, `report`) are overwritten by the node that owns them.

## Dynamic fan-out with bounded concurrency
* The planner produces N tasks (one per company × topic, capped by `MAX_RESEARCH_TASKS`, default 24; extra tasks are **reported as skipped**, never dropped silently).
* The dispatcher takes up to `MAX_PARALLEL_RESEARCHERS` (default 4) tasks off the queue and returns one `Send("researcher", payload)` for each. LangGraph runs them in the same superstep. When they finish, the `researcher → dispatcher` edge fires once and the next batch goes out. `max_concurrency` on the invoke config enforces the same bound.
* **LLM calls are gated separately**: `MAX_CONCURRENT_LLM_CALLS` (default 1). Retrieval runs in parallel; model calls run one at a time.
* *Measured on the 2-core dev sandbox* (`scripts/benchmark_concurrency.py`): parallel retrieval batches were **not** faster (9 tasks: 1.00 s serial vs 1.14–1.19 s parallel), and concurrent Ollama calls were not faster (4 calls: 7.7 s at 1, 9.2 s at 2). Results depend on the CPU, so run the script on your own machine.

## Conditional routing and retries
* `route_dispatch`: if a batch is in flight, `Send` its tasks; otherwise go to the analyst.
* `route_after_verify`: if the verifier failed claims (or a task found no evidence) **and** `attempt < MAX_VERIFICATION_RETRIES` (default 1), the verifier queues only the affected tasks with `retry=True` (wider query, double K, fiscal-year filter dropped). Otherwise go to the reporter. The retry budget bounds the loop, and the recursion limit is set from the task and retry caps.

## Failure handling
| Failure | Behaviour |
|---|---|
| LLM unusable at start (Ollama down, model not pulled) | run fails in preflight with the reason; no agent events written |
| One research worker raises | that task is marked `failed` in Coverage; the run continues |
| LLM output invalid for a stage | that stage falls back to its deterministic path, with an `info` event and `*_fallback` source |
| LLM unreachable mid-run (connection / timeout) | circuit breaker: remaining stages skip the LLM immediately; one system event |
| Ollama runner crash (`model runner has unexpectedly stopped`) | one automatic retry in the provider |
| Whole run exceeds `RESEARCH_TIMEOUT_S` (1800 s) | marked failed |

Every report carries `execution.stages`: which of planner / researcher / analyst / verifier / reporter actually used the LLM in that run. LLM-mode reports list any fallbacks first in Limitations.

## Events (what the Agent Monitor shows)
Each node writes `(agent, status, message, data)` rows. They describe actions and outcomes only: the plan and its source, the tool calls the LLM requested and what Python executed, claim counts, verifier verdicts with one-line reasons, and which report sections were LLM-written or rejected. No hidden reasoning is recorded, and the provider discards Ollama's `thinking` field.
