# ADR-0006 — Per-run execution mode, visible fallbacks, circuit breaker
**Context.** Demos and evaluation need both modes side by side. A local server can be down, and a 4B model sometimes returns unusable output.
**Decision.**
* `ResearchRequest.mode` = `deterministic | llm`. The default is LLM when a provider is configured; LLM without a provider returns 400.
* In LLM mode, a preflight health check fails the run before any agent runs if the model is unusable.
* Mid-run, each stage falls back to its deterministic path when the LLM output is invalid, with an event, and `execution.stages` records it.
* After a connection or timeout error, a per-run circuit breaker makes the remaining stages skip the LLM immediately instead of each waiting for a timeout.
* LLM-mode reports list fallbacks first in Limitations.

**Alternatives.** Fail the whole run on any LLM error (fragile with a small model). Silently fall back (mislabelled results).
**Consequences.** A run labelled "LLM mode" can contain rule-based stages, and the report says exactly which ones.
