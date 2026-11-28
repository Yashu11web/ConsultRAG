# ADR-0005 — Python does the arithmetic; LLM verdicts can only downgrade
**Context.** Small models misstate numbers and percentages, and an LLM approving its own claims is not evidence of correctness.
**Decision.**
* The analyst's quantitative core is shared by both modes: metric rows, unit, currency and scale parsing, consolidated/standalone basis, comparable series, and growth `(current − previous) / |previous| × 100` computed in Python.
* LLM-extracted figures are kept only if the value occurs in the cited passage.
* Cross-company comparisons require identical metric name, basis, unit, currency, scale and period.
* The verifier's deterministic checks always run. The LLM critique runs on LLM-written claims and can turn *supported* into *unsupported/insufficient*, never the reverse.
* The reporter may use only numbers found in verified claims.

**Alternatives.** Let the LLM compute (unverifiable). LLM-only verification (self-grading).
**Consequences.** The LLM adds coverage (prose facts, synthesis) without becoming a source of numbers. The evaluation reports the LLM critique as an *estimate*, separate from ground truth.
