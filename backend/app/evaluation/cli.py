"""Reproducible evaluation from the command line (run from backend/):

    python -m app.evaluation.cli                                   # retrieval + deterministic pipeline
    python -m app.evaluation.cli --modes deterministic llm         # + local LLM pipeline (slow)
    python -m app.evaluation.cli --modes llm --questions q01,q04,q13 --top-k 3

Uses the current library (load the sample documents first) and the configured LLM.
Prints a table and writes evaluation/results/<id>.json (+ .md summary).
"""
from __future__ import annotations

import argparse
import sys

from app.evaluation.runner import METRIC_KIND, RESULTS_DIR, run_evaluation

COLS = ["recall_at_k", "precision_at_k", "mrr", "latency_ms", "citation_accuracy", "gold_fact_accuracy",
        "deterministic_pass_rate", "verifier_pass_rate", "llm_critique_support_rate", "tokens", "cost_usd"]


def fmt(v, col):
    if v is None:
        return "—"
    if col == "latency_ms":
        return f"{v / 1000:.1f}s" if v >= 1000 else f"{v:.1f}ms"
    if col in ("tokens",):
        return f"{v:,.0f}"
    if col == "cost_usd":
        return f"${v:.2f}"
    return f"{v:.3f}" if col == "mrr" else f"{v * 100:.1f}%"


def to_markdown(r: dict) -> str:
    head = "| Strategy | n | " + " | ".join(f"{c} ({METRIC_KIND.get(c, '')})" for c in COLS) + " |"
    lines = [f"# Evaluation {r['id']}", "", f"Dataset `{r['dataset']}`, K = {r['top_k']}, questions: "
             f"{', '.join(r['question_ids'])}, created {r['created_at']}", "", head,
             "|" + "---|" * (len(COLS) + 2)]
    for k, v in r["summary"].items():
        label = k + (f" ({v.get('model')})" if v.get("model") else "")
        lines.append(f"| {label} | {v.get('n')} | " + " | ".join(fmt(v.get(c), c) for c in COLS) + " |")
    lines += ["", "## How to read the metrics", ""] + [f"- **{k}** — {t}" for k, t in r["notes"].items()]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="consultrag_eval.json")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--modes", nargs="*", default=["deterministic"], choices=["deterministic", "llm"])
    ap.add_argument("--questions", default=None, help="comma-separated question ids (default: all)")
    a = ap.parse_args()
    r = run_evaluation(a.dataset, a.top_k, include_pipeline=bool(a.modes), modes=a.modes,
                       question_ids=a.questions.split(",") if a.questions else None,
                       progress=lambda m: print("  ..", m, flush=True))
    md = to_markdown(r)
    (RESULTS_DIR / f"{r['id']}.md").write_text(md)
    print(md)
    print(f"saved {RESULTS_DIR / (r['id'] + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
