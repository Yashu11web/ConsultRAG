"""Evaluation: retrieval benchmarks preserved; self-check and independent metrics kept apart."""
from app.evaluation.runner import STRATEGIES, run_evaluation, score_gold_facts


def test_gold_fact_scoring_distinguishes_correct_contradicted_absent():
    report = {"metrics_table": [{"company": "Acme", "metric": "Revenue", "financial_year": "FY2025", "value": 10.0}],
              "findings": {"risks": [{"text": "Floating-rate debt is 28% of project debt."}]}}
    facts = [{"type": "metric", "company": "Acme", "metric": "Revenue", "financial_year": "FY2025", "value": 10.0},
             {"type": "metric", "company": "Acme", "metric": "Revenue", "financial_year": "FY2025", "value": 11.0},
             {"type": "metric", "company": "Acme", "metric": "Revenue", "financial_year": "FY2024", "value": 9.0},
             {"type": "text", "contains": "28%"}]
    g = score_gold_facts(report, facts)
    assert (g["correct"], g["contradicted"], g["absent"]) == (2, 1, 1)


def test_full_evaluation_reports_both_kinds_separately(library):
    r = run_evaluation(top_k=3, include_pipeline=True)
    s = r["summary"]
    assert set(STRATEGIES) <= set(s) and "multi_agent_deterministic" in s     # retrieval benchmarks preserved
    for k in STRATEGIES:
        assert "verifier_pass_rate" not in s[k] and 0 <= s[k]["precision_at_k"] <= 1
    ma = s["multi_agent_deterministic"]
    assert 0 <= ma["verifier_pass_rate"] <= 1 and 0 <= ma["gold_fact_accuracy"] <= 1
    assert ma["gold_facts"]["total"] == 9 and ma["cost_usd"] == 0.0 and ma["tokens"] == 0
    assert ma["llm_critique_support_rate"] is None                           # no LLM judge in deterministic mode
    kind = r["metric_kind"]
    assert kind["verifier_pass_rate"] == "self_check" and kind["gold_fact_accuracy"] == "ground_truth"
    assert kind["llm_critique_support_rate"] == "llm_judge" and kind["deterministic_pass_rate"] == "automated_deterministic"
    assert "faithfulness" not in ma and "manual" in r["notes"]


def test_question_subset_and_cli_markdown(library):
    from app.evaluation.cli import to_markdown
    r = run_evaluation(top_k=3, include_pipeline=False, question_ids=["q01", "q04"])
    assert r["questions"] == 2 and r["question_ids"] == ["q01", "q04"] and r["modes"] == []
    md = to_markdown(r)
    assert "ground_truth" in md and "| dense | 2 |" in md
