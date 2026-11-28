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
    assert set(STRATEGIES) <= set(s) and "multi_agent" in s          # retrieval benchmarks preserved
    for k in STRATEGIES:
        assert s[k]["verifier_pass_rate"] is None and s[k]["gold_fact_accuracy"] is None
    ma = s["multi_agent"]
    assert 0 <= ma["verifier_pass_rate"] <= 1 and 0 <= ma["gold_fact_accuracy"] <= 1
    assert ma["gold_facts"]["total"] == 9
    assert r["metric_kind"]["verifier_pass_rate"] == "self_check"
    assert r["metric_kind"]["gold_fact_accuracy"] == "independent"
    assert "faithfulness" not in ma
