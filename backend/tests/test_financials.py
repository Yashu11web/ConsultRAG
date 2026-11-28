"""Structured metric extraction: units, currencies, scales, basis, conflicts, comparability."""
from app.agents import analyst
from app.agents.financials import assess_metrics, extract_metrics, parse_unit
from app.models.schemas import Evidence, Metric, ResearchPlan, ResearchTask


def ev(eid, text, company="Acme Ltd", task="T1", section=None, page=2):
    return Evidence(evidence_id=eid, chunk_id="c" + eid, document_id="d" + eid, document_name=f"{company}.pdf",
                    page_number=page, text=text, company=company, section=section,
                    retrieval_method="hybrid_rrf", score=1.0, task_id=task)


def test_units_currency_and_scale():
    assert vars(parse_unit("USD million")) == {"kind": "currency", "currency": "USD", "scale": "million"}
    assert vars(parse_unit("₹ crore")) == {"kind": "currency", "currency": "INR", "scale": "crore"}
    assert vars(parse_unit("Rs. lakh")) == {"kind": "currency", "currency": "INR", "scale": "lakh"}
    assert vars(parse_unit("US$ bn")) == {"kind": "currency", "currency": "USD", "scale": "billion"}
    assert parse_unit("%").kind == "percent"
    assert vars(parse_unit("MW")) == {"kind": "quantity", "currency": None, "scale": None}


def test_indian_year_formats_negatives_and_source_page():
    ms = extract_metrics(ev("T1.1", "Highlights follow. Profit after tax (₹ crore): FY2022-23 (12.4), "
                                    "FY2023-24 85.0, 2024-25 120.5.", page=7))
    assert [(m.financial_year, m.value) for m in ms] == [("FY2023", -12.4), ("FY2024", 85.0), ("FY2025", 120.5)]
    m = ms[0]
    assert (m.currency, m.scale, m.unit_kind) == ("INR", "crore", "currency")
    assert (m.document_name, m.page_number, m.evidence_id) == ("Acme Ltd.pdf", 7, "T1.1")


def test_consolidated_and_standalone_are_separate_series():
    text = ("Results. Consolidated revenue (INR crore): FY2024 900.0, FY2025 1,000.0. "
            "Standalone revenue (INR crore): FY2024 500.0, FY2025 520.0.")
    ms = extract_metrics(ev("T1.1", text))
    assert {m.basis for m in ms} == {"consolidated", "standalone"}
    series, issues = assess_metrics(ms, [], ["Acme Ltd"])
    assert len(series) == 2 and not issues


def test_basis_from_section_heading():
    ms = extract_metrics(ev("T1.1", "Key figures. Revenue (USD million): FY2024 10.0, FY2025 12.0.",
                            section="Consolidated Financial Statements"))
    assert {m.basis for m in ms} == {"consolidated"}


def test_conflicting_values_are_reported_and_excluded():
    a = extract_metrics(ev("T1.1", "x. Revenue (USD million): FY2024 100.0, FY2025 110.0."))
    b = extract_metrics(ev("T1.2", "x. Revenue (USD million): FY2024 100.0, FY2025 125.0."))
    series, issues = assess_metrics(a + b, [], ["Acme Ltd"])
    conflict = [i for i in issues if i.kind == "conflict"]
    assert len(conflict) == 1 and conflict[0].financial_year == "FY2025"
    assert set(conflict[0].evidence_ids) == {"T1.1", "T1.2"}
    assert list(series[0].points) == ["FY2024"]         # agreeing year kept, conflicting year excluded


def test_incompatible_units_are_not_combined():
    a = extract_metrics(ev("T1.1", "x. Revenue (USD million): FY2024 100.0, FY2025 110.0."))
    b = extract_metrics(ev("T1.2", "x. Revenue (INR crore): FY2023 700.0, FY2022 650.0."))
    series, issues = assess_metrics(a + b, [], ["Acme Ltd"])
    assert not series and issues[0].kind == "incompatible_units"


def test_missing_years_and_companies_without_figures():
    ms = extract_metrics(ev("T1.1", "x. Revenue (USD million): FY2024 100.0, FY2025 110.0."))
    _, issues = assess_metrics(ms, ["FY2023", "FY2024"], ["Acme Ltd", "Other Co"])
    kinds = {(i.kind, i.company) for i in issues}
    assert ("missing_year", "Acme Ltd") in kinds and ("no_figures", "Other Co") in kinds


def _plan(*companies):
    return ResearchPlan(companies=list(companies), is_comparison=True, tasks=[
        ResearchTask(task_id=f"T{i}", query="q", topic="financial performance", company=c)
        for i, c in enumerate(companies, 1)])


def test_no_comparison_across_currencies():
    a = ev("T1.1", "x. Revenue (USD million): FY2024 100.0, FY2025 120.0.", "Acme Ltd", "T1")
    b = ev("T2.1", "x. Revenue (INR crore): FY2024 100.0, FY2025 150.0.", "Bharat Ltd", "T2")
    an = analyst.analyze_extractive(_plan("Acme Ltd", "Bharat Ltd"), [a, b])
    assert not [c for c in an.claims if c.kind == "interpretation"]
    assert any(i.kind == "not_comparable" for i in an.issues)
    assert len([c for c in an.claims if c.kind == "computed"]) == 2   # each growth rate still reported


def test_comparison_when_definitions_match():
    a = ev("T1.1", "x. Revenue (USD million): FY2024 100.0, FY2025 120.0.", "Acme Ltd", "T1")
    b = ev("T2.1", "x. Revenue (USD million): FY2024 200.0, FY2025 210.0.", "Beta Inc", "T2")
    an = analyst.analyze_extractive(_plan("Acme Ltd", "Beta Inc"), [a, b])
    inter = [c for c in an.claims if c.kind == "interpretation"]
    assert len(inter) == 1 and inter[0].text.startswith("Acme Ltd's Revenue") and "FY2024 to FY2025" in inter[0].text


def test_target_years_scope_growth():
    e = ev("T1.1", "x. Revenue (USD million): FY2023 80.0, FY2024 100.0, FY2025 120.0.", "Acme Ltd", "T1")
    plan = _plan("Acme Ltd").model_copy(update={"financial_years": ["FY2024", "FY2025"], "is_comparison": False})
    an = analyst.analyze_extractive(plan, [e])
    calc = [c.calc for c in an.claims if c.kind == "computed"][0]
    assert (calc["from"], calc["to"], calc["result"]) == (100.0, 120.0, 20.0)
    assert {m.financial_year for m in an.metrics} == {"FY2024", "FY2025"}     # FY2023 out of scope


def test_llm_metrics_get_structured_checks():
    from app.services import llm as llm_mod

    class L(llm_mod.LLMProvider):
        def __init__(self):
            super().__init__("m", "k", "", 1, 10)

        def complete(self, system, user):
            import json
            return json.dumps({"claims": [], "metrics": [
                {"company": "Acme Ltd", "metric": "Revenue", "financial_year": "2023-24", "value": 100.0,
                 "unit": "INR crore", "evidence_id": "T1.1"},
                {"company": "Acme Ltd", "metric": "Revenue", "financial_year": "FY2025", "value": 9.0,
                 "unit": "INR crore", "evidence_id": "T9.9"}]}), 1, 1
    e = ev("T1.1", "Revenue (INR crore): FY2024 100.0.", "Acme Ltd", "T1", page=3)
    an = analyst.analyze_llm(L(), None, "q", _plan("Acme Ltd"), [e])
    m = an.metrics[0]
    assert (m.financial_year, m.currency, m.scale, m.page_number) == ("FY2024", "INR", "crore", 3)
    assert any(i.kind == "no_evidence" and i.evidence_ids == ["T9.9"] for i in an.issues)
