"""End-to-end LangGraph runs: extractive mode, and LLM mode with a scripted fake provider
(no real API key exists in CI — the fake exercises the same code path and token accounting)."""
import json

import pytest

from app.models.schemas import ResearchRequest
from app.services import llm as llm_mod
from app.services import research


class FakeLLM(llm_mod.LLMProvider):
    """Plans 2 tasks; the first analysis contains a fabricated number, which the verifier
    must catch and send back for retry; the second analysis is clean."""
    name = "fake"

    def __init__(self):
        super().__init__("fake-model", "x", "", 1, 100)
        self.calls: list[tuple[str, str]] = []
        self.analyses = 0

    def complete(self, system, user):
        self.calls.append((system, user))
        if system.startswith("You are the planning agent"):
            out = {"objective": "Assess Northwind's financial performance", "query_type": "factual",
                   "companies": ["Northwind Retail Group", "Made Up Corp"], "financial_years": [], "topics": ["financial performance"],
                   "tasks": [
                       {"task_id": "A", "query": "Northwind revenue net income", "topic": "financial performance",
                        "company": "Northwind Retail Group"},
                       {"task_id": "B", "query": "Northwind principal risks", "topic": "risks",
                        "company": "Made Up Corp"}]}
        elif system.startswith("You are the business analyst"):
            self.analyses += 1
            blocks = user.split("<evidence ")[1:]
            fin = next(b.split('id="')[1].split('"')[0] for b in blocks if "Revenue (USD million)" in b)
            number = "9,999.9" if self.analyses == 1 else "1,588.1"
            out = {"findings": [
                {"kind": "fact", "topic": "financial performance", "company": "Northwind Retail Group",
                 "text": f"Northwind reported revenue of {number} USD million in FY2025.", "evidence_ids": [fin]},
                {"kind": "interpretation", "topic": "financial performance", "company": "Northwind Retail Group",
                 "text": "Revenue growth suggests strong demand for Northwind's online channel.",
                 "evidence_ids": [fin]}],
                "metrics": [{"company": "Northwind Retail Group", "metric": "Free cash flow", "financial_year": "FY2025",
                             "value": 96.4, "unit": "USD million", "evidence_id": fin}]}
        elif system.startswith("You are the verification critic"):
            out = {"results": []}            # defer to deterministic checks
        elif system.startswith("You are the report-writing agent"):
            out = {"executive_summary": {"text": "Northwind's verified figures show continued growth.",
                                         "claim_ids": ["C1"]},
                   "company_comparison": [{"company": "Northwind Retail Group", "text": "Growth continued.",
                                           "claim_ids": ["C1"]}],
                   "revenue_profitability": {"text": "Revenue rose.", "claim_ids": ["C1"]},
                   "risk_analysis": {"text": "No risk claims were verified.", "claim_ids": ["C1"]},
                   "recommendations": [{"text": "Keep investing in online growth.", "claim_ids": ["C1"]}]}
        else:                                # recommendations
            out = {"recommendations": [{"text": "Keep investing in online growth.", "based_on": ["C2"]}]}
        return "```json\n" + json.dumps(out) + "\n```", 100, 20


@pytest.fixture
def fake_llm():
    f = FakeLLM()
    llm_mod.set_llm_override(f)
    yield f
    llm_mod.set_llm_override(None)


def test_extractive_run_end_to_end(library):
    rid = research.run_sync(ResearchRequest(query="Compare Northwind and Aurora financial performance and risks"))
    run = research.get_run(rid)
    assert run["status"] == "completed" and run["mode"] == "deterministic"
    rep = run["report"]
    assert rep["verification"]["verdict"] == "PASS"
    assert rep["metrics_table"] and rep["references"]
    assert rep["recommendations"]["source"] == "heuristic"
    assert any("Deterministic mode" in l for l in rep["limitations"])
    agents = [e["agent"] for e in research.events(rid) if e["agent"] != "system"]
    assert agents[0] == "planner" and sum(a.startswith("researcher:") for a in agents) == 8
    for c in [c for items in rep["findings"].values() for c in items]:     # every finding cites evidence
        assert c["evidence_ids"] and c["verification"]["method"]
    ev_ids = {e["evidence_id"] for e in rep["evidence"]}
    assert {r["evidence_id"] for r in rep["references"]} <= ev_ids


def test_llm_mode_with_verifier_retry(library, fake_llm):
    rid = research.run_sync(ResearchRequest(query="How is Northwind performing financially?"))
    run = research.get_run(rid)
    assert run["status"] == "completed", run["error"]
    assert run["mode"] == "llm"
    # 1st analysis had a fabricated number → verifier FAIL → retry → 2nd analysis clean
    assert fake_llm.analyses == 2
    events = research.events(rid)
    assert any(e["agent"] == "verifier" and e["message"].startswith("FAIL") for e in events)
    assert any(e["agent"].startswith("researcher:T1") and "Retrying" in e["message"] for e in events)
    rep = run["report"]
    assert rep["verification"]["verdict"] == "PASS", run["verification"]
    llm_claims = [c for items in rep["findings"].values() for c in items if "1,588.1 USD million" in c["text"]]
    assert llm_claims                                               # the corrected LLM fact passed
    assert any(m["metric"] == "Free cash flow" and m["value"] == 96.4 for m in rep["metrics_table"])  # prose figure
    assert any(c["kind"] == "computed" for items in rep["findings"].values() for c in items)          # Python math
    assert any(e["evidence_id"].startswith("T1r.") for e in rep["evidence"])
    assert rep["recommendations"]["source"] == "llm"
    # planner guardrail: unknown company dropped
    assert "Made Up Corp" not in rep["methodology"]["companies"]
    assert run["tokens"] == rep["stats"]["tokens"]["total"] == 120 * len(fake_llm.calls)
    # every prompt carries the untrusted-content guard
    assert all(llm_mod.UNTRUSTED_NOTE in s for s, _ in fake_llm.calls)


def test_retry_budget_is_respected(library, fake_llm, monkeypatch):
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "max_verification_retries", 0)
    rid = research.run_sync(ResearchRequest(query="How is Northwind performing financially?"))
    rep = research.get_run(rid)["report"]
    assert fake_llm.analyses == 1
    assert rep["verification"]["verdict"] == "FAIL"
    assert rep["flagged_claims"] and "9,999.9" in rep["flagged_claims"][0]["text"]
    assert all("9,999.9" not in c["text"] for items in rep["findings"].values() for c in items)


def test_failing_llm_falls_back_visibly(library):
    class Broken(FakeLLM):
        def complete(self, system, user):
            self.calls.append((system, user))
            raise llm_mod.LLMError("provider returned garbage")
    b = Broken()
    llm_mod.set_llm_override(b)
    try:
        rid = research.run_sync(ResearchRequest(query="Northwind revenue"))
    finally:
        llm_mod.set_llm_override(None)
    run = research.get_run(rid)
    assert run["status"] == "completed" and run["mode"] == "llm"
    ex = run["report"]["execution"]
    assert ex["stages"]["planner"] == "rule_fallback" and ex["stages"]["analyst"] == "rule_fallback"
    assert ex["stages"]["reporter"] == "rule_fallback" and ex["fallbacks"]
    assert run["report"]["limitations"][0].startswith("LLM mode, but these stages fell back")
    assert run["tokens"] == 0                                   # no call succeeded


def test_unreachable_provider_trips_circuit_breaker(library):
    class Down(FakeLLM):
        def complete(self, system, user):
            self.calls.append((system, user))
            raise llm_mod.LLMError("Cannot connect to Ollama at http://localhost:11434")
    d = Down()
    llm_mod.set_llm_override(d)
    try:
        rid = research.run_sync(ResearchRequest(query="Compare Northwind and Aurora risks"))
    finally:
        llm_mod.set_llm_override(None)
    assert len(d.calls) == 1                                   # planner tried once; later stages skipped the LLM
    assert any("LLM provider unreachable" in e["message"] for e in research.events(rid))
    assert research.get_run(rid)["report"]["execution"]["llm_unavailable_reason"]
