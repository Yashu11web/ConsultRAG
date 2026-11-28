"""Phase 5 — deterministic + LLM-critique verification, and guarded LLM report writing."""
from app.agents import reporter, verifier
from app.models.schemas import (Analysis, Claim, DataIssue, Evidence, ResearchPlan, ResearchTask)
from app.services.llm import LLMError

ROW = "Highlights. Revenue (USD million): FY2024 1,402.8, FY2025 1,588.1. Wage inflation is a principal risk."


def ev(eid, text=ROW, task="T1"):
    return Evidence(evidence_id=eid, chunk_id="c" + eid, document_id="d1", document_name="nw.pdf", page_number=2,
                    text=text, company="Northwind Retail Group", retrieval_method="hybrid_rrf", score=1.0, task_id=task)


def claim(cid, text, kind="fact", origin="rule", ids=("T1.1",), calc=None, topic="financial performance"):
    return Claim(claim_id=cid, text=text, kind=kind, topic=topic, company="Northwind Retail Group", task_id="T1",
                 evidence_ids=list(ids), calc=calc, origin=origin)


class Critic:
    name, model = "critic", "critic"

    def __init__(self, results=None, exc=None):
        self.results, self.exc, self.calls = results or [], exc, []

    def complete_json(self, system, user, usage=None, schema=None):
        self.calls.append(user)
        if self.exc:
            raise self.exc
        return {"results": self.results}


GROWTH = claim("C1", "Revenue changed by +13.2% from FY2024 (1,402.8) to FY2025 (1,588.1).", "computed",
               calc={"op": "growth_pct", "from": 1402.8, "to": 1588.1, "result": 13.2})


def test_llm_interpretation_may_reuse_computed_numbers_but_not_invent():
    a = Analysis(claims=[GROWTH,
                         claim("C2", "The 13.2% growth suggests resilient demand.", "interpretation", "llm"),
                         claim("C3", "Growth of 40% suggests market share gains.", "interpretation", "llm")])
    v = verifier.verify(a, [ev("T1.1")], ["T1"], 0)
    by = {c.claim_id: c for c in v.checks}
    assert by["C2"].method != "numbers" and by["C3"].method == "numbers" and not by["C3"].supported


def test_conflicting_figures_cannot_be_verified():
    a = Analysis(claims=[claim("C1", "Northwind reported Revenue of 1,588.1 USD million in FY2025.")],
                 issues=[DataIssue(kind="conflict", company="Northwind Retail Group", metric="Revenue",
                                   financial_year="FY2025", detail="sources disagree", evidence_ids=["T1.1", "T1.2"])])
    v = verifier.verify(a, [ev("T1.1")], ["T1"], 0)
    assert v.checks[0].method == "conflict" and not v.checks[0].supported


def test_critique_only_downgrades_and_only_llm_claims_by_default():
    a = Analysis(claims=[GROWTH, claim("C2", "Wage inflation is a principal risk.", origin="llm", topic="risks"),
                         claim("C3", "The CEO resigned.", origin="llm")])
    critic = Critic([{"claim_id": "C2", "verdict": "unsupported", "reason": "not about Northwind"},
                     {"claim_id": "C3", "verdict": "supported", "reason": "fine"}])
    v = verifier.verify(a, [ev("T1.1")], ["T1"], 0, critic, None)
    by = {c.claim_id: c for c in v.checks}
    assert by["C2"].method == "llm_critique" and not by["C2"].supported and by["C2"].llm_verdict == "unsupported"
    assert not by["C3"].supported and by["C3"].method != "llm_critique"   # failed deterministic check stays failed
    assert "C1" not in critic.calls[0] and "C2" in critic.calls[0]       # rule claims not sent by default
    assert v.llm_critique["status"] == "ok" and v.llm_critique["downgraded"] == 1


def test_critique_failure_keeps_deterministic_result():
    a = Analysis(claims=[claim("C1", "Wage inflation is a principal risk.", origin="llm", topic="risks")])
    v = verifier.verify(a, [ev("T1.1")], ["T1"], 0, Critic(exc=LLMError("did not respond")), None)
    assert v.verdict == "PASS" and v.llm_critique["status"] == "failed"


def test_retry_budget_bounds_loop_inputs():
    a = Analysis(claims=[claim("C1", "Revenue was 9,999.9 USD million.")])
    v = verifier.verify(a, [ev("T1.1")], ["T1", "T2"], 0)
    assert v.verdict == "FAIL" and v.retry_task_ids == ["T1", "T2"]      # flagged task + task without evidence


# ------------------------------------------------------------------ reporter guard
OK = [GROWTH, claim("C2", "Wage inflation is a principal risk.", topic="risks")]
BY = {c.claim_id: c for c in OK}


def test_guard_rejects_stray_numbers_and_unknown_claims():
    assert reporter.guard_section("Revenue rose 13.2% to 1,588.1.", ["C1"], BY) is None
    assert "found in no verified claim" in reporter.guard_section("Revenue rose 25%.", ["C1"], BY)
    assert "unknown" in reporter.guard_section("Fine.", ["C9"], BY)
    assert "no verified" in reporter.guard_section("Fine.", [], BY)


class Writer:
    name, model = "writer", "writer"

    def __init__(self, payload):
        self.payload = payload

    def complete_json(self, system, user, usage=None, schema=None):
        return self.payload


def test_llm_sections_are_guarded_and_fall_back_per_section():
    tmpl = reporter.template_narrative(OK, ["Northwind Retail Group"], [], "template summary")
    payload = {"executive_summary": {"text": "Revenue grew 13.2%; wage inflation is the key risk.", "claim_ids": ["C1", "C2"]},
               "company_comparison": [{"company": "Northwind Retail Group", "text": "Revenue reached 1,588.1.",
                                       "claim_ids": ["C2"]}],                                    # number from C1
               "revenue_profitability": {"text": "Revenue rose 13.2%.", "claim_ids": ["C1"]},
               "risk_analysis": {"text": "Wages could rise 50%.", "claim_ids": ["C2"]},          # invented number
               "recommendations": [{"text": "Contain labour costs.", "claim_ids": ["C2"]}]}
    sections, rejected = reporter.llm_narrative(Writer(payload), None, "q", OK, "", tmpl)
    assert sections["executive_summary"]["source"] == "llm"
    assert sections["executive_summary"]["evidence_ids"] == ["T1.1"]
    assert sections["risk_analysis"]["source"] == "template" and rejected[0]["section"] == "Risk analysis"
    assert sections["recommendations"][0]["source"] == "llm"
    comp = sections["company_comparison"][0]
    assert comp["source"] == "llm" and comp["claim_ids"] == ["C2", "C1"]     # citation repaired, not rejected


def _report(llm=None, mode="deterministic"):
    from app.models.schemas import Verification, ClaimCheck
    plan = ResearchPlan(companies=["Northwind Retail Group"], tasks=[
        ResearchTask(task_id="T1", query="q", topic="financial performance", company="Northwind Retail Group")])
    v = Verification(verdict="PASS", checked=2, supported=2, flagged=0,
                     checks=[ClaimCheck(claim_id=c.claim_id, supported=True, method="calc", reason="ok") for c in OK])
    return reporter.build_report("How is Northwind doing?", plan, Analysis(claims=OK), v, [ev("T1.1")],
                                 mode, "hybrid_rerank", llm, None)


def test_deterministic_report_has_template_sections_and_exports():
    r = _report()
    assert r["narrative"]["source"] == "template"
    assert r["narrative"]["sections"]["risk_analysis"]["claim_ids"] == ["C2"]
    md = reporter.to_markdown(r)
    assert "## Risk analysis" in md and "[T1.1]" in md and "deterministic templates" in md
    assert reporter.to_pdf(r).startswith(b"%PDF")


def test_llm_report_failure_falls_back_to_templates():
    class Dead:
        name, model = "d", "d"

        def complete_json(self, *a, **k):
            raise LLMError("timeout")
    r = _report(Dead(), "llm")
    assert r["narrative"]["source"] == "template_fallback" and r["recommendations"]["source"] == "heuristic"


def test_company_label_follows_cited_claims():
    other = claim("C3", "Aurora reported Revenue of 918.7 USD million in FY2025.")
    other = other.model_copy(update={"company": "Aurora Logistics Ltd"})
    ok = OK + [other]
    tmpl = reporter.template_narrative(ok, ["Northwind Retail Group"], [], "t")
    payload = {"executive_summary": {"text": "Both grew.", "claim_ids": ["C1"]},
               "company_comparison": [{"company": "Northwind Retail Group",
                                       "text": "Aurora reached 918.7 while Northwind grew 13.2%.", "claim_ids": ["C1", "C3"]}],
               "revenue_profitability": {"text": "Revenue rose 13.2%.", "claim_ids": ["C1"]},
               "risk_analysis": {"text": "Wage inflation is a risk.", "claim_ids": ["C2"]}}
    sections, _ = reporter.llm_narrative(Writer(payload), None, "q", ok, "", tmpl)
    assert sections["company_comparison"][0]["company"] == "Aurora Logistics Ltd & Northwind Retail Group"
