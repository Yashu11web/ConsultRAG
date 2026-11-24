"""Agent 4 — Verification / Critic.

Checks every claim against the evidence it cites. Deterministic checks always
run (they're cheap and explainable); an LLM judge is added when a provider is
configured. A claim is supported only if every applicable check passes.

Deterministic checks
  1. citation     every cited evidence id exists
  2. numbers      every number in a fact appears in its cited evidence
  3. calc         computed claims: inputs appear in evidence, result recomputes
  4. compare      interpretations: the stated ordering matches the inputs
  5. semantic     fact text is verbatim in the evidence, or embedding cosine ≥ threshold
"""
from __future__ import annotations

from app.agents.common import numbers_in
from app.config import get_settings
from app.models.schemas import Analysis, ClaimCheck, Evidence, Verification
from app.retrieval import models
from app.services.llm import LLMProvider, Usage, evidence_block


def _close(a: float, b: float, tol: float = 0.051) -> bool:
    return abs(a - b) <= tol or (b != 0 and abs(a - b) / abs(b) < 1e-4)


def _norm(t: str) -> str:
    return " ".join(t.lower().split())


def deterministic_checks(analysis: Analysis, evidence: list[Evidence]) -> list[ClaimCheck]:
    ev = {e.evidence_id: e for e in evidence}
    threshold = get_settings().verifier_support_threshold
    checks: list[ClaimCheck] = []
    computed_results: list[float] = []

    for c in analysis.claims:
        missing = [i for i in c.evidence_ids if i not in ev]
        if not c.evidence_ids or missing:
            checks.append(ClaimCheck(claim_id=c.claim_id, supported=False, method="citation",
                                     reason=f"cites unknown evidence {missing}" if missing else "no citation"))
            continue
        cited = [ev[i] for i in c.evidence_ids]
        ev_text = " ".join(e.text for e in cited)
        ev_nums = numbers_in(ev_text)

        if c.kind == "computed":
            calc = c.calc or {}
            if calc.get("op") != "growth_pct" or not all(k in calc for k in ("from", "to", "result")):
                checks.append(ClaimCheck(claim_id=c.claim_id, supported=False, method="calc",
                                         reason="computed claim has no checkable calculation"))
                continue
            inputs_ok = all(any(_close(calc[k], n) for n in ev_nums) for k in ("from", "to"))
            recomputed = (calc["to"] - calc["from"]) / abs(calc["from"]) * 100 if calc["from"] else None
            ok = inputs_ok and recomputed is not None and abs(recomputed - calc["result"]) <= 0.15
            if ok:
                computed_results.append(round(recomputed, 1))
            checks.append(ClaimCheck(
                claim_id=c.claim_id, supported=ok, method="calc",
                score=round(recomputed, 2) if recomputed is not None else None,
                reason="inputs found in evidence and growth recomputes" if ok else
                ("input numbers not found in cited evidence" if not inputs_ok
                 else f"stated {calc['result']} but recomputes to {recomputed:.1f}")))
            continue

        if c.kind == "interpretation" and c.calc and c.calc.get("op") == "compare":
            a, b = c.calc.get("a"), c.calc.get("b")
            known = all(any(_close(x, r, 0.15) for r in computed_results) for x in (a, b))
            ok = known and a is not None and b is not None and a >= b
            checks.append(ClaimCheck(claim_id=c.claim_id, supported=ok, method="compare",
                                     reason="ordering matches verified computed values" if ok
                                     else "comparison inputs not verified or ordering wrong"))
            continue

        # facts (and free-text interpretations): numbers, then text support
        bad = [n for n in numbers_in(c.text) if not any(_close(n, x) for x in ev_nums)]
        if bad and c.kind == "fact":
            checks.append(ClaimCheck(claim_id=c.claim_id, supported=False, method="numbers",
                                     reason=f"numbers not found in cited evidence: {bad[:5]}"))
            continue
        if _norm(c.text) in _norm(ev_text):
            checks.append(ClaimCheck(claim_id=c.claim_id, supported=True, method="verbatim", score=1.0,
                                     reason="claim text appears verbatim in cited evidence"))
            continue
        vecs = models.embed([c.text] + [e.text for e in cited])
        sim = float(models.cosine(vecs[:1], vecs[1:]).max())
        checks.append(ClaimCheck(claim_id=c.claim_id, supported=sim >= threshold, method="semantic",
                                 score=round(sim, 3),
                                 reason=f"max cosine similarity to cited evidence {sim:.2f} "
                                        f"(threshold {threshold})"))
    return checks


JUDGE_SYSTEM = """You are the verification agent. For each claim decide whether the cited
evidence DIRECTLY supports it (numbers, entities and direction must match).
Interpretations are supported only if the facts they rely on are in the evidence.
Return JSON: {"results":[{"claim_id":"C1","supported":true,"reason":"..."}]}"""


def llm_judge(llm: LLMProvider, usage: Usage, analysis: Analysis, evidence: list[Evidence]) -> dict[str, dict]:
    claims = "\n".join(f'{c.claim_id} [{c.kind}] cites {c.evidence_ids}: {c.text}' for c in analysis.claims)
    data = llm.complete_json(JUDGE_SYSTEM, f"Claims:\n{claims}\n\nEvidence:\n{evidence_block(evidence)}", usage)
    return {r["claim_id"]: r for r in data.get("results", []) if "claim_id" in r}


def verify(analysis: Analysis, evidence: list[Evidence], task_ids: list[str], attempt: int,
           llm: LLMProvider | None = None, usage: Usage | None = None) -> Verification:
    checks = deterministic_checks(analysis, evidence)
    if llm is not None:
        judged = llm_judge(llm, usage, analysis, evidence)
        merged = []
        for ch in checks:
            j = judged.get(ch.claim_id)
            if ch.supported and j is not None and not j.get("supported", True):
                ch = ch.model_copy(update={"supported": False, "method": "llm_judge",
                                           "reason": f"LLM judge: {j.get('reason', 'not supported')}"})
            merged.append(ch)
        checks = merged

    flagged_ids = {c.claim_id for c in checks if not c.supported}
    claim_task = {c.claim_id: c.task_id for c in analysis.claims}
    retry = {claim_task[i] for i in flagged_ids if claim_task.get(i)}
    # tasks that produced no evidence at all are also worth a wider retry
    with_evidence = {e.task_id for e in evidence}
    retry |= {t for t in task_ids if t not in with_evidence}

    return Verification(
        verdict="FAIL" if flagged_ids or retry else "PASS",
        checked=len(checks), supported=len(checks) - len(flagged_ids), flagged=len(flagged_ids),
        checks=checks, retry_task_ids=sorted(retry), attempt=attempt,
    )
