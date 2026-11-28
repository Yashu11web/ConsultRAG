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
from pydantic import ValidationError

from app.models.schemas import Analysis, ClaimCheck, Evidence, LLMCritique, LLMCritiqueItem, Verification
from app.retrieval import models
from app.services.llm import LLMError, LLMProvider, Usage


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
        if c.kind == "interpretation":          # may reuse verified computed results, but invent nothing
            bad = [n for n in bad if not any(_close(n, r, 0.15) for r in computed_results)]
        if bad and (c.kind == "fact" or c.origin == "llm"):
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


CRITIC_SYSTEM = """You are the verification critic. For each claim, check it against the passages it cites.
verdict "supported": the passages directly state it (for an interpretation: the cited facts justify it).
verdict "unsupported": the passages contradict it, or it adds facts/numbers they do not contain.
verdict "insufficient": the passages are related but do not establish it.
reason: one short sentence (max 25 words) naming the decisive point. No other commentary."""


def llm_critique(llm: LLMProvider, usage: Usage | None, claims: list, evidence: list[Evidence],
                 chars: int = 600) -> dict[str, LLMCritiqueItem]:
    """Structured critique of `claims`, showing only the passages they cite."""
    ev = {e.evidence_id: e for e in evidence}
    cited = sorted({i for c in claims for i in c.evidence_ids if i in ev})
    passages = "\n".join(f'<evidence id="{i}" page="{ev[i].page_number}">{" ".join(ev[i].text.split())[:chars]}'
                         f"</evidence>" for i in cited)
    listing = "\n".join(f"{c.claim_id} [{c.kind}] cites {c.evidence_ids}: {c.text}" for c in claims)
    data = llm.complete_json(CRITIC_SYSTEM, f"Claims:\n{listing}\n\nPassages:\n{passages}", usage,
                             schema=LLMCritique.model_json_schema())
    return {r.claim_id.strip(): r for r in LLMCritique.model_validate(data).results}


def conflict_checks(analysis: Analysis, checks: list[ClaimCheck]) -> list[ClaimCheck]:
    """A claim that states a figure the sources disagree on cannot be verified."""
    conflicts = [i for i in analysis.issues if i.kind == "conflict"]
    if not conflicts:
        return checks
    by_id = {c.claim_id: c for c in analysis.claims}
    out = []
    for ch in checks:
        c = by_id[ch.claim_id]
        for i in conflicts:
            if (ch.supported and set(i.evidence_ids) & set(c.evidence_ids) and i.financial_year
                    and i.financial_year in c.text and (i.metric or "").split(" (")[0].lower() in c.text.lower()):
                ch = ch.model_copy(update={"supported": False, "method": "conflict",
                                           "reason": f"sources disagree on {i.metric} {i.financial_year}"})
        out.append(ch)
    return out


def verify(analysis: Analysis, evidence: list[Evidence], task_ids: list[str], attempt: int,
           llm: LLMProvider | None = None, usage: Usage | None = None, critique_scope: str = "llm_claims"
           ) -> Verification:
    """Deterministic checks always run. In LLM mode an LLM critique may additionally
    DOWNGRADE claims that passed (never upgrade one that failed). critique_scope:
    "llm_claims" (default — rule claims are already checked arithmetically/verbatim) or "all"."""
    checks = conflict_checks(analysis, deterministic_checks(analysis, evidence))
    critique = None
    if llm is not None:
        passed = {c.claim_id for c in checks if c.supported}
        targets = [c for c in analysis.claims if c.claim_id in passed
                   and (critique_scope == "all" or c.origin == "llm")]
        if not targets:
            critique = {"status": "skipped", "checked": 0, "downgraded": 0,
                        "note": "no LLM-written claims passed the deterministic checks"}
        else:
            try:
                judged = llm_critique(llm, usage, targets, evidence)
                merged, down = [], 0
                for ch in checks:
                    j = judged.get(ch.claim_id)
                    if j is not None:
                        ch = ch.model_copy(update={"llm_verdict": j.verdict, "llm_reason": j.reason.strip() or None})
                        if ch.supported and j.verdict != "supported":
                            down += 1
                            ch = ch.model_copy(update={"supported": False, "method": "llm_critique",
                                                       "reason": f"LLM critique ({j.verdict}): {j.reason.strip()}"})
                    merged.append(ch)
                checks = merged
                critique = {"status": "ok", "checked": len(targets), "answered": len(judged),
                            "downgraded": down, "note": ""}
            except (LLMError, ValidationError) as exc:
                critique = {"status": "failed", "checked": 0, "downgraded": 0,
                            "note": f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]} — deterministic checks only"}

    flagged_ids = {c.claim_id for c in checks if not c.supported}
    claim_task = {c.claim_id: c.task_id for c in analysis.claims}
    retry = {claim_task[i] for i in flagged_ids if claim_task.get(i)}
    # tasks that produced no evidence at all are also worth a wider retry
    with_evidence = {e.task_id for e in evidence}
    retry |= {t for t in task_ids if t not in with_evidence}

    return Verification(
        verdict="FAIL" if flagged_ids or retry else "PASS",
        checked=len(checks), supported=len(checks) - len(flagged_ids), flagged=len(flagged_ids),
        checks=checks, retry_task_ids=sorted(retry), attempt=attempt, llm_critique=critique,
    )
