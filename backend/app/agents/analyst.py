"""Agent 3 — Business Analyst.

Turns evidence into structured claims, keeping three kinds apart:
  fact            directly reported in a cited passage
  computed        arithmetic on reported numbers (growth rates) — carries `calc`
  interpretation  the analyst's comparison / judgement, built on the above
"""
from __future__ import annotations

from collections import defaultdict

from app.agents.common import TOPICS, fmt_num, sentences
from app.agents.financials import _ROW, assess_metrics, basis_label, enrich, extract_metrics, in_scope
from app.models.schemas import Analysis, Claim, DataIssue, Evidence, LLMAnalysis, Metric, ResearchPlan
from app.services.llm import LLMProvider, Usage, evidence_block

__all__ = ["extract_metrics", "analyze_extractive", "analyze_llm"]


def _best_sentences(evs: list[Evidence], topic: str, n: int) -> list[tuple[str, Evidence]]:
    kws = TOPICS.get(topic, [])
    scored = []
    for rank, e in enumerate(evs):
        text = e.text
        if e.section and text.startswith(e.section):     # drop the page heading
            text = text[len(e.section):].strip()
        for s in sentences(text):
            if _ROW.search(s):                     # metric rows are handled as metrics
                continue
            hits = sum(k in s.lower() for k in kws)
            if kws and hits == 0:
                continue
            scored.append((hits - 0.15 * rank, s, e))
    scored.sort(key=lambda x: x[0], reverse=True)
    seen, out = set(), []
    for _, s, e in scored:
        key = s.lower()[:80]
        if key not in seen:
            seen.add(key)
            out.append((s, e))
        if len(out) == n:
            break
    return out


def _unit_suffix(m) -> str:
    if m.unit_kind == "percent":
        return "%"
    return f" {m.unit}" if m.unit else ""


class _Claims:
    def __init__(self):
        self.items: list[Claim] = []

    def add(self, text, kind, topic, company, task_id, ev_ids, calc=None, origin="rule"):
        self.items.append(Claim(claim_id=f"C{len(self.items) + 1}", text=text, kind=kind, topic=topic,
                                company=company, task_id=task_id, evidence_ids=ev_ids, calc=calc, origin=origin))


def _by_task(evidence: list[Evidence]) -> dict[str, list[Evidence]]:
    by_task: dict[str, list[Evidence]] = defaultdict(list)
    for e in evidence:
        by_task[e.task_id].append(e)
    return by_task


def quantitative(plan: ResearchPlan, evidence: list[Evidence], claims: "_Claims",
                 extra_metrics: list[Metric] | None = None):
    """Deterministic financial analysis, shared by both modes: metric rows (+ verified extra
    figures), comparable series, growth computed in Python, strict cross-company comparison."""
    add = claims.add
    by_task = _by_task(evidence)
    # 1) structured metrics from financial evidence → comparable series + explicit issues
    fin_tasks = [t for t in plan.tasks if t.topic == "financial performance"]
    metrics = [m for t in fin_tasks for e in by_task.get(t.task_id, []) for m in extract_metrics(e)]
    metrics += list(extra_metrics or [])
    years = plan.financial_years
    series, issues = assess_metrics(metrics, years, [t.company for t in fin_tasks])
    task_of = {t.company: t.task_id for t in fin_tasks}

    growth: list[tuple] = []          # (series, growth, first, last)
    for s in sorted(series, key=lambda s: (str(s.company), s.metric, str(s.basis))):
        pts = in_scope(s, years)
        if not pts:
            continue
        name = s.metric + basis_label(s.basis)
        who = s.company or "The company"
        latest = pts[-1]
        add(f"{who} reported {name} of {fmt_num(latest.value)}{_unit_suffix(latest)} in {latest.financial_year}.",
            "fact", "financial performance", s.company, task_of.get(s.company), [latest.evidence_id])
        first = pts[0]
        if len(pts) >= 2 and first.value and latest.unit_kind != "percent":
            g = (latest.value - first.value) / abs(first.value) * 100
            growth.append((s, g, first, latest))
            add(f"{who}'s {name} changed by {g:+.1f}% from {first.financial_year} "
                f"({fmt_num(first.value)}) to {latest.financial_year} ({fmt_num(latest.value)}).",
                "computed", "financial performance", s.company, task_of.get(s.company),
                sorted({first.evidence_id, latest.evidence_id}),
                {"op": "growth_pct", "from": first.value, "to": latest.value, "result": round(g, 1)})

    # 2) cross-company interpretation — only between strictly comparable series:
    #    same metric definition and basis, same unit/currency/scale, same period
    if plan.is_comparison:
        groups: dict[tuple, list[tuple]] = defaultdict(list)
        for s, g, first, last in growth:
            groups[(s.metric.lower(), s.basis, s.sig, first.financial_year, last.financial_year)].append((s, g))
        by_name: dict[str, set] = defaultdict(set)
        for (name, *_rest), members in groups.items():
            by_name[name].add(tuple(_rest))
        for (name, basis, sig, y0, y1), members in groups.items():
            if len(members) < 2:
                continue
            ranked = sorted(members, key=lambda x: x[1], reverse=True)
            (sa, ga), (sb, gb) = ranked[0], ranked[-1]
            ev_ids = sorted({m.evidence_id for s in (sa, sb) for m in in_scope(s, years)
                             if m.financial_year in (y0, y1)})
            label = sa.metric + basis_label(basis)
            add(f"{sa.company}'s {label} trend outperformed {sb.company}'s from {y0} to {y1} "
                f"({ga:+.1f}% vs {gb:+.1f}%).",
                "interpretation", "financial performance", None, None, ev_ids,
                {"op": "compare", "a": round(ga, 1), "b": round(gb, 1)})
        for name, variants in by_name.items():
            if len(variants) > 1:
                comps = sorted({str(s.company) for s, *_ in growth if s.metric.lower() == name})
                issues.append(DataIssue(
                    kind="not_comparable", metric=name,
                    detail=f"'{name}' for {', '.join(comps)} differs in basis, unit/currency or period, "
                           "so growth rates were not compared."))
    return series, issues


def analyze_extractive(plan: ResearchPlan, evidence: list[Evidence]) -> Analysis:
    claims = _Claims()
    series, issues = quantitative(plan, evidence, claims)
    by_task = _by_task(evidence)
    years = plan.financial_years

    # 3) qualitative facts per task: best topic sentences, quoted verbatim
    for task in plan.tasks:
        evs = by_task.get(task.task_id, [])
        n = 1 if task.topic == "financial performance" and series else 3
        for s, e in _best_sentences(evs, task.topic, n):
            claims.add(s, "fact", task.topic, task.company, task.task_id, [e.evidence_id])

    # figure-level year filter: only figures for the target years are reported
    return Analysis(claims=claims.items, metrics=[m for s in series for m in in_scope(s, years)], issues=issues)


ANALYST_SYSTEM = """You are the business analyst agent. Using ONLY the evidence passages, write findings
for the research question. The system has already extracted the figures listed under "Figures
already extracted" and computes all growth rates and comparisons itself.
Rules:
- metrics: ONLY additional figures stated in the passages that are NOT in the extracted list (e.g. a
  figure written in a sentence). Copy the number and unit exactly as written; financial_year like
  "FY2024"; cite the passage id that states it. Never calculate a number.
- findings: 2-4 per research task.
  kind "fact": something a passage states directly; keep its numbers and wording close to the source.
  kind "interpretation": your reading of what the evidence means (a trend, a comparison, an
  implication); word it as interpretation ("suggests", "indicates") and use no new numbers.
- Every finding cites 1-4 passage ids that support it. Do not use outside knowledge.
- Never compare figures with different units, currencies, consolidated/standalone bases or years."""


def _compact(plan: ResearchPlan, evidence: list[Evidence], per_task: int, chars: int) -> str:
    """Bounded prompt: up to `per_task` passages per task, each truncated — a local model's
    context window and CPU time are the limits."""
    by_task = _by_task(evidence)
    blocks = []
    for t in plan.tasks:
        for e in by_task.get(t.task_id, [])[:per_task]:
            text = " ".join(e.text.split())[:chars]
            blocks.append(f'<evidence id="{e.evidence_id}" task="{t.task_id}" company="{e.company or ""}" '
                          f'doc="{e.document_name}" page="{e.page_number}">\n{text}\n</evidence>')
    return "\n".join(blocks)


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 0.051 or (b != 0 and abs(a - b) / abs(b) < 1e-4)


def analyze_llm(llm: LLMProvider, usage: Usage, query: str, plan: ResearchPlan,
                evidence: list[Evidence], feedback: str = "", per_task: int = 5, chars: int = 700) -> Analysis:
    """LLM-assisted analysis. The model contributes (a) extra figures stated in prose and
    (b) written findings; Python verifies each figure against its cited passage and does all
    arithmetic. Raises LLMError/ValidationError on unusable output (caller falls back)."""
    from app.agents.common import numbers_in
    ev = {e.evidence_id: e for e in evidence}
    known = [m for t in plan.tasks if t.topic == "financial performance"
             for e in _by_task(evidence).get(t.task_id, []) for m in extract_metrics(e)]
    known_txt = "\n".join(sorted({f"- {m.company}: {m.metric} {m.financial_year} = {m.value:g} {m.unit}"
                                  for m in known})) or "(none)"
    tasks = "\n".join(f"{t.task_id}: [{t.company or 'all companies'}] {t.topic}" for t in plan.tasks)
    user = (f"Research question:\n{query}\n\nResearch tasks:\n{tasks}\n\n"
            + (f"Target years: {plan.financial_years}\n\n" if plan.financial_years else "")
            + (f"Verifier feedback on the previous attempt (fix or drop these claims):\n{feedback}\n\n"
               if feedback else "")
            + f"Figures already extracted:\n{known_txt}\n\nEvidence:\n{_compact(plan, evidence, per_task, chars)}")
    out = LLMAnalysis.model_validate(llm.complete_json(ANALYST_SYSTEM, user, usage,
                                                       schema=LLMAnalysis.model_json_schema()))
    issues: list[DataIssue] = []
    extra: list[Metric] = []
    for m in out.metrics:                       # every LLM figure must be stated in its passage
        e = ev.get(m.evidence_id.strip())
        if e is None:
            issues.append(DataIssue(kind="no_evidence", company=m.company, metric=m.metric,
                                    financial_year=m.financial_year, evidence_ids=[m.evidence_id],
                                    detail="LLM-extracted figure cites an unknown passage; discarded."))
            continue
        if not any(_close(m.value, n) for n in numbers_in(e.text)):
            issues.append(DataIssue(kind="no_evidence", company=m.company, metric=m.metric,
                                    financial_year=m.financial_year, evidence_ids=[e.evidence_id],
                                    detail=f"LLM-extracted value {m.value:g} does not appear in the cited passage; "
                                           "discarded."))
            continue
        em = enrich(Metric(company=e.company, metric=m.metric.strip(), financial_year=m.financial_year,
                           value=m.value, unit=m.unit.strip(), basis=m.basis, evidence_id=e.evidence_id), e)
        if em is not None:
            extra.append(em)

    claims = _Claims()
    series, q_issues = quantitative(plan, evidence, claims, extra)
    for f in out.findings:
        ids = [i.strip() for i in f.evidence_ids if i.strip() in ev]
        if not ids:
            issues.append(DataIssue(kind="no_evidence", company=f.company, detail=f"LLM finding cites no valid "
                                    f"passage and was dropped: {f.text[:120]}"))
            continue
        task_id = ev[ids[0]].task_id                  # retries target the task that produced the evidence
        claims.add(f.text.strip(), f.kind, f.topic.strip().lower(), ev[ids[0]].company if f.company else None,
                   task_id, ids, origin="llm")
    return Analysis(claims=claims.items, metrics=[m for s in series for m in in_scope(s, plan.financial_years)],
                    issues=issues + q_issues, source="llm",
                    note=f"{len(extra)} LLM figure(s) verified and added; {len(out.findings)} LLM finding(s)")
