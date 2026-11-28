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
from app.models.schemas import Analysis, Claim, DataIssue, Evidence, ResearchPlan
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


def analyze_extractive(plan: ResearchPlan, evidence: list[Evidence]) -> Analysis:
    claims: list[Claim] = []
    by_task: dict[str, list[Evidence]] = defaultdict(list)
    for e in evidence:
        by_task[e.task_id].append(e)

    def add(text, kind, topic, company, task_id, ev_ids, calc=None):
        claims.append(Claim(claim_id=f"C{len(claims) + 1}", text=text, kind=kind, topic=topic,
                            company=company, task_id=task_id, evidence_ids=ev_ids, calc=calc))

    # 1) structured metrics from financial evidence → comparable series + explicit issues
    fin_tasks = [t for t in plan.tasks if t.topic == "financial performance"]
    metrics = [m for t in fin_tasks for e in by_task.get(t.task_id, []) for m in extract_metrics(e)]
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

    # 3) qualitative facts per task: best topic sentences, quoted verbatim
    for task in plan.tasks:
        evs = by_task.get(task.task_id, [])
        n = 1 if task.topic == "financial performance" and series else 3
        for s, e in _best_sentences(evs, task.topic, n):
            add(s, "fact", task.topic, task.company, task.task_id, [e.evidence_id])

    # figure-level year filter: only figures for the target years are reported
    return Analysis(claims=claims, metrics=[m for s in series for m in in_scope(s, years)], issues=issues)


ANALYST_SYSTEM = """You are the business analyst agent. Using ONLY the evidence provided,
produce structured findings for the research question.
Rules:
- Every claim must cite evidence ids that directly support it.
- kind="fact": directly stated in the evidence (keep numbers exactly as written).
- kind="computed": arithmetic you did on reported numbers; include
  "calc": {"op":"growth_pct","from":<number>,"to":<number>,"result":<rounded 1dp>}.
- kind="interpretation": your comparison or judgement; say so in the wording.
- Extract reported financial metrics into "metrics" with the unit exactly as written
  (e.g. "USD million", "INR crore", "%"), financial_year like "FY2024", and
  "basis": "consolidated" | "standalone" | null when the source states it.
- Never compare figures with different units, currencies, bases or definitions.
- If evidence for part of the question is missing, do not guess; omit it.
Return JSON: {"claims":[{"claim_id":"C1","text":"...","kind":"fact|computed|interpretation",
"topic":"...","company":"...|null","task_id":"T1|null","evidence_ids":["T1.2"],"calc":null}],
"metrics":[{"company":"...","metric":"Revenue","financial_year":"FY2024","value":1402.8,
"unit":"USD million","evidence_id":"T1.1"}]}"""


def analyze_llm(llm: LLMProvider, usage: Usage, query: str, plan: ResearchPlan,
                evidence: list[Evidence], feedback: str = "") -> Analysis:
    tasks = "\n".join(f"{t.task_id}: [{t.company}] {t.topic}" for t in plan.tasks)
    user = (f"Research question:\n{query}\n\nResearch tasks:\n{tasks}\n\n"
            + (f"Verifier feedback from the previous attempt (fix these):\n{feedback}\n\n" if feedback else "")
            + f"Evidence:\n{evidence_block(evidence)}")
    data = llm.complete_json(ANALYST_SYSTEM, user, usage)
    analysis = Analysis.model_validate({"claims": data.get("claims", []), "metrics": data.get("metrics", [])})
    # renumber claim ids to keep them unique and stable
    claims = [c.model_copy(update={"claim_id": f"C{i}"}) for i, c in enumerate(analysis.claims, 1)]
    # the same deterministic unit/year/conflict checks as extractive mode
    ev = {e.evidence_id: e for e in evidence}
    metrics, issues = [], []
    for m in analysis.metrics:
        em = enrich(m, ev.get(m.evidence_id))
        if em is None:
            issues.append(DataIssue(kind="no_evidence", company=m.company, metric=m.metric,
                                    financial_year=m.financial_year,
                                    detail=f"Metric cites unknown evidence '{m.evidence_id}' or an unreadable "
                                           "year; discarded.", evidence_ids=[m.evidence_id]))
        else:
            metrics.append(em)
    fin = [t.company for t in plan.tasks if t.topic == "financial performance"]
    series, more = assess_metrics(metrics, plan.financial_years, fin)
    clean = [m for s in series for m in in_scope(s, plan.financial_years)]
    return Analysis(claims=claims, metrics=clean, issues=issues + more)
