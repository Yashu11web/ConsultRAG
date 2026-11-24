"""Agent 3 — Business Analyst.

Turns evidence into structured claims, keeping three kinds apart:
  fact            directly reported in a cited passage
  computed        arithmetic on reported numbers (growth rates) — carries `calc`
  interpretation  the analyst's comparison / judgement, built on the above
"""
from __future__ import annotations

import re
from collections import defaultdict

from app.agents.common import TOPICS, fmt_num, sentences
from app.models.schemas import Analysis, Claim, Evidence, Metric, ResearchPlan
from app.services.llm import LLMProvider, Usage, evidence_block

# "Revenue (USD million): FY2023 1,240.5, FY2024 1,402.8, FY2025 1,588.1."
_ROW = re.compile(
    r"(?:^|[.;|•]\s+)(?P<label>[A-Z][A-Za-z &/()%-]{2,60}?):\s*"
    r"(?P<vals>(?:FY\s?\d{4}\s+-?\$?[\d,]+(?:\.\d+)?%?[,;]?\s*){2,})"
)
_PAIR = re.compile(r"FY\s?(\d{4})\s+-?\$?([\d,]+(?:\.\d+)?)(%?)")
_UNIT = re.compile(r"\(([^)]+)\)")


def extract_metrics(ev: Evidence) -> list[Metric]:
    out = []
    for m in _ROW.finditer(ev.text):
        label = m.group("label").strip()
        unit_m = _UNIT.search(label)
        unit = unit_m.group(1) if unit_m else ""
        name = _UNIT.sub("", label).strip()
        for year, val, pct in _PAIR.findall(m.group("vals")):
            out.append(Metric(company=ev.company, metric=name, financial_year=f"FY{year}",
                              value=float(val.replace(",", "")), unit=unit or ("%" if pct else ""),
                              evidence_id=ev.evidence_id))
    return out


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


def analyze_extractive(plan: ResearchPlan, evidence: list[Evidence]) -> Analysis:
    claims: list[Claim] = []
    by_task: dict[str, list[Evidence]] = defaultdict(list)
    for e in evidence:
        by_task[e.task_id].append(e)

    def add(text, kind, topic, company, task_id, ev_ids, calc=None):
        claims.append(Claim(claim_id=f"C{len(claims) + 1}", text=text, kind=kind, topic=topic,
                            company=company, task_id=task_id, evidence_ids=ev_ids, calc=calc))

    # 1) metrics from financial evidence, deduplicated (company, metric, year)
    metrics: dict[tuple, Metric] = {}
    for task in plan.tasks:
        for e in by_task.get(task.task_id, []):
            for m in extract_metrics(e):
                metrics.setdefault((m.company, m.metric.lower(), m.financial_year), m)

    task_of = {t.company: t.task_id for t in plan.tasks if t.topic == "financial performance"}
    series: dict[tuple, list[Metric]] = defaultdict(list)
    for m in metrics.values():
        series[(m.company, m.metric)].append(m)

    growth: dict[tuple, float] = {}
    for (company, name), ms in sorted(series.items(), key=lambda x: (str(x[0][0]), x[0][1])):
        ms.sort(key=lambda m: m.financial_year)
        latest = ms[-1]
        unit = f" {latest.unit}" if latest.unit and latest.unit != "%" else ("%" if latest.unit == "%" else "")
        add(f"{company or 'The company'} reported {name} of {fmt_num(latest.value)}{unit} in {latest.financial_year}.",
            "fact", "financial performance", company, task_of.get(company), [latest.evidence_id])
        first = ms[0]
        if len(ms) >= 2 and first.value and latest.unit != "%":
            g = (latest.value - first.value) / abs(first.value) * 100
            growth[(company, name)] = g
            add(f"{company or 'The company'}'s {name} changed by {g:+.1f}% from {first.financial_year} "
                f"({fmt_num(first.value)}) to {latest.financial_year} ({fmt_num(latest.value)}).",
                "computed", "financial performance", company, task_of.get(company),
                sorted({first.evidence_id, latest.evidence_id}),
                {"op": "growth_pct", "from": first.value, "to": latest.value, "result": round(g, 1)})

    # 2) cross-company interpretation on shared metrics
    if plan.is_comparison:
        names = defaultdict(dict)
        for (company, name), g in growth.items():
            names[name][company] = g
        for name, per in names.items():
            if len(per) >= 2:
                ranked = sorted(per.items(), key=lambda x: x[1], reverse=True)
                (ca, ga), (cb, gb) = ranked[0], ranked[-1]
                ev_ids = sorted({i for c in (ca, cb) for m in series[(c, name)] for i in [m.evidence_id]})
                add(f"{ca}'s {name} trend outperformed {cb}'s over the period ({ga:+.1f}% vs {gb:+.1f}%).",
                    "interpretation", "financial performance", None, None, ev_ids,
                    {"op": "compare", "a": round(ga, 1), "b": round(gb, 1)})

    # 3) qualitative facts per task: best topic sentences, quoted verbatim
    for task in plan.tasks:
        evs = by_task.get(task.task_id, [])
        n = 1 if task.topic == "financial performance" and metrics else 3
        for s, e in _best_sentences(evs, task.topic, n):
            add(s, "fact", task.topic, task.company, task.task_id, [e.evidence_id])

    return Analysis(claims=claims, metrics=list(metrics.values()))


ANALYST_SYSTEM = """You are the business analyst agent. Using ONLY the evidence provided,
produce structured findings for the research question.
Rules:
- Every claim must cite evidence ids that directly support it.
- kind="fact": directly stated in the evidence (keep numbers exactly as written).
- kind="computed": arithmetic you did on reported numbers; include
  "calc": {"op":"growth_pct","from":<number>,"to":<number>,"result":<rounded 1dp>}.
- kind="interpretation": your comparison or judgement; say so in the wording.
- Extract reported financial metrics into "metrics".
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
    analysis = Analysis.model_validate(data)
    # renumber claim ids to keep them unique and stable
    claims = [c.model_copy(update={"claim_id": f"C{i}"}) for i, c in enumerate(analysis.claims, 1)]
    return analysis.model_copy(update={"claims": claims})
