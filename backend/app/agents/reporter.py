"""Agent 5 — Report Generator.

Builds a structured consulting-style report from VERIFIED claims only.
Flagged claims are listed separately so nothing unsupported is presented as fact.
Exports: Markdown and PDF (reportlab).
"""
from __future__ import annotations

import io
from collections import defaultdict

from pydantic import ValidationError

from app.models.schemas import Analysis, DataIssue, Evidence, LLMReport, ResearchPlan, Verification
from app.services.llm import LLMError, LLMProvider, Usage

KIND_LABEL = {"fact": "Reported fact", "computed": "Calculated", "interpretation": "Analyst interpretation"}


def _references(evidence: list[Evidence], used: set[str]) -> list[dict]:
    refs = []
    for e in evidence:
        if e.evidence_id in used:
            refs.append({"evidence_id": e.evidence_id, "document_id": e.document_id,
                         "document_name": e.document_name, "page_number": e.page_number,
                         "company": e.company, "excerpt": e.text[:300]})
    return refs


def coverage(plan: ResearchPlan, evidence: list[Evidence], failed: dict | None = None) -> list[dict]:
    """Every requested (company, topic) pair and what happened to it — nothing silently dropped."""
    got = {e.task_id for e in evidence}
    failed = failed or {}

    def status(t):
        if t.task_id in got:
            return "researched", ""
        if t.task_id in failed:
            return "failed", f"research worker failed: {failed[t.task_id]}"
        return "no_evidence", "retrieval returned no passages (including after retry)"
    rows = [{"task_id": t.task_id, "company": t.company, "topic": t.topic,
             "status": status(t)[0], "detail": status(t)[1]} for t in plan.tasks]
    rows += [{"task_id": None, "company": s.company, "topic": s.topic, "status": "skipped", "detail": s.reason}
             for s in plan.skipped_tasks]
    return rows


def year_scope(plan: ResearchPlan) -> dict:
    fy = plan.financial_years
    notes = []
    if plan.report_years:
        notes.append(f"Documents restricted to reports for {', '.join(plan.report_years)} (document-level "
                     "reporting year). A report usually also contains comparative figures for earlier years.")
    if fy:
        notes.append(f"Target figure years {', '.join(fy)} ({'selected by the user' if plan.year_source == 'user' else 'taken from the question'}). "
                     "Financial searches kept passages that mention these years; extracted figures were then "
                     "filtered by their own year. A passage mentioning a year does not guarantee a figure for it — "
                     "missing years are listed under data issues.")
    else:
        notes.append("No year restriction: all years found in the evidence were used.")
    return {"financial_years": fy, "year_source": plan.year_source, "report_years": plan.report_years,
            "note": " ".join(notes)}


# ------------------------------------------------------------------ narrative sections
SECTION_TITLES = {"executive_summary": "Executive summary", "company_comparison": "Company-wise comparison",
                  "revenue_profitability": "Revenue and profitability", "risk_analysis": "Risk analysis",
                  "growth_strategies": "Growth strategies", "key_insights": "Key insights",
                  "recommendations": "Recommendations"}

REPORTER_SYSTEM = """You are the report-writing agent of a consulting research system. Write the report
sections from the VERIFIED CLAIMS ONLY.
Rules:
- Every section cites the claim ids (e.g. "C3") it is based on, in claim_ids.
- Use only numbers that appear in the claims you cite; never compute or estimate new numbers.
- Recommendations must follow from cited claims; do not invent facts, companies or figures.
- If no claims cover a section, omit it (null or empty list).
- Plain professional English, at most 4 sentences per section."""


def _section(text: str, claim_ids: list[str], claims_by_id: dict, source: str, **extra) -> dict:
    ev = sorted({e for i in claim_ids for e in claims_by_id[i].evidence_ids}) if claims_by_id else []
    return {"text": text, "claim_ids": claim_ids, "evidence_ids": ev, "source": source, **extra}


def template_narrative(ok_claims: list, companies: list[str], recommendations: list[dict], summary: str) -> dict:
    """Deterministic report sections assembled from verified claims (Mode A)."""
    by_id = {c.claim_id: c for c in ok_claims}

    def join(cs, n=4):
        cs = cs[:n]
        return (" ".join(c.text.rstrip(".") + "." for c in cs), [c.claim_id for c in cs]) if cs else None

    sec: dict = {"executive_summary": _section(summary, [], {}, "template")}
    comp = []
    for co in companies:
        j = join([c for c in ok_claims if c.company == co and c.topic == "financial performance"], 4)
        if j:
            comp.append(_section(j[0], j[1], by_id, "template", company=co))
    sec["company_comparison"] = comp
    for key, pick in (("revenue_profitability", lambda c: c.topic == "financial performance" and c.kind != "fact"),
                      ("risk_analysis", lambda c: c.topic == "risks"),
                      ("growth_strategies", lambda c: c.topic == "strategy")):
        j = join([c for c in ok_claims if pick(c)])
        sec[key] = _section(j[0], j[1], by_id, "template") if j else None
    sec["key_insights"] = [_section(c.text, [c.claim_id], by_id, "template")
                           for c in ok_claims if c.kind == "interpretation"][:5]
    sec["recommendations"] = [_section(r["text"], r.get("based_on", []), by_id, "template")
                              for r in recommendations if all(i in by_id for i in r.get("based_on", []))]
    return sec


def repair_citations(text: str, claim_ids: list[str], by_id: dict) -> tuple[list[str], str | None]:
    """Check an LLM-written section against the verified claims.
    * it must cite at least one claim, and only verified ones;
    * every number must occur in a verified claim. A number found in a verified claim the
      section did not cite is accepted and that claim is ADDED to its citations (so citations
      stay complete); a number found in no verified claim rejects the section.
    Returns (claim_ids, None) when acceptable, else (claim_ids, reason)."""
    from app.agents.common import numbers_in
    ids = [i.strip() for i in claim_ids]
    bad = [i for i in ids if i not in by_id]
    if bad:
        return ids, f"cites unverified/unknown claims {bad}"
    if not ids:
        return ids, "cites no verified claim"
    nums = {cid: numbers_in(c.text) for cid, c in by_id.items()}
    out, invented = list(ids), []
    for n in numbers_in(text):
        if any(abs(n - a) <= 0.051 for i in out for a in nums[i]):
            continue
        source = next((cid for cid, ns in nums.items() if any(abs(n - a) <= 0.051 for a in ns)), None)
        (out.append(source) if source else invented.append(n))
    if invented:
        return out, f"contains numbers found in no verified claim: {invented[:4]}"
    return out, None


def guard_section(text: str, claim_ids: list[str], by_id: dict) -> str | None:
    return repair_citations(text, claim_ids, by_id)[1]


def llm_narrative(llm: LLMProvider, usage: Usage | None, query: str, ok_claims: list, issues_txt: str,
                  template: dict) -> tuple[dict, list[dict]]:
    by_id = {c.claim_id: c for c in ok_claims}
    listing = "\n".join(f"{c.claim_id} [{c.kind}{', ' + c.company if c.company else ''}; {c.topic}]: {c.text}"
                        for c in ok_claims[:45])
    user = f"Research question:\n{query}\n\nVerified claims:\n{listing}\n\n" + \
           (f"Known gaps and data issues:\n{issues_txt}\n" if issues_txt else "")
    raw = LLMReport.model_validate(llm.complete_json(REPORTER_SYSTEM, user, usage, schema=LLMReport.model_json_schema()))
    sections: dict = {}
    rejected: list[dict] = []

    def accept(key, s, fallback, **extra):
        if s is None or not s.text.strip():
            return fallback
        ids, why = repair_citations(s.text, s.claim_ids, by_id)
        if why:
            rejected.append({"section": SECTION_TITLES.get(key, key), "reason": why, "text": s.text[:200]})
            return fallback
        return _section(s.text.strip(), ids, by_id, "llm", **extra)

    sections["executive_summary"] = accept("executive_summary", raw.executive_summary, template["executive_summary"])
    def company_label(c) -> str:
        # the label comes from the claims the block cites, not from the model's wording
        ids, _ = repair_citations(c.text, c.claim_ids, by_id)
        cos = sorted({by_id[i].company for i in ids if i in by_id and by_id[i].company})
        return " & ".join(cos) if cos else c.company
    comp = [x for x in (accept("company_comparison", c, None, company=company_label(c))
                        for c in raw.company_comparison) if x]
    sections["company_comparison"] = comp or template["company_comparison"]
    for key in ("revenue_profitability", "risk_analysis", "growth_strategies"):
        sections[key] = accept(key, getattr(raw, key), template[key])
    for key in ("key_insights", "recommendations"):
        items = [x for x in (accept(key, s, None) for s in getattr(raw, key)) if x]
        sections[key] = items or template[key]
    return sections, rejected


def build_report(query: str, plan: ResearchPlan, analysis: Analysis, verification: Verification,
                 evidence: list[Evidence], mode: str, retrieval: str,
                 llm: LLMProvider | None = None, usage: Usage | None = None, failed_tasks: dict | None = None) -> dict:
    supported = {c.claim_id for c in verification.checks if c.supported}
    reason = {c.claim_id: c for c in verification.checks}
    ok_claims = [c for c in analysis.claims if c.claim_id in supported]
    bad_claims = [c for c in analysis.claims if c.claim_id not in supported]

    def as_dict(c):
        ch = reason.get(c.claim_id)
        return {"claim_id": c.claim_id, "text": c.text, "kind": c.kind, "kind_label": KIND_LABEL[c.kind],
                "topic": c.topic, "company": c.company, "evidence_ids": c.evidence_ids,
                "origin": c.origin,
                "verification": {"method": ch.method, "reason": ch.reason, "score": ch.score,
                                 "llm_verdict": ch.llm_verdict, "llm_reason": ch.llm_reason} if ch else None}

    findings = defaultdict(list)
    for c in ok_claims:
        findings[c.topic].append(as_dict(c))

    verified_metric_ev = {e for c in ok_claims for e in c.evidence_ids}
    metrics = [m.model_dump() for m in analysis.metrics if m.evidence_id in verified_metric_ev]
    metrics.sort(key=lambda m: (str(m["company"]), m["metric"], m["financial_year"]))

    trends = [as_dict(c) for c in ok_claims if c.kind == "computed"]
    risks = findings.get("risks", [])
    strategy = findings.get("strategy", [])

    companies = plan.companies or sorted({c.company for c in ok_claims if c.company})
    summary_lines = [
        f"This report answers: “{query.strip().rstrip('.?!')}”.",
        f"{len(ok_claims)} of {len(analysis.claims)} claims passed verification against the source documents"
        + (f"; {len(bad_claims)} were flagged and excluded from the findings." if bad_claims else "."),
    ]
    for c in [c for c in ok_claims if c.kind in ("computed", "interpretation")][:4]:
        summary_lines.append(c.text)

    recommendations: list[dict] = []
    rec_label = "heuristic"
    if True:                                   # deterministic recommendations (templates over verified claims)
        for r in risks[:2]:
            recommendations.append({"text": f"Monitor and mitigate: {r['text']}", "based_on": [r["claim_id"]]})
        for s in strategy[:2]:
            recommendations.append({"text": f"Track execution of: {s['text']}", "based_on": [s["claim_id"]]})
        for c in ok_claims:
            if c.kind == "computed" and c.calc and c.calc.get("result", 0) < 0:
                recommendations.append({"text": f"Investigate the decline noted: {c.text}",
                                        "based_on": [c.claim_id]})

    limitations = []
    if mode != "llm":
        limitations.append("Deterministic mode (no LLM): findings are extracted verbatim and growth rates are "
                           "computed arithmetically; report sections and recommendations are rule-based templates, "
                           "not generated advice.")
    if bad_claims:
        limitations.append(f"{len(bad_claims)} claim(s) failed verification and are listed under Flagged claims.")
    missing = [t.task_id for t in plan.tasks if t.task_id in verification.retry_task_ids]
    if missing:
        limitations.append(f"Research tasks {', '.join(missing)} still had weak evidence after retries.")
    limitations.append("Analysis covers only the uploaded documents; it is not independent financial advice.")

    cov = coverage(plan, evidence, failed_tasks)
    issues: list[DataIssue] = list(analysis.issues)
    for c in plan.unresolved_companies:
        issues.append(DataIssue(kind="unknown_company", company=c,
                                detail="Requested company is not in the selected documents; not researched."))
    incomplete = [r for r in cov if r["status"] != "researched"]
    if incomplete:
        limitations.insert(0, f"Coverage is incomplete: {len(incomplete)} of {len(cov)} requested "
                              "company/topic task(s) were skipped or found no evidence (see Coverage).")
    n_missing = sum(i.kind == "missing_year" for i in issues)
    n_conflict = sum(i.kind in ("conflict", "incompatible_units") for i in issues)
    if n_missing or n_conflict:
        limitations.append(f"Financial evidence: {n_missing} metric(s) with missing years and {n_conflict} "
                           "conflicting or unit-incompatible metric(s) — see Data issues.")
    scope = year_scope(plan)
    limitations.append(scope["note"])

    # narrative sections: templates always; LLM-written sections in LLM mode (each guarded)
    template = template_narrative(ok_claims, companies, recommendations, " ".join(summary_lines))
    narrative = {"source": "template", "sections": template, "rejected": [], "note": ""}
    if llm is not None and ok_claims:
        issues_txt = "\n".join(f"- {i.kind}: {i.company or ''} {i.metric or ''} {i.financial_year or ''} {i.detail}"
                               for i in issues[:12])
        try:
            sections, rejected = llm_narrative(llm, usage, query, ok_claims, issues_txt, template)
            narrative = {"source": "llm", "sections": sections, "rejected": rejected,
                         "note": f"{len(rejected)} LLM-written section(s) rejected by the citation/number guard"
                                 if rejected else ""}
        except (LLMError, ValidationError) as exc:
            narrative["source"] = "template_fallback"
            narrative["note"] = f"LLM report writing failed ({type(exc).__name__}: {str(exc).splitlines()[0][:160]})"
    llm_recs = [r for r in narrative["sections"]["recommendations"] if r["source"] == "llm"]
    if llm_recs:
        recommendations = [{"text": r["text"], "based_on": r["claim_ids"]} for r in llm_recs]
        rec_label = "llm"
    exec_summary = narrative["sections"]["executive_summary"]["text"]
    if narrative["rejected"]:
        limitations.append(narrative["note"] + " and replaced by template text.")
    if narrative["source"] == "template_fallback":
        limitations.append(narrative["note"] + "; template sections used.")

    used = {i for c in ok_claims for i in c.evidence_ids}
    return {
        "title": f"Research report: {query[:90]}",
        "query": query,
        "mode": mode,
        "executive_summary": exec_summary,
        "narrative": narrative,
        "methodology": {
            "retrieval": retrieval,
            "tasks": [t.model_dump() for t in plan.tasks],
            "companies": companies,
            "financial_years": plan.financial_years,
            "verification_attempts": verification.attempt + 1,
            "task_limit": plan.task_limit,
            "year_scope": scope,
            "description": ("A planner split the question into research tasks that ran in parallel. "
                            f"Each task retrieved evidence with {retrieval} retrieval. The analyst separated "
                            "reported facts, calculations and interpretations; the verifier checked every "
                            "claim against its cited passages before this report was written."),
        },
        "findings": dict(findings),
        "metrics_table": metrics,
        "trends": trends,
        "risks": risks,
        "opportunities": strategy,
        "recommendations": {"source": rec_label, "items": recommendations},
        "limitations": limitations,
        "coverage": cov,
        "data_issues": [i.model_dump() for i in issues],
        "verification": {"verdict": verification.verdict, "checked": verification.checked,
                         "supported": verification.supported, "flagged": verification.flagged},
        "flagged_claims": [as_dict(c) for c in bad_claims],
        "references": _references(evidence, used),
    }


# ------------------------------------------------------------------ exports
def _narrative_items(r: dict):
    """(title, [(heading or None, text, evidence_ids, source)]) for the analysis sections."""
    sec = (r.get("narrative") or {}).get("sections") or {}
    out = []
    comp = sec.get("company_comparison") or []
    if comp:
        out.append(("Company-wise comparison", [(c.get("company"), c["text"], c["evidence_ids"], c["source"]) for c in comp]))
    for key in ("revenue_profitability", "risk_analysis", "growth_strategies"):
        s = sec.get(key)
        if s:
            out.append((SECTION_TITLES[key], [(None, s["text"], s["evidence_ids"], s["source"])]))
    ins = sec.get("key_insights") or []
    if ins:
        out.append(("Key insights", [(None, s["text"], s["evidence_ids"], s["source"]) for s in ins]))
    return out


def to_markdown(r: dict) -> str:
    cite = lambda ids: " " + " ".join(f"[{i}]" for i in ids) if ids else ""
    out = [f"# {r['title']}", "", f"*Mode: {r['mode']} · Verification: {r['verification']['verdict']} "
           f"({r['verification']['supported']}/{r['verification']['checked']} claims supported)*", "",
           "## Executive summary", "", r["executive_summary"] + cite(
               ((r.get("narrative") or {}).get("sections") or {}).get("executive_summary", {}).get("evidence_ids", [])),
           ""]
    src = (r.get("narrative") or {}).get("source", "template")
    out += [f"*Report sections written by: {'the LLM (each checked against verified claims)' if src == 'llm' else 'deterministic templates'}*", ""]
    for title, items in _narrative_items(r):
        out += [f"## {title}", ""]
        for head, text, ev_ids, _src in items:
            out.append(f"- **{head}:** {text}{cite(ev_ids)}" if head else f"- {text}{cite(ev_ids)}")
        out.append("")
    out += ["## Methodology", "",
           r["methodology"]["description"], ""]
    for t in r["methodology"]["tasks"]:
        out.append(f"- **{t['task_id']}** {t.get('company') or 'All companies'} — {t['topic']}")
    out.append("")
    ys = r["methodology"].get("year_scope")
    if ys:
        out += [f"*Year scope:* {ys['note']}", ""]
    if r.get("coverage"):
        out += ["## Coverage", "", "| Task | Company | Topic | Status | Detail |", "|---|---|---|---|---|"]
        out += [f"| {c['task_id'] or '—'} | {c['company'] or 'All'} | {c['topic']} | {c['status']} | {c['detail']} |"
                for c in r["coverage"]] + [""]
    if r["metrics_table"]:
        out += ["## Key metrics", "", "| Company | Metric | Basis | Year | Value | Unit | Source |",
                "|---|---|---|---|---|---|---|"]
        for m in r["metrics_table"]:
            src = f"[{m['evidence_id']}]" + (f" {m.get('document_name')} p.{m.get('page_number')}"
                                             if m.get("page_number") else "")
            out.append(f"| {m['company'] or ''} | {m['metric']} | {m.get('basis') or '—'} | {m['financial_year']} | "
                       f"{m['value']:,.1f} | {m['unit']} | {src} |")
        out.append("")
    if r.get("data_issues"):
        out += ["## Data issues (missing, conflicting or non-comparable evidence)", ""]
        out += [f"- **{i['kind'].replace('_', ' ')}** — {i.get('company') or ''} {i.get('metric') or ''} "
                f"{i.get('financial_year') or ''}: {i['detail']}".replace("  ", " ") for i in r["data_issues"]] + [""]
    out += ["## Findings", ""]
    for topic, items in r["findings"].items():
        out += [f"### {topic.title()}", ""]
        for c in items:
            out.append(f"- *{c['kind_label']}:* {c['text']}{cite(c['evidence_ids'])}")
        out.append("")
    rec = r["recommendations"]
    out += [f"## Recommendations ({'LLM-generated' if rec['source'] == 'llm' else 'rule-based'})", ""]
    out += [f"- {x['text']} (based on {', '.join(x.get('based_on', []))})" for x in rec["items"]] or ["- None"]
    out += ["", "## Limitations", ""] + [f"- {x}" for x in r["limitations"]] + [""]
    if r["flagged_claims"]:
        out += ["## Flagged claims (failed verification)", ""]
        out += [f"- {c['text']} — {c['verification']['reason'] if c['verification'] else ''}"
                for c in r["flagged_claims"]] + [""]
    out += ["## References", ""]
    for ref in r["references"]:
        out.append(f"- [{ref['evidence_id']}] {ref['document_name']}, page {ref['page_number']}")
    return "\n".join(out) + "\n"


def to_pdf(r: dict) -> bytes:
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=17, textColor=colors.HexColor("#111827"))
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=13, textColor=colors.HexColor("#1e3a8a"),
                        spaceBefore=10)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=colors.HexColor("#6b7280"))
    P = lambda t, s=body: Paragraph(escape(str(t)), s)
    cite = lambda ids: " " + " ".join(f"[{i}]" for i in ids)

    v = r["verification"]
    story = [P(r["title"], h1),
             P(f"Mode: {r['mode']} · Verification: {v['verdict']} ({v['supported']}/{v['checked']} claims supported)",
               small), Spacer(1, 6),
             P("Executive summary", h2), P(r["executive_summary"])]
    for title, items in _narrative_items(r):
        story.append(P(title, h2))
        for head, text, ev_ids, _src in items:
            story.append(P(f"• {head + ': ' if head else ''}{text}{cite(ev_ids) if ev_ids else ''}"))
    story += [P("Methodology", h2), P(r["methodology"]["description"])]
    ys = r["methodology"].get("year_scope")
    if ys:
        story.append(P(f"Year scope: {ys['note']}", small))
    if r.get("coverage"):
        story.append(P("Coverage", h2))
        for c in r["coverage"]:
            story.append(P(f"• {c['company'] or 'All companies'} — {c['topic']}: {c['status']}"
                           + (f" ({c['detail']})" if c["detail"] else ""), small))
    if r["metrics_table"]:
        story.append(P("Key metrics", h2))
        data = [["Company", "Metric", "Basis", "Year", "Value", "Unit", "Src"]] + [
            [m["company"] or "", m["metric"], m.get("basis") or "—", m["financial_year"], f"{m['value']:,.1f}",
             m["unit"], f"{m['evidence_id']} p.{m.get('page_number') or '?'}"]
            for m in r["metrics_table"]]
        t = Table(data, repeatRows=1, colWidths=[34 * mm, 30 * mm, 20 * mm, 16 * mm, 22 * mm, 24 * mm, 22 * mm])
        t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e0e7ff")),
                               ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1"))]))
        story.append(t)
    if r.get("data_issues"):
        story.append(P("Data issues (missing, conflicting or non-comparable evidence)", h2))
        for i in r["data_issues"]:
            story.append(P(f"• {i['kind'].replace('_', ' ')}: {i.get('company') or ''} {i.get('metric') or ''} "
                           f"{i.get('financial_year') or ''} — {i['detail']}", small))
    story.append(P("Findings", h2))
    for topic, items in r["findings"].items():
        story.append(P(topic.title(), ParagraphStyle("h3", parent=body, fontName="Helvetica-Bold")))
        for c in items:
            story.append(P(f"• {c['kind_label']}: {c['text']}{cite(c['evidence_ids'])}"))
    rec = r["recommendations"]
    story.append(P(f"Recommendations ({'LLM-generated' if rec['source'] == 'llm' else 'rule-based'})", h2))
    for x in rec["items"]:
        story.append(P(f"• {x['text']}"))
    story.append(P("Limitations", h2))
    for x in r["limitations"]:
        story.append(P(f"• {x}"))
    if r["flagged_claims"]:
        story.append(P("Flagged claims (failed verification)", h2))
        for c in r["flagged_claims"]:
            story.append(P(f"• {c['text']}", small))
    story.append(P("References", h2))
    for ref in r["references"]:
        story.append(P(f"[{ref['evidence_id']}] {ref['document_name']}, page {ref['page_number']}", small))

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm,
                      topMargin=16 * mm, bottomMargin=16 * mm, title=r["title"]).build(story)
    return buf.getvalue()
