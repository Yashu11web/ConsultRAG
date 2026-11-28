"""Agent 5 — Report Generator.

Builds a structured consulting-style report from VERIFIED claims only.
Flagged claims are listed separately so nothing unsupported is presented as fact.
Exports: Markdown and PDF (reportlab).
"""
from __future__ import annotations

import io
from collections import defaultdict

from app.models.schemas import Analysis, DataIssue, Evidence, ResearchPlan, Verification
from app.services.llm import LLMProvider, Usage

KIND_LABEL = {"fact": "Reported fact", "computed": "Calculated", "interpretation": "Analyst interpretation"}


def _references(evidence: list[Evidence], used: set[str]) -> list[dict]:
    refs = []
    for e in evidence:
        if e.evidence_id in used:
            refs.append({"evidence_id": e.evidence_id, "document_id": e.document_id,
                         "document_name": e.document_name, "page_number": e.page_number,
                         "company": e.company, "excerpt": e.text[:300]})
    return refs


def coverage(plan: ResearchPlan, evidence: list[Evidence]) -> list[dict]:
    """Every requested (company, topic) pair and what happened to it — nothing silently dropped."""
    got = {e.task_id for e in evidence}
    rows = [{"task_id": t.task_id, "company": t.company, "topic": t.topic,
             "status": "researched" if t.task_id in got else "no_evidence",
             "detail": "" if t.task_id in got else "retrieval returned no passages (including after retry)"}
            for t in plan.tasks]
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


def build_report(query: str, plan: ResearchPlan, analysis: Analysis, verification: Verification,
                 evidence: list[Evidence], mode: str, retrieval: str,
                 llm: LLMProvider | None = None, usage: Usage | None = None) -> dict:
    supported = {c.claim_id for c in verification.checks if c.supported}
    reason = {c.claim_id: c for c in verification.checks}
    ok_claims = [c for c in analysis.claims if c.claim_id in supported]
    bad_claims = [c for c in analysis.claims if c.claim_id not in supported]

    def as_dict(c):
        ch = reason.get(c.claim_id)
        return {"claim_id": c.claim_id, "text": c.text, "kind": c.kind, "kind_label": KIND_LABEL[c.kind],
                "topic": c.topic, "company": c.company, "evidence_ids": c.evidence_ids,
                "verification": {"method": ch.method, "reason": ch.reason, "score": ch.score} if ch else None}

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
    if llm is not None and ok_claims:
        try:
            data = llm.complete_json(
                "You are a strategy consultant. Based ONLY on the verified findings, write 3-5 concise, "
                "actionable recommendations. Each must reference claim ids it relies on. "
                'Return JSON: {"recommendations":[{"text":"...","based_on":["C1"]}]}',
                "Question: " + query + "\nVerified findings:\n" +
                "\n".join(f"{c.claim_id} [{c.kind}]: {c.text}" for c in ok_claims), usage)
            recommendations = [r for r in data.get("recommendations", []) if r.get("text")][:5]
            rec_label = "llm"
        except Exception:  # recommendations are optional — fall back
            recommendations = []
    if not recommendations:
        for r in risks[:2]:
            recommendations.append({"text": f"Monitor and mitigate: {r['text']}", "based_on": [r["claim_id"]]})
        for s in strategy[:2]:
            recommendations.append({"text": f"Track execution of: {s['text']}", "based_on": [s["claim_id"]]})
        for c in ok_claims:
            if c.kind == "computed" and c.calc and c.calc.get("result", 0) < 0:
                recommendations.append({"text": f"Investigate the decline noted: {c.text}",
                                        "based_on": [c.claim_id]})

    limitations = []
    if mode == "extractive":
        limitations.append("Demo mode (no LLM configured): findings are extracted verbatim and growth rates are "
                           "computed arithmetically; recommendations are rule-based templates, not generated advice.")
    if bad_claims:
        limitations.append(f"{len(bad_claims)} claim(s) failed verification and are listed under Flagged claims.")
    missing = [t.task_id for t in plan.tasks if t.task_id in verification.retry_task_ids]
    if missing:
        limitations.append(f"Research tasks {', '.join(missing)} still had weak evidence after retries.")
    limitations.append("Analysis covers only the uploaded documents; it is not independent financial advice.")

    cov = coverage(plan, evidence)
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

    used = {i for c in ok_claims for i in c.evidence_ids}
    return {
        "title": f"Research report: {query[:90]}",
        "query": query,
        "mode": mode,
        "executive_summary": " ".join(summary_lines),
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
def to_markdown(r: dict) -> str:
    cite = lambda ids: " " + " ".join(f"[{i}]" for i in ids) if ids else ""
    out = [f"# {r['title']}", "", f"*Mode: {r['mode']} · Verification: {r['verification']['verdict']} "
           f"({r['verification']['supported']}/{r['verification']['checked']} claims supported)*", "",
           "## Executive summary", "", r["executive_summary"], "", "## Methodology", "",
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
             P("Executive summary", h2), P(r["executive_summary"]),
             P("Methodology", h2), P(r["methodology"]["description"])]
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
