"""Agent 5 — Report Generator.

Builds a structured consulting-style report from VERIFIED claims only.
Flagged claims are listed separately so nothing unsupported is presented as fact.
Exports: Markdown and PDF (reportlab).
"""
from __future__ import annotations

import io
from collections import defaultdict

from app.models.schemas import Analysis, Evidence, ResearchPlan, Verification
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
    if r["metrics_table"]:
        out += ["## Key metrics", "", "| Company | Metric | Year | Value | Unit | Source |",
                "|---|---|---|---|---|---|"]
        for m in r["metrics_table"]:
            out.append(f"| {m['company'] or ''} | {m['metric']} | {m['financial_year']} | "
                       f"{m['value']:,.1f} | {m['unit']} | [{m['evidence_id']}] |")
        out.append("")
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
    if r["metrics_table"]:
        story.append(P("Key metrics", h2))
        data = [["Company", "Metric", "Year", "Value", "Unit", "Src"]] + [
            [m["company"] or "", m["metric"], m["financial_year"], f"{m['value']:,.1f}", m["unit"], m["evidence_id"]]
            for m in r["metrics_table"]]
        t = Table(data, repeatRows=1, colWidths=[38 * mm, 38 * mm, 18 * mm, 24 * mm, 30 * mm, 18 * mm])
        t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e0e7ff")),
                               ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1"))]))
        story.append(t)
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
