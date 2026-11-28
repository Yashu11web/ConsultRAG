"""Structured financial-metric handling for the analyst.

* parse labelled metric rows:  "Revenue (USD million): FY2023 1,240.5, FY2024 1,402.8"
  also "(₹ crore)", "(Rs. crore)", "(INR bn)", "(%)", "(MW)", "FY24", "2023-24",
  negatives as "-12.4" or "(12.4)"
* structured units: kind (currency / percent / quantity), currency code, scale
* basis: consolidated vs standalone, from the row label or the section/page text
* assess_metrics(): groups figures into comparable series and reports — never hides —
  missing years, conflicting values and incompatible units.

Comparability rule (deliberately strict): two figures are comparable only when the
metric name (case-insensitive, unit stripped), basis, unit kind, currency and scale
all match. No synonym merging: "Revenue from operations" and "Total income" are
different definitions and are never compared.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from app.agents.common import normalize_fy
from app.models.schemas import DataIssue, Evidence, Metric

_CURRENCY = [
    ("INR", re.compile(r"(?:\bINR\b|\bRs\.?|₹)", re.I)),
    ("USD", re.compile(r"(?:\bUSD\b|US\$|\$)", re.I)),
    ("EUR", re.compile(r"(?:\bEUR\b|€)", re.I)),
    ("GBP", re.compile(r"(?:\bGBP\b|£)", re.I)),
]
_SCALE = [
    ("thousand", re.compile(r"\b(?:thousands?|'?000s?|k)\b", re.I)),
    ("lakh", re.compile(r"\blakhs?\b", re.I)),
    ("crore", re.compile(r"\b(?:crores?|cr)\b", re.I)),
    ("million", re.compile(r"\b(?:millions?|mn|m)\b", re.I)),
    ("billion", re.compile(r"\b(?:billions?|bn|b)\b", re.I)),
]
_BASIS = re.compile(r"\b(consolidated|standalone|stand-alone)\b", re.I)

_YEAR_TOK = r"(?:FY\s?'?\d{2}(?:\d{2})?(?:\s?[-/–]\s?\d{2}(?:\d{2})?)?|20\d{2}\s?[-/–]\s?\d{2}|20\d{2})"
_VAL = r"\(?-?[$₹€£]?\s?\d[\d,]*(?:\.\d+)?\)?%?"
_PAIR = re.compile(rf"(?P<y>{_YEAR_TOK})\s*:?\s+(?P<v>{_VAL})")
_ROW = re.compile(
    rf"(?:^|[.;|•]\s+)(?P<label>[A-Z](?:Rs\.|[A-Za-z &/()%₹$€£'-]){{2,80}}?):\s*"
    rf"(?P<vals>(?:{_YEAR_TOK}\s*:?\s+{_VAL}[,;]?\s*){{2,}})"
)
_UNIT = re.compile(r"\(([^)]+)\)")


@dataclass
class UnitInfo:
    kind: str = "unknown"          # currency | percent | quantity | unknown
    currency: str | None = None
    scale: str | None = None


def parse_unit(unit: str | None) -> UnitInfo:
    u = (unit or "").strip()
    if not u:
        return UnitInfo()
    if "%" in u or re.search(r"\b(?:percent|per cent|pct)\b", u, re.I):
        return UnitInfo(kind="percent")
    cur = next((code for code, rx in _CURRENCY if rx.search(u)), None)
    scale = next((name for name, rx in _SCALE if rx.search(u)), None)
    if cur:
        return UnitInfo(kind="currency", currency=cur, scale=scale)
    return UnitInfo(kind="quantity", scale=scale)


def parse_value(raw: str) -> float:
    s = raw.strip()
    neg = s.startswith("(") and s.rstrip("%").endswith(")") or "-" in s
    num = re.sub(r"[^\d.]", "", s)
    return -float(num) if neg else float(num)


def basis_of(label: str, ev: Evidence) -> str | None:
    m = _BASIS.search(label)
    if not m and ev.section:
        m = _BASIS.search(ev.section)
    if not m:
        found = {x.lower().replace("stand-alone", "standalone") for x in _BASIS.findall(ev.text)}
        return found.pop() if len(found) == 1 else None
    return m.group(1).lower().replace("stand-alone", "standalone")


def extract_metrics(ev: Evidence) -> list[Metric]:
    out = []
    for m in _ROW.finditer(ev.text):
        label = m.group("label").strip()
        unit_m = _UNIT.search(label)
        unit = unit_m.group(1).strip() if unit_m else ""
        name = _BASIS.sub("", _UNIT.sub("", label)).strip(" -")
        for pm in _PAIR.finditer(m.group("vals")):
            fy = normalize_fy(pm.group("y"))
            if not fy:
                continue
            raw = pm.group("v")
            info = parse_unit(unit or ("%" if raw.endswith("%") else ""))
            out.append(Metric(
                company=ev.company, metric=name, financial_year=fy, value=parse_value(raw),
                unit=unit or ("%" if raw.endswith("%") else ""), evidence_id=ev.evidence_id,
                unit_kind=info.kind, currency=info.currency, scale=info.scale, basis=basis_of(label, ev),
                document_id=ev.document_id, document_name=ev.document_name, page_number=ev.page_number))
    return out


def enrich(m: Metric, ev: Evidence | None) -> Metric | None:
    """Fill structured fields for an LLM-produced metric; None if it cites unknown evidence
    or its year can't be read."""
    if ev is None:
        return None
    fy = normalize_fy(m.financial_year)
    if not fy:
        return None
    upd: dict = {"financial_year": fy, "document_id": ev.document_id, "document_name": ev.document_name,
                 "page_number": ev.page_number}
    if m.unit_kind == "unknown":
        info = parse_unit(m.unit)
        upd.update(unit_kind=info.kind, currency=m.currency or info.currency, scale=m.scale or info.scale)
    if m.basis is None:
        upd["basis"] = basis_of(m.metric, ev)
    return m.model_copy(update=upd)


# ------------------------------------------------------------------ series & issues
def metric_key(m: Metric) -> tuple:
    """Identity of a metric definition (not of its unit)."""
    return (m.company, " ".join(m.metric.lower().split()), m.basis)


def unit_sig(m: Metric) -> tuple:
    return (m.unit_kind, m.currency, m.scale, m.unit.lower() if m.unit_kind == "quantity" else None)


def basis_label(b: str | None) -> str:
    return f" ({b})" if b else ""


@dataclass
class Series:
    company: str | None
    metric: str
    basis: str | None
    unit: str
    sig: tuple
    points: dict[str, Metric] = field(default_factory=dict)   # year -> metric

    @property
    def years(self) -> list[str]:
        return sorted(self.points)


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 0.05 or (b != 0 and abs(a - b) / abs(b) < 1e-4)


def assess_metrics(metrics: list[Metric], target_years: list[str],
                   financial_companies: list[str | None]) -> tuple[list[Series], list[DataIssue]]:
    """Group figures into clean, comparable series; return explicit issues for the rest."""
    issues: list[DataIssue] = []
    by_key: dict[tuple, dict[str, list[Metric]]] = defaultdict(lambda: defaultdict(list))
    for m in metrics:
        by_key[metric_key(m)][m.financial_year].append(m)

    series: list[Series] = []
    for key, years in by_key.items():
        company, _, basis = key
        sample = next(iter(years.values()))[0]
        name = sample.metric + basis_label(basis)
        sigs = {unit_sig(m) for ms in years.values() for m in ms}
        if len(sigs) > 1:
            units = sorted({m.unit or "(no unit)" for ms in years.values() for m in ms})
            issues.append(DataIssue(
                kind="incompatible_units", company=company, metric=name,
                detail=f"Reported in different units ({', '.join(units)}); figures not combined or compared.",
                evidence_ids=sorted({m.evidence_id for ms in years.values() for m in ms})))
            continue
        s = Series(company, sample.metric, basis, sample.unit, sigs.pop())
        for fy, ms in sorted(years.items()):
            distinct = []
            for m in ms:
                if not any(_close(m.value, d.value) for d in distinct):
                    distinct.append(m)
            if len(distinct) > 1:
                vals = ", ".join(f"{d.value:,.1f} [{d.evidence_id}]" for d in distinct)
                issues.append(DataIssue(
                    kind="conflict", company=company, metric=name, financial_year=fy,
                    detail=f"Sources disagree for {fy}: {vals}. This year is excluded from calculations.",
                    evidence_ids=[d.evidence_id for d in distinct]))
                continue
            s.points[fy] = ms[0]
        if s.points:
            series.append(s)

    if target_years:
        for s in series:
            missing = [y for y in target_years if y not in s.points]
            if missing:
                issues.append(DataIssue(
                    kind="missing_year", company=s.company, metric=s.metric + basis_label(s.basis),
                    financial_year=", ".join(missing),
                    detail=f"No figure found in the retrieved evidence for {', '.join(missing)}."))
    have_figures = {s.company for s in series}
    for c in financial_companies:
        if c not in have_figures and not any(i.company == c for i in issues):
            issues.append(DataIssue(kind="no_figures", company=c,
                                    detail="No structured financial figures were found in the retrieved evidence."))
    return series, issues


def in_scope(s: Series, target_years: list[str]) -> list[Metric]:
    ys = [y for y in s.years if not target_years or y in target_years]
    return [s.points[y] for y in ys]
