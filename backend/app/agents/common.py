"""Small shared helpers for the agents (no LLM calls here)."""
from __future__ import annotations

import re

TOPICS: dict[str, list[str]] = {
    "financial performance": ["revenue", "sales", "profit", "income", "margin", "earnings", "ebitda",
                              "financial", "performance", "cash flow", "growth"],
    "risks": ["risk", "risks", "threat", "uncertaint", "exposure", "challenge", "headwind"],
    "strategy": ["strategy", "strategies", "strategic", "future", "outlook", "plan", "initiative",
                 "expansion", "priorit", "investment"],
    "operations": ["operation", "operational", "supply chain", "workforce", "efficiency", "capacity"],
}

# Retrieval query used for each topic — phrased like the language of annual reports.
TOPIC_QUERY: dict[str, str] = {
    "financial performance": "financial highlights revenue net income operating margin growth",
    "risks": "principal risks uncertainties risk factors operational risk",
    "strategy": "strategy outlook future plans strategic priorities investment",
    "operations": "operations efficiency capacity supply chain workforce",
}

_NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?")
_YEARISH = re.compile(r"^(?:19|20)\d{2}$")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def detect_topics(text: str) -> list[str]:
    t = text.lower()
    found = [name for name, kws in TOPICS.items() if any(k in t for k in kws)]
    # "growth strategy" alone shouldn't drag in financials unless money words appear
    if "financial performance" in found and "strategy" in found and not any(
        k in t for k in ["revenue", "sales", "profit", "income", "margin", "earnings", "financial"]
    ):
        found.remove("financial performance")
    return found


def numbers_in(text: str, skip_years: bool = True) -> list[float]:
    out = []
    for m in _NUM.findall(text):
        raw = m.rstrip("%").replace(",", "")
        if skip_years and _YEARISH.match(raw):
            continue
        try:
            out.append(float(raw))
        except ValueError:
            pass
    return out


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if len(s.strip()) > 25]


def fmt_num(x: float) -> str:
    return f"{x:,.1f}" if abs(x) < 1e15 else str(x)


# ------------------------------------------------------------------ fiscal years
# Canonical form everywhere is "FY<end year>", e.g. "FY2024". Indian-style
# "2023-24" / "FY2023-24" and short "FY24" are mapped to the year the period ends.
_FY_RE = re.compile(
    r"\bFY\s?(?P<a1>20\d{2})\s?[-/–]\s?(?P<a2>\d{2}(?:\d{2})?)\b"
    r"|\b(?P<b1>20\d{2})\s?[-/–]\s?(?P<b2>\d{2})\b"
    r"|\bFY\s?'?(?P<c>\d{2})\b"
    r"|\bFY\s?(?P<d>20\d{2})\b"
    r"|\b(?P<e>20\d{2})\b",
    re.I,
)


def _fy_from_match(m: re.Match) -> str | None:
    g = m.groupdict()
    if g["a1"]:
        end = g["a2"]
        return f"FY{end}" if len(end) == 4 else f"FY{g['a1'][:2]}{end}"
    if g["b1"]:
        start, end = int(g["b1"]), int(g["b2"])
        # "2023-24" is a fiscal year only when the second part is the next year
        return f"FY{start + 1}" if end == (start + 1) % 100 else f"FY{start}"
    if g["c"]:
        return f"FY20{g['c']}"
    return f"FY{g['d'] or g['e']}"


def fiscal_years_in(text: str) -> list[str]:
    """Every fiscal/calendar year mentioned in the text, canonicalised and sorted."""
    return sorted({fy for m in _FY_RE.finditer(text or "") if (fy := _fy_from_match(m))})


def normalize_fy(value: str | None) -> str | None:
    """'2024' | 'FY24' | 'FY 2024' | '2023-24' | 'FY2023-24' -> 'FY2024'; None if unrecognised."""
    if value is None:
        return None
    m = _FY_RE.fullmatch(value.strip()) if value.strip() else None
    if not m:
        return None
    if m.group("b1") and int(m.group("b2")) != (int(m.group("b1")) + 1) % 100:
        return None                                   # "2023-25" is a range, not one fiscal year
    return _fy_from_match(m)


def normalize_fy_list(values) -> list[str]:
    """Canonicalise a list of years; raises ValueError naming any it can't parse."""
    out, bad = set(), []
    for v in values or []:
        fy = normalize_fy(str(v))
        (out.add(fy) if fy else bad.append(v))
    if bad:
        raise ValueError(f"Unrecognised financial year(s): {bad}. Use e.g. FY2024, 2024 or 2023-24.")
    return sorted(out)


def fy_int(fy: str) -> int:
    return int(fy[2:])
