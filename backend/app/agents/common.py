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
