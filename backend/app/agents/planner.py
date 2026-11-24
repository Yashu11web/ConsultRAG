"""Agent 1 — Supervisor / Planner.

Understands the question (companies, years, topics, comparison?) and
decomposes it into independent research tasks that run in parallel.
"""
from __future__ import annotations

import re

from app.agents.common import TOPIC_QUERY, detect_topics
from app.models.schemas import ResearchPlan, ResearchTask
from app.services.llm import LLMProvider, Usage

_COMPARE = re.compile(r"\b(compare|comparison|versus|vs\.?|both|between|relative to|against)\b", re.I)
_LAST_N = re.compile(r"\blast\s+(two|three|four|five|\d)\s+(?:financial\s+|fiscal\s+)?years\b", re.I)
_WORDNUM = {"two": 2, "three": 3, "four": 4, "five": 5}


def _match_companies(query: str, known: list[str]) -> list[str]:
    q = query.lower()
    hits = []
    for c in known:
        first = c.split()[0].lower()
        if c.lower() in q or (len(first) > 3 and re.search(rf"\b{re.escape(first)}\b", q)):
            hits.append(c)
    return hits


def _years(query: str, available: list[str]) -> list[str]:
    explicit = sorted(set(re.findall(r"\b(20\d{2})\b", query)))
    if explicit:
        return explicit
    m = _LAST_N.search(query)
    if m and available:
        n = _WORDNUM.get(m.group(1).lower()) or int(m.group(1))
        return sorted(available)[-n:]
    return []


def plan_extractive(query: str, known_companies: list[str], known_years: list[str]) -> ResearchPlan:
    companies = _match_companies(query, known_companies)
    is_cmp = bool(_COMPARE.search(query)) or len(companies) > 1
    if not companies and is_cmp:
        companies = list(known_companies)          # "compare the companies" with generic names
    topics = detect_topics(query) or ["general"]
    years = _years(query, known_years)

    tasks: list[ResearchTask] = []
    for company in companies or [None]:
        for topic in topics:
            base = TOPIC_QUERY.get(topic, query)
            q = f"{company} {base}" if company else (f"{query} {base}" if topic != "general" else query)
            tasks.append(ResearchTask(task_id=f"T{len(tasks) + 1}", query=q, topic=topic,
                                      company=company))
    return ResearchPlan(companies=companies, financial_years=years, topics=topics,
                        is_comparison=is_cmp, tasks=tasks)


PLANNER_SYSTEM = """You are the planning agent of a financial research system.
Decompose the user's research question into small, independent retrieval tasks.
Each task must target ONE company (or null) and ONE topic. Use only company names
from the provided list. Topics should be short, e.g. "financial performance",
"risks", "strategy", "operations". Write each task query as a search query in the
vocabulary of annual reports. Return JSON:
{"companies":[...], "financial_years":[...], "topics":[...], "is_comparison":bool,
 "tasks":[{"task_id":"T1","query":"...","topic":"...","company":"..."|null}]}
Use at most 10 tasks."""


def plan_llm(llm: LLMProvider, usage: Usage, query: str, known_companies: list[str],
             known_years: list[str]) -> ResearchPlan:
    user = (f"Known companies in the document library: {known_companies}\n"
            f"Known financial years: {known_years}\n\nResearch question:\n{query}")
    data = llm.complete_json(PLANNER_SYSTEM, user, usage)
    plan = ResearchPlan.model_validate(data)
    # Guardrails: unknown companies become unfiltered tasks; cap and renumber tasks.
    tasks = []
    for t in plan.tasks[:10]:
        company = t.company if t.company in known_companies else None
        tasks.append(t.model_copy(update={"task_id": f"T{len(tasks) + 1}", "company": company}))
    if not tasks:
        raise ValueError("planner produced no tasks")
    return plan.model_copy(update={"tasks": tasks,
                                   "companies": [c for c in plan.companies if c in known_companies]})
