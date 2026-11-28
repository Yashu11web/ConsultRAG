"""Agent 1 — Supervisor / Planner.

Understands the question (companies, years, topics, comparison?) and
decomposes it into independent research tasks that run in parallel.
"""
from __future__ import annotations

import re

from app.agents.common import TOPIC_QUERY, detect_topics, fiscal_years_in, fy_int
from app.models.schemas import ResearchPlan, ResearchTask, SkippedTask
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


def resolve_company(name: str | None, known: list[str]) -> str | None:
    """Map a company name (e.g. from the LLM) onto a library company, or None if unknown."""
    if not name:
        return None
    n = name.strip().lower()
    for c in known:
        if c.lower() == n:
            return c
    for c in known:
        cl = c.lower()
        first = cl.split()[0]
        if cl in n or n in cl or (len(first) > 3 and re.search(rf"\b{re.escape(first)}\b", n)):
            return c
    return None


def query_years(query: str, report_years: list[str]) -> list[str]:
    """Figure years the question asks about. Explicit years win; "last N years" counts
    back from the latest reporting year in the library (not from report-year metadata,
    which only says which year a document reports on)."""
    explicit = fiscal_years_in(query)
    if explicit:
        return explicit
    m = _LAST_N.search(query)
    if m and report_years:
        n = _WORDNUM.get(m.group(1).lower()) or int(m.group(1))
        latest = max(fy_int(y) for y in report_years)
        return [f"FY{y}" for y in range(latest - n + 1, latest + 1)]
    return []


def plan_extractive(query: str, known_companies: list[str], known_years: list[str]) -> ResearchPlan:
    companies = _match_companies(query, known_companies)
    is_cmp = bool(_COMPARE.search(query)) or len(companies) > 1
    if not companies and is_cmp:
        companies = list(known_companies)          # "compare the companies" with generic names
    topics = detect_topics(query) or ["general"]
    years = query_years(query, known_years)

    tasks: list[ResearchTask] = []
    for company in companies or [None]:
        for topic in topics:
            base = TOPIC_QUERY.get(topic, query)
            q = f"{company} {base}" if company else (f"{query} {base}" if topic != "general" else query)
            tasks.append(ResearchTask(task_id=f"T{len(tasks) + 1}", query=q, topic=topic,
                                      company=company))
    return ResearchPlan(companies=companies, financial_years=years, year_source="query" if years else "none",
                        topics=topics, is_comparison=is_cmp, tasks=tasks)


PLANNER_SYSTEM = """You are the planning agent of a financial research system.
Decompose the user's research question into small, independent retrieval tasks.
Each task must target ONE company (or null) and ONE topic. Use only company names
from the provided list. Topics should be short, e.g. "financial performance",
"risks", "strategy", "operations". Write each task query as a search query in the
vocabulary of annual reports. Return JSON:
{"companies":[...], "financial_years":[...], "topics":[...], "is_comparison":bool,
 "tasks":[{"task_id":"T1","query":"...","topic":"...","company":"..."|null}]}
Cover every (company, topic) pair the question needs; do not merge companies into one task."""


def plan_llm(llm: LLMProvider, usage: Usage, query: str, known_companies: list[str],
             known_years: list[str]) -> ResearchPlan:
    user = (f"Known companies in the document library: {known_companies}\n"
            f"Known financial years: {known_years}\n\nResearch question:\n{query}")
    data = llm.complete_json(PLANNER_SYSTEM, user, usage)
    plan = ResearchPlan.model_validate(data)
    if not plan.tasks:
        raise ValueError("planner produced no tasks")
    years = sorted({y for y in (fiscal_years_in(" ".join(plan.financial_years)) or query_years(query, known_years))})
    return plan.model_copy(update={"financial_years": years, "year_source": "query" if years else "none"})


def finalize_plan(plan: ResearchPlan, known_companies: list[str], max_tasks: int,
                  user_years: list[str] | None = None, report_years: list[str] | None = None,
                  unknown_requested: list[str] | None = None) -> ResearchPlan:
    """Shared guardrails for both planners — nothing is dropped silently.

    1. Company names are resolved against the library; tasks naming an unknown company
       are NOT turned into unrestricted searches — they are reported as skipped.
    2. Every (company, topic) pair the plan declares gets a task (gaps are filled).
    3. Tasks beyond `max_tasks` are reported in `skipped_tasks`, ordered so every
       company gets the first topic before any company gets a second one.
    4. Target fiscal years (user selection wins over the question) are attached to every task.
    """
    skipped: list[SkippedTask] = []
    unresolved = list(unknown_requested or [])
    tasks: list[ResearchTask] = []
    for t in plan.tasks:
        if t.company is None:
            tasks.append(t)
            continue
        c = resolve_company(t.company, known_companies)
        if c is None:
            unresolved.append(t.company)
            skipped.append(SkippedTask(company=t.company, topic=t.topic,
                                       reason="company not found in the document library"))
            continue
        tasks.append(t.model_copy(update={"company": c}))

    companies = []
    for name in plan.companies:
        c = resolve_company(name, known_companies)
        if c is None:
            unresolved.append(name)
        elif c not in companies:
            companies.append(c)
    for t in tasks:
        if t.company and t.company not in companies:
            companies.append(t.company)

    topics = list(dict.fromkeys(plan.topics or [t.topic for t in tasks]))
    have = {(t.company, t.topic) for t in tasks}
    for c in companies:                                   # fill coverage gaps
        for topic in topics:
            if (c, topic) not in have:
                tasks.append(ResearchTask(task_id="", topic=topic, company=c,
                                          query=f"{c} {TOPIC_QUERY.get(topic, topic)}"))
                have.add((c, topic))

    # topic-major order: all companies for topic 1, then topic 2, ...
    rank = {t: i for i, t in enumerate(topics)}
    tasks.sort(key=lambda t: (rank.get(t.topic, len(rank)), companies.index(t.company) if t.company in companies else -1))
    kept, over = tasks[:max_tasks], tasks[max_tasks:]
    skipped += [SkippedTask(company=t.company, topic=t.topic,
                            reason=f"exceeds the task limit (MAX_RESEARCH_TASKS={max_tasks})") for t in over]

    years = list(user_years) if user_years else list(plan.financial_years)
    source = "user" if user_years else ("query" if years else "none")
    kept = [t.model_copy(update={"task_id": f"T{i}", "financial_years": years}) for i, t in enumerate(kept, 1)]
    return plan.model_copy(update={
        "tasks": kept, "companies": companies, "topics": topics, "skipped_tasks": skipped,
        "unresolved_companies": list(dict.fromkeys(unresolved)), "financial_years": years,
        "year_source": source, "report_years": list(report_years or []), "task_limit": max_tasks})
