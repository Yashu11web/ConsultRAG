"""Agent 1 — Supervisor / Planner.

Understands the question (companies, years, topics, comparison?) and
decomposes it into independent research tasks that run in parallel.

Two planners share one set of guardrails (`finalize_plan`):
  plan_extractive  rule-based: name matching + topic keyword map   (deterministic mode)
  plan_llm         the LLM reads the question and the library summary and returns
                   a JSON plan constrained by `LLMPlan`'s schema    (LLM mode)
The LLM plan is never trusted blindly: companies are resolved against the library,
companies the question doesn't name are dropped (and reported), years are taken from
the question deterministically where possible, and tasks are de-duplicated and capped.
"""
from __future__ import annotations

import re

from app.agents.common import TOPIC_QUERY, detect_topics, fiscal_years_in, fy_int, normalize_fy
from app.models.schemas import LLMPlan, ResearchPlan, ResearchTask, SkippedTask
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


def _norm_name(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s&]", " ", s.lower()).split())


def resolve_company(name: str | None, known: list[str]) -> str | None:
    """Map a company name (e.g. from the LLM: "Aurora Logistics Ltd.") onto a library
    company, or None if unknown. Punctuation and case are ignored."""
    if not name or not name.strip():
        return None
    n = _norm_name(name)
    for c in known:
        if _norm_name(c) == n:
            return c
    for c in known:
        cl = _norm_name(c)
        first = cl.split()[0]
        if cl in n or n in cl or (len(first) > 3 and re.search(rf"\b{re.escape(first)}\b", n)):
            return c
    return None


EVIDENCE_FOR_TOPIC = {"financial performance": ["financial_metrics"], "risks": ["risk_factors"],
                      "strategy": ["strategy"], "operations": ["operations"], "general": ["narrative"]}


def canonical_topic(topic: str) -> str:
    """Map a free-text topic onto the shared vocabulary when it clearly belongs to one
    ("revenue growth" -> "financial performance"), so retrieval and analysis route it
    correctly; otherwise keep the LLM's wording."""
    t = " ".join(topic.lower().split())
    if t in TOPIC_QUERY or t == "general":
        return t
    found = detect_topics(t)
    return found[0] if len(found) == 1 else t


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
                                      company=company, evidence_types=EVIDENCE_FOR_TOPIC.get(topic, ["narrative"])))
    qtype = "comparative" if is_cmp else ("analytical" if len(topics) > 1 else "factual")
    return ResearchPlan(objective=query.strip()[:300], query_type=qtype, planner_source="rule",
                        companies=companies, financial_years=years, year_source="query" if years else "none",
                        topics=topics, is_comparison=is_cmp, tasks=tasks)


PLANNER_SYSTEM = """You are the planning agent of a financial research system.
Decompose the research question into small, independent retrieval tasks.
Rules:
- One task = ONE company (or null for industry/market context) and ONE topic.
- Use company names exactly as listed in the library. Only include companies the question asks about;
  if it asks about "all companies" or compares without naming them, use the listed ones.
- Prefer these topics: "financial performance", "risks", "strategy", "operations". Use another short
  topic only if none fits.
- "query" is a short search query in the vocabulary of annual reports.
- evidence_types: what the task needs (financial_metrics, narrative, risk_factors, strategy, operations,
  market_context).
- query_type: factual (one fact), comparative (two or more companies/years), analytical (why/how/trends).
- financial_years: only years the question asks about, e.g. "FY2024".
Keep it brief: at most one task per company and topic."""


def _search_query(q: str, topic: str, company: str | None) -> str:
    """Small models often echo the topic as the query ("risks"); give retrieval something
    to work with: the company plus the topic's annual-report vocabulary."""
    q = " ".join(q.split())
    if len(q.split()) < 4 or q.lower() == topic:
        q = f"{q} {TOPIC_QUERY.get(topic, '')}".strip()
    if company and company.split()[0].lower() not in q.lower():
        q = f"{company} {q}"
    return q


def plan_llm(llm: LLMProvider, usage: Usage, query: str, known_companies: list[str],
             known_years: list[str], fiscal_years: list[str] | None = None) -> ResearchPlan:
    """LLM decomposition, validated against `LLMPlan`. Raises LLMError / ValidationError /
    ValueError on unusable output — the caller falls back to the rule-based planner."""
    user = (f"Library companies: {known_companies or 'none tagged'}\n"
            f"Report years in library: {known_years or 'unknown'}\n"
            + (f"Years mentioned in documents: {fiscal_years}\n" if fiscal_years else "")
            + f"\nResearch question:\n{query}")
    data = llm.complete_json(PLANNER_SYSTEM, user, usage, schema=LLMPlan.model_json_schema())
    raw = LLMPlan.model_validate(data)

    # Companies: if the question itself names library companies, the LLM may not add others.
    named = _match_companies(query, known_companies)
    notes, tasks, dropped = [], [], []
    for t in raw.tasks:
        company = t.company.strip() if t.company and t.company.strip() else None
        resolved = resolve_company(company, known_companies) if company else None
        if named and resolved and resolved not in named:
            dropped.append(resolved)
            continue
        if not t.query.strip():
            continue
        topic = canonical_topic(t.topic)
        ev_types = list(dict.fromkeys(t.evidence_types)) or EVIDENCE_FOR_TOPIC.get(topic, ["narrative"])
        # A company-less task when the question names companies would search every company's
        # documents — assign it to each named company instead (market context may stay global).
        targets = [company]
        if company is None and named and "market_context" not in ev_types:
            targets = named
            notes.append(f"company-less '{topic}' task assigned to {named}")
        for c in targets:
            tasks.append(ResearchTask(task_id="", company=c, topic=topic, query=_search_query(t.query, topic, c),
                                      evidence_types=ev_types))
    if dropped:
        notes.append(f"ignored LLM tasks for companies the question does not mention: {sorted(set(dropped))}")
    if not tasks:
        raise ValueError("LLM plan contained no usable tasks")

    # Years: the question parsed deterministically wins; LLM years only if it found none,
    # and only years that occur in the library.
    years = query_years(query, known_years)
    source = "query" if years else "none"
    if not years:
        llm_years = sorted({fy for y in raw.financial_years if (fy := normalize_fy(y))})
        allowed = set(fiscal_years or [])          # years actually mentioned in the library, when known
        years = [y for y in llm_years if not allowed or y in allowed]
        if years:
            source = "query"
            notes.append(f"years {years} inferred by the LLM planner")
    companies = [c for c in (resolve_company(n, known_companies) or n for n in raw.companies)
                 if not (named and c in known_companies and c not in named)]
    companies += [c for c in named if c not in companies]          # every named company is covered
    topics = list(dict.fromkeys(t.topic for t in tasks))
    return ResearchPlan(objective=raw.objective.strip() or query[:300], query_type=raw.query_type,
                        planner_source="llm", planner_note="; ".join(notes),
                        companies=companies, financial_years=years, year_source=source, topics=topics,
                        is_comparison=raw.query_type == "comparative" or len(set(t.company for t in tasks)) > 1,
                        tasks=tasks)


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

    deduped, seen = [], set()                              # one task per (company, topic)
    for t in tasks:
        if (t.company, t.topic) not in seen:
            seen.add((t.company, t.topic))
            deduped.append(t)
    tasks = deduped
    topics = list(dict.fromkeys(plan.topics or [t.topic for t in tasks]))
    have = {(t.company, t.topic) for t in tasks}
    for c in companies:                                   # fill coverage gaps
        for topic in topics:
            if (c, topic) not in have:
                tasks.append(ResearchTask(task_id="", topic=topic, company=c,
                                          query=f"{c} {TOPIC_QUERY.get(topic, topic)}",
                                          evidence_types=EVIDENCE_FOR_TOPIC.get(topic, ["narrative"])))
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


def attach_scope(plan: ResearchPlan, docs: list[dict], config: dict) -> ResearchPlan:
    """Record, per task, the documents it may search and the metadata filters it will use,
    so the plan shown to the user states exactly what each worker is allowed to read."""
    tasks = []
    for t in plan.tasks:
        in_scope = [d["name"] for d in docs if t.company is None or d["company"] == t.company]
        filters = {"company": t.company or (config.get("companies") or None),
                   "document_ids": config.get("document_ids"), "report_years": config.get("report_years"),
                   "fiscal_years": t.financial_years or None}
        tasks.append(t.model_copy(update={"documents": in_scope,
                                          "filters": {k: v for k, v in filters.items() if v}}))
    return plan.model_copy(update={"tasks": tasks})
