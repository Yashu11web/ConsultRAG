"""REAL Ollama integration tests (marker: ollama).

Skipped automatically unless a server with the model is reachable:
  OLLAMA_TEST_URL   (default http://localhost:11434)
  OLLAMA_TEST_MODEL (default qwen3:4b)
Run:  pytest -m ollama -v
"""
import os

import httpx
import pytest

from app.services import llm as llm_mod

URL = os.environ.get("OLLAMA_TEST_URL", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_TEST_MODEL", "qwen3:4b")


def _ready() -> bool:
    try:
        return httpx.post(f"{URL}/api/show", json={"model": MODEL}, timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


pytestmark = [pytest.mark.ollama, pytest.mark.skipif(not _ready(), reason=f"no Ollama with {MODEL} at {URL}")]


def _p(**kw):
    return llm_mod.OllamaProvider(MODEL, "", URL, kw.pop("timeout", 300), kw.pop("max_tokens", 256),
                                  num_ctx=4096, temperature=0.0, think=False, **kw)


def test_live_health():
    h = _p().health()
    assert h["reachable"] and h["model_available"] and h["version"]


def test_live_native_json_and_usage():
    usage = llm_mod.Usage()
    schema = {"type": "object", "properties": {"sum": {"type": "number"}}, "required": ["sum"]}
    out = _p().complete_json('Return JSON {"sum": <number>}.', "What is 2 + 3?", usage, schema=schema)
    assert out.get("sum") == 5
    assert usage.input_tokens > 0 and usage.output_tokens > 0


def test_live_thinking_not_returned():
    p = llm_mod.OllamaProvider(MODEL, "", URL, 300, 512, num_ctx=4096, temperature=0.0, think=None)
    text, _, _ = p.complete("Answer with one word.", "Capital of France?")
    assert "<think>" not in text and text.strip()


def test_live_llm_planner_produces_valid_scoped_plan():
    from app.agents import planner
    cos = ["Northwind Retail Group", "Aurora Logistics Ltd", "Cobalt Energy Corp"]
    p = llm_mod.OllamaProvider(MODEL, "", URL, 300, 1024, num_ctx=4096, temperature=0.0, think=False)
    draft = planner.plan_llm(p, llm_mod.Usage(), "What are Cobalt Energy's principal risks?", cos, ["FY2025"])
    plan = planner.finalize_plan(draft, cos, 24)
    assert plan.planner_source == "llm" and plan.tasks
    assert {t.company for t in plan.tasks} == {"Cobalt Energy Corp"}      # never an unrestricted task


def test_live_researcher_round_is_valid_and_scoped(library):
    from app.agents import researcher
    from app.models.schemas import ResearchTask
    cos = ["Northwind Retail Group", "Aurora Logistics Ltd", "Cobalt Energy Corp"]
    task = ResearchTask(task_id="T1", company="Aurora Logistics Ltd", topic="operations",
                        query="Aurora driver shortage and fleet electrification plan",
                        evidence_types=["operations", "strategy"])
    ev, _, trace = researcher.research_llm(_p(max_tokens=512), llm_mod.Usage(), task, 1, "hybrid_rerank",
                                           allowed_companies=cos)
    assert trace and "error" not in trace[0]                       # schema-valid decision from the real model
    assert all(e.company == "Aurora Logistics Ltd" for e in ev)    # tools never left the task scope
