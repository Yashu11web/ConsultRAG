"""Phase 6 — per-run execution mode, preflight, worker failure isolation, concurrency."""
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.models.schemas import ResearchRequest
from app.services import llm as llm_mod
from app.services import research


class Counting(llm_mod.LLMProvider):
    name = "counting"

    def __init__(self):
        super().__init__("m", "", "", 1, 1)
        self.n = 0

    def complete(self, system, user):
        self.n += 1
        raise llm_mod.LLMError("unused")


def test_deterministic_mode_can_be_chosen_per_run_even_with_llm_configured(library):
    p = Counting()
    llm_mod.set_llm_override(p)
    try:
        assert research.current_mode() == "llm"
        rid = research.run_sync(ResearchRequest(query="Northwind risks", mode="deterministic"))
    finally:
        llm_mod.set_llm_override(None)
    run = research.get_run(rid)
    assert run["mode"] == "deterministic" and p.n == 0 and run["config"]["llm"] is None
    assert set(run["report"]["execution"]["stages"].values()) == {"rule"}


def test_llm_mode_without_provider_is_rejected(library):
    with pytest.raises(research.ModeUnavailable):
        research.run_sync(ResearchRequest(query="Northwind risks", mode="llm"))
    from app.main import app
    with TestClient(app) as c:
        r = c.post("/api/research", json={"query": "Northwind risks", "mode": "llm"})
        assert r.status_code == 400 and "no LLM provider" in r.json()["detail"]


def test_unreachable_ollama_fails_before_any_agent_runs(library, monkeypatch):
    s = get_settings()
    for k, v in {"llm_provider": "ollama", "llm_model": "qwen3:4b", "llm_base_url": "http://127.0.0.1:9"}.items():
        monkeypatch.setattr(s, k, v)
    rid = research.run_sync(ResearchRequest(query="Northwind risks"))
    run = research.get_run(rid)
    assert run["status"] == "failed" and run["mode"] == "llm" and "not usable" in run["error"]
    assert {e["agent"] for e in research.events(rid)} == {"system"}      # no invented agent activity


def test_failed_research_worker_is_isolated_and_reported(library, monkeypatch):
    from app.agents import researcher
    real = researcher.research

    def flaky(task, *a, **k):
        if task.topic == "risks":
            raise RuntimeError("index unavailable")
        return real(task, *a, **k)
    monkeypatch.setattr(researcher, "research", flaky)
    rid = research.run_sync(ResearchRequest(query="Northwind financial performance and risks"))
    run = research.get_run(rid)
    assert run["status"] == "completed"
    cov = {(c["topic"]): c for c in run["report"]["coverage"]}
    assert cov["risks"]["status"] == "failed" and "index unavailable" in cov["risks"]["detail"]
    assert cov["financial performance"]["status"] == "researched"
    assert any(e["status"] == "failed" and e["agent"].startswith("researcher:") for e in research.events(rid))


def test_status_reports_default_mode(library):
    from app.main import app
    with TestClient(app) as c:
        st = c.get("/api/llm/status").json()
        assert st["default_mode"] == "deterministic" and st["llm_configured"] is False
        assert c.get("/api/settings").json()["modes_available"] == ["deterministic"]
