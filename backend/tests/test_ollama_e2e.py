"""Full multi-agent run on a REAL Ollama model (slow: ~18 min on a 2-core CPU, a few minutes
on a laptop). Opt-in:  OLLAMA_E2E=1 pytest -m ollama_e2e -v -s"""
import os

import pytest

from app.models.schemas import ResearchRequest
from app.services import research

pytestmark = [pytest.mark.ollama_e2e,
              pytest.mark.skipif(os.environ.get("OLLAMA_E2E") != "1", reason="set OLLAMA_E2E=1 to run")]


def test_full_llm_run_multi_company(library, monkeypatch):
    from app.config import get_settings
    s = get_settings()
    for k, v in {"llm_provider": "ollama", "llm_model": os.environ.get("OLLAMA_TEST_MODEL", "qwen3:4b"),
                 "llm_base_url": os.environ.get("OLLAMA_TEST_URL", "http://localhost:11434"),
                 "llm_timeout_s": 900.0, "research_timeout_s": 3600.0}.items():
        monkeypatch.setattr(s, k, v)
    rid = research.run_sync(ResearchRequest(query="Compare Northwind and Aurora financial performance and risks",
                                            top_k=4))
    run = research.get_run(rid)
    assert run["status"] == "completed", run["error"]
    rep = run["report"]
    print("execution:", rep["execution"], "seconds:", run["latency_ms"] / 1000, "tokens:", run["tokens"])
    assert rep["execution"]["mode"] == "llm" and run["tokens"] > 0
    assert {"Northwind Retail Group", "Aurora Logistics Ltd"} <= {t["company"] for t in rep["methodology"]["tasks"]}
    assert rep["verification"]["checked"] > 0 and rep["references"]
    for sec in rep["narrative"]["sections"]["company_comparison"]:       # every section is cited
        assert sec["claim_ids"] and sec["evidence_ids"]
