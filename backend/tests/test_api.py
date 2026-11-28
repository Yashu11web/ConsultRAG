import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

SAMPLES = Path(__file__).resolve().parents[2] / "sample_documents"


@pytest.fixture(scope="module")
def client(library):
    from app.main import app
    with TestClient(app) as c:
        yield c


def test_settings_never_expose_keys(client, monkeypatch):
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "llm_api_key", "sk-secret-123")
    body = client.get("/api/settings").text
    assert "sk-secret-123" not in body
    assert client.get("/api/settings").json()["mode"] == "deterministic"


def test_upload_validation(client):
    r = client.post("/api/documents", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 422
    r = client.post("/api/documents", files={"file": ("x.pdf", b"not a pdf at all", "application/pdf")})
    assert r.status_code == 422
    f = SAMPLES / "cobalt_energy_annual_report_2025.pdf"
    r = client.post("/api/documents", files={"file": (f.name, f.read_bytes(), "application/pdf")})
    assert r.status_code == 409


def test_documents_listing_file_and_patch(client, library):
    docs = client.get("/api/documents").json()
    assert len(docs) >= 4
    doc = next(d for d in docs if d["name"] == "sector_outlook_2025.pdf")
    r = client.get(f"/api/documents/{doc['id']}/file")
    assert r.status_code == 200 and r.content.startswith(b"%PDF")
    r = client.patch(f"/api/documents/{doc['id']}", json={"company": "Industry"})
    assert r.json()["company"] == "Industry"
    chunks = client.get(f"/api/documents/{doc['id']}/chunks?page=2").json()
    assert chunks and all(c["company"] == "Industry" and c["page_number"] == 2 for c in chunks)
    from app.retrieval.hybrid import retrieve
    hits, _ = retrieve("sector trends", 3, "dense", companies=["Industry"])
    assert hits                                                      # Qdrant payload updated too
    client.patch(f"/api/documents/{doc['id']}", json={"company": ""})


def test_research_flow_sse_and_exports(client):
    rid = client.post("/api/research", json={"query": "What are Aurora's principal risks and strategy?"}).json()["run_id"]
    for _ in range(120):
        run = client.get(f"/api/research/{rid}").json()
        if run["status"] != "running":
            break
        time.sleep(0.5)
    assert run["status"] == "completed", run.get("error")
    with client.stream("GET", f"/api/research/{rid}/events") as s:
        text = "".join(s.iter_text())
    assert "event: agent" in text and "event: done" in text and "planner" in text
    md = client.get(f"/api/research/{rid}/export?format=md")
    assert md.status_code == 200 and "## Executive summary" in md.text
    pdf = client.get(f"/api/research/{rid}/export?format=pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    hist = client.get("/api/history").json()
    assert any(h["id"] == rid and h["verdict"] for h in hist)
    st = client.get("/api/stats").json()
    assert st["documents"] >= 4 and st["runs"] >= 1 and st["claims_checked"] >= 1


def test_research_validation(client):
    assert client.post("/api/research", json={"query": "x"}).status_code == 422
    assert client.get("/api/research/run_missing").status_code == 404


def test_evaluation_endpoint(client):
    r = client.post("/api/evaluation/run", json={"top_k": 3, "include_pipeline": False})
    assert r.status_code == 200
    s = r.json()["summary"]
    assert set(s) == {"dense", "bm25", "hybrid", "hybrid_rerank"}
    assert all(0 <= v["recall_at_k"] <= 1 and 0 <= v["mrr"] <= 1 for v in s.values())
    assert client.get("/api/evaluation/results").json()


def test_delete_document(client):
    import pymupdf as fitz
    d = fitz.open(); p = d.new_page(); p.insert_text((72, 72), "Temp Holdings Ltd annual note 2024 " * 3)
    r = client.post("/api/documents", files={"file": ("temp.pdf", d.tobytes(), "application/pdf")})
    assert r.status_code == 201, r.text
    doc_id = r.json()["id"]
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert client.get(f"/api/documents/{doc_id}").status_code == 404


def test_evaluation_runs_are_kept_out_of_history(client):
    from app.models.schemas import ResearchRequest
    from app.services import research
    rid = research.run_sync(ResearchRequest(query="Cobalt Energy principal risks"), origin="evaluation")
    assert research.get_run(rid)["status"] == "completed"
    assert all(h["id"] != rid for h in client.get("/api/history").json())


def test_report_export_json_has_no_secrets(client, monkeypatch):
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "llm_api_key", "sk-secret-xyz")
    rid = client.get("/api/history").json()[0]["id"]
    assert "sk-secret-xyz" not in client.get(f"/api/research/{rid}").text
