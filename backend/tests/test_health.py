from fastapi.testclient import TestClient


def test_health_reports_dependencies(library):
    from app.main import app
    with TestClient(app) as c:
        r = c.get("/api/health")
        assert r.status_code == 200
        assert r.json()["checks"] == {"database": "ok", "vector_store": "ok"}


def test_health_is_503_when_vector_store_fails(library, monkeypatch):
    from app.main import app
    from app.retrieval import vector_store

    def boom():
        raise RuntimeError("down")
    monkeypatch.setattr(vector_store, "count", boom)
    with TestClient(app) as c:
        r = c.get("/api/health")
        assert r.status_code == 503 and r.json()["detail"]["checks"]["vector_store"].startswith("error")
