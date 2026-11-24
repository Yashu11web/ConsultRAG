"""Test fixtures: an isolated data directory with the sample documents indexed."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "sample_documents"


@pytest.fixture(scope="session", autouse=True)
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    os.environ["DATA_DIR"] = str(d)
    for k in ("LLM_PROVIDER", "LLM_API_KEY", "LLM_MODEL", "QDRANT_URL"):
        os.environ[k] = ""
    from app.config import get_settings
    from app.database import db
    from app.retrieval import vector_store
    get_settings.cache_clear()
    vector_store.reset_client()
    db._initialized_for = None
    return d


@pytest.fixture(scope="session")
def library(data_dir):
    if not list(SAMPLES.glob("*.pdf")):
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_sample_documents.py")], check=True)
    from app.database import db
    from app.ingestion import service
    docs = {}
    for f in sorted(SAMPLES.glob("*.pdf")):
        existing = db.row("SELECT * FROM documents WHERE name=?", (f.name,))
        docs[f.name] = existing or service.ingest(f.name, f.read_bytes())
    return docs
