"""Uploads every PDF in sample_documents/ through the running API.
    python scripts/load_sample_documents.py [--api http://localhost:8000]
"""
import argparse
import sys
from pathlib import Path

import httpx

ap = argparse.ArgumentParser()
ap.add_argument("--api", default="http://localhost:8000")
args = ap.parse_args()

folder = Path(__file__).resolve().parents[1] / "sample_documents"
files = sorted(folder.glob("*.pdf"))
if not files:
    sys.exit("No PDFs found — run scripts/generate_sample_documents.py first.")
for f in files:
    r = httpx.post(f"{args.api}/api/documents", files={"file": (f.name, f.read_bytes(), "application/pdf")},
                   timeout=300)
    if r.status_code == 201:
        d = r.json()
        print(f"indexed  {f.name}: {d['pages']} pages, {d['chunks']} chunks, company={d['company']}")
    elif r.status_code == 409:
        print(f"skipped  {f.name}: already uploaded")
    else:
        print(f"FAILED   {f.name}: {r.status_code} {r.text[:200]}")
