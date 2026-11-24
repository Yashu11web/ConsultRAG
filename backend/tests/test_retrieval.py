import pytest

from app.retrieval.hybrid import METHODS, rrf_fuse, retrieve


def test_rrf_rewards_agreement():
    a, b, c = {"id": "a"}, {"id": "b"}, {"id": "c"}
    fused = rrf_fuse([[a, b, c], [b, c, a]], k=60)
    assert fused[0][0]["id"] == "b"                    # ranked high by both lists
    assert abs(fused[0][1] - (1 / 62 + 1 / 61)) < 1e-9


@pytest.mark.parametrize("method", METHODS)
def test_every_method_finds_the_revenue_page(library, method):
    # top-5: dense MiniLM ranks the number-heavy page 4th — the eval lab shows this weakness
    hits, ms = retrieve("Northwind Retail Group revenue net income", 5, method)
    assert hits and ms >= 0
    assert any(h.chunk["document_name"].startswith("northwind") and h.chunk["page_number"] == 2 for h in hits)


def test_company_filter(library):
    hits, _ = retrieve("principal risks", 5, "hybrid", companies=["Aurora Logistics Ltd"])
    assert hits and all(h.chunk["company"] == "Aurora Logistics Ltd" for h in hits)


def test_document_filter(library):
    doc_id = library["sector_outlook_2025.pdf"]["id"]
    hits, _ = retrieve("risks", 5, "hybrid_rerank", document_ids=[doc_id])
    assert hits and all(h.chunk["document_id"] == doc_id for h in hits)


def test_no_duplicate_chunks(library):
    hits, _ = retrieve("strategy outlook", 10, "hybrid_rerank")
    ids = [h.chunk["id"] for h in hits]
    assert len(ids) == len(set(ids))
