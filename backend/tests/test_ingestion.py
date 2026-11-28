import pymupdf as fitz
import pytest

from app.ingestion.pdf import PDFError, chunk_pages, detect_years, extract_pages, validate_pdf_bytes


def _pdf(pages_text, password=None):
    doc = fitz.open()
    for t in pages_text:
        p = doc.new_page()
        p.insert_textbox(fitz.Rect(50, 50, 550, 800), t, fontsize=10)
    kw = {}
    if password:
        kw = dict(encryption=fitz.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw=password)
    return doc.tobytes(**kw)


def test_rejects_empty_and_non_pdf():
    with pytest.raises(PDFError):
        validate_pdf_bytes(b"")
    with pytest.raises(PDFError):
        validate_pdf_bytes(b"hello world, not a pdf")


def test_rejects_encrypted_pdf():
    with pytest.raises(PDFError, match="(?i)encrypt|password"):
        extract_pages(_pdf(["secret text " * 20], password="pw"))


def test_rejects_pdf_without_text():
    with pytest.raises(PDFError):
        extract_pages(_pdf([""]))


def test_chunks_keep_page_numbers_and_never_cross_pages():
    data = _pdf(["Financial Highlights\n" + "alpha " * 300, "Principal Risks\n" + "beta " * 50])
    pages = extract_pages(data)
    chunks = chunk_pages(pages)
    assert {c.page_number for c in chunks} == {1, 2}
    for c in chunks:
        words = set(c.text.split())
        assert not ({"alpha", "beta"} <= words)
    assert len([c for c in chunks if c.page_number == 1]) >= 2     # long page split with overlap


def test_detect_years():
    assert detect_years("Annual Report FY2025 covering 2024 and FY 2023") == ["2023", "2024", "2025"]


def test_library_metadata(library):
    d = library["northwind_retail_annual_report_2025.pdf"]
    assert d["status"] == "indexed" and d["pages"] == 5
    assert d["company"] == "Northwind Retail Group" and d["financial_year"] == "FY2025"   # canonical reporting year


def test_duplicate_upload_rejected(library):
    from pathlib import Path
    from app.ingestion import service
    f = Path(__file__).resolve().parents[2] / "sample_documents" / "northwind_retail_annual_report_2025.pdf"
    with pytest.raises(service.DuplicateDocument):
        service.ingest(f.name, f.read_bytes())
