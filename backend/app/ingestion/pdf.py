"""PDF validation, page-aware extraction, cleaning and chunking."""
from __future__ import annotations

import re
from dataclasses import dataclass

import pymupdf as fitz  # PyMuPDF

from app.config import get_settings


class PDFError(ValueError):
    """A PDF that can't be used (corrupt, encrypted, empty, not a PDF)."""


@dataclass
class Page:
    number: int          # 1-based, matches what a PDF viewer shows
    text: str


@dataclass
class Chunk:
    page_number: int
    section: str | None
    text: str


_YEAR = re.compile(r"\b(?:FY\s?)?(20\d{2})\b")


def validate_pdf_bytes(data: bytes) -> None:
    if not data:
        raise PDFError("File is empty.")
    if not data[:1024].lstrip().startswith(b"%PDF"):
        raise PDFError("File is not a PDF (missing %PDF header).")
    limit = get_settings().max_upload_mb * 1024 * 1024
    if len(data) > limit:
        raise PDFError(f"File exceeds the {get_settings().max_upload_mb} MB upload limit.")


def clean_text(text: str) -> str:
    text = text.replace("­", "")                 # soft hyphens
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)        # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(data: bytes) -> list[Page]:
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several types for corrupt files
        raise PDFError(f"Could not open PDF: {exc}") from exc
    if doc.needs_pass:
        raise PDFError("PDF is password-protected.")
    pages = [Page(i + 1, clean_text(p.get_text("text"))) for i, p in enumerate(doc)]
    doc.close()
    if not any(p.text for p in pages):
        raise PDFError("No extractable text (the PDF may be scanned images; OCR is not supported).")
    return pages


def _looks_like_heading(line: str) -> bool:
    s = line.strip()
    if not (3 <= len(s) <= 80) or s.endswith((".", ",", ";")):
        return False
    words = s.split()
    if len(words) > 9 or any(ch.isdigit() for ch in s[:2]) and len(words) < 2:
        return False
    return s[0].isupper() and sum(w[0].isupper() for w in words if w[0].isalpha()) >= max(1, len(words) // 2)


def chunk_pages(pages: list[Page], size: int | None = None, overlap: int | None = None) -> list[Chunk]:
    """Word-window chunking that never crosses a page boundary, so every chunk
    maps to exactly one page for citations. The most recent heading seen on the
    page (or carried over from earlier pages) is stored as the section."""
    s = get_settings()
    size = size or s.chunk_size_words
    overlap = overlap if overlap is not None else s.chunk_overlap_words
    if overlap >= size:
        raise ValueError("chunk overlap must be smaller than chunk size")

    chunks: list[Chunk] = []
    section: str | None = None
    for page in pages:
        if not page.text:
            continue
        lines = [l for l in page.text.split("\n") if l.strip()]
        words: list[tuple[str, str | None]] = []
        for line in lines:
            if _looks_like_heading(line):
                section = line.strip()
            words.extend((w, section) for w in line.split())
        start = 0
        while start < len(words):
            window = words[start:start + size]
            chunks.append(Chunk(page.number, window[0][1], " ".join(w for w, _ in window)))
            if start + size >= len(words):
                break
            start += size - overlap
    return chunks


def detect_years(text: str) -> list[str]:
    return sorted({m.group(1) for m in _YEAR.finditer(text)})
