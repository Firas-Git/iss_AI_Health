"""
etl/ingestion/pdf_extractor.py

Extracts raw text and structural metadata from PDF regulatory documents.

Strategy:
  - Primary:  PyMuPDF (fitz) — fast, preserves layout blocks and page numbers.
  - Fallback: pdfplumber — better for table-heavy or complex layouts.

Each page is returned as a dict containing:
  - page_number : int
  - text        : str  (raw extracted text)
  - source      : str  (file name, used as document identifier)
"""

from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF

from backend.core.logger import get_logger

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Primary extractor — PyMuPDF
# ─────────────────────────────────────────────────────────────────────────────

def extract_pdf_pymupdf(pdf_path: Path) -> list[dict]:
    """
    Extract text page-by-page using PyMuPDF.

    Returns a list of page records:
        [{"source": str, "page_number": int, "text": str}, ...]
    """
    records: list[dict] = []

    try:
        doc = fitz.open(str(pdf_path))
        logger.info(f"[PyMuPDF] Opened '{pdf_path.name}' — {len(doc)} pages")

        for page_index, page in enumerate(doc, start=1):
            # Extract text with layout preservation (preserves reading order)
            text = page.get_text("text")

            if text.strip():  # Skip blank pages
                records.append({
                    "source": pdf_path.name,
                    "source_path": str(pdf_path),
                    "page_number": page_index,
                    "text": text,
                })

        doc.close()
        logger.info(f"[PyMuPDF] Extracted {len(records)} non-empty pages from '{pdf_path.name}'")

    except Exception as exc:
        logger.error(f"[PyMuPDF] Failed on '{pdf_path}': {exc}")
        # Attempt fallback
        records = extract_pdf_pdfplumber(pdf_path)

    return records


# ─────────────────────────────────────────────────────────────────────────────
# Fallback extractor — pdfplumber
# ─────────────────────────────────────────────────────────────────────────────

def extract_pdf_pdfplumber(pdf_path: Path) -> list[dict]:
    """
    Fallback extractor using pdfplumber.
    Better for PDFs with complex tables or non-standard encoding.
    """
    try:
        import pdfplumber
    except ImportError:
        logger.error("pdfplumber not installed. Run: pip install pdfplumber")
        return []

    records: list[dict] = []

    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            logger.info(f"[pdfplumber] Opened '{pdf_path.name}' — {len(pdf.pages)} pages")

            for page_index, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""

                if text.strip():
                    records.append({
                        "source": pdf_path.name,
                        "source_path": str(pdf_path),
                        "page_number": page_index,
                        "text": text,
                    })

        logger.info(f"[pdfplumber] Extracted {len(records)} pages from '{pdf_path.name}'")

    except Exception as exc:
        logger.error(f"[pdfplumber] Failed on '{pdf_path}': {exc}")

    return records


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def extract_pdf(pdf_path: str | Path, fallback: bool = True) -> list[dict]:
    """
    Main entry point for PDF extraction.

    Args:
        pdf_path : path to the PDF file
        fallback : if True, fall back to pdfplumber on PyMuPDF failure

    Returns:
        List of page records with keys: source, source_path, page_number, text
    """
    path = Path(pdf_path)

    if not path.exists():
        logger.error(f"PDF not found: {path}")
        return []

    if not path.suffix.lower() == ".pdf":
        logger.warning(f"File does not have .pdf extension: {path}")

    return extract_pdf_pymupdf(path)


def extract_all_pdfs(directory: str | Path) -> list[dict]:
    """
    Extract text from all PDF files in a directory.

    Returns a flat list of page records across all documents.
    """
    directory = Path(directory)
    pdf_files = sorted(directory.glob("**/*.pdf"))

    if not pdf_files:
        logger.warning(f"No PDF files found in: {directory}")
        return []

    logger.info(f"Found {len(pdf_files)} PDF file(s) in '{directory}'")

    all_records: list[dict] = []
    for pdf_file in pdf_files:
        records = extract_pdf(pdf_file)
        all_records.extend(records)

    logger.info(f"Total pages extracted from all PDFs: {len(all_records)}")
    return all_records
