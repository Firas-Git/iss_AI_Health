"""
etl/cleaning/text_cleaner.py

Cleans and normalizes raw extracted text for Arabic and French regulatory documents.

Pipeline (in order):
  1. Unicode normalization (NFC)
  2. Remove control characters and non-printable bytes
  3. Strip page headers/footers patterns (page numbers, watermarks)
  4. Arabic-specific: normalize Hamza variants, remove Tashkeel (diacritics)
  5. French-specific: preserve accented characters, fix common OCR artefacts
  6. Collapse excessive whitespace and blank lines
  7. Detect dominant language of the cleaned text
"""

import re
import unicodedata
from typing import Optional

from langdetect import detect, LangDetectException

from backend.core.logger import get_logger

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Arabic normalization helpers
# ─────────────────────────────────────────────────────────────────────────────

# Arabic Tashkeel (diacritical marks) Unicode range
_ARABIC_DIACRITICS = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4"
    r"\u06E7\u06E8\u06EA-\u06ED]"
)

# Map variant Hamza/Alef forms to their canonical form
_ARABIC_NORMALIZE_MAP = str.maketrans({
    "\u0622": "\u0627",  # Alef with Madda  → Alef
    "\u0623": "\u0627",  # Alef with Hamza above → Alef
    "\u0625": "\u0627",  # Alef with Hamza below → Alef
    "\u0671": "\u0627",  # Alef Wasla → Alef
    "\u0629": "\u0647",  # Ta Marbuta → Ha
    "\u0649": "\u064A",  # Alef Maqsura → Ya
})


def _normalize_arabic(text: str) -> str:
    """Remove diacritics and normalize Hamza/Alef variants."""
    text = _ARABIC_DIACRITICS.sub("", text)
    text = text.translate(_ARABIC_NORMALIZE_MAP)
    return text


# ─────────────────────────────────────────────────────────────────────────────
# General cleaning helpers
# ─────────────────────────────────────────────────────────────────────────────

# Patterns typical of PDF header/footer noise
_PAGE_NUMBER_PATTERN = re.compile(
    r"(?im)^\s*[-–—]?\s*page\s*\d+\s*[-–—]?\s*$"
    r"|^\s*\d+\s*$"                         # standalone page numbers
    r"|journal officiel.*?n°.*?\d{4}"       # JORT header fragment (fr)
    r"|الرائد الرسمي.*?عدد",               # JORT header fragment (ar)
    re.IGNORECASE | re.UNICODE,
)

# Repeated separator characters used as visual dividers in PDFs
_SEPARATOR_PATTERN = re.compile(r"[-=_*]{4,}")

# Collapse 3+ consecutive newlines to 2
_MULTI_NEWLINE = re.compile(r"\n{3,}")

# Collapse multiple spaces/tabs to a single space
_MULTI_SPACE = re.compile(r"[ \t]{2,}")

# Non-printable / control characters (excluding \n, \t)
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]")


def _remove_control_chars(text: str) -> str:
    return _CONTROL_CHARS.sub("", text)


def _strip_page_noise(text: str) -> str:
    text = _PAGE_NUMBER_PATTERN.sub("", text)
    text = _SEPARATOR_PATTERN.sub("", text)
    return text


def _collapse_whitespace(text: str) -> str:
    text = _MULTI_SPACE.sub(" ", text)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Language detection
# ─────────────────────────────────────────────────────────────────────────────

def detect_language(text: str) -> str:
    """
    Detect the dominant language of a text snippet.

    Returns ISO 639-1 code: "fr", "ar", or "unknown".
    Uses the first 500 characters for speed.
    """
    sample = text[:500].strip()
    if not sample:
        return "unknown"

    try:
        lang = detect(sample)
        # langdetect may return sub-codes (e.g. "ar-Arab"); normalize
        return lang.split("-")[0]
    except LangDetectException:
        return "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# Main cleaning function
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> dict:
    """
    Full cleaning pipeline for a single raw text string.

    Args:
        text : raw text extracted from PDF or HTML

    Returns:
        {
            "text"     : str   — cleaned, normalized text
            "language" : str   — detected language code ("fr" | "ar" | "unknown")
        }
    """
    if not text or not text.strip():
        return {"text": "", "language": "unknown"}

    # Step 1: Unicode NFC normalization
    text = unicodedata.normalize("NFC", text)

    # Step 2: Remove control characters
    text = _remove_control_chars(text)

    # Step 3: Strip page header/footer noise
    text = _strip_page_noise(text)

    # Step 4: Arabic normalization (safe to apply — only affects Arabic codepoints)
    text = _normalize_arabic(text)

    # Step 5: Collapse whitespace
    text = _collapse_whitespace(text)

    # Step 6: Detect language
    language = detect_language(text)

    return {"text": text, "language": language}


# ─────────────────────────────────────────────────────────────────────────────
# Batch cleaning
# ─────────────────────────────────────────────────────────────────────────────

def clean_records(records: list[dict]) -> list[dict]:
    """
    Apply clean_text() to a list of page/document records produced by extractors.

    Each record must contain a "text" key.
    The function adds "cleaned_text" and "language" keys to each record.
    Records with empty cleaned text are discarded.

    Args:
        records : list of dicts from pdf_extractor or html_extractor

    Returns:
        Filtered list with "cleaned_text" and "language" added.
    """
    cleaned: list[dict] = []

    for record in records:
        raw_text = record.get("text", "")
        result = clean_text(raw_text)

        if not result["text"]:
            logger.debug(f"Skipping empty record from '{record.get('source', '?')}'")
            continue

        cleaned_record = {
            **record,
            "text": result["text"],          # overwrite raw with cleaned
            "language": result["language"],
        }
        cleaned.append(cleaned_record)

    logger.info(
        f"Cleaning complete: {len(cleaned)}/{len(records)} records retained"
    )
    return cleaned
