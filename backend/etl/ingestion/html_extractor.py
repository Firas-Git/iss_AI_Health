"""
etl/ingestion/html_extractor.py

Extracts text content from HTML regulatory documents and web pages.

Supports:
  - Local HTML files
  - Remote URLs (optional — pass fetch=True)

Each document returns a single record with:
  - source       : filename or URL
  - text         : cleaned body text (tags stripped)
  - title        : <title> tag content if present
  - language     : lang attribute from <html> if present
"""

from pathlib import Path
from typing import Optional

import requests
from bs4 import BeautifulSoup

from backend.core.logger import get_logger

logger = get_logger(__name__)

# Tags whose content should be entirely discarded (navigation, scripts, etc.)
_NOISE_TAGS = [
    "script", "style", "noscript", "header", "footer",
    "nav", "aside", "form", "button", "iframe",
]

# Request headers to mimic a browser (avoids simple bot-blocking)
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; OHS-Regulatory-Bot/1.0; "
        "+https://stmt.tn/chatbot)"
    )
}


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_html(html_content: str, source: str) -> dict:
    """
    Parse raw HTML string into a structured record.

    Strips noise tags, extracts visible text, preserves title and language.
    """
    soup = BeautifulSoup(html_content, "lxml")

    # Remove noise tags in-place
    for tag in _NOISE_TAGS:
        for element in soup.find_all(tag):
            element.decompose()

    # Extract metadata
    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else ""

    html_tag = soup.find("html")
    language = html_tag.get("lang", "") if html_tag else ""

    # Extract body text; fall back to full document if no <body>
    body = soup.find("body") or soup
    text = body.get_text(separator="\n", strip=True)

    return {
        "source": source,
        "title": title,
        "language": language,
        "text": text,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Local file extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_html_file(html_path: str | Path) -> Optional[dict]:
    """
    Extract text from a local HTML file.

    Returns:
        A record dict or None on failure.
    """
    path = Path(html_path)

    if not path.exists():
        logger.error(f"HTML file not found: {path}")
        return None

    try:
        # Try UTF-8 first; fall back to Latin-1 (common in older JORT PDFs converted to HTML)
        try:
            html_content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            html_content = path.read_text(encoding="latin-1")

        record = _parse_html(html_content, source=path.name)
        logger.info(f"[HTML] Extracted '{path.name}' — {len(record['text'])} chars")
        return record

    except Exception as exc:
        logger.error(f"[HTML] Failed on '{path}': {exc}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Remote URL extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_html_url(url: str, timeout: int = 15) -> Optional[dict]:
    """
    Fetch and extract text from a remote HTML URL.

    Args:
        url     : target URL
        timeout : request timeout in seconds

    Returns:
        A record dict or None on failure.
    """
    try:
        response = requests.get(url, headers=_HEADERS, timeout=timeout)
        response.raise_for_status()

        # Honour server-declared encoding; default to UTF-8
        response.encoding = response.apparent_encoding or "utf-8"
        html_content = response.text

        record = _parse_html(html_content, source=url)
        logger.info(f"[HTML] Fetched '{url}' — {len(record['text'])} chars")
        return record

    except requests.RequestException as exc:
        logger.error(f"[HTML] Network error fetching '{url}': {exc}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Batch extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_all_html(directory: str | Path) -> list[dict]:
    """
    Extract text from all .html / .htm files in a directory.

    Returns a list of record dicts.
    """
    directory = Path(directory)
    html_files = sorted(
        list(directory.glob("**/*.html")) + list(directory.glob("**/*.htm"))
    )

    if not html_files:
        logger.warning(f"No HTML files found in: {directory}")
        return []

    logger.info(f"Found {len(html_files)} HTML file(s) in '{directory}'")

    records: list[dict] = []
    for html_file in html_files:
        record = extract_html_file(html_file)
        if record:
            records.append(record)

    logger.info(f"Total HTML documents extracted: {len(records)}")
    return records
