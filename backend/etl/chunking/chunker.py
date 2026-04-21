"""
etl/chunking/chunker.py

Splits cleaned document text into overlapping semantic chunks suitable for
embedding and retrieval.

Strategy — Sliding Window with Sentence Boundary Respect:
  - Split text into sentences first (regex-based, Arabic + French aware)
  - Accumulate sentences into a chunk until chunk_size is reached
  - Slide forward by (chunk_size - overlap) characters
  - Each chunk inherits all metadata from its parent record plus its own
    positional metadata (chunk_index, char_start, char_end)

Output chunk schema:
  {
      "chunk_id"    : str   — unique identifier: "{source}_p{page}_c{idx}"
      "source"      : str   — original filename / URL
      "source_path" : str   — absolute path (PDF) or URL
      "page_number" : int   — page of origin (PDF) or 0 (HTML)
      "chunk_index" : int   — position of chunk within the document page
      "language"    : str   — "fr" | "ar" | "unknown"
      "text"        : str   — chunk text content
      "char_start"  : int   — start character offset within page text
      "char_end"    : int   — end character offset within page text
      "metadata"    : dict  — any additional fields passed in the record
  }
"""

import re
from typing import Any

from backend.core.config import settings
from backend.core.logger import get_logger

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Sentence splitter — bilingual (French + Arabic)
# ─────────────────────────────────────────────────────────────────────────────

# Sentence boundary: period/ellipsis/Arabic sentence end followed by whitespace
_SENTENCE_BOUNDARY = re.compile(
    r"(?<=[.!?؟…])\s+"   # After Latin/Arabic sentence-ending punctuation
    r"|(?<=\n)\s*\n",     # Or double newline (paragraph break)
    re.UNICODE,
)


def _split_sentences(text: str) -> list[str]:
    """
    Split text into sentence-level units.
    Falls back to newline splitting for texts without punctuation.
    """
    sentences = _SENTENCE_BOUNDARY.split(text)
    # Remove empty strings produced by the split
    return [s.strip() for s in sentences if s.strip()]


# ─────────────────────────────────────────────────────────────────────────────
# Core chunking logic
# ─────────────────────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> list[dict]:
    """
    Split a single text string into overlapping chunks.

    Args:
        text          : cleaned text to chunk
        chunk_size    : max characters per chunk (default from settings)
        chunk_overlap : overlap in characters between consecutive chunks

    Returns:
        List of {"text": str, "char_start": int, "char_end": int}
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    if not text.strip():
        return []

    sentences = _split_sentences(text)
    chunks: list[dict] = []

    current_sentences: list[str] = []
    current_length: int = 0
    char_cursor: int = 0

    for sentence in sentences:
        sentence_len = len(sentence)

        # If adding this sentence would exceed chunk_size AND we already
        # have content, flush the current chunk first
        if current_length + sentence_len > chunk_size and current_sentences:
            chunk_text_str = " ".join(current_sentences)
            char_start = text.find(current_sentences[0], char_cursor)
            char_end = char_start + len(chunk_text_str)

            chunks.append({
                "text": chunk_text_str,
                "char_start": max(char_start, 0),
                "char_end": char_end,
            })

            # Slide: remove sentences from the front until we are within overlap
            while current_sentences and current_length > chunk_overlap:
                removed = current_sentences.pop(0)
                current_length -= len(removed) + 1  # +1 for the space
                char_cursor = text.find(
                    current_sentences[0], char_cursor
                ) if current_sentences else char_end

        current_sentences.append(sentence)
        current_length += sentence_len + 1  # +1 for space separator

    # Flush the last remaining chunk
    if current_sentences:
        chunk_text_str = " ".join(current_sentences)
        char_start = text.find(current_sentences[0], char_cursor)
        char_end = char_start + len(chunk_text_str)

        chunks.append({
            "text": chunk_text_str,
            "char_start": max(char_start, 0),
            "char_end": char_end,
        })

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Record-level chunker
# ─────────────────────────────────────────────────────────────────────────────

def chunk_record(record: dict) -> list[dict]:
    """
    Chunk a single cleaned record (from text_cleaner) and attach metadata.

    Args:
        record : dict with keys: source, page_number, text, language, ...

    Returns:
        List of fully annotated chunk dicts.
    """
    source = record.get("source", "unknown")
    page_number = record.get("page_number", 0)
    language = record.get("language", "unknown")
    text = record.get("text", "")

    raw_chunks = chunk_text(text)
    annotated: list[dict] = []

    # Collect any extra metadata fields to preserve
    extra_metadata = {
        k: v for k, v in record.items()
        if k not in {"text", "source", "page_number", "language", "source_path"}
    }

    for idx, raw_chunk in enumerate(raw_chunks):
        chunk_id = f"{source}_p{page_number}_c{idx}"

        annotated.append({
            "chunk_id": chunk_id,
            "source": source,
            "source_path": record.get("source_path", ""),
            "page_number": page_number,
            "chunk_index": idx,
            "language": language,
            "text": raw_chunk["text"],
            "char_start": raw_chunk["char_start"],
            "char_end": raw_chunk["char_end"],
            "metadata": extra_metadata,
        })

    return annotated


# ─────────────────────────────────────────────────────────────────────────────
# Batch chunking
# ─────────────────────────────────────────────────────────────────────────────

def chunk_all_records(records: list[dict]) -> list[dict]:
    """
    Chunk a list of cleaned records.

    Args:
        records : output from text_cleaner.clean_records()

    Returns:
        Flat list of all chunk dicts across all records.
    """
    all_chunks: list[dict] = []

    for record in records:
        chunks = chunk_record(record)
        all_chunks.extend(chunks)

    logger.info(
        f"Chunking complete: {len(all_chunks)} chunks from {len(records)} records"
    )
    return all_chunks
