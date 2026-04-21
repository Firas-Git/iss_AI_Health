"""
pipeline/ingest_pipeline.py

Orchestrates the full offline ETL pipeline:

  Raw files (PDF + HTML)
      ↓  [Ingestion]
  Page / document records
      ↓  [Cleaning]
  Cleaned, language-tagged records
      ↓  [Chunking]
  Annotated chunks
      ↓  [Persistence]
  JSON file in processed/

This module produces the chunk corpus that Step 3 (embedding + indexing)
will consume. Run it via: python scripts/run_ingestion.py
"""

import json
from pathlib import Path

from backend.core.config import settings
from backend.core.logger import get_logger
from backend.etl.ingestion.pdf_extractor import extract_all_pdfs
from backend.etl.ingestion.html_extractor import extract_all_html
from backend.etl.cleaning.text_cleaner import clean_records
from backend.etl.chunking.chunker import chunk_all_records

logger = get_logger(__name__)

# Output filename for the serialized chunk corpus
_CHUNKS_OUTPUT_FILE = "chunks.json"


def run_ingestion_pipeline(
    raw_dir: Path | None = None,
    output_dir: Path | None = None,
) -> list[dict]:
    """
    Execute the full ETL pipeline.

    Args:
        raw_dir    : directory containing raw PDF/HTML files
                     (defaults to settings.raw_data_dir)
        output_dir : directory to write chunks.json
                     (defaults to settings.processed_data_dir)

    Returns:
        List of all chunk dicts (also persisted to disk as JSON).
    """
    raw_dir = raw_dir or settings.raw_data_dir
    output_dir = output_dir or settings.processed_data_dir

    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Starting ETL ingestion pipeline")
    logger.info(f"  Source directory : {raw_dir}")
    logger.info(f"  Output directory : {output_dir}")
    logger.info("=" * 60)

    # ── Step 1: Ingestion ─────────────────────────────────────
    logger.info("[1/4] Extracting PDFs...")
    pdf_records = extract_all_pdfs(raw_dir)

    logger.info("[1/4] Extracting HTML files...")
    html_records = extract_all_html(raw_dir)

    all_records = pdf_records + html_records
    logger.info(f"[1/4] Total raw records: {len(all_records)}")

    if not all_records:
        logger.warning(
            "No documents found. Place PDF or HTML files in: "
            f"{raw_dir.resolve()}"
        )
        return []

    # ── Step 2: Cleaning ──────────────────────────────────────
    logger.info("[2/4] Cleaning and normalizing text...")
    cleaned_records = clean_records(all_records)
    logger.info(f"[2/4] Records after cleaning: {len(cleaned_records)}")

    # ── Step 3: Chunking ──────────────────────────────────────
    logger.info("[3/4] Chunking documents...")
    chunks = chunk_all_records(cleaned_records)
    logger.info(f"[3/4] Total chunks produced: {len(chunks)}")

    # ── Step 4: Persistence ───────────────────────────────────
    output_path = output_dir / _CHUNKS_OUTPUT_FILE
    logger.info(f"[4/4] Saving chunks to {output_path}...")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    logger.info("=" * 60)
    logger.info(f"Pipeline complete. {len(chunks)} chunks saved to {output_path}")
    logger.info("=" * 60)

    return chunks


def load_chunks(processed_dir: Path | None = None) -> list[dict]:
    """
    Load previously persisted chunks from disk.

    Used by the embedding pipeline (Step 3) to avoid re-running ETL.

    Args:
        processed_dir : path containing chunks.json
                        (defaults to settings.processed_data_dir)

    Returns:
        List of chunk dicts, or empty list if file not found.
    """
    processed_dir = Path(processed_dir or settings.processed_data_dir)
    chunks_path = processed_dir / _CHUNKS_OUTPUT_FILE

    if not chunks_path.exists():
        logger.warning(
            f"Chunks file not found: {chunks_path}. "
            "Run the ingestion pipeline first."
        )
        return []

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    logger.info(f"Loaded {len(chunks)} chunks from {chunks_path}")
    return chunks
