"""
scripts/run_ingestion.py

CLI entry point to trigger the ETL ingestion pipeline.

Usage:
    # From project root with virtual env active:
    python scripts/run_ingestion.py

    # Override source and output directories:
    python scripts/run_ingestion.py --raw-dir path/to/raw --output-dir path/to/out

    # Dry-run: show stats without saving
    python scripts/run_ingestion.py --dry-run
"""

import argparse
import sys
from pathlib import Path

# Ensure the project root is on PYTHONPATH when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.pipeline.ingest_pipeline import run_ingestion_pipeline
from backend.core.logger import get_logger

logger = get_logger("run_ingestion")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the OHS Regulatory Chatbot ETL ingestion pipeline."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Directory containing raw PDF and HTML files. "
             "Defaults to settings.raw_data_dir (backend/data/raw).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write chunks.json. "
             "Defaults to settings.processed_data_dir (backend/data/processed).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the pipeline but do not write output to disk.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("Launching ingestion pipeline...")

    chunks = run_ingestion_pipeline(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir if not args.dry_run else None,
    )

    if args.dry_run:
        logger.info(f"[Dry-run] Pipeline produced {len(chunks)} chunks (not saved).")
    else:
        logger.info(f"Done. {len(chunks)} chunks ready for embedding.")

    # Print a sample chunk to verify output
    if chunks:
        sample = chunks[0]
        logger.info("─── Sample chunk ───────────────────────────────────")
        logger.info(f"  chunk_id   : {sample['chunk_id']}")
        logger.info(f"  source     : {sample['source']}")
        logger.info(f"  page       : {sample['page_number']}")
        logger.info(f"  language   : {sample['language']}")
        logger.info(f"  text[:120] : {sample['text'][:120]!r}")
        logger.info("────────────────────────────────────────────────────")


if __name__ == "__main__":
    main()
