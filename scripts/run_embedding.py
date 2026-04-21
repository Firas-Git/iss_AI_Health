"""
scripts/run_embedding.py

CLI entry point to trigger the embedding + FAISS indexing pipeline.

Usage:
    # From project root with virtual env active:
    python scripts/run_embedding.py

    # Override directories:
    python scripts/run_embedding.py --processed-dir path/to/processed --index-dir path/to/index

    # Adjust encoding batch size (lower if GPU/RAM limited):
    python scripts/run_embedding.py --batch-size 32

    # Show index stats only (don't re-embed):
    python scripts/run_embedding.py --stats-only
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.pipeline.embed_pipeline import run_embed_pipeline
from backend.embeddings.indexer import index_stats, index_exists
from backend.core.logger import get_logger

logger = get_logger("run_embedding")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed regulatory chunks and build the FAISS index."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Directory containing chunks.json (default: settings.processed_data_dir)",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Directory to write FAISS index files (default: settings.index_dir)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Encoding batch size (default: 64)",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Print index statistics without re-running embedding.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.stats_only:
        if index_exists(args.index_dir):
            stats = index_stats(args.index_dir)
            logger.info("Index statistics:")
            for key, value in stats.items():
                logger.info(f"  {key:20s}: {value}")
        else:
            logger.warning("No index found. Run without --stats-only to build it.")
        return

    stats = run_embed_pipeline(
        processed_dir=args.processed_dir,
        index_dir=args.index_dir,
        batch_size=args.batch_size,
    )

    if stats.get("exists"):
        logger.info("Index is ready for retrieval.")
    else:
        logger.error("Pipeline failed. Check logs above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
