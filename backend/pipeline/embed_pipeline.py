"""
pipeline/embed_pipeline.py

Orchestrates the offline embedding + indexing pipeline:

  chunks.json  (from ingest_pipeline)
      ↓  [Embedder]
  float32 embeddings matrix  (N × dim)
      ↓  [Indexer]
  faiss.index + metadata.json  (in settings.index_dir)

Run via: python scripts/run_embedding.py
"""

from pathlib import Path

from backend.core.config import settings
from backend.core.logger import get_logger
from backend.embeddings.embedder import Embedder
from backend.embeddings.indexer import build_index, index_stats
from backend.pipeline.ingest_pipeline import load_chunks

logger = get_logger(__name__)


def run_embed_pipeline(
    processed_dir: Path | None = None,
    index_dir: Path | None = None,
    batch_size: int = 64,
) -> dict:
    """
    Load chunks, embed them, build and persist the FAISS index.

    Args:
        processed_dir : directory containing chunks.json
        index_dir     : directory to write faiss.index + metadata.json
        batch_size    : sentences per encoding batch

    Returns:
        Index statistics dict (from indexer.index_stats).
    """
    processed_dir = Path(processed_dir or settings.processed_data_dir)
    index_dir = Path(index_dir or settings.index_dir)

    logger.info("=" * 60)
    logger.info("Starting Embedding + Indexing pipeline")
    logger.info(f"  Chunks source : {processed_dir}")
    logger.info(f"  Index output  : {index_dir}")
    logger.info("=" * 60)

    # ── Step 1: Load chunks ───────────────────────────────────
    logger.info("[1/3] Loading chunks from disk...")
    chunks = load_chunks(processed_dir)

    if not chunks:
        logger.error(
            "No chunks found. Run the ingestion pipeline first:\n"
            "  python scripts/run_ingestion.py"
        )
        return {"exists": False, "error": "no chunks found"}

    logger.info(f"[1/3] Loaded {len(chunks)} chunks")

    # ── Step 2: Generate embeddings ───────────────────────────
    logger.info("[2/3] Generating embeddings...")
    embedder = Embedder()
    embeddings = embedder.embed_chunks(chunks, batch_size=batch_size)
    logger.info(f"[2/3] Embeddings shape: {embeddings.shape}")

    # ── Step 3: Build + persist FAISS index ───────────────────
    logger.info("[3/3] Building and persisting FAISS index...")
    build_index(embeddings, chunks, index_dir=index_dir)

    stats = index_stats(index_dir)
    logger.info("=" * 60)
    logger.info("Embedding pipeline complete.")
    logger.info(f"  Total chunks indexed : {stats.get('total_chunks')}")
    logger.info(f"  Unique sources       : {stats.get('unique_sources')}")
    logger.info(f"  Language breakdown   : {stats.get('languages')}")
    logger.info("=" * 60)

    return stats
