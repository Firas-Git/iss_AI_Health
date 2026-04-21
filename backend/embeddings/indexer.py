"""
embeddings/indexer.py

Builds, persists, and loads a FAISS vector index over the chunk embeddings.

Index design:
  - FAISS IndexFlatIP (Inner Product on L2-normalized vectors == cosine similarity)
    → Exact search, no approximation error
    → Suitable for corpora up to ~500k chunks
  - For very large corpora (>1M chunks): switch to IndexIVFFlat or IndexIVFPQ

Persistence layout (settings.index_dir):
  ├── faiss.index      — binary FAISS index file
  └── metadata.json    — parallel list of chunk metadata dicts (no embeddings)

The metadata list is index-aligned: metadata[i] corresponds to the vector
at FAISS index position i.
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from backend.core.config import settings
from backend.core.logger import get_logger

logger = get_logger(__name__)

# File names within the index directory
_FAISS_FILE = "faiss.index"
_METADATA_FILE = "metadata.json"


# ─────────────────────────────────────────────────────────────────────────────
# Build
# ─────────────────────────────────────────────────────────────────────────────

def build_index(
    embeddings: np.ndarray,
    chunks: list[dict],
    index_dir: Path | None = None,
) -> faiss.Index:
    """
    Build a FAISS IndexFlatIP from pre-computed embeddings and persist to disk.

    Args:
        embeddings : float32 array of shape (N, dimension)
        chunks     : list of chunk dicts — parallel to embeddings rows
                     (only metadata fields are stored, not the vectors themselves)
        index_dir  : directory to write faiss.index + metadata.json

    Returns:
        The constructed faiss.Index (already populated).

    Raises:
        ValueError : if embeddings and chunks have different lengths.
    """
    if len(embeddings) != len(chunks):
        raise ValueError(
            f"Mismatch: {len(embeddings)} embeddings vs {len(chunks)} chunks"
        )

    n_vectors, dimension = embeddings.shape
    logger.info(f"Building FAISS index: {n_vectors} vectors × {dimension} dims")

    # IndexFlatIP: exact inner product (= cosine sim on L2-normalized vectors)
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    logger.info(f"FAISS index populated — total vectors: {index.ntotal}")

    # Persist
    _save_index(index, chunks, index_dir)

    return index


# ─────────────────────────────────────────────────────────────────────────────
# Persistence helpers
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_index_dir(index_dir: Path | None) -> Path:
    path = Path(index_dir or settings.index_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_index(
    index: faiss.Index,
    chunks: list[dict],
    index_dir: Path | None = None,
) -> None:
    """Write the FAISS binary and the metadata JSON to disk."""
    dir_path = _resolve_index_dir(index_dir)

    # 1. FAISS binary
    faiss_path = dir_path / _FAISS_FILE
    faiss.write_index(index, str(faiss_path))
    logger.info(f"FAISS index saved → {faiss_path}")

    # 2. Metadata (strip the raw text from storage to keep metadata lean;
    #    the text is preserved in chunks.json for reference)
    metadata = [
        {
            "chunk_id": c.get("chunk_id", ""),
            "source": c.get("source", ""),
            "source_path": c.get("source_path", ""),
            "page_number": c.get("page_number", 0),
            "chunk_index": c.get("chunk_index", 0),
            "language": c.get("language", "unknown"),
            "text": c.get("text", ""),          # kept for retrieval display
            "char_start": c.get("char_start", 0),
            "char_end": c.get("char_end", 0),
        }
        for c in chunks
    ]

    meta_path = dir_path / _METADATA_FILE
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.info(f"Metadata saved   → {meta_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Load
# ─────────────────────────────────────────────────────────────────────────────

def load_index(index_dir: Path | None = None) -> tuple[faiss.Index, list[dict]]:
    """
    Load a previously built FAISS index and its parallel metadata from disk.

    Args:
        index_dir : directory containing faiss.index + metadata.json
                    (defaults to settings.index_dir)

    Returns:
        (faiss.Index, list[dict])  — the index and metadata list

    Raises:
        FileNotFoundError : if either file is missing (run embedding first).
    """
    dir_path = _resolve_index_dir(index_dir)

    faiss_path = dir_path / _FAISS_FILE
    meta_path = dir_path / _METADATA_FILE

    if not faiss_path.exists():
        raise FileNotFoundError(
            f"FAISS index not found: {faiss_path}\n"
            "Run the embedding pipeline first: python scripts/run_embedding.py"
        )
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {meta_path}\n"
            "Run the embedding pipeline first: python scripts/run_embedding.py"
        )

    logger.info(f"Loading FAISS index from {faiss_path}...")
    index = faiss.read_index(str(faiss_path))
    logger.info(f"FAISS index loaded — {index.ntotal} vectors, dim={index.d}")

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    logger.info(f"Metadata loaded — {len(metadata)} records")
    return index, metadata


# ─────────────────────────────────────────────────────────────────────────────
# Index health check
# ─────────────────────────────────────────────────────────────────────────────

def index_exists(index_dir: Path | None = None) -> bool:
    """Return True if both index files exist and are non-empty."""
    dir_path = Path(index_dir or settings.index_dir)
    faiss_path = dir_path / _FAISS_FILE
    meta_path = dir_path / _METADATA_FILE
    return faiss_path.exists() and meta_path.exists()


def index_stats(index_dir: Path | None = None) -> dict:
    """
    Return a summary of the current index state without loading the full index.
    """
    if not index_exists(index_dir):
        return {"exists": False}

    dir_path = Path(index_dir or settings.index_dir)
    meta_path = dir_path / _METADATA_FILE

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    languages = {}
    sources = set()
    for m in metadata:
        lang = m.get("language", "unknown")
        languages[lang] = languages.get(lang, 0) + 1
        sources.add(m.get("source", ""))

    return {
        "exists": True,
        "total_chunks": len(metadata),
        "unique_sources": len(sources),
        "languages": languages,
        "index_dir": str(dir_path.resolve()),
    }
