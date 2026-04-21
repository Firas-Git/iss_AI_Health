"""
retrieval/retriever.py

Handles the online retrieval half of the RAG pipeline:

  User query (str)
      ↓  embed_single()         → query vector (1 × dim)
      ↓  faiss_index.search()   → top-k (distances, indices)
      ↓  metadata lookup        → list[RetrievedChunk]

A RetrievedChunk is a plain dataclass carrying everything the generation
layer needs: the passage text, its similarity score, and full citation
metadata (source file, page number, language, chunk id).

The Retriever is designed as a class so the heavy objects (FAISS index,
metadata list, embedder) are loaded once at startup and reused across
all incoming requests.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import faiss
import numpy as np

from backend.core.config import settings
from backend.core.logger import get_logger
from backend.embeddings.embedder import Embedder, get_embedder
from backend.embeddings.indexer import load_index

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    """
    A single passage returned by the retrieval layer.

    Fields:
        rank        : position in the result list (0 = most relevant)
        score       : cosine similarity score in [-1, 1] (higher = more relevant)
        chunk_id    : unique identifier of the chunk (source_pN_cM)
        source      : original document filename
        source_path : absolute path or URL of the source document
        page_number : page of origin within the source document
        language    : "fr" | "ar" | "unknown"
        text        : the passage text (used in the LLM prompt)
    """
    rank: int
    score: float
    chunk_id: str
    source: str
    source_path: str
    page_number: int
    language: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    def citation_label(self) -> str:
        """
        Human-readable citation string for prompt injection and UI display.
        e.g. "[1] code_travail.pdf — page 12"
        """
        return f"[{self.rank + 1}] {self.source} — page {self.page_number}"


# ─────────────────────────────────────────────────────────────────────────────
# Retriever
# ─────────────────────────────────────────────────────────────────────────────

class Retriever:
    """
    Stateful retriever that holds the FAISS index and metadata in memory.

    Typical usage (inside FastAPI lifespan or pipeline):
        retriever = Retriever()           # loads index + embedder
        results = retriever.retrieve("accidents du travail déclaration", k=5)
    """

    def __init__(
        self,
        index_dir=None,
        embedder: Embedder | None = None,
    ) -> None:
        """
        Load the FAISS index, metadata, and embedding model.

        Args:
            index_dir : path to the directory containing faiss.index + metadata.json.
                        Defaults to settings.index_dir.
            embedder  : optional pre-loaded Embedder instance (avoids double-loading
                        the model when the embedder is already in memory).
        """
        logger.info("Initializing Retriever...")

        self._index: faiss.Index
        self._metadata: list[dict]
        self._index, self._metadata = load_index(index_dir)

        self._embedder: Embedder = embedder or get_embedder()

        logger.info(
            f"Retriever ready — {self._index.ntotal} vectors, "
            f"dim={self._index.d}"
        )

    # ── Public API ────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """
        Retrieve the top-k most relevant chunks for a natural language query.

        Args:
            query     : user query in French or Arabic (or mixed)
            k         : number of results to return (default: settings.top_k)
            min_score : discard results with cosine similarity below this threshold

        Returns:
            List of RetrievedChunk ordered by descending similarity score.
        """
        k = k or settings.top_k

        if not query.strip():
            logger.warning("retrieve() called with empty query")
            return []

        # 1. Embed the query (L2-normalized → inner product == cosine sim)
        query_vector = self._embedder.embed_single(query)   # shape (1, dim)

        # 2. FAISS search — returns distances and index positions
        distances, indices = self._index.search(query_vector, k)
        # distances shape: (1, k), indices shape: (1, k)

        # 3. Hydrate results with metadata
        results: list[RetrievedChunk] = []

        for rank, (score, idx) in enumerate(zip(distances[0], indices[0])):
            if idx == -1:
                # FAISS returns -1 for unfilled slots when k > index.ntotal
                continue

            score = float(score)

            if score < min_score:
                logger.debug(f"Skipping chunk {idx} — score {score:.4f} < min_score {min_score}")
                continue

            meta = self._metadata[idx]
            results.append(
                RetrievedChunk(
                    rank=rank,
                    score=score,
                    chunk_id=meta.get("chunk_id", f"chunk_{idx}"),
                    source=meta.get("source", "unknown"),
                    source_path=meta.get("source_path", ""),
                    page_number=meta.get("page_number", 0),
                    language=meta.get("language", "unknown"),
                    text=meta.get("text", ""),
                )
            )

        logger.info(
            f"Query: '{query[:60]}...' → {len(results)} chunks retrieved "
            f"(top score: {results[0].score:.4f})" if results else
            f"Query: '{query[:60]}' → 0 chunks retrieved"
        )

        return results

    def retrieve_dicts(
        self,
        query: str,
        k: int | None = None,
        min_score: float = 0.0,
    ) -> list[dict]:
        """
        Convenience wrapper that returns plain dicts instead of dataclasses.
        Used by the FastAPI response serializer.
        """
        return [c.to_dict() for c in self.retrieve(query, k, min_score)]


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton
# ─────────────────────────────────────────────────────────────────────────────

_retriever_instance: Retriever | None = None


def get_retriever() -> Retriever:
    """
    Return the shared Retriever instance, creating it on first call.
    Subsequent calls return the cached instance (index stays in memory).
    """
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = Retriever()
    return _retriever_instance
