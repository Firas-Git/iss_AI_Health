"""
embeddings/embedder.py

Encodes text chunks into dense vector representations using a multilingual
sentence-transformer model.

Model choice:
  - Default: "paraphrase-multilingual-mpnet-base-v2"
      → 768-dim, trained on 50+ languages including French and Arabic
      → Strong semantic similarity for cross-lingual retrieval
  - Alternative: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
      → 384-dim, faster, lower memory — good for constrained environments

The same model MUST be used at index time AND at query time so that
query vectors and document vectors live in the same vector space.
"""

from __future__ import annotations

import numpy as np

from backend.core.config import settings
from backend.core.logger import get_logger

logger = get_logger(__name__)


class Embedder:
    """
    Wrapper around SentenceTransformer that provides batch encoding
    with progress reporting and consistent output shape.
    """

    def __init__(self, model_name: str | None = None) -> None:
        """
        Load the sentence-transformer model.

        Args:
            model_name : HuggingFace model identifier.
                         Defaults to settings.embedding_model.
        """
        self.model_name = model_name or settings.embedding_model
        logger.info(f"Loading embedding model: '{self.model_name}'")

        # Lazy import — keeps the server boot fast when sentence_transformers
        # / torch are still being installed. The model loads on first use.
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise RuntimeError(
                "sentence-transformers not installed.\n"
                "Run: pip install sentence-transformers"
            )

        self._model = SentenceTransformer(self.model_name)
        logger.info(
            f"Model loaded — embedding dimension: {self._model.get_sentence_embedding_dimension()}"
        )

    @property
    def dimension(self) -> int:
        """Return the output embedding dimension."""
        return self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """
        Encode a list of text strings into an embedding matrix.

        Args:
            texts      : list of text strings to encode
            batch_size : number of texts processed per forward pass

        Returns:
            np.ndarray of shape (N, dimension), dtype float32
        """
        if not texts:
            logger.warning("embed() called with empty text list")
            return np.empty((0, self.dimension), dtype=np.float32)

        logger.info(f"Encoding {len(texts)} texts (batch_size={batch_size})...")

        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,   # L2-normalize → cosine sim == dot product
        )

        logger.info(f"Encoding complete — shape: {embeddings.shape}")
        return embeddings.astype(np.float32)

    def embed_single(self, text: str) -> np.ndarray:
        """
        Encode a single text string.

        Args:
            text : query or document string

        Returns:
            np.ndarray of shape (1, dimension), dtype float32
        """
        return self.embed([text])

    def embed_chunks(self, chunks: list[dict], batch_size: int = 64) -> np.ndarray:
        """
        Extract the "text" field from a list of chunk dicts and encode them.

        Args:
            chunks     : list of chunk dicts (from chunker.py)
            batch_size : encoding batch size

        Returns:
            np.ndarray of shape (N, dimension), dtype float32
        """
        texts = [chunk["text"] for chunk in chunks]
        return self.embed(texts, batch_size=batch_size)


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton — lazy-loaded on first use
# ─────────────────────────────────────────────────────────────────────────────

_embedder_instance: Embedder | None = None


def get_embedder() -> Embedder:
    """
    Return the shared Embedder instance, creating it on first call.
    Use this in the retrieval pipeline to avoid reloading the model.
    """
    global _embedder_instance
    if _embedder_instance is None:
        _embedder_instance = Embedder()
    return _embedder_instance
