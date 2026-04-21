"""
retrieval/reranker.py

Optional cross-encoder re-ranking stage.

Why re-rank?
  The bi-encoder (SBERT) encodes query and document independently, which is
  fast but loses fine-grained query-document interaction.
  A cross-encoder jointly encodes the (query, passage) pair, capturing
  token-level interactions → higher precision at the cost of latency.

Workflow:
  1. Retriever returns top-k candidate chunks via FAISS (fast bi-encoder)
  2. Reranker re-scores each (query, chunk.text) pair using a cross-encoder
  3. Candidates are re-sorted by the new score
  4. Top-n (≤ k) are forwarded to the generation layer

Model:
  Default: "cross-encoder/ms-marco-MiniLM-L-6-v2"
    → Trained on MS-MARCO passage ranking
    → Fast (6-layer MiniLM) and effective for passage relevance scoring
    → Outputs a raw logit (higher = more relevant)

Controlled by settings.reranking_enabled — set to false to skip this stage.
"""

from __future__ import annotations

from backend.core.config import settings
from backend.core.logger import get_logger
from backend.retrieval.retriever import RetrievedChunk

logger = get_logger(__name__)


class Reranker:
    """
    Cross-encoder re-ranker for the retrieved candidate passages.

    Usage:
        reranker = Reranker()
        reranked = reranker.rerank(query, candidates, top_n=5)
    """

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.reranker_model
        logger.info(f"Loading cross-encoder model: '{self.model_name}'")
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            raise RuntimeError(
                "sentence-transformers not installed.\n"
                "Run: pip install sentence-transformers"
            )
        self._model = CrossEncoder(self.model_name)
        logger.info("Cross-encoder loaded.")

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_n: int | None = None,
    ) -> list[RetrievedChunk]:
        """
        Re-score and re-sort candidate chunks using the cross-encoder.

        Args:
            query      : original user query string
            candidates : list of RetrievedChunk from the bi-encoder retriever
            top_n      : number of top results to return after re-ranking
                         (defaults to all candidates)

        Returns:
            Re-sorted list of RetrievedChunk with updated rank and score fields.
        """
        if not candidates:
            return []

        top_n = top_n or len(candidates)

        # Build (query, passage) pairs for the cross-encoder
        pairs = [(query, chunk.text) for chunk in candidates]

        logger.info(
            f"Re-ranking {len(pairs)} candidates with cross-encoder..."
        )

        # Predict relevance scores — returns a 1-D array of logits
        scores = self._model.predict(pairs)

        # Attach cross-encoder score to each candidate
        scored = list(zip(scores, candidates))

        # Sort descending by cross-encoder score
        scored.sort(key=lambda x: x[0], reverse=True)

        # Rebuild with updated rank and score
        reranked: list[RetrievedChunk] = []
        for new_rank, (new_score, chunk) in enumerate(scored[:top_n]):
            reranked.append(
                RetrievedChunk(
                    rank=new_rank,
                    score=float(new_score),
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    source_path=chunk.source_path,
                    page_number=chunk.page_number,
                    language=chunk.language,
                    text=chunk.text,
                )
            )

        logger.info(
            f"Re-ranking complete — top score: {reranked[0].score:.4f}"
            if reranked else "Re-ranking returned no results."
        )

        return reranked


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton — only instantiated when reranking is enabled
# ─────────────────────────────────────────────────────────────────────────────

_reranker_instance: Reranker | None = None


def get_reranker() -> Reranker:
    """Return the shared Reranker instance, loading the model once."""
    global _reranker_instance
    if _reranker_instance is None:
        _reranker_instance = Reranker()
    return _reranker_instance


# ─────────────────────────────────────────────────────────────────────────────
# Convenience function used by the RAG pipeline
# ─────────────────────────────────────────────────────────────────────────────

def rerank_if_enabled(
    query: str,
    candidates: list[RetrievedChunk],
    top_n: int | None = None,
) -> list[RetrievedChunk]:
    """
    Re-rank candidates only if settings.reranking_enabled is True.
    Otherwise return candidates unchanged.

    This is the function called by the RAG pipeline — it handles
    the feature-flag check so callers don't need to.
    """
    if not settings.reranking_enabled:
        logger.debug("Re-ranking disabled (RERANKING_ENABLED=false)")
        return candidates

    return get_reranker().rerank(query, candidates, top_n=top_n)
