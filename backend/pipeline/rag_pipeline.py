"""
pipeline/rag_pipeline.py

End-to-end RAG pipeline: query in → grounded answer out.

  User query (str)
      ↓  [Retriever]        query → embed → FAISS k-NN → top-k chunks
      ↓  [Reranker]         optional cross-encoder re-scoring
      ↓  [LLM Client]       prompt(system + context + query) → answer
      ↓
  RAGResponse

This module is the single entry point called by the FastAPI route.
Both the Retriever and Embedder are loaded once at startup via their
module-level singletons and reused across all requests.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

from backend.core.config import settings
from backend.core.logger import get_logger
from backend.retrieval.retriever import RetrievedChunk, get_retriever
from backend.retrieval.reranker import rerank_if_enabled
from backend.generation.llm_client import generate_response

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Response model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RAGResponse:
    """
    Structured response returned by the RAG pipeline to the API layer.

    Fields:
        answer     : generated answer text with inline citations e.g. [1], [2]
        citations  : structured source list for frontend rendering
        model      : LLM model identifier used for generation
        usage      : token count statistics
        query      : original user query (echoed for logging / UI)
        language   : detected query language
        error      : non-None if any step in the pipeline failed
    """
    answer: str
    citations: list[dict]
    model: str
    usage: dict
    query: str
    language: str
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_rag_pipeline(
    query: str,
    k: int | None = None,
    conversation_history: list[dict] | None = None,
) -> RAGResponse:
    """
    Execute the full RAG pipeline for a single user query.

    Args:
        query                : user query in French or Arabic
        k                    : number of passages to retrieve
                               (defaults to settings.top_k)
        conversation_history : prior conversation turns for multi-turn support
                               Format: [{"role": "user"|"assistant", "content": str}, ...]

    Returns:
        RAGResponse dataclass.
    """
    k = k or settings.top_k
    logger.info(f"RAG pipeline started | query='{query[:80]}' | k={k}")

    # ── 1. Retrieve ───────────────────────────────────────────
    try:
        retriever = get_retriever()
        candidates: list[RetrievedChunk] = retriever.retrieve(query, k=k)
    except Exception as exc:
        logger.error(f"Retrieval failed: {exc}")
        return RAGResponse(
            answer="",
            citations=[],
            model=settings.llm_model,
            usage={},
            query=query,
            language="unknown",
            error=f"Retrieval error: {exc}",
        )

    if not candidates:
        logger.warning("No passages retrieved — returning empty-context response")

    # ── 2. Re-rank (optional) ─────────────────────────────────
    chunks = rerank_if_enabled(query, candidates, top_n=k)

    # ── 3. Generate ───────────────────────────────────────────
    result = generate_response(
        query=query,
        chunks=chunks,
        conversation_history=conversation_history,
    )

    return RAGResponse(
        answer=result["answer"],
        citations=result["citations"],
        model=result["model"],
        usage=result["usage"],
        query=query,
        language=result.get("language", "unknown"),
        error=result.get("error"),
    )
