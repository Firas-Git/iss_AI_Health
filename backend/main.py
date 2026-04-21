"""
backend/main.py

FastAPI application entry point.

Startup sequence (lifespan):
  1. Verify FAISS index exists on disk
  2. Pre-load the Retriever (loads FAISS index + embedding model into RAM)
     so the first request is not slow
  3. Start accepting requests

Shutdown sequence:
  - Resources released automatically (Python GC)

Run:
    uvicorn backend.main:app --reload --port 8000
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.core.config import settings
from backend.core.logger import get_logger
from backend.api.middleware import RequestLoggingMiddleware, register_exception_handlers
from backend.api.routes import chat as chat_router
from backend.embeddings.indexer import index_exists, index_stats

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Lifespan — startup / shutdown
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Code before `yield` runs at startup; code after `yield` runs at shutdown.
    Pre-loads heavy objects so they are ready before the first request arrives.
    """
    logger.info("=" * 60)
    logger.info("OHS Regulatory Chatbot API — starting up")
    logger.info(f"  LLM provider     : {settings.llm_provider}")
    logger.info(f"  LLM model        : {settings.llm_model}")
    logger.info(f"  Embedding model  : {settings.embedding_model}")
    logger.info(f"  Top-k retrieval  : {settings.top_k}")
    logger.info(f"  Re-ranking       : {settings.reranking_enabled}")

    # ── Check index ───────────────────────────────────────────
    if index_exists():
        stats = index_stats()
        logger.info(
            f"  FAISS index      : {stats['total_chunks']} chunks "
            f"| {stats['unique_sources']} sources "
            f"| {stats['languages']}"
        )
        # Pre-warm: load retriever (index + embedding model) into memory now
        logger.info("  Pre-loading retriever...")
        from backend.retrieval.retriever import get_retriever
        get_retriever()
        logger.info("  Retriever ready.")
    else:
        logger.warning(
            "  FAISS index NOT FOUND. "
            "/chat will return errors until the embedding pipeline is run:\n"
            "    python scripts/run_ingestion.py\n"
            "    python scripts/run_embedding.py"
        )

    logger.info("=" * 60)
    logger.info("API ready — http://127.0.0.1:8000/docs")

    yield  # ← application runs here

    logger.info("OHS Regulatory Chatbot API — shutting down")


# ─────────────────────────────────────────────────────────────────────────────
# Application
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="OHS Regulatory Chatbot API",
    description=(
        "Intelligent bilingual (French/Arabic) RAG chatbot for occupational "
        "health and safety regulatory monitoring — Société Tunisienne de "
        "Médecine du Travail (STMT)."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


# ─────────────────────────────────────────────────────────────────────────────
# Middleware
# ─────────────────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(RequestLoggingMiddleware)

register_exception_handlers(app)


# ─────────────────────────────────────────────────────────────────────────────
# Routers
# ─────────────────────────────────────────────────────────────────────────────

app.include_router(chat_router.router)


# ─────────────────────────────────────────────────────────────────────────────
# Root routes
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", tags=["health"])
async def root():
    """Health check — confirms the API is running."""
    return {
        "status": "ok",
        "service": "OHS Regulatory Chatbot API",
        "version": "1.0.0",
        "docs": "/docs",
    }


@app.get("/status", tags=["health"])
async def status():
    """Return FAISS index statistics and system configuration."""
    idx_stats = index_stats() if index_exists() else {"exists": False}
    return {
        "index": idx_stats,
        "config": {
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "top_k": settings.top_k,
            "reranking_enabled": settings.reranking_enabled,
        },
    }
