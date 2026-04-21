"""
core/config.py
Centralized configuration loaded from .env via Pydantic BaseSettings.
Import `settings` wherever configuration values are needed.
"""

from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── LLM ──────────────────────────────────────────────────
    openai_api_key: str = ""
    mistral_api_key: str = ""
    groq_api_key: str = ""
    llm_provider: str = "openai"        # "openai" | "mistral" | "groq"
    llm_model: str = "gpt-4o"

    # ── Embedding ─────────────────────────────────────────────
    embedding_model: str = "paraphrase-multilingual-mpnet-base-v2"
    embedding_dimension: int = 768

    # ── Retrieval ─────────────────────────────────────────────
    top_k: int = 7
    reranking_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ── Chunking ──────────────────────────────────────────────
    chunk_size: int = 512           # max tokens/characters per chunk
    chunk_overlap: int = 64         # overlap between consecutive chunks

    # ── Paths ─────────────────────────────────────────────────
    raw_data_dir: Path = Path("backend/data/raw")
    processed_data_dir: Path = Path("backend/data/processed")
    index_dir: Path = Path("backend/data/index")

    # ── API ───────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]

    class Config:
        env_file = "backend/.env"
        env_file_encoding = "utf-8"


# Singleton — import this instance everywhere
settings = Settings()
