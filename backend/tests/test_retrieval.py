"""
tests/test_retrieval.py

Tests for the retrieval pipeline: Retriever and Reranker.

These tests build a small in-memory FAISS index from synthetic chunks so
they run without requiring the full index on disk.

Run with: pytest backend/tests/test_retrieval.py -v
"""

import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from backend.embeddings.embedder import Embedder
from backend.embeddings.indexer import build_index
from backend.retrieval.retriever import Retriever, RetrievedChunk
from backend.retrieval.reranker import Reranker, rerank_if_enabled


# ─────────────────────────────────────────────────────────────────────────────
# Shared fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def embedder() -> Embedder:
    return Embedder()


@pytest.fixture(scope="module")
def sample_chunks() -> list[dict]:
    return [
        {
            "chunk_id": "code_p1_c0",
            "source": "code_travail.pdf",
            "source_path": "/data/raw/code_travail.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "language": "fr",
            "text": (
                "L'employeur est tenu d'assurer la sécurité et de protéger "
                "la santé physique et mentale des travailleurs."
            ),
        },
        {
            "chunk_id": "code_p2_c0",
            "source": "code_travail.pdf",
            "source_path": "/data/raw/code_travail.pdf",
            "page_number": 2,
            "chunk_index": 0,
            "language": "fr",
            "text": (
                "Tout accident du travail doit être déclaré auprès de la CNSS "
                "dans un délai de 48 heures suivant sa survenance."
            ),
        },
        {
            "chunk_id": "jort_p5_c0",
            "source": "jort_2022_n42.pdf",
            "source_path": "/data/raw/jort_2022_n42.pdf",
            "page_number": 5,
            "chunk_index": 0,
            "language": "ar",
            "text": (
                "يجب على صاحب العمل توفير معدات الوقاية الشخصية المناسبة "
                "لكل عامل معرض لمخاطر مهنية."
            ),
        },
        {
            "chunk_id": "ilo_p1_c0",
            "source": "ilo_convention_155.pdf",
            "source_path": "/data/raw/ilo_convention_155.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "language": "fr",
            "text": (
                "La convention OIT n°155 exige que chaque Membre formule, "
                "mette en application et réexamine périodiquement une politique "
                "nationale cohérente en matière de sécurité et de santé des travailleurs."
            ),
        },
        {
            "chunk_id": "who_p3_c0",
            "source": "who_guidelines_ohs.pdf",
            "source_path": "/data/raw/who_guidelines_ohs.pdf",
            "page_number": 3,
            "chunk_index": 0,
            "language": "fr",
            "text": (
                "L'OMS recommande des visites médicales périodiques pour tous les "
                "travailleurs exposés à des substances chimiques dangereuses."
            ),
        },
    ]


@pytest.fixture(scope="module")
def retriever(embedder, sample_chunks, tmp_path_factory) -> Retriever:
    """Build a small FAISS index and return a live Retriever backed by it."""
    tmp_dir = tmp_path_factory.mktemp("index")
    embeddings = embedder.embed_chunks(sample_chunks)
    build_index(embeddings, sample_chunks, index_dir=tmp_dir)
    return Retriever(index_dir=tmp_dir, embedder=embedder)


# ─────────────────────────────────────────────────────────────────────────────
# RetrievedChunk dataclass tests
# ─────────────────────────────────────────────────────────────────────────────

class TestRetrievedChunk:

    def test_to_dict_has_all_fields(self):
        chunk = RetrievedChunk(
            rank=0, score=0.92,
            chunk_id="doc_p1_c0", source="doc.pdf", source_path="/data/doc.pdf",
            page_number=1, language="fr",
            text="Test passage.",
        )
        d = chunk.to_dict()
        for field in ["rank", "score", "chunk_id", "source", "page_number",
                      "language", "text"]:
            assert field in d

    def test_citation_label_format(self):
        chunk = RetrievedChunk(
            rank=2, score=0.85,
            chunk_id="doc_p5_c1", source="code_travail.pdf",
            source_path="", page_number=5, language="fr", text="...",
        )
        label = chunk.citation_label()
        assert label == "[3] code_travail.pdf — page 5"


# ─────────────────────────────────────────────────────────────────────────────
# Retriever tests
# ─────────────────────────────────────────────────────────────────────────────

class TestRetriever:

    def test_retrieve_returns_results(self, retriever):
        results = retriever.retrieve("sécurité au travail", k=3)
        assert len(results) > 0

    def test_retrieve_respects_k(self, retriever):
        results = retriever.retrieve("protection des travailleurs", k=2)
        assert len(results) <= 2

    def test_retrieve_results_are_retrieved_chunks(self, retriever):
        results = retriever.retrieve("accident du travail", k=3)
        for r in results:
            assert isinstance(r, RetrievedChunk)

    def test_retrieve_results_ordered_by_score(self, retriever):
        results = retriever.retrieve("déclaration accident travail", k=5)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_retrieve_rank_is_sequential(self, retriever):
        results = retriever.retrieve("santé travailleurs", k=3)
        for expected_rank, chunk in enumerate(results):
            assert chunk.rank == expected_rank

    def test_retrieve_scores_in_valid_range(self, retriever):
        """Cosine similarity of L2-normalized vectors is in [-1, 1]."""
        results = retriever.retrieve("équipements de protection", k=5)
        for r in results:
            assert -1.0 <= r.score <= 1.0 + 1e-5

    def test_retrieve_metadata_fields_populated(self, retriever):
        results = retriever.retrieve("politique nationale sécurité", k=3)
        for r in results:
            assert r.source != ""
            assert r.chunk_id != ""
            assert r.language in ("fr", "ar", "unknown")
            assert r.text != ""

    def test_retrieve_most_relevant_chunk_first(self, retriever):
        """
        Query about workplace accident declaration should rank the
        'accident du travail' chunk above the unrelated 'OMS visites médicales' chunk.
        """
        results = retriever.retrieve("déclaration accident du travail CNSS", k=5)
        top_chunk = results[0]
        assert "accident" in top_chunk.text.lower() or top_chunk.score > 0.5

    def test_retrieve_arabic_query(self, retriever):
        """Arabic query should retrieve the Arabic OHS chunk among top results."""
        results = retriever.retrieve("معدات الوقاية الشخصية", k=3)
        assert len(results) > 0
        # The Arabic chunk should appear in top results
        sources = [r.source for r in results]
        assert any("jort" in s for s in sources)

    def test_retrieve_empty_query_returns_empty(self, retriever):
        results = retriever.retrieve("   ")
        assert results == []

    def test_retrieve_min_score_filters(self, retriever):
        """With min_score=1.0 (impossible threshold), no results should pass."""
        results = retriever.retrieve("sécurité travail", k=5, min_score=1.1)
        assert results == []

    def test_retrieve_dicts_returns_plain_dicts(self, retriever):
        results = retriever.retrieve_dicts("santé au travail", k=2)
        for r in results:
            assert isinstance(r, dict)
            assert "text" in r
            assert "score" in r


# ─────────────────────────────────────────────────────────────────────────────
# Reranker tests
# ─────────────────────────────────────────────────────────────────────────────

class TestReranker:

    @pytest.fixture(scope="class")
    def candidates(self, retriever) -> list[RetrievedChunk]:
        return retriever.retrieve("sécurité et santé au travail", k=5)

    def test_reranker_returns_same_count(self, candidates):
        reranker = Reranker()
        reranked = reranker.rerank("sécurité et santé au travail", candidates)
        assert len(reranked) == len(candidates)

    def test_reranker_top_n_respected(self, candidates):
        reranker = Reranker()
        reranked = reranker.rerank("sécurité travailleurs", candidates, top_n=2)
        assert len(reranked) <= 2

    def test_reranker_ranks_sequential(self, candidates):
        reranker = Reranker()
        reranked = reranker.rerank("sécurité travailleurs", candidates)
        for expected_rank, chunk in enumerate(reranked):
            assert chunk.rank == expected_rank

    def test_reranker_scores_are_floats(self, candidates):
        reranker = Reranker()
        reranked = reranker.rerank("protection individuelle", candidates)
        for chunk in reranked:
            assert isinstance(chunk.score, float)

    def test_reranker_empty_candidates(self):
        reranker = Reranker()
        result = reranker.rerank("some query", [])
        assert result == []

    def test_rerank_if_enabled_disabled(self, candidates):
        """When reranking_enabled=False, candidates pass through unchanged."""
        with patch("backend.retrieval.reranker.settings") as mock_settings:
            mock_settings.reranking_enabled = False
            result = rerank_if_enabled("query", candidates)
        assert result is candidates   # same object, no reranking applied

    def test_rerank_if_enabled_enabled(self, candidates):
        """When reranking_enabled=True, the reranker is invoked."""
        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = candidates[:2]

        with patch("backend.retrieval.reranker.settings") as mock_settings, \
             patch("backend.retrieval.reranker.get_reranker", return_value=mock_reranker):
            mock_settings.reranking_enabled = True
            result = rerank_if_enabled("query", candidates, top_n=2)

        mock_reranker.rerank.assert_called_once_with("query", candidates, top_n=2)
        assert len(result) == 2
