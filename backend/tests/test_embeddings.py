"""
tests/test_embeddings.py

Unit tests for the embedding and FAISS indexing modules.
Run with: pytest backend/tests/test_embeddings.py -v

Note: These tests load a real model on first run (~400 MB download on first use).
Subsequent runs use the HuggingFace local cache.
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from backend.embeddings.embedder import Embedder
from backend.embeddings.indexer import (
    build_index,
    load_index,
    index_exists,
    index_stats,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def embedder() -> Embedder:
    """Shared embedder instance across all tests in this module."""
    return Embedder()


@pytest.fixture
def sample_chunks() -> list[dict]:
    return [
        {
            "chunk_id": "doc_p1_c0",
            "source": "code_travail.pdf",
            "source_path": "/data/raw/code_travail.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "language": "fr",
            "text": "L'employeur est tenu d'assurer la sécurité des travailleurs.",
            "char_start": 0,
            "char_end": 62,
        },
        {
            "chunk_id": "doc_p1_c1",
            "source": "code_travail.pdf",
            "source_path": "/data/raw/code_travail.pdf",
            "page_number": 1,
            "chunk_index": 1,
            "language": "fr",
            "text": "Des équipements de protection individuelle doivent être fournis.",
            "char_start": 63,
            "char_end": 127,
        },
        {
            "chunk_id": "jort_p2_c0",
            "source": "jort_2023.pdf",
            "source_path": "/data/raw/jort_2023.pdf",
            "page_number": 2,
            "chunk_index": 0,
            "language": "ar",
            "text": "يجب على صاحب العمل توفير بيئة عمل آمنة وصحية لجميع العمال.",
            "char_start": 0,
            "char_end": 60,
        },
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Embedder tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEmbedder:

    def test_dimension_is_positive(self, embedder):
        assert embedder.dimension > 0

    def test_embed_returns_correct_shape(self, embedder, sample_chunks):
        texts = [c["text"] for c in sample_chunks]
        embeddings = embedder.embed(texts)
        assert embeddings.shape == (len(texts), embedder.dimension)

    def test_embed_returns_float32(self, embedder):
        emb = embedder.embed(["test text"])
        assert emb.dtype == np.float32

    def test_embed_single_returns_shape_1(self, embedder):
        emb = embedder.embed_single("La sécurité au travail.")
        assert emb.shape == (1, embedder.dimension)

    def test_embeddings_are_l2_normalized(self, embedder):
        """L2 norms should be ~1.0 since normalize_embeddings=True."""
        texts = ["text one", "text two", "text three"]
        embeddings = embedder.embed(texts)
        norms = np.linalg.norm(embeddings, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_embed_empty_list(self, embedder):
        emb = embedder.embed([])
        assert emb.shape[0] == 0

    def test_embed_chunks_method(self, embedder, sample_chunks):
        embeddings = embedder.embed_chunks(sample_chunks)
        assert embeddings.shape[0] == len(sample_chunks)

    def test_similar_texts_have_high_cosine_similarity(self, embedder):
        """Semantically similar texts should score closer than unrelated texts."""
        texts = [
            "La sécurité au travail est essentielle.",
            "Il faut protéger la santé des employés.",   # related
            "Le chat mange du poisson.",                   # unrelated
        ]
        embeddings = embedder.embed(texts)
        sim_related = float(np.dot(embeddings[0], embeddings[1]))
        sim_unrelated = float(np.dot(embeddings[0], embeddings[2]))
        assert sim_related > sim_unrelated

    def test_french_arabic_cross_lingual_similarity(self, embedder):
        """
        Multilingual model should produce closer vectors for semantically
        equivalent French/Arabic sentences than for unrelated pairs.
        """
        fr = "La sécurité et la santé au travail."
        ar = "السلامة والصحة في مكان العمل."
        unrelated = "Le ciel est bleu aujourd'hui."

        embeddings = embedder.embed([fr, ar, unrelated])
        sim_cross = float(np.dot(embeddings[0], embeddings[1]))
        sim_noise = float(np.dot(embeddings[0], embeddings[2]))
        assert sim_cross > sim_noise


# ─────────────────────────────────────────────────────────────────────────────
# Indexer tests
# ─────────────────────────────────────────────────────────────────────────────

class TestIndexer:

    def test_build_and_load_index(self, embedder, sample_chunks):
        """Build an index, persist it, reload it, and verify vector count."""
        embeddings = embedder.embed_chunks(sample_chunks)

        with tempfile.TemporaryDirectory() as tmp_dir:
            index = build_index(embeddings, sample_chunks, index_dir=tmp_dir)
            assert index.ntotal == len(sample_chunks)

            loaded_index, metadata = load_index(index_dir=tmp_dir)
            assert loaded_index.ntotal == len(sample_chunks)
            assert len(metadata) == len(sample_chunks)

    def test_metadata_fields_preserved(self, embedder, sample_chunks):
        embeddings = embedder.embed_chunks(sample_chunks)

        with tempfile.TemporaryDirectory() as tmp_dir:
            build_index(embeddings, sample_chunks, index_dir=tmp_dir)
            _, metadata = load_index(index_dir=tmp_dir)

            assert metadata[0]["chunk_id"] == sample_chunks[0]["chunk_id"]
            assert metadata[0]["source"] == sample_chunks[0]["source"]
            assert metadata[0]["language"] == sample_chunks[0]["language"]
            assert metadata[0]["text"] == sample_chunks[0]["text"]

    def test_index_search_returns_self_as_top_hit(self, embedder, sample_chunks):
        """Searching with a chunk's own embedding should return it as the top result."""
        embeddings = embedder.embed_chunks(sample_chunks)

        with tempfile.TemporaryDirectory() as tmp_dir:
            index = build_index(embeddings, sample_chunks, index_dir=tmp_dir)

            # Query with the embedding of the first chunk
            query_vec = embeddings[0:1]
            distances, indices = index.search(query_vec, k=1)

            assert indices[0][0] == 0   # top result is the chunk itself

    def test_index_exists_false_before_build(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            assert not index_exists(tmp_dir)

    def test_index_exists_true_after_build(self, embedder, sample_chunks):
        embeddings = embedder.embed_chunks(sample_chunks)
        with tempfile.TemporaryDirectory() as tmp_dir:
            build_index(embeddings, sample_chunks, index_dir=tmp_dir)
            assert index_exists(tmp_dir)

    def test_index_stats_structure(self, embedder, sample_chunks):
        embeddings = embedder.embed_chunks(sample_chunks)
        with tempfile.TemporaryDirectory() as tmp_dir:
            build_index(embeddings, sample_chunks, index_dir=tmp_dir)
            stats = index_stats(tmp_dir)

            assert stats["exists"] is True
            assert stats["total_chunks"] == len(sample_chunks)
            assert "languages" in stats
            assert "fr" in stats["languages"]
            assert "ar" in stats["languages"]

    def test_mismatched_embeddings_chunks_raises(self, embedder, sample_chunks):
        embeddings = embedder.embed_chunks(sample_chunks)
        with tempfile.TemporaryDirectory() as tmp_dir:
            with pytest.raises(ValueError, match="Mismatch"):
                build_index(embeddings, sample_chunks[:-1], index_dir=tmp_dir)
