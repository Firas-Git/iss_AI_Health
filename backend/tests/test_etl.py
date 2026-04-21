"""
tests/test_etl.py

Unit tests for the ETL pipeline: cleaning and chunking modules.
Run with: pytest backend/tests/test_etl.py -v
"""

import pytest
from backend.etl.cleaning.text_cleaner import clean_text, detect_language
from backend.etl.chunking.chunker import chunk_text, chunk_record


# ─────────────────────────────────────────────────────────────────────────────
# Text Cleaner Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestCleanText:
    def test_removes_control_characters(self):
        raw = "Article 1\x00\x0b\x1fTexte normal."
        result = clean_text(raw)
        assert "\x00" not in result["text"]
        assert "Article 1" in result["text"]

    def test_collapses_multiple_newlines(self):
        raw = "Ligne 1\n\n\n\n\nLigne 2"
        result = clean_text(raw)
        assert "\n\n\n" not in result["text"]

    def test_arabic_diacritics_removed(self):
        # Text with Tashkeel (fatha, kasra, damma)
        raw = "الصِّحَّةُ والسَّلامةُ المِهنِيَّةُ"
        result = clean_text(raw)
        # Diacritics should be removed, base letters preserved
        assert "الصحة" in result["text"] or "الصحه" in result["text"]

    def test_arabic_hamza_normalization(self):
        raw = "إشتراطات الأمان"   # Alef with Hamza below + Alef with Hamza above
        result = clean_text(raw)
        # Both should normalize to plain Alef (ا)
        assert "\u0625" not in result["text"]   # Alef with Hamza below gone
        assert "\u0623" not in result["text"]   # Alef with Hamza above gone

    def test_empty_input(self):
        result = clean_text("")
        assert result["text"] == ""
        assert result["language"] == "unknown"

    def test_returns_language(self):
        result = clean_text("La sécurité au travail est fondamentale.")
        assert result["language"] == "fr"


class TestDetectLanguage:
    def test_french_detected(self):
        text = "Le code du travail tunisien protège les droits des travailleurs."
        assert detect_language(text) == "fr"

    def test_arabic_detected(self):
        text = "قانون الشغل التونسي يضمن حقوق العمال في مجال السلامة المهنية"
        assert detect_language(text) == "ar"

    def test_empty_returns_unknown(self):
        assert detect_language("") == "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# Chunker Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestChunkText:
    _FRENCH_TEXT = (
        "Article 1. L'employeur est tenu d'assurer la sécurité et de protéger "
        "la santé physique et mentale des travailleurs. "
        "Article 2. Des mesures de prévention doivent être mises en place. "
        "Article 3. Tout accident du travail doit être déclaré dans les 24 heures. "
        "Article 4. Les équipements de protection individuelle sont obligatoires. "
        "Article 5. Une visite médicale annuelle est requise pour chaque employé."
    )

    def test_produces_chunks(self):
        chunks = chunk_text(self._FRENCH_TEXT, chunk_size=200, chunk_overlap=30)
        assert len(chunks) >= 1

    def test_chunk_within_size(self):
        chunks = chunk_text(self._FRENCH_TEXT, chunk_size=200, chunk_overlap=30)
        for chunk in chunks:
            # Allow slight overflow from last sentence completion
            assert len(chunk["text"]) <= 400

    def test_chunk_has_required_keys(self):
        chunks = chunk_text(self._FRENCH_TEXT)
        for chunk in chunks:
            assert "text" in chunk
            assert "char_start" in chunk
            assert "char_end" in chunk

    def test_short_text_single_chunk(self):
        short = "Article 1. Texte court."
        chunks = chunk_text(short, chunk_size=512)
        assert len(chunks) == 1
        assert chunks[0]["text"] == short

    def test_empty_text_no_chunks(self):
        chunks = chunk_text("")
        assert chunks == []


class TestChunkRecord:
    def test_chunk_record_metadata(self):
        record = {
            "source": "code_travail.pdf",
            "source_path": "/data/raw/code_travail.pdf",
            "page_number": 5,
            "language": "fr",
            "text": (
                "Article 1. L'employeur est tenu d'assurer la sécurité. "
                "Article 2. Des mesures de prévention doivent être mises en place."
            ),
        }
        chunks = chunk_record(record)
        assert len(chunks) >= 1
        for chunk in chunks:
            assert chunk["source"] == "code_travail.pdf"
            assert chunk["page_number"] == 5
            assert chunk["language"] == "fr"
            assert "chunk_id" in chunk
            assert chunk["chunk_id"].startswith("code_travail.pdf_p5_c")

    def test_chunk_id_unique(self):
        record = {
            "source": "doc.pdf",
            "source_path": "/data/raw/doc.pdf",
            "page_number": 1,
            "language": "fr",
            "text": " ".join([f"Article {i}. Texte de l'article numéro {i}." for i in range(20)]),
        }
        chunks = chunk_record(record)
        ids = [c["chunk_id"] for c in chunks]
        assert len(ids) == len(set(ids)), "Chunk IDs must be unique"
