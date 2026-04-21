"""
tests/test_generation.py

Tests for the generation layer: prompt builder, citation validator,
and RAG pipeline orchestration.

All LLM API calls are mocked — these tests do NOT require an API key or
make any network requests.

Run with: pytest backend/tests/test_generation.py -v
"""

from unittest.mock import patch, MagicMock

import pytest

from backend.retrieval.retriever import RetrievedChunk
from backend.generation.prompt_builder import (
    build_messages,
    build_citation_list,
    _build_context_block,
)
from backend.generation.llm_client import (
    generate_response,
    _validate_citations,
)
from backend.pipeline.rag_pipeline import run_rag_pipeline, RAGResponse


# ─────────────────────────────────────────────────────────────────────────────
# Shared fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def fr_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            rank=0, score=0.93,
            chunk_id="code_p1_c0", source="code_travail.pdf",
            source_path="/data/raw/code_travail.pdf",
            page_number=12, language="fr",
            text=(
                "L'employeur est tenu d'assurer la sécurité et de protéger "
                "la santé physique et mentale des travailleurs."
            ),
        ),
        RetrievedChunk(
            rank=1, score=0.87,
            chunk_id="jort_p5_c0", source="jort_2022_n42.pdf",
            source_path="/data/raw/jort_2022_n42.pdf",
            page_number=5, language="fr",
            text=(
                "Tout accident du travail doit être déclaré auprès de la CNSS "
                "dans un délai de 48 heures suivant sa survenance."
            ),
        ),
    ]


@pytest.fixture
def ar_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            rank=0, score=0.91,
            chunk_id="jort_ar_p2_c0", source="jort_2023_ar.pdf",
            source_path="/data/raw/jort_2023_ar.pdf",
            page_number=2, language="ar",
            text="يجب على صاحب العمل توفير بيئة عمل آمنة وصحية لجميع العمال.",
        ),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Prompt builder tests
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildContextBlock:

    def test_context_contains_source(self, fr_chunks):
        block = _build_context_block(fr_chunks)
        assert "code_travail.pdf" in block
        assert "jort_2022_n42.pdf" in block

    def test_context_contains_page_number(self, fr_chunks):
        block = _build_context_block(fr_chunks)
        assert "Page: 12" in block
        assert "Page: 5" in block

    def test_context_contains_reference_numbers(self, fr_chunks):
        block = _build_context_block(fr_chunks)
        assert "[1]" in block
        assert "[2]" in block

    def test_context_contains_passage_text(self, fr_chunks):
        block = _build_context_block(fr_chunks)
        assert "employeur" in block
        assert "accident" in block

    def test_empty_chunks_returns_fallback(self):
        block = _build_context_block([])
        assert block != ""   # fallback message returned

    def test_long_passage_is_truncated(self):
        long_chunk = RetrievedChunk(
            rank=0, score=0.9,
            chunk_id="x", source="x.pdf", source_path="",
            page_number=1, language="fr",
            text="A" * 2000,    # exceeds _MAX_PASSAGE_CHARS
        )
        block = _build_context_block([long_chunk])
        assert "..." in block


class TestBuildMessages:

    def test_messages_have_system_role(self, fr_chunks):
        msgs = build_messages("Quels sont les droits des travailleurs?", fr_chunks)
        roles = [m["role"] for m in msgs]
        assert "system" in roles

    def test_messages_have_user_role(self, fr_chunks):
        msgs = build_messages("Quels sont les droits des travailleurs?", fr_chunks)
        roles = [m["role"] for m in msgs]
        assert "user" in roles

    def test_user_message_contains_query(self, fr_chunks):
        query = "Quels sont les droits des travailleurs?"
        msgs = build_messages(query, fr_chunks)
        user_msg = next(m for m in msgs if m["role"] == "user")
        assert query in user_msg["content"]

    def test_user_message_contains_context(self, fr_chunks):
        msgs = build_messages("question", fr_chunks)
        user_msg = next(m for m in msgs if m["role"] == "user")
        assert "code_travail.pdf" in user_msg["content"]

    def test_french_system_prompt_used_for_fr_query(self, fr_chunks):
        msgs = build_messages("question", fr_chunks, query_language="fr")
        system_msg = next(m for m in msgs if m["role"] == "system")
        assert "RÈGLES STRICTES" in system_msg["content"]

    def test_arabic_system_prompt_used_for_ar_query(self, ar_chunks):
        msgs = build_messages("سؤال", ar_chunks, query_language="ar")
        system_msg = next(m for m in msgs if m["role"] == "system")
        assert "القواعد الصارمة" in system_msg["content"]

    def test_conversation_history_injected(self, fr_chunks):
        history = [
            {"role": "user", "content": "Question précédente"},
            {"role": "assistant", "content": "Réponse précédente"},
        ]
        msgs = build_messages("Nouvelle question", fr_chunks,
                              conversation_history=history)
        roles = [m["role"] for m in msgs]
        # Should be: system, user(prior), assistant(prior), user(current)
        assert roles.count("user") == 2
        assert roles.count("assistant") == 1

    def test_arabic_user_message_label(self, ar_chunks):
        msgs = build_messages("السؤال", ar_chunks, query_language="ar")
        user_msg = next(m for m in msgs if m["role"] == "user")
        assert "السياق" in user_msg["content"]


class TestBuildCitationList:

    def test_citation_list_length(self, fr_chunks):
        citations = build_citation_list(fr_chunks)
        assert len(citations) == len(fr_chunks)

    def test_citation_ref_format(self, fr_chunks):
        citations = build_citation_list(fr_chunks)
        assert citations[0]["ref"] == "[1]"
        assert citations[1]["ref"] == "[2]"

    def test_citation_has_required_keys(self, fr_chunks):
        citations = build_citation_list(fr_chunks)
        for c in citations:
            for key in ["ref", "source", "page", "language", "score", "excerpt"]:
                assert key in c

    def test_citation_score_rounded(self, fr_chunks):
        citations = build_citation_list(fr_chunks)
        for c in citations:
            assert isinstance(c["score"], float)
            assert len(str(c["score"]).split(".")[-1]) <= 4

    def test_citation_excerpt_truncated(self):
        long_chunk = RetrievedChunk(
            rank=0, score=0.9,
            chunk_id="x", source="x.pdf", source_path="",
            page_number=1, language="fr",
            text="B" * 500,
        )
        citations = build_citation_list([long_chunk])
        assert len(citations[0]["excerpt"]) <= 310  # 300 chars + "..."


# ─────────────────────────────────────────────────────────────────────────────
# Citation validator tests
# ─────────────────────────────────────────────────────────────────────────────

class TestValidateCitations:

    def test_valid_citations_extracted(self):
        answer = "Selon [1] et [2], l'employeur doit assurer la sécurité."
        valid = _validate_citations(answer, num_chunks=3)
        assert "[1]" in valid
        assert "[2]" in valid

    def test_out_of_range_citation_not_in_valid(self):
        answer = "Voir [5] pour plus d'informations."
        valid = _validate_citations(answer, num_chunks=3)
        assert "[5]" not in valid

    def test_no_citations_returns_empty(self):
        valid = _validate_citations("Réponse sans citation.", num_chunks=3)
        assert valid == []

    def test_all_valid_citations_returned(self):
        answer = "D'après [1], [2] et [3], les obligations sont claires."
        valid = _validate_citations(answer, num_chunks=3)
        assert set(valid) == {"[1]", "[2]", "[3]"}


# ─────────────────────────────────────────────────────────────────────────────
# LLM client tests (all API calls mocked)
# ─────────────────────────────────────────────────────────────────────────────

class TestGenerateResponse:

    def _make_mock_openai_response(self, text: str):
        """Build a minimal mock of the OpenAI response structure."""
        mock_response = MagicMock()
        mock_response.choices[0].message.content = text
        mock_response.model = "gpt-4o"
        mock_response.usage.prompt_tokens = 200
        mock_response.usage.completion_tokens = 80
        mock_response.usage.total_tokens = 280
        return mock_response

    def test_generate_response_structure(self, fr_chunks):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = (
            self._make_mock_openai_response(
                "Selon [1], l'employeur est tenu d'assurer la sécurité."
            )
        )

        with patch("backend.generation.llm_client.settings") as mock_settings, \
             patch("backend.generation.llm_client.OpenAI", return_value=mock_client):
            mock_settings.llm_provider = "openai"
            mock_settings.llm_model = "gpt-4o"
            mock_settings.openai_api_key = "sk-test"

            result = generate_response("Obligations de l'employeur?", fr_chunks)

        assert "answer" in result
        assert "citations" in result
        assert "model" in result
        assert "usage" in result
        assert result["error"] is None

    def test_generate_response_answer_not_empty(self, fr_chunks):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = (
            self._make_mock_openai_response("L'employeur [1] doit assurer la sécurité.")
        )

        with patch("backend.generation.llm_client.settings") as mock_settings, \
             patch("backend.generation.llm_client.OpenAI", return_value=mock_client):
            mock_settings.llm_provider = "openai"
            mock_settings.llm_model = "gpt-4o"
            mock_settings.openai_api_key = "sk-test"

            result = generate_response("Question?", fr_chunks)

        assert len(result["answer"]) > 0

    def test_generate_response_api_error_returns_error_field(self, fr_chunks):
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("API timeout")

        with patch("backend.generation.llm_client.settings") as mock_settings, \
             patch("backend.generation.llm_client.OpenAI", return_value=mock_client):
            mock_settings.llm_provider = "openai"
            mock_settings.llm_model = "gpt-4o"
            mock_settings.openai_api_key = "sk-test"

            result = generate_response("Question?", fr_chunks)

        assert result["error"] is not None
        assert result["answer"] == ""

    def test_generate_response_unknown_provider_raises(self, fr_chunks):
        with patch("backend.generation.llm_client.settings") as mock_settings:
            mock_settings.llm_provider = "unknown_provider"
            mock_settings.llm_model = "model"

            result = generate_response("Question?", fr_chunks)

        assert result["error"] is not None


# ─────────────────────────────────────────────────────────────────────────────
# RAG pipeline end-to-end tests (retriever + generator mocked)
# ─────────────────────────────────────────────────────────────────────────────

class TestRAGPipeline:

    def _mock_retriever(self, chunks):
        mock = MagicMock()
        mock.retrieve.return_value = chunks
        return mock

    def test_rag_response_is_rag_response_type(self, fr_chunks):
        with patch("backend.pipeline.rag_pipeline.get_retriever",
                   return_value=self._mock_retriever(fr_chunks)), \
             patch("backend.pipeline.rag_pipeline.rerank_if_enabled",
                   return_value=fr_chunks), \
             patch("backend.pipeline.rag_pipeline.generate_response",
                   return_value={
                       "answer": "Réponse [1].", "citations": [],
                       "model": "gpt-4o", "usage": {}, "error": None,
                   }):
            response = run_rag_pipeline("Question sécurité")

        assert isinstance(response, RAGResponse)

    def test_rag_response_contains_answer(self, fr_chunks):
        with patch("backend.pipeline.rag_pipeline.get_retriever",
                   return_value=self._mock_retriever(fr_chunks)), \
             patch("backend.pipeline.rag_pipeline.rerank_if_enabled",
                   return_value=fr_chunks), \
             patch("backend.pipeline.rag_pipeline.generate_response",
                   return_value={
                       "answer": "L'employeur doit [1].", "citations": [],
                       "model": "gpt-4o", "usage": {"total_tokens": 100}, "error": None,
                   }):
            response = run_rag_pipeline("Obligations employeur?")

        assert "employeur" in response.answer

    def test_rag_response_echoes_query(self, fr_chunks):
        query = "Quels sont les délais de déclaration?"
        with patch("backend.pipeline.rag_pipeline.get_retriever",
                   return_value=self._mock_retriever(fr_chunks)), \
             patch("backend.pipeline.rag_pipeline.rerank_if_enabled",
                   return_value=fr_chunks), \
             patch("backend.pipeline.rag_pipeline.generate_response",
                   return_value={
                       "answer": "48 heures [1].", "citations": [],
                       "model": "gpt-4o", "usage": {}, "error": None,
                   }):
            response = run_rag_pipeline(query)

        assert response.query == query

    def test_rag_retrieval_failure_returns_error(self):
        mock_retriever = MagicMock()
        mock_retriever.retrieve.side_effect = RuntimeError("Index not loaded")

        with patch("backend.pipeline.rag_pipeline.get_retriever",
                   return_value=mock_retriever):
            response = run_rag_pipeline("Question?")

        assert response.error is not None
        assert response.answer == ""

    def test_rag_to_dict_serializable(self, fr_chunks):
        with patch("backend.pipeline.rag_pipeline.get_retriever",
                   return_value=self._mock_retriever(fr_chunks)), \
             patch("backend.pipeline.rag_pipeline.rerank_if_enabled",
                   return_value=fr_chunks), \
             patch("backend.pipeline.rag_pipeline.generate_response",
                   return_value={
                       "answer": "Réponse.", "citations": [],
                       "model": "gpt-4o", "usage": {}, "error": None,
                   }):
            response = run_rag_pipeline("Question?")

        d = response.to_dict()
        assert isinstance(d, dict)
        assert "answer" in d
        assert "citations" in d
