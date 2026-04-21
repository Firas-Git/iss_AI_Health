"""
tests/test_api.py

Integration tests for the FastAPI endpoints.
Uses TestClient (synchronous HTTPX) — no real server needed.
All RAG pipeline calls are mocked so no index or LLM key is required.

Run with: pytest backend/tests/test_api.py -v
"""

from unittest.mock import patch, MagicMock

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.pipeline.rag_pipeline import RAGResponse


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    """
    TestClient with lifespan disabled so tests don't try to load the
    FAISS index or the embedding model.
    """
    with patch("backend.main.index_exists", return_value=False):
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c


def _mock_rag_response(
    answer: str = "L'employeur doit déclarer l'accident dans 48h [1].",
    error: str | None = None,
) -> RAGResponse:
    return RAGResponse(
        answer=answer,
        citations=[
            {
                "ref": "[1]",
                "source": "code_travail.pdf",
                "page": 12,
                "language": "fr",
                "score": 0.93,
                "excerpt": "Tout accident du travail doit être déclaré...",
            }
        ],
        model="gpt-4o",
        usage={"prompt_tokens": 200, "completion_tokens": 80, "total_tokens": 280},
        query="Quels sont les délais?",
        language="fr",
        error=error,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Root / health
# ─────────────────────────────────────────────────────────────────────────────

class TestHealthEndpoints:

    def test_root_returns_200(self, client):
        response = client.get("/")
        assert response.status_code == 200

    def test_root_body_has_status_ok(self, client):
        response = client.get("/")
        assert response.json()["status"] == "ok"

    def test_status_endpoint_returns_200(self, client):
        response = client.get("/status")
        assert response.status_code == 200

    def test_status_body_has_config(self, client):
        response = client.get("/status")
        data = response.json()
        assert "config" in data
        assert "llm_provider" in data["config"]

    def test_status_body_has_index(self, client):
        response = client.get("/status")
        data = response.json()
        assert "index" in data


# ─────────────────────────────────────────────────────────────────────────────
# POST /chat
# ─────────────────────────────────────────────────────────────────────────────

class TestChatEndpoint:

    def test_chat_returns_200(self, client):
        with patch("backend.api.routes.chat.run_rag_pipeline",
                   return_value=_mock_rag_response()):
            response = client.post("/chat", json={"query": "Quels sont les délais?"})
        assert response.status_code == 200

    def test_chat_response_has_answer(self, client):
        with patch("backend.api.routes.chat.run_rag_pipeline",
                   return_value=_mock_rag_response()):
            response = client.post("/chat", json={"query": "Droits des travailleurs?"})
        data = response.json()
        assert "answer" in data
        assert len(data["answer"]) > 0

    def test_chat_response_has_citations(self, client):
        with patch("backend.api.routes.chat.run_rag_pipeline",
                   return_value=_mock_rag_response()):
            response = client.post("/chat", json={"query": "Délai déclaration?"})
        data = response.json()
        assert "citations" in data
        assert isinstance(data["citations"], list)

    def test_chat_response_has_timestamp(self, client):
        with patch("backend.api.routes.chat.run_rag_pipeline",
                   return_value=_mock_rag_response()):
            response = client.post("/chat", json={"query": "Question?"})
        data = response.json()
        assert "timestamp" in data
        assert data["timestamp"].endswith("Z")

    def test_chat_response_echoes_query(self, client):
        query = "Quels sont les équipements obligatoires?"
        mock = _mock_rag_response()
        mock.query = query
        with patch("backend.api.routes.chat.run_rag_pipeline", return_value=mock):
            response = client.post("/chat", json={"query": query})
        assert response.json()["query"] == query

    def test_chat_response_has_session_id(self, client):
        with patch("backend.api.routes.chat.run_rag_pipeline",
                   return_value=_mock_rag_response()):
            response = client.post(
                "/chat",
                json={"query": "Question?", "session_id": "test-session-1"},
            )
        assert response.json()["session_id"] == "test-session-1"

    def test_chat_response_has_model(self, client):
        with patch("backend.api.routes.chat.run_rag_pipeline",
                   return_value=_mock_rag_response()):
            response = client.post("/chat", json={"query": "Question?"})
        assert response.json()["model"] == "gpt-4o"

    def test_chat_response_has_usage(self, client):
        with patch("backend.api.routes.chat.run_rag_pipeline",
                   return_value=_mock_rag_response()):
            response = client.post("/chat", json={"query": "Question?"})
        usage = response.json()["usage"]
        assert "total_tokens" in usage

    def test_chat_empty_query_returns_422(self, client):
        response = client.post("/chat", json={"query": ""})
        assert response.status_code == 422

    def test_chat_missing_query_returns_422(self, client):
        response = client.post("/chat", json={})
        assert response.status_code == 422

    def test_chat_query_too_long_returns_422(self, client):
        response = client.post("/chat", json={"query": "x" * 2001})
        assert response.status_code == 422

    def test_chat_k_param_respected(self, client):
        mock_pipeline = MagicMock(return_value=_mock_rag_response())
        with patch("backend.api.routes.chat.run_rag_pipeline", mock_pipeline):
            client.post("/chat", json={"query": "Question?", "k": 3})
        mock_pipeline.assert_called_once()
        call_kwargs = mock_pipeline.call_args
        assert call_kwargs.kwargs.get("k") == 3 or call_kwargs.args[1] == 3

    def test_chat_hard_error_returns_500(self, client):
        error_response = _mock_rag_response(answer="", error="Index not found")
        with patch("backend.api.routes.chat.run_rag_pipeline",
                   return_value=error_response):
            response = client.post("/chat", json={"query": "Question?"})
        assert response.status_code == 500

    def test_chat_soft_error_returns_200_with_error_field(self, client):
        """Soft error: LLM quota exceeded — partial response with error field."""
        soft_error = _mock_rag_response(
            answer="Réponse partielle.", error="LLM quota exceeded"
        )
        with patch("backend.api.routes.chat.run_rag_pipeline",
                   return_value=soft_error):
            response = client.post("/chat", json={"query": "Question?"})
        assert response.status_code == 200
        assert response.json()["error"] == "LLM quota exceeded"

    def test_chat_arabic_query(self, client):
        ar_response = RAGResponse(
            answer="يجب على صاحب العمل [1] توفير بيئة آمنة.",
            citations=[],
            model="gpt-4o",
            usage={},
            query="ما هي التزامات صاحب العمل؟",
            language="ar",
            error=None,
        )
        with patch("backend.api.routes.chat.run_rag_pipeline",
                   return_value=ar_response):
            response = client.post(
                "/chat",
                json={"query": "ما هي التزامات صاحب العمل؟"},
            )
        assert response.status_code == 200
        assert response.json()["language"] == "ar"


# ─────────────────────────────────────────────────────────────────────────────
# Session history endpoints
# ─────────────────────────────────────────────────────────────────────────────

class TestSessionHistory:

    def test_get_history_empty_session(self, client):
        response = client.get("/chat/history?session_id=brand-new-session")
        assert response.status_code == 200
        data = response.json()
        assert data["messages"] == []
        assert data["turn_count"] == 0

    def test_history_populated_after_chat(self, client):
        session = "history-test-session"
        with patch("backend.api.routes.chat.run_rag_pipeline",
                   return_value=_mock_rag_response()):
            client.post("/chat", json={"query": "Question?", "session_id": session})

        history = client.get(f"/chat/history?session_id={session}").json()
        assert history["turn_count"] == 1
        assert len(history["messages"]) == 2   # user + assistant

    def test_clear_history(self, client):
        session = "clear-test-session"
        with patch("backend.api.routes.chat.run_rag_pipeline",
                   return_value=_mock_rag_response()):
            client.post("/chat", json={"query": "Question?", "session_id": session})

        delete_resp = client.delete(f"/chat/history?session_id={session}")
        assert delete_resp.status_code == 200
        assert delete_resp.json()["cleared"] is True

        history = client.get(f"/chat/history?session_id={session}").json()
        assert history["messages"] == []

    def test_clear_nonexistent_session_returns_cleared_false(self, client):
        response = client.delete("/chat/history?session_id=does-not-exist")
        assert response.status_code == 200
        assert response.json()["cleared"] is False
