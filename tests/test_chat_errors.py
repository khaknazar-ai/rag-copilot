"""Unavailable services give a clear 503 instead of a bare 500."""

import pytest
from fastapi import HTTPException
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.api.routes import chat as chat_route
from app.core.schemas import ChatRequest
from app.ingestion.embeddings import EmbeddingServiceError


@pytest.mark.parametrize(
    ("error", "hint"),
    [
        (EmbeddingServiceError("Ollama is down"), "Ollama"),
        (UnexpectedResponse(400, "Bad Request", b"wrong vector size", {}), "indexer"),
        (ResponseHandlingException(ConnectionError("refused")), "Qdrant is running"),
    ],
)
def test_search_failure_is_a_503_with_a_hint(monkeypatch, error, hint):
    class FailingRetriever:
        def retrieve(self, **_):
            raise error

    monkeypatch.setattr(chat_route, "Retriever", FailingRetriever)
    with pytest.raises(HTTPException) as caught:
        chat_route.chat(ChatRequest(question="Lost passport"))
    assert caught.value.status_code == 503
    assert hint in caught.value.detail
