from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app import main
from app.schemas import AskResponse, Source


@pytest.fixture
def client():
    return TestClient(main.app)


def test_ask_rejects_empty_question(client):
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422


def test_ask_rejects_blank_question(client):
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 422


def test_ask_rejects_too_long_question(client):
    response = client.post("/ask", json={"question": "a" * 1001})
    assert response.status_code == 422


def test_ask_happy_path(client, monkeypatch):
    fake_result = AskResponse(
        answer="Overfitting means...",
        sources=[Source(type="glossary", detail="Matched glossary terms: Overfitting")],
    )
    monkeypatch.setattr(main, "answer_question", AsyncMock(return_value=fake_result))

    response = client.post("/ask", json={"question": "What is overfitting?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Overfitting means..."
    assert body["sources"][0]["type"] == "glossary"


def test_ask_returns_502_on_llm_error(client, monkeypatch):
    async def raise_llm_error(question):
        raise main.LLMError("boom")

    monkeypatch.setattr(main, "answer_question", raise_llm_error)

    response = client.post("/ask", json={"question": "What is overfitting?"})

    assert response.status_code == 502
