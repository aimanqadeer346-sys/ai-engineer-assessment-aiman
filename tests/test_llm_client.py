import json

import pytest
from groq import GroqError
from unittest.mock import AsyncMock

from app import llm_client


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeChoice:
    def __init__(self, content):
        self.message = FakeMessage(content)


class FakeCompletion:
    def __init__(self, content):
        self.choices = [FakeChoice(content)]


@pytest.mark.asyncio
async def test_classify_question_parses_valid_json(monkeypatch):
    fake_response = FakeCompletion(json.dumps({"category": "glossary", "hero_name": None}))
    monkeypatch.setattr(
        llm_client._client.chat.completions, "create", AsyncMock(return_value=fake_response)
    )

    result = await llm_client.classify_question("What is overfitting?")
    assert result == {"category": "glossary", "hero_name": None}


@pytest.mark.asyncio
async def test_classify_question_falls_back_on_malformed_json(monkeypatch):
    fake_response = FakeCompletion("not valid json at all")
    monkeypatch.setattr(
        llm_client._client.chat.completions, "create", AsyncMock(return_value=fake_response)
    )

    result = await llm_client.classify_question("asdkjasd")
    assert result == {"category": "none", "hero_name": None}


@pytest.mark.asyncio
async def test_classify_question_falls_back_on_invalid_category(monkeypatch):
    fake_response = FakeCompletion(json.dumps({"category": "unknown_category"}))
    monkeypatch.setattr(
        llm_client._client.chat.completions, "create", AsyncMock(return_value=fake_response)
    )

    result = await llm_client.classify_question("???")
    assert result["category"] == "none"


@pytest.mark.asyncio
async def test_generate_answer_returns_stripped_content(monkeypatch):
    fake_response = FakeCompletion("  Here is the answer.  ")
    monkeypatch.setattr(
        llm_client._client.chat.completions, "create", AsyncMock(return_value=fake_response)
    )

    answer = await llm_client.generate_answer("question", "context")
    assert answer == "Here is the answer."


@pytest.mark.asyncio
async def test_retries_once_then_raises_llm_error(monkeypatch):
    mock_create = AsyncMock(side_effect=GroqError("boom"))
    monkeypatch.setattr(llm_client._client.chat.completions, "create", mock_create)

    with pytest.raises(llm_client.LLMError):
        await llm_client.classify_question("test")
    assert mock_create.call_count == 2
