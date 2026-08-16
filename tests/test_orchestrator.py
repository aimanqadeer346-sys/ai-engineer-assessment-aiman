from unittest.mock import AsyncMock

import pytest

from app import orchestrator
from app.superhero_source import SuperheroAPIError


@pytest.mark.asyncio
async def test_glossary_only_question(monkeypatch):
    monkeypatch.setattr(
        orchestrator.llm_client,
        "classify_question",
        AsyncMock(return_value={"category": "glossary", "hero_name": None}),
    )
    monkeypatch.setattr(
        orchestrator.glossary_source,
        "search_glossary",
        lambda question, top_k=3: [{"term": "Overfitting", "definition": "..."}],
    )
    monkeypatch.setattr(
        orchestrator.llm_client, "generate_answer", AsyncMock(return_value="Overfitting is ...")
    )

    result = await orchestrator.answer_question("What is overfitting?")

    assert result.answer == "Overfitting is ..."
    assert len(result.sources) == 1
    assert result.sources[0].type == "glossary"
    assert "Overfitting" in result.sources[0].detail


@pytest.mark.asyncio
async def test_superhero_found_question(monkeypatch):
    monkeypatch.setattr(
        orchestrator.llm_client,
        "classify_question",
        AsyncMock(return_value={"category": "superhero", "hero_name": "Batman"}),
    )
    monkeypatch.setattr(
        orchestrator.superhero_source,
        "search_superhero",
        AsyncMock(return_value={"name": "Batman", "biography": {}, "powerstats": {}}),
    )
    monkeypatch.setattr(
        orchestrator.llm_client, "generate_answer", AsyncMock(return_value="Batman is ...")
    )

    result = await orchestrator.answer_question("Who is Batman?")

    assert result.sources[0].type == "superhero"
    assert "Batman" in result.sources[0].detail


@pytest.mark.asyncio
async def test_superhero_not_found_falls_back_to_general_knowledge(monkeypatch):
    monkeypatch.setattr(
        orchestrator.llm_client,
        "classify_question",
        AsyncMock(return_value={"category": "superhero", "hero_name": "Nonexistent Hero XYZ"}),
    )
    monkeypatch.setattr(
        orchestrator.superhero_source,
        "search_superhero",
        AsyncMock(side_effect=SuperheroAPIError("not found")),
    )
    monkeypatch.setattr(
        orchestrator.llm_client,
        "generate_answer",
        AsyncMock(return_value="I don't know that hero."),
    )

    result = await orchestrator.answer_question("Who is Nonexistent Hero XYZ?")

    assert result.sources[0].type == "llm_general_knowledge"


@pytest.mark.asyncio
async def test_superhero_without_extracted_name(monkeypatch):
    monkeypatch.setattr(
        orchestrator.llm_client,
        "classify_question",
        AsyncMock(return_value={"category": "superhero", "hero_name": None}),
    )
    monkeypatch.setattr(
        orchestrator.llm_client, "generate_answer", AsyncMock(return_value="Superheroes are ...")
    )

    result = await orchestrator.answer_question("Tell me about superheroes in general")

    assert result.sources[0].type == "llm_general_knowledge"


@pytest.mark.asyncio
async def test_both_category_combines_sources(monkeypatch):
    monkeypatch.setattr(
        orchestrator.llm_client,
        "classify_question",
        AsyncMock(return_value={"category": "both", "hero_name": "Iron Man"}),
    )
    monkeypatch.setattr(
        orchestrator.glossary_source,
        "search_glossary",
        lambda question, top_k=3: [{"term": "Neural Network", "definition": "..."}],
    )
    monkeypatch.setattr(
        orchestrator.superhero_source,
        "search_superhero",
        AsyncMock(return_value={"name": "Iron Man", "biography": {}, "powerstats": {}}),
    )
    monkeypatch.setattr(
        orchestrator.llm_client, "generate_answer", AsyncMock(return_value="Combined answer")
    )

    result = await orchestrator.answer_question("Compare a neural network to Iron Man's JARVIS")

    types = {source.type for source in result.sources}
    assert types == {"glossary", "superhero"}


@pytest.mark.asyncio
async def test_none_category_reports_out_of_scope(monkeypatch):
    monkeypatch.setattr(
        orchestrator.llm_client,
        "classify_question",
        AsyncMock(return_value={"category": "none", "hero_name": None}),
    )
    monkeypatch.setattr(
        orchestrator.llm_client,
        "generate_answer",
        AsyncMock(return_value="I can only answer questions about AI/ML or superheroes."),
    )

    result = await orchestrator.answer_question("What's the weather today?")

    assert len(result.sources) == 1
    assert result.sources[0].type == "none"
