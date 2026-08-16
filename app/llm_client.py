import json
import logging

from groq import AsyncGroq, GroqError

from app.config import settings

logger = logging.getLogger(__name__)

_client = AsyncGroq(api_key=settings.groq_api_key)

_VALID_CATEGORIES = {"glossary", "superhero", "both", "none"}

_CLASSIFY_SYSTEM_PROMPT = """You are a routing classifier for a chatbot that only knows about two things:
1. "glossary": AI/ML concepts and terminology (e.g. neural networks, overfitting, transformers).
2. "superhero": comic book / movie superheroes and supervillains (e.g. Batman, Iron Man).

Given the user's question, respond with ONLY a JSON object of the form:
{"category": "glossary" | "superhero" | "both" | "none", "hero_name": "<name>" | null}

- Use "both" only if the question clearly references both an AI/ML concept AND a specific superhero.
- Set "hero_name" to the specific superhero/character name mentioned, if any, otherwise null.
- Use "none" if the question is about neither topic.
Respond with the JSON object only, no other text."""

_ANSWER_SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the context provided below.
If context is provided, base your answer strictly on it and keep the answer concise (2-4 sentences).
If no context is provided because the question is out of scope, politely say you can only answer
questions about AI/ML concepts or superheroes, and do not make up an answer."""


class LLMError(Exception):
    pass


async def _create_completion(**kwargs):
    try:
        return await _client.chat.completions.create(**kwargs)
    except GroqError:
        try:
            return await _client.chat.completions.create(**kwargs)
        except GroqError as exc:
            raise LLMError(f"Groq call failed after retry: {exc}") from exc


async def classify_question(question: str) -> dict:
    response = await _create_completion(
        model=settings.groq_model,
        messages=[
            {"role": "system", "content": _CLASSIFY_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )

    raw = response.choices[0].message.content
    try:
        parsed = json.loads(raw)
        category = parsed.get("category")
        if category not in _VALID_CATEGORIES:
            raise ValueError(f"unexpected category: {category!r}")
        return {"category": category, "hero_name": parsed.get("hero_name")}
    except (json.JSONDecodeError, ValueError, AttributeError) as exc:
        logger.warning("Failed to parse classification response %r: %s", raw, exc)
        return {"category": "none", "hero_name": None}


async def generate_answer(question: str, context: str) -> str:
    user_content = (
        f"Context:\n{context}\n\nQuestion: {question}" if context else f"Question: {question}"
    )
    response = await _create_completion(
        model=settings.groq_model,
        messages=[
            {"role": "system", "content": _ANSWER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()
