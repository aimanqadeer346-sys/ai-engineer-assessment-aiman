from app import glossary_source, llm_client, superhero_source
from app.schemas import AskResponse, Source
from app.superhero_source import SuperheroAPIError


async def answer_question(question: str) -> AskResponse:
    """Core pipeline: classify the question, gather context from whichever
    source(s) apply, generate a grounded answer, and report honestly where
    each piece of context came from (or didn't)."""
    classification = await llm_client.classify_question(question)
    category = classification["category"]
    hero_name = classification.get("hero_name")

    context_parts: list[str] = []
    sources: list[Source] = []

    if category in ("glossary", "both"):
        matches = glossary_source.search_glossary(question)
        if matches:
            terms = ", ".join(match["term"] for match in matches)
            context_parts.append(
                "AI/ML Glossary entries:\n"
                + "\n".join(f"- {m['term']}: {m['definition']}" for m in matches)
            )
            sources.append(Source(type="glossary", detail=f"Matched glossary terms: {terms}"))
        else:
            sources.append(
                Source(type="glossary", detail="No matching glossary term found for this question")
            )

    if category in ("superhero", "both"):
        if hero_name:
            try:
                hero = await superhero_source.search_superhero(hero_name)
                context_parts.append(
                    "Superhero data:\n" + superhero_source.format_hero_context(hero)
                )
                sources.append(
                    Source(
                        type="superhero",
                        detail=f"Superhero API lookup for '{hero_name}' (found: {hero.get('name')})",
                    )
                )
            except SuperheroAPIError as exc:
                sources.append(
                    Source(
                        type="llm_general_knowledge",
                        detail=(
                            f"Superhero API lookup for '{hero_name}' failed ({exc}); "
                            "answer falls back to the model's general knowledge"
                        ),
                    )
                )
        else:
            sources.append(
                Source(
                    type="llm_general_knowledge",
                    detail=(
                        "Question appeared to be about a superhero but no specific character "
                        "name was identified; answer falls back to the model's general knowledge"
                    ),
                )
            )

    if category == "none":
        sources.append(
            Source(
                type="none",
                detail="Question is out of scope for the AI/ML glossary and Superhero API",
            )
        )

    context_text = "\n\n".join(context_parts)
    answer = await llm_client.generate_answer(question, context_text)

    return AskResponse(answer=answer, sources=sources)
