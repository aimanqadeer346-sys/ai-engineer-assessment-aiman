# AI Glossary & Superhero Chatbot

A FastAPI service with a single endpoint, `POST /ask`, that answers natural-language
questions about either of two sources:

- an **AI/ML glossary** — a small, hand-curated CSV of ~70 terms and definitions
  ([app/data/ai-glossary.csv](app/data/ai-glossary.csv))
- **superheroes** — via the [Superhero API](https://superheroapi.com/)

The bot decides which source(s) a question needs using an LLM call (Groq), gathers
context from the relevant source(s), generates the final answer with a second Groq
call, and always reports where the information came from.

## Setup

1. `python -m venv .venv` and activate it
   (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS/Linux)
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and fill in your keys:
   - `GROQ_API_KEY` — from [console.groq.com](https://console.groq.com) (free, email signup)
   - `SUPERHERO_API_TOKEN` — from [superheroapi.com](https://superheroapi.com/) (free, sign in with GitHub)

## Run

```
uvicorn app.main:app --reload
```

Then try it:

```bash
# Glossary only
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is overfitting in machine learning?"}'

# Superhero only
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Who is Batman?"}'

# Both sources at once
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Explain neural networks and tell me about Iron Man"}'

# Out of scope (neither source applies)
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Who is the president of France?"}'
```

Every response looks like:

```json
{
  "answer": "...",
  "sources": [
    {"type": "glossary", "detail": "Matched glossary terms: Neural Network"},
    {"type": "superhero", "detail": "Superhero API lookup for 'Iron Man' (found: Iron Man)"}
  ]
}
```

`sources[].type` is one of `glossary`, `superhero`, `llm_general_knowledge` (the model
answered from its own knowledge because a lookup wasn't possible), or `none` (question
was out of scope for both sources).

## Examples

**AI/ML glossary question**
![AI glossary example](screenshots/AiGlossary.png)

**Superhero question**
![Superhero example](screenshots/SuperHero.png)

**Both sources at once**
![Both sources example](screenshots/BothSources.png)

**Out-of-scope question**
![Out of scope example](screenshots/OutOfScope.png)

## Tests

```
pytest -v
```

All 23 tests run without real API keys or network access — the Groq and Superhero API
calls are monkeypatched. They cover: glossary retrieval scoring, LLM response
parsing/fallback behavior, the orchestrator's source-selection logic per category, and
`/ask` input validation.

## Design decisions & corners cut

- **Routing**: one Groq call classifies the question into `glossary` / `superhero` /
  `both` / `none` and extracts a hero name if present, rather than keyword matching.
  More robust to phrasing, at the cost of an extra LLM round-trip per request.
- **Glossary retrieval**: simple keyword/substring + token-overlap scoring
  ([app/glossary_source.py](app/glossary_source.py)) instead of embeddings — the
  dataset is ~70 rows, so this is reliable and avoids adding a vector store.
- **Dataset**: a self-curated glossary rather than a downloaded CSV, so the content is
  clean and every entry is something I can personally vouch for/explain.
- **Superhero API**: only the first search result is used; no merging of multiple
  same-named characters.
- **Honesty about sourcing**: if the question seems superhero-related but no specific
  name was extracted, or the Superhero API lookup fails, the response is labeled
  `llm_general_knowledge` rather than falsely claiming a source was used.
- **No conversation memory, caching, auth, or rate limiting** — out of scope for this
  assessment; each `/ask` call is independent.
- **Error handling**: invalid input → 422 (via Pydantic validation), Groq failures →
  one retry then 502, Superhero API failures are caught and folded into the response
  instead of failing the whole request.
