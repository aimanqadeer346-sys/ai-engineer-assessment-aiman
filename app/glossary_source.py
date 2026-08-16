import csv
import re
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "ai_glossary.csv"

_STOPWORDS = {
    "what", "is", "a", "an", "the", "of", "in", "on", "for", "to", "and", "or",
    "are", "how", "does", "do", "explain", "tell", "me", "about", "define", "with",
}


@lru_cache(maxsize=1)
def load_glossary() -> list[dict]:
    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _aliases(term: str) -> list[str]:
    """A term like 'Large Language Model (LLM)' matches either the full
    phrase or its parenthetical abbreviation."""
    aliases = [term]
    match = re.search(r"\(([^)]+)\)", term)
    if match:
        aliases.append(match.group(1))
        aliases.append(re.sub(r"\s*\([^)]+\)", "", term).strip())
    return aliases


def _tokenize(text: str) -> set:
    return {
        w for w in re.findall(r"[a-zA-Z0-9]+", text.lower())
        if w not in _STOPWORDS and len(w) > 1
    }


def search_glossary(question: str, top_k: int = 3) -> list[dict]:
    """Score each glossary row against the question: an exact alias match
    (e.g. the term itself or its abbreviation appearing as a whole word)
    scores highest; otherwise fall back to token overlap between the
    question and the term's own words. Small dataset, so this simple
    scoring is reliable without needing embeddings."""
    glossary = load_glossary()
    question_lower = question.lower()
    question_tokens = _tokenize(question)

    scored = []
    for row in glossary:
        term = row["term"]
        best_score = 0.0

        for alias in _aliases(term):
            pattern = r"\b" + re.escape(alias.lower()) + r"\b"
            if re.search(pattern, question_lower):
                best_score = max(best_score, 100.0)

        if best_score == 0.0 and question_tokens:
            term_tokens = _tokenize(term)
            if term_tokens:
                overlap = len(term_tokens & question_tokens)
                if overlap:
                    best_score = max(best_score, overlap / len(term_tokens) * 10)

        if best_score > 0:
            scored.append((best_score, row))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [row for _, row in scored[:top_k]]
