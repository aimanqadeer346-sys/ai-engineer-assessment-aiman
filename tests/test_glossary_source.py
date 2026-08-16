from app.glossary_source import search_glossary


def test_exact_term_match_ranks_first():
    results = search_glossary("What is overfitting?")
    assert results
    assert results[0]["term"] == "Overfitting"


def test_abbreviation_match():
    results = search_glossary("Can you explain RAG?")
    assert results
    assert results[0]["term"] == "Retrieval-Augmented Generation (RAG)"


def test_unrelated_question_returns_no_matches():
    results = search_glossary("What's the weather like today?")
    assert results == []


def test_top_k_limits_results():
    results = search_glossary("neural network deep learning transformer", top_k=2)
    assert len(results) <= 2
