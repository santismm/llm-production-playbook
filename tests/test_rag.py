"""Tests for the TF-IDF retriever and offline answerer."""

from __future__ import annotations

import pytest

from llm_playbook import (
    Document,
    RagPipeline,
    TfidfRetriever,
    extractive_generate,
    tokenize,
)

CORPUS = [
    Document("cats", "Cats are small domesticated felines that purr and chase mice."),
    Document("dogs", "Dogs are loyal canines that bark and fetch sticks."),
    Document("astronomy", "A black hole is a region of spacetime where gravity is extreme."),
]


def _retriever() -> TfidfRetriever:
    r = TfidfRetriever()
    r.index(CORPUS)
    return r


def test_retriever_ranks_relevant_doc_first():
    r = _retriever()
    results = r.retrieve("which animal purrs and chases mice", k=3)
    assert results, "expected at least one result"
    assert results[0].document.doc_id == "cats"
    # Scores must be sorted descending.
    scores = [c.score for c in results]
    assert scores == sorted(scores, reverse=True)


def test_retriever_respects_k():
    r = _retriever()
    results = r.retrieve("animal", k=1)
    assert len(results) <= 1


def test_retriever_filters_zero_score():
    r = _retriever()
    # Query shares no tokens with any document.
    results = r.retrieve("quantum chromodynamics lagrangian", k=3)
    assert results == []


def test_retriever_invalid_k_raises():
    r = _retriever()
    with pytest.raises(ValueError):
        r.retrieve("cats", k=0)


def test_empty_index_returns_empty():
    r = TfidfRetriever()
    r.index([])
    assert r.size == 0
    assert r.retrieve("anything", k=3) == []


def test_tokenize_lowercases_and_splits():
    assert tokenize("Hello, World! 42") == ["hello", "world", "42"]


def test_extractive_generate_picks_grounded_sentence():
    r = _retriever()
    context = r.retrieve("what do dogs do", k=2)
    answer = extractive_generate("what do dogs do", context)
    assert "Dogs" in answer or "dogs" in answer.lower()


def test_extractive_generate_handles_no_context():
    answer = extractive_generate("anything", [])
    assert "don't have enough information" in answer


def test_pipeline_answer_returns_answer_and_context():
    pipeline = RagPipeline()
    pipeline.index(CORPUS)
    answer, context = pipeline.answer("loyal canines that bark", k=2)
    assert isinstance(answer, str) and answer
    assert context and context[0].document.doc_id == "dogs"
