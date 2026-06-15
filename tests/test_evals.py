"""Tests for the offline evaluation harness."""

from __future__ import annotations

from llm_playbook import (
    Document,
    EvalCase,
    RagPipeline,
    answer_match,
    context_precision,
    evaluate,
    groundedness,
)
from llm_playbook.rag import RetrievedChunk

CORPUS = [
    Document("rag", "RAG grounds a model in retrieved context to reduce hallucination."),
    Document("tfidf", "TF-IDF and cosine similarity rank documents against a query."),
]


def _chunks() -> list[RetrievedChunk]:
    return [RetrievedChunk(document=d, score=1.0) for d in CORPUS]


def test_groundedness_full_support():
    context = _chunks()
    score = groundedness("RAG grounds a model in retrieved context", context)
    assert score == 1.0


def test_groundedness_partial_support():
    context = _chunks()
    score = groundedness("RAG grounds bananas elephants", context)
    assert 0.0 < score < 1.0


def test_groundedness_empty_answer():
    assert groundedness("", _chunks()) == 0.0


def test_context_precision():
    context = _chunks()
    # Expected answer overlaps only the first chunk.
    precision = context_precision(context, "hallucination grounded context")
    assert 0.0 < precision <= 1.0


def test_answer_match_substring_and_exact():
    assert answer_match("the capital is paris", "paris")
    assert answer_match("paris", "paris", mode="exact")
    assert not answer_match("the capital is paris", "paris", mode="exact")


def test_evaluate_report_pass_rate():
    pipeline = RagPipeline()
    pipeline.index(CORPUS)
    cases = [
        EvalCase("how does RAG reduce hallucination", "context"),
        EvalCase("what ranks documents against a query", "cosine"),
    ]
    report = evaluate(pipeline, cases, k=2)
    assert report.n_cases == 2
    assert 0.0 <= report.pass_rate <= 1.0
    assert report.match_rate > 0.0
    assert "pass_rate" in report.summary()
