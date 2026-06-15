"""Offline evaluation harness for the RAG pipeline.

Metrics are deterministic and require no LLM judge, so the same inputs always
produce the same scores:

* ``groundedness`` -- fraction of answer tokens supported by the retrieved
  context (is the answer actually backed by what was retrieved?).
* ``context_precision`` -- fraction of retrieved chunks that are relevant to the
  expected answer (signal vs. noise in retrieval).
* ``answer_match`` -- exact / substring match of the answer against an expected
  answer.

``evaluate`` runs these over a list of ``EvalCase`` records and returns a
``EvalReport`` with per-case results and aggregate pass rates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .rag import RagPipeline, RetrievedChunk

__all__ = [
    "EvalCase",
    "CaseResult",
    "EvalReport",
    "groundedness",
    "context_precision",
    "answer_match",
    "evaluate",
]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def groundedness(answer: str, context: list[RetrievedChunk]) -> float:
    """Fraction of answer tokens that appear in the retrieved context (0..1)."""
    answer_tokens = _tokens(answer)
    if not answer_tokens:
        return 0.0
    context_tokens: set[str] = set()
    for chunk in context:
        context_tokens.update(_tokens(chunk.document.text))
    supported = sum(1 for t in answer_tokens if t in context_tokens)
    return supported / len(answer_tokens)


def context_precision(context: list[RetrievedChunk], expected_answer: str) -> float:
    """Fraction of retrieved chunks relevant to the expected answer (0..1).

    A chunk is "relevant" if it shares at least one content token with the
    expected answer. This is a coarse but useful proxy for retrieval quality.
    """
    if not context:
        return 0.0
    expected_tokens = set(_tokens(expected_answer))
    if not expected_tokens:
        return 0.0
    relevant = 0
    for chunk in context:
        chunk_tokens = set(_tokens(chunk.document.text))
        if chunk_tokens & expected_tokens:
            relevant += 1
    return relevant / len(context)


def answer_match(answer: str, expected: str, *, mode: str = "substring") -> bool:
    """Compare an answer to an expected string.

    ``mode`` is ``"exact"`` (normalized equality) or ``"substring"`` (expected
    appears within the answer, case-insensitive).
    """
    a = " ".join(_tokens(answer))
    e = " ".join(_tokens(expected))
    if mode == "exact":
        return a == e
    if mode == "substring":
        return e in a
    raise ValueError(f"unknown match mode: {mode!r}")


@dataclass(frozen=True)
class EvalCase:
    """A single evaluation case."""

    query: str
    expected_answer: str
    match_mode: str = "substring"


@dataclass(frozen=True)
class CaseResult:
    """Per-case evaluation result."""

    query: str
    answer: str
    expected_answer: str
    groundedness: float
    context_precision: float
    matched: bool

    @property
    def passed(self) -> bool:
        """A case passes if it matches the expected answer and is grounded."""
        return self.matched and self.groundedness > 0.0


@dataclass(frozen=True)
class EvalReport:
    """Aggregate evaluation report over many cases."""

    results: list[CaseResult] = field(default_factory=list)

    @property
    def n_cases(self) -> int:
        return len(self.results)

    @property
    def pass_rate(self) -> float:
        """Fraction of cases that passed (0..1)."""
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.passed) / len(self.results)

    @property
    def match_rate(self) -> float:
        """Fraction of cases whose answer matched the expected answer."""
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.matched) / len(self.results)

    @property
    def mean_groundedness(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.groundedness for r in self.results) / len(self.results)

    @property
    def mean_context_precision(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.context_precision for r in self.results) / len(self.results)

    def summary(self) -> str:
        """A compact, human-readable one-block summary."""
        return (
            f"cases={self.n_cases} "
            f"pass_rate={self.pass_rate:.2f} "
            f"match_rate={self.match_rate:.2f} "
            f"mean_groundedness={self.mean_groundedness:.2f} "
            f"mean_context_precision={self.mean_context_precision:.2f}"
        )


def evaluate(pipeline: RagPipeline, cases: list[EvalCase], k: int = 3) -> EvalReport:
    """Run the pipeline over ``cases`` and return an aggregate report."""
    results: list[CaseResult] = []
    for case in cases:
        answer, context = pipeline.answer(case.query, k=k)
        results.append(
            CaseResult(
                query=case.query,
                answer=answer,
                expected_answer=case.expected_answer,
                groundedness=groundedness(answer, context),
                context_precision=context_precision(context, case.expected_answer),
                matched=answer_match(answer, case.expected_answer, mode=case.match_mode),
            )
        )
    return EvalReport(results=results)
