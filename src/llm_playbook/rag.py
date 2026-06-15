"""Minimal, dependency-free RAG pipeline.

This module implements a small Retrieval-Augmented Generation pipeline that runs
entirely offline on the Python standard library:

* ``TfidfRetriever`` -- a clean, swappable retriever that tokenizes documents,
  builds a TF-IDF matrix, and ranks documents by cosine similarity.
* ``extractive_generate`` -- a deterministic "answerer" that selects the most
  relevant sentence(s) from the retrieved context. No LLM, no network, so the
  pipeline produces identical output on any machine.
* ``RagPipeline`` -- glue that wires a retriever to the answerer and exposes
  ``retrieve`` and ``generate``.

The retriever is defined behind a small protocol so you can swap TF-IDF for a
vector store or a hosted embedding model without touching the rest of the code.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

__all__ = [
    "Document",
    "RetrievedChunk",
    "Retriever",
    "TfidfRetriever",
    "RagPipeline",
    "tokenize",
    "split_sentences",
    "extractive_generate",
]

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def tokenize(text: str) -> list[str]:
    """Lowercase and split text into alphanumeric tokens."""
    return _TOKEN_RE.findall(text.lower())


def split_sentences(text: str) -> list[str]:
    """Split text into sentences on terminal punctuation."""
    parts = [s.strip() for s in _SENTENCE_RE.split(text.strip())]
    return [p for p in parts if p]


@dataclass(frozen=True)
class Document:
    """A single corpus document."""

    doc_id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieval result: a document plus its similarity score."""

    document: Document
    score: float


@runtime_checkable
class Retriever(Protocol):
    """Swappable retriever interface.

    Any object that can be fitted on a corpus and return ranked chunks for a
    query satisfies this protocol -- e.g. a vector store or a hosted embedding
    retriever could be dropped in place of ``TfidfRetriever``.
    """

    def index(self, documents: list[Document]) -> None: ...

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]: ...


class TfidfRetriever:
    """A TF-IDF retriever with cosine-similarity ranking.

    Pure standard library: no numpy, no sklearn. Document vectors are sparse
    dicts mapping term -> tf-idf weight, L2-normalized so cosine similarity is a
    plain dot product.
    """

    def __init__(self) -> None:
        self._documents: list[Document] = []
        self._doc_vectors: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}

    @property
    def size(self) -> int:
        """Number of indexed documents."""
        return len(self._documents)

    def index(self, documents: list[Document]) -> None:
        """Fit the retriever on a corpus and precompute document vectors."""
        self._documents = list(documents)
        n_docs = len(self._documents)
        if n_docs == 0:
            self._idf = {}
            self._doc_vectors = []
            return

        # Document frequency per term.
        df: Counter[str] = Counter()
        tokenized: list[list[str]] = []
        for doc in self._documents:
            tokens = tokenize(doc.text)
            tokenized.append(tokens)
            for term in set(tokens):
                df[term] += 1

        # Smoothed IDF: log((1 + N) / (1 + df)) + 1, always positive.
        self._idf = {
            term: math.log((1 + n_docs) / (1 + freq)) + 1.0 for term, freq in df.items()
        }

        self._doc_vectors = [self._vectorize(tokens) for tokens in tokenized]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        """Build an L2-normalized tf-idf vector from a token list."""
        if not tokens:
            return {}
        counts = Counter(tokens)
        total = len(tokens)
        vector: dict[str, float] = {}
        for term, count in counts.items():
            idf = self._idf.get(term)
            if idf is None:
                continue  # term unseen at index time -> no contribution
            vector[term] = (count / total) * idf
        norm = math.sqrt(sum(weight * weight for weight in vector.values()))
        if norm == 0.0:
            return {}
        return {term: weight / norm for term, weight in vector.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        """Cosine similarity of two L2-normalized sparse vectors (a dot product)."""
        if not a or not b:
            return 0.0
        # Iterate over the smaller vector for speed.
        if len(a) > len(b):
            a, b = b, a
        return sum(weight * b.get(term, 0.0) for term, weight in a.items())

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        """Return the top-``k`` documents ranked by cosine similarity."""
        if k <= 0:
            raise ValueError("k must be a positive integer")
        if not self._documents:
            return []
        query_vec = self._vectorize(tokenize(query))
        scored = [
            RetrievedChunk(document=doc, score=self._cosine(query_vec, vec))
            for doc, vec in zip(self._documents, self._doc_vectors)
        ]
        # Stable sort by score desc, then by doc_id for determinism.
        scored.sort(key=lambda c: (-c.score, c.document.doc_id))
        return [c for c in scored[:k] if c.score > 0.0]


def extractive_generate(query: str, context: list[RetrievedChunk]) -> str:
    """Deterministic offline answerer.

    Picks the sentence from the retrieved context most similar to the query
    (token-overlap scored by the same TF-IDF idea, locally). Returns a grounded,
    reproducible answer with no model call. If nothing overlaps, says so.
    """
    if not context:
        return "I don't have enough information in the provided context to answer that."

    query_terms = set(tokenize(query))
    if not query_terms:
        return "Please provide a question."

    best_sentence = ""
    best_score = 0.0
    for chunk in context:
        for sentence in split_sentences(chunk.document.text):
            sentence_terms = tokenize(sentence)
            if not sentence_terms:
                continue
            overlap = sum(1 for t in sentence_terms if t in query_terms)
            # Normalize by sentence length to avoid favoring long sentences.
            score = overlap / math.sqrt(len(sentence_terms))
            if score > best_score:
                best_score = score
                best_sentence = sentence

    if best_score == 0.0:
        return "I don't have enough information in the provided context to answer that."
    return best_sentence


class RagPipeline:
    """End-to-end RAG: retrieve relevant context, then answer extractively."""

    def __init__(self, retriever: Retriever | None = None) -> None:
        self.retriever: Retriever = retriever or TfidfRetriever()

    def index(self, documents: list[Document]) -> None:
        """Index a corpus into the underlying retriever."""
        self.retriever.index(documents)

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        """Retrieve the top-``k`` context chunks for a query."""
        return self.retriever.retrieve(query, k=k)

    def generate(self, query: str, context: list[RetrievedChunk]) -> str:
        """Generate a deterministic, grounded answer from retrieved context."""
        return extractive_generate(query, context)

    def answer(self, query: str, k: int = 3) -> tuple[str, list[RetrievedChunk]]:
        """Convenience: retrieve and generate in one call.

        Returns the answer and the context that produced it (useful for evals).
        """
        context = self.retrieve(query, k=k)
        return self.generate(query, context), context
