"""llm_playbook -- a practical, offline playbook for taking LLMs to production.

Public API:

* RAG:        ``Document``, ``RetrievedChunk``, ``TfidfRetriever``, ``RagPipeline``
* Guardrails: ``redact_pii``, ``detect_prompt_injection``, ``validate_output``
* Evals:      ``EvalCase``, ``evaluate``, ``groundedness``, ``context_precision``
* Cost:       ``Workload``, ``estimate``, ``MODEL_TIERS``

Everything runs on the Python standard library, with no network calls.
"""

from __future__ import annotations

from .cost import (
    MODEL_TIERS,
    CostEstimate,
    ModelTier,
    Workload,
    estimate,
    get_tier,
)
from .evals import (
    CaseResult,
    EvalCase,
    EvalReport,
    answer_match,
    context_precision,
    evaluate,
    groundedness,
)
from .guardrails import (
    InjectionResult,
    PIIResult,
    ValidationResult,
    detect_prompt_injection,
    redact_pii,
    validate_output,
)
from .rag import (
    Document,
    RagPipeline,
    RetrievedChunk,
    Retriever,
    TfidfRetriever,
    extractive_generate,
    split_sentences,
    tokenize,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # rag
    "Document",
    "RetrievedChunk",
    "Retriever",
    "TfidfRetriever",
    "RagPipeline",
    "extractive_generate",
    "tokenize",
    "split_sentences",
    # guardrails
    "PIIResult",
    "InjectionResult",
    "ValidationResult",
    "redact_pii",
    "detect_prompt_injection",
    "validate_output",
    # evals
    "EvalCase",
    "CaseResult",
    "EvalReport",
    "groundedness",
    "context_precision",
    "answer_match",
    "evaluate",
    # cost
    "ModelTier",
    "MODEL_TIERS",
    "Workload",
    "CostEstimate",
    "estimate",
    "get_tier",
]
