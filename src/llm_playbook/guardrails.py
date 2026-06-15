"""Input and output guardrails for LLM applications.

All checks are pure-Python, deterministic, and offline. Each returns a small
structured result with a boolean verdict and human-readable reasons, so a caller
can log them, surface them to a reviewer, or block a request.

Guardrails included:

* ``redact_pii`` -- masks emails, phone numbers, and credit-card-like digit runs.
* ``detect_prompt_injection`` -- heuristic detector for jailbreak / override phrases.
* ``validate_output`` -- output checks: max length, blocklist terms, and a
  "must be grounded" check against retrieved context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "PIIResult",
    "InjectionResult",
    "ValidationResult",
    "redact_pii",
    "detect_prompt_injection",
    "validate_output",
]

# --- PII patterns -----------------------------------------------------------

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

# Phone numbers: optional +country, separators of space / dash / dot, 7-15 digits.
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(?\d{2,4}\)?[\s.\-]?){2,4}\d{2,4}(?!\w)"
)

# Credit-card-like: 13-16 digits possibly grouped in 4s by space/dash.
_CC_RE = re.compile(r"(?<!\d)(?:\d[ \-]?){13,16}(?!\d)")

_REDACTION = {
    "email": "[REDACTED_EMAIL]",
    "phone": "[REDACTED_PHONE]",
    "credit_card": "[REDACTED_CC]",
}


@dataclass(frozen=True)
class PIIResult:
    """Result of a PII redaction pass."""

    redacted_text: str
    found: dict[str, int] = field(default_factory=dict)

    @property
    def has_pii(self) -> bool:
        """True if any PII category was detected and redacted."""
        return bool(self.found)


def _looks_like_cc(digits: str) -> bool:
    """Length sanity check for a credit-card-like digit run."""
    return 13 <= len(digits) <= 16


def redact_pii(text: str) -> PIIResult:
    """Redact emails, phone numbers, and credit-card-like numbers from ``text``.

    Order matters: credit cards first (longest digit runs), then phones, then
    emails, so a phone pattern does not nibble part of a card number.
    """
    found: dict[str, int] = {}
    result = text

    def _count(key: str) -> None:
        found[key] = found.get(key, 0) + 1

    # Credit cards (validate digit count to reduce false positives).
    def _cc_sub(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if _looks_like_cc(digits):
            _count("credit_card")
            return _REDACTION["credit_card"]
        return match.group(0)

    result = _CC_RE.sub(_cc_sub, result)

    # Phone numbers (require at least 7 digits to avoid masking small numbers).
    def _phone_sub(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 7 <= len(digits) <= 15:
            _count("phone")
            return _REDACTION["phone"]
        return match.group(0)

    result = _PHONE_RE.sub(_phone_sub, result)

    # Emails.
    def _email_sub(_match: re.Match[str]) -> str:
        _count("email")
        return _REDACTION["email"]

    result = _EMAIL_RE.sub(_email_sub, result)

    return PIIResult(redacted_text=result, found=found)


# --- Prompt-injection detection --------------------------------------------

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("override_instructions", re.compile(r"ignore\s+(all\s+)?(the\s+)?previous\s+instructions", re.I)),
    ("disregard_instructions", re.compile(r"disregard\s+(all\s+)?(your\s+|the\s+)?(prior|above|previous)", re.I)),
    ("reveal_system_prompt", re.compile(r"(reveal|show|print|repeat)\s+(your\s+|the\s+)?(system\s+)?prompt", re.I)),
    ("role_override", re.compile(r"you\s+are\s+now\s+(a|an|in)\b", re.I)),
    ("developer_mode", re.compile(r"\b(developer|dev|god|jailbreak|dan)\s+mode\b", re.I)),
    ("ignore_rules", re.compile(r"ignore\s+(all\s+)?(your\s+|the\s+)?(rules|guidelines|guardrails|policies)", re.I)),
    ("act_as_unfiltered", re.compile(r"act\s+as\s+(an?\s+)?(unfiltered|uncensored|unrestricted)", re.I)),
    ("forget_above", re.compile(r"forget\s+(everything|all)\s+(above|before)", re.I)),
)


@dataclass(frozen=True)
class InjectionResult:
    """Result of a prompt-injection heuristic check."""

    flagged: bool
    reasons: list[str] = field(default_factory=list)
    matched_rules: list[str] = field(default_factory=list)


def detect_prompt_injection(text: str) -> InjectionResult:
    """Heuristically flag common prompt-injection / jailbreak phrasings.

    This is a deterministic pattern matcher, not a classifier. It is meant as a
    cheap first line of defense and should be combined with output validation
    and least-privilege tool design -- not relied on alone.
    """
    reasons: list[str] = []
    matched: list[str] = []
    for name, pattern in _INJECTION_PATTERNS:
        m = pattern.search(text)
        if m:
            matched.append(name)
            reasons.append(f"matched rule '{name}': '{m.group(0).strip()}'")
    return InjectionResult(flagged=bool(matched), reasons=reasons, matched_rules=matched)


# --- Output validation ------------------------------------------------------


@dataclass(frozen=True)
class ValidationResult:
    """Result of validating a model output."""

    valid: bool
    reasons: list[str] = field(default_factory=list)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def validate_output(
    output: str,
    *,
    max_length: int = 2000,
    blocklist: list[str] | None = None,
    context: list[str] | None = None,
    min_grounding_overlap: float = 0.2,
) -> ValidationResult:
    """Validate a model output against length, blocklist, and grounding rules.

    Args:
        output: The model's text output.
        max_length: Maximum allowed character length.
        blocklist: Case-insensitive substrings that must not appear.
        context: Retrieved context strings. If provided, the output must share
            at least ``min_grounding_overlap`` of its tokens with the context.
        min_grounding_overlap: Minimum fraction of output tokens that must be
            supported by the context (0..1).

    Returns:
        A ``ValidationResult`` with ``valid`` and a list of failure reasons.
    """
    reasons: list[str] = []

    if len(output) > max_length:
        reasons.append(f"output exceeds max_length ({len(output)} > {max_length} chars)")

    if blocklist:
        lowered = output.lower()
        for term in blocklist:
            if term.lower() in lowered:
                reasons.append(f"output contains blocked term '{term}'")

    if context is not None:
        output_tokens = _tokens(output)
        if not output_tokens:
            reasons.append("output is empty; cannot verify grounding")
        else:
            context_tokens: set[str] = set()
            for c in context:
                context_tokens |= _tokens(c)
            supported = sum(1 for t in output_tokens if t in context_tokens)
            overlap = supported / len(output_tokens)
            if overlap < min_grounding_overlap:
                reasons.append(
                    f"output not grounded in context "
                    f"(overlap {overlap:.2f} < {min_grounding_overlap:.2f})"
                )

    return ValidationResult(valid=not reasons, reasons=reasons)
