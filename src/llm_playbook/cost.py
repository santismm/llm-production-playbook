"""Token-based cost and latency estimator.

A back-of-the-envelope planner for LLM workloads. Given a workload (number of
requests and average input/output token counts) and a model tier, it estimates
total token spend, dollar cost, and wall-clock latency.

IMPORTANT: the numbers in ``MODEL_TIERS`` are ILLUSTRATIVE, round figures for
teaching the math. They use GENERIC tier names ("frontier", "mid", "small") and
are NOT the official prices or throughput of any specific vendor or model.
Always plug in your provider's current published rates before making decisions.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "ModelTier",
    "MODEL_TIERS",
    "Workload",
    "CostEstimate",
    "estimate",
    "get_tier",
]


@dataclass(frozen=True)
class ModelTier:
    """A representative model price/performance tier.

    Attributes:
        name: Generic tier label.
        input_usd_per_1m: Illustrative USD per 1M input tokens.
        output_usd_per_1m: Illustrative USD per 1M output tokens.
        tokens_per_sec: Illustrative output throughput (tokens/second).
        first_token_latency_s: Illustrative time-to-first-token in seconds.
    """

    name: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    tokens_per_sec: float
    first_token_latency_s: float


# ILLUSTRATIVE figures only -- generic tiers, not any vendor's official pricing.
MODEL_TIERS: dict[str, ModelTier] = {
    "frontier": ModelTier(
        name="frontier",
        input_usd_per_1m=5.00,
        output_usd_per_1m=15.00,
        tokens_per_sec=60.0,
        first_token_latency_s=0.60,
    ),
    "mid": ModelTier(
        name="mid",
        input_usd_per_1m=1.00,
        output_usd_per_1m=3.00,
        tokens_per_sec=110.0,
        first_token_latency_s=0.35,
    ),
    "small": ModelTier(
        name="small",
        input_usd_per_1m=0.15,
        output_usd_per_1m=0.60,
        tokens_per_sec=180.0,
        first_token_latency_s=0.20,
    ),
}


def get_tier(name: str) -> ModelTier:
    """Look up a model tier by name, raising a clear error if unknown."""
    try:
        return MODEL_TIERS[name]
    except KeyError:
        valid = ", ".join(sorted(MODEL_TIERS))
        raise KeyError(f"unknown tier {name!r}; choose one of: {valid}") from None


@dataclass(frozen=True)
class Workload:
    """A workload to estimate.

    Attributes:
        n_requests: Number of requests in the workload.
        avg_input_tokens: Average input (prompt) tokens per request.
        avg_output_tokens: Average output (completion) tokens per request.
        concurrency: Number of requests served in parallel (>= 1). Affects only
            wall-clock latency, not cost.
    """

    n_requests: int
    avg_input_tokens: int
    avg_output_tokens: int
    concurrency: int = 1

    def __post_init__(self) -> None:
        if self.n_requests < 0:
            raise ValueError("n_requests must be >= 0")
        if self.avg_input_tokens < 0 or self.avg_output_tokens < 0:
            raise ValueError("token counts must be >= 0")
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")


@dataclass(frozen=True)
class CostEstimate:
    """The result of estimating a workload against a tier."""

    tier: str
    total_input_tokens: int
    total_output_tokens: int
    input_cost_usd: float
    output_cost_usd: float
    total_cost_usd: float
    per_request_latency_s: float
    total_latency_s: float

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    def summary(self) -> str:
        """Compact, human-readable summary (costs are illustrative)."""
        return (
            f"tier={self.tier} "
            f"requests_tokens={self.total_tokens:,} "
            f"cost=${self.total_cost_usd:,.4f} "
            f"per_request_latency={self.per_request_latency_s:.2f}s "
            f"total_latency={self.total_latency_s:.1f}s "
            f"(illustrative)"
        )


def estimate(workload: Workload, tier_name: str) -> CostEstimate:
    """Estimate cost and latency for a workload on a given tier.

    Cost = (input_tokens / 1e6) * input_rate + (output_tokens / 1e6) * output_rate.
    Per-request latency = first_token_latency + output_tokens / tokens_per_sec.
    Total latency assumes requests are spread across ``concurrency`` workers.
    """
    tier = get_tier(tier_name)

    total_input = workload.n_requests * workload.avg_input_tokens
    total_output = workload.n_requests * workload.avg_output_tokens

    input_cost = (total_input / 1_000_000) * tier.input_usd_per_1m
    output_cost = (total_output / 1_000_000) * tier.output_usd_per_1m
    total_cost = input_cost + output_cost

    per_request_latency = tier.first_token_latency_s + (
        workload.avg_output_tokens / tier.tokens_per_sec if tier.tokens_per_sec else 0.0
    )

    # Wall-clock for the batch: requests fan out across concurrency workers.
    batches = -(-workload.n_requests // workload.concurrency)  # ceil division
    total_latency = batches * per_request_latency

    return CostEstimate(
        tier=tier.name,
        total_input_tokens=total_input,
        total_output_tokens=total_output,
        input_cost_usd=round(input_cost, 6),
        output_cost_usd=round(output_cost, 6),
        total_cost_usd=round(total_cost, 6),
        per_request_latency_s=round(per_request_latency, 4),
        total_latency_s=round(total_latency, 2),
    )
