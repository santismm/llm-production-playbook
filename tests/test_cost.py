"""Tests for the cost & latency estimator."""

from __future__ import annotations

import pytest

from llm_playbook import MODEL_TIERS, Workload, estimate, get_tier


def test_tier_table_has_generic_names():
    assert set(MODEL_TIERS) == {"frontier", "mid", "small"}


def test_get_tier_unknown_raises():
    with pytest.raises(KeyError):
        get_tier("does-not-exist")


def test_cost_math_is_correct():
    # 1000 requests, 100 input + 100 output tokens each on the "small" tier.
    workload = Workload(n_requests=1000, avg_input_tokens=100, avg_output_tokens=100)
    est = estimate(workload, "small")
    tier = get_tier("small")

    assert est.total_input_tokens == 100_000
    assert est.total_output_tokens == 100_000

    expected_input = (100_000 / 1_000_000) * tier.input_usd_per_1m
    expected_output = (100_000 / 1_000_000) * tier.output_usd_per_1m
    assert est.input_cost_usd == pytest.approx(expected_input, rel=1e-6)
    assert est.output_cost_usd == pytest.approx(expected_output, rel=1e-6)
    assert est.total_cost_usd == pytest.approx(expected_input + expected_output, rel=1e-6)


def test_frontier_costs_more_than_small():
    workload = Workload(n_requests=100, avg_input_tokens=500, avg_output_tokens=500)
    frontier = estimate(workload, "frontier")
    small = estimate(workload, "small")
    assert frontier.total_cost_usd > small.total_cost_usd


def test_concurrency_reduces_total_latency():
    serial = estimate(
        Workload(n_requests=100, avg_input_tokens=10, avg_output_tokens=100, concurrency=1),
        "mid",
    )
    parallel = estimate(
        Workload(n_requests=100, avg_input_tokens=10, avg_output_tokens=100, concurrency=10),
        "mid",
    )
    assert parallel.total_latency_s < serial.total_latency_s
    # Per-request latency is unaffected by concurrency.
    assert parallel.per_request_latency_s == serial.per_request_latency_s


def test_invalid_workload_raises():
    with pytest.raises(ValueError):
        Workload(n_requests=-1, avg_input_tokens=10, avg_output_tokens=10)
    with pytest.raises(ValueError):
        Workload(n_requests=1, avg_input_tokens=10, avg_output_tokens=10, concurrency=0)
