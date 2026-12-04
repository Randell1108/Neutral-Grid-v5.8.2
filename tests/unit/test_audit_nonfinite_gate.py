"""Decision-time numeric validity regressions; no market or account access."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from neutralgrid.validation.microstructure_hard_gate import MicrostructureHardGate


def _evaluate(**overrides):
    values = dict(round_trip_cost_pct=0.2, spread_cost_pct=0.05,
                  funding_cost_pct=-0.1, sufficient_liquidity=True,
                  profit_per_grid_pct=0.8, dynamic_profit_floor_pct=None)
    values.update(overrides)
    gate = MicrostructureHardGate(SimpleNamespace(
        max_round_trip_pct=0.5, max_spread_to_profit_ratio=0.3,
        max_funding_drag_pct=0.5))
    return gate.evaluate(**values)


@pytest.mark.parametrize("field,code", [
    ("round_trip_cost_pct", "round_trip_cost"),
    ("spread_cost_pct", "spread_cost"),
    ("funding_cost_pct", "funding_cost"),
    ("profit_per_grid_pct", "profit_per_grid"),
])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_decision_input_rejected(field, code, value):
    result = _evaluate(**{field: value})
    assert result.passed is False
    assert f"data_invalid:{code}" in result.rejection_codes


@pytest.mark.parametrize("field,code", [
    ("round_trip_cost_pct", "round_trip_cost"),
    ("spread_cost_pct", "spread_cost"),
    ("funding_cost_pct", "funding_cost"),
    ("profit_per_grid_pct", "profit_per_grid"),
])
def test_missing_decision_input_preserves_missing_code(field, code):
    result = _evaluate(**{field: None})
    assert result.passed is False
    assert f"data_missing:{code}" in result.rejection_codes


@pytest.mark.parametrize("floor", [None, float("nan"), float("inf"), 100.0])
def test_telemetry_only_profit_floor_does_not_become_gate(floor):
    assert _evaluate(dynamic_profit_floor_pct=floor).passed is True


def test_finite_signed_funding_and_equal_thresholds_preserved():
    assert _evaluate(round_trip_cost_pct=0.5, spread_cost_pct=0.24,
                     funding_cost_pct=-0.5).passed is True


@pytest.mark.parametrize("profit", [0.0, -1.0])
def test_nonpositive_finite_profit_retains_existing_rejection(profit):
    result = _evaluate(profit_per_grid_pct=profit)
    assert result.passed is False
    assert any(code.startswith("spread_to_profit_too_high")
               for code in result.rejection_codes)


def test_estimator_nan_funding_reaches_gate_and_fails_closed():
    from neutralgrid.validation.microstructure import MicrostructureEstimator

    costs = MicrostructureEstimator().estimate_costs(
        order_book={"bids": [[100.0, 1000.0]], "asks": [[100.01, 1000.0]]},
        funding_rate=float("nan"), volatility_pct=1.0)
    gate = MicrostructureHardGate(SimpleNamespace(
        max_round_trip_pct=0.5, max_spread_to_profit_ratio=0.3,
        max_funding_drag_pct=0.5))
    result = gate.evaluate_from_costs(ms_costs=costs, profit_per_grid_pct=0.8)
    assert result.passed is False
    assert "data_invalid:funding_cost" in result.rejection_codes
