"""Focused regression tests for the canonical-winner profit-per-grid gate.

Covers the exact inverse, the gross-to-net floor conversion, floor precedence,
boundary feasibility at seven intervals, the narrow-band classification, and the
cap diagnosis that must precede any repair.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from neutralgrid.core.config import get_config
from neutralgrid.grid.calculator import GridCalculator
from neutralgrid.grid.formulas import (
    effective_fee_rate,
    net_floor_from_gross,
    profit_pct_from_spacing,
    required_spacing_for_profit,
)

C = 0.0002
COHORT = 0.527


def _vres(low: float, high: float):
    mid = (low + high) / 2.0
    return SimpleNamespace(
        symbol="GATETESTUSDT",
        is_valid=True,
        range_high=high,
        range_low=low,
        current_price=mid,
        atr_1m=mid * 0.001,
    )


def _boundary_high(low: float, k_pct: float, n: int = 7) -> float:
    spacing = required_spacing_for_profit(k_pct, C)
    return low * (1.0 + spacing) ** n


@pytest.mark.parametrize("k", [0.29, 0.459, 0.527, 0.607, 0.69, 1.0, 1.94])
def test_exact_inverse_identity(k: float) -> None:
    spacing = required_spacing_for_profit(k, C)
    assert abs(profit_pct_from_spacing(spacing, C) - k) < 1e-9


@pytest.mark.parametrize("micro", [0.0878, 0.2955, 0.9215, 1.9424])
def test_net_floor_round_trips_to_gross(micro: float) -> None:
    net = net_floor_from_gross(micro, C)
    gross = (net / 100.0 + 2.0 * C) / (1.0 - C) * 100.0
    assert abs(gross - micro) < 1e-9


def test_spacing_is_never_below_required() -> None:
    calc = GridCalculator()
    for k in (0.527, 0.69, 1.2):
        required = required_spacing_for_profit(k, C)
        spacing = calc.calculate_grid_spacing(0.0, 100.0, 2.0, min_profit_pct_override=k)
        assert spacing >= required - 1e-12
        assert spacing <= float(get_config().grid.max_spacing_pct) + 1e-12


def test_exact_boundary_is_valid_at_seven_intervals() -> None:
    calc = GridCalculator()
    high = _boundary_high(100.0, COHORT)
    params = calc.generate_params(_vres(100.0, high), min_profit_pct=COHORT)
    assert params.is_valid, params.reason
    assert params.num_grids == 7
    assert params.profit_per_grid_pct is not None
    assert params.profit_per_grid_pct >= COHORT - 1e-9


def test_narrow_band_reports_band_too_narrow() -> None:
    calc = GridCalculator()
    params = calc.generate_params(_vres(100.0, 103.0), min_profit_pct=COHORT)
    assert params.is_valid is False
    assert str(params.reason).startswith("band_too_narrow_for_floor")


def test_floor_above_cap_is_diagnosed_before_repair() -> None:
    calc = GridCalculator()
    params = calc.generate_params(_vres(80.0, 100.0), min_profit_pct=3.5)
    assert params.is_valid is False
    assert str(params.reason).startswith("profit_floor_exceeds_spacing_cap")


def test_missing_floor_falls_back_to_cohort() -> None:
    calc = GridCalculator()
    high = _boundary_high(100.0, COHORT)
    params = calc.generate_params(_vres(100.0, high), min_profit_pct=None)
    assert params.is_valid, params.reason
    assert params.num_grids == 7


def test_repair_outputs_are_recomputed_from_final_count() -> None:
    calc = GridCalculator()
    params = calc.generate_params(_vres(100.0, 106.0), min_profit_pct=COHORT)
    assert params.is_valid, params.reason
    assert params.num_grids == 7
    expected_spacing = ((1.06) ** (1.0 / 7.0) - 1.0) * 100.0
    assert params.grid_spacing_pct == pytest.approx(expected_spacing, abs=1e-4)
    assert params.profit_per_grid_pct == pytest.approx(0.7957, abs=1e-3)
    assert params.expected_net_return_pct == pytest.approx(1.7864, abs=1e-3)
