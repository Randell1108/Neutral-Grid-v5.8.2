"""Policy B1: producer min_grids aligns with the model's training support."""

from __future__ import annotations

from types import SimpleNamespace

from neutralgrid.core.config import get_config
from neutralgrid.grid.calculator import GridCalculator


def _vres(band_pct: float) -> SimpleNamespace:
    low = 100.0
    high = low * (1.0 + band_pct / 100.0)
    mid = (low + high) / 2.0
    return SimpleNamespace(
        symbol="SUPPORTUSDT",
        is_valid=True,
        range_high=high,
        range_low=low,
        current_price=mid,
        atr_1m=mid * 0.001,
    )


def test_default_min_grids_matches_training_support_floor() -> None:
    assert get_config().grid.min_grids == 7


def test_band_below_seven_grid_floor_is_rejected() -> None:
    params = GridCalculator().generate_params(_vres(3.5), min_profit_pct=0.527)
    assert params.is_valid is False
    assert params.reason is not None
    assert params.reason.startswith("band_too_narrow_for_floor")
    assert "n_min=7" in params.reason
    assert "band_required=4.037976%" in params.reason


def test_band_above_seven_grid_floor_yields_at_least_seven_grids() -> None:
    params = GridCalculator().generate_params(_vres(4.1), min_profit_pct=0.527)
    assert params.is_valid is True, params.reason
    assert params.num_grids is not None and params.num_grids >= 7
