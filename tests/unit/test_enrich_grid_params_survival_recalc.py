from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from neutralgrid.scanner.enrich_grid_params import (
    _RegimeData,
    _apply_ou_params_from_scan_row,
    _grid_bounds_range_size_pct,
    _recalculate_survival_prob_from_grid,
)
from neutralgrid.validation.stochastic import SURVIVAL_RECIPE_VERSION


def _make_regime_data(*, current_price: float = 100.0, survival_prob: float = 0.41) -> _RegimeData:
    vres = SimpleNamespace(current_price=current_price)
    return _RegimeData(
        market_data={},
        vres=vres,
        survival_prob=survival_prob,
    )


def test_apply_ou_params_from_scan_row_copies_present_values() -> None:
    rd = _make_regime_data()
    scan_row = pd.Series(
        {
            "ou_theta": 0.123456,
            "ou_mu": 10.5,
            "ou_sigma": 0.009876,
        }
    )

    _apply_ou_params_from_scan_row(rd, scan_row)

    assert rd.ou_theta == pytest.approx(0.123456)
    assert rd.ou_mu == pytest.approx(10.5)
    assert rd.ou_sigma == pytest.approx(0.009876)


def test_grid_bounds_recalc_uses_generated_bounds_before_stage_b() -> None:
    rd = _make_regime_data(current_price=100.0, survival_prob=0.22)
    # Deliberately different detrended values prove the RAW bundle is used.
    rd.ou_theta = 0.0
    rd.ou_mu = 6.0
    rd.ou_sigma = 0.99
    rd.survival_theta_unclipped = 0.18
    rd.survival_mu = 4.45
    rd.survival_sigma = 0.03
    rd.survival_fit_status = "mean_reverting_fit"
    rd.survival_recipe = SURVIVAL_RECIPE_VERSION
    grid = SimpleNamespace(grid_lower=95.0, grid_upper=105.0)

    cfg = SimpleNamespace(
        stochastic=SimpleNamespace(
            survival_horizon_bars=24,
            survival_mc_paths=1234,
        )
    )
    checker = SimpleNamespace()

    def _compute_survival_probability(**kwargs):
        checker.kwargs = kwargs
        return 0.7312

    checker.compute_survival_probability = _compute_survival_probability

    with patch("neutralgrid.scanner.enrich_grid_params.get_config", return_value=cfg):
        with patch(
            "neutralgrid.validation.stochastic.StochasticRegimeChecker",
            return_value=checker,
        ):
            recalculated = _recalculate_survival_prob_from_grid(rd, grid, sym="BTCUSDT")

    assert _grid_bounds_range_size_pct(grid.grid_lower, grid.grid_upper) == pytest.approx(10.0)
    assert recalculated == pytest.approx(0.7312)
    assert checker.kwargs["ou_theta"] == pytest.approx(0.18)
    assert checker.kwargs["ou_mu"] == pytest.approx(4.45)
    assert checker.kwargs["ou_sigma"] == pytest.approx(0.03)
    assert checker.kwargs["current_log_price"] == pytest.approx(4.605170185988092)
    assert checker.kwargs["range_low_log"] == pytest.approx(4.553876891600541)
    assert checker.kwargs["range_high_log"] == pytest.approx(4.653960350157523)
    assert checker.kwargs["horizon"] == 24
    assert checker.kwargs["n_paths"] == 1234


def test_grid_bounds_recalc_fails_closed_and_preserves_original_value() -> None:
    rd = _make_regime_data(current_price=100.0, survival_prob=0.41)
    rd.ou_theta = 0.18
    rd.ou_mu = 4.45
    rd.ou_sigma = 0.03
    rd.survival_theta_unclipped = 0.18
    rd.survival_mu = 4.45
    rd.survival_sigma = 0.03
    rd.survival_fit_status = "mean_reverting_fit"
    rd.survival_recipe = SURVIVAL_RECIPE_VERSION
    grid = SimpleNamespace(grid_lower=95.0, grid_upper=105.0)
    original = rd.survival_prob

    cfg = SimpleNamespace(
        stochastic=SimpleNamespace(
            survival_horizon_bars=24,
            survival_mc_paths=1234,
        )
    )

    class _ExplodingChecker:
        def __init__(self, *_args, **_kwargs):
            pass

        def compute_survival_probability(self, **_kwargs):
            raise RuntimeError("boom")

    with patch("neutralgrid.scanner.enrich_grid_params.get_config", return_value=cfg):
        with patch(
            "neutralgrid.validation.stochastic.StochasticRegimeChecker",
            _ExplodingChecker,
        ):
            recalculated = _recalculate_survival_prob_from_grid(rd, grid, sym="BTCUSDT")
            if recalculated is not None:
                rd.survival_prob = recalculated

    assert recalculated is None
    assert rd.survival_prob == pytest.approx(original)


def test_clipped_detrended_tuple_cannot_restore_unavailable_survival() -> None:
    rd = _make_regime_data()
    rd.survival_prob = None
    rd.ou_theta, rd.ou_mu, rd.ou_sigma = 0.0, 4.6, 0.02
    grid = SimpleNamespace(grid_lower=95.0, grid_upper=105.0)
    assert _recalculate_survival_prob_from_grid(rd, grid) is None


@pytest.mark.parametrize("status,recipe,theta,survival", [
    ("nonpositive_fitted_reversion_speed", SURVIVAL_RECIPE_VERSION, -0.01, .5),
    ("mean_reverting_fit", "legacy_unverified", .1, .5),
    ("mean_reverting_fit", SURVIVAL_RECIPE_VERSION, 0.0, .5),
    ("mean_reverting_fit", SURVIVAL_RECIPE_VERSION, .1, None),
    ("mean_reverting_fit", SURVIVAL_RECIPE_VERSION, .1, float("nan")),
])
def test_raw_survival_bundle_must_be_valid_and_available(status, recipe, theta, survival):
    rd = _make_regime_data()
    rd.survival_prob = survival
    rd.survival_theta_unclipped, rd.survival_mu, rd.survival_sigma = theta, 4.6, .02
    rd.survival_fit_status, rd.survival_recipe = status, recipe
    grid = SimpleNamespace(grid_lower=95.0, grid_upper=105.0)
    assert _recalculate_survival_prob_from_grid(rd, grid) is None


def test_fresh_invalid_fit_is_not_overridden_by_older_scan_fit():
    rd = _make_regime_data()
    rd.survival_fit_status = "nonpositive_fitted_reversion_speed"
    rd.survival_theta_unclipped = -.01
    scan = pd.Series({"survival_fit_status": "mean_reverting_fit", "survival_theta_unclipped": .1,
                      "survival_mu": 4.6, "survival_sigma": .02, "survival_recipe": SURVIVAL_RECIPE_VERSION})
    _apply_ou_params_from_scan_row(rd, scan)
    assert rd.survival_fit_status == "nonpositive_fitted_reversion_speed"
    assert rd.survival_theta_unclipped == -.01


def test_explicit_scan_raw_bundle_is_preserved_without_rounding():
    rd = _make_regime_data()
    scan = pd.Series({"survival_fit_status": "mean_reverting_fit", "survival_theta_unclipped": .123456789,
                      "survival_mu": 4.6, "survival_sigma": .023456789, "survival_recipe": SURVIVAL_RECIPE_VERSION})
    _apply_ou_params_from_scan_row(rd, scan)
    assert rd.survival_theta_unclipped == .123456789
    assert rd.survival_sigma == .023456789
    assert rd.survival_recipe == SURVIVAL_RECIPE_VERSION
