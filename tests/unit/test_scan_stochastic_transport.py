from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from neutralgrid.scanner.scan import _compute_stochastic_features
from neutralgrid.validation.stochastic import SURVIVAL_RECIPE_VERSION


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), "bad"])
def test_bad_scan_close_is_rejected_without_dropping_time_step(bad):
    values = np.linspace(9.0, 11.0, 300).astype(object if isinstance(bad, str) else float)
    values[100] = bad
    frame = pd.DataFrame({"close": values, "high": np.full(300, 12.0), "low": np.full(300, 8.0)})
    with patch("neutralgrid.scanner.scan.StochasticRegimeChecker") as checker:
        result = _compute_stochastic_features(frame, None, None, None)
    checker.assert_not_called()
    assert result["survival_prob"] is None
    assert result["survival_fit_status"] == "invalid_stochastic_prices"


def test_scan_transports_distinct_raw_fit_and_missing_survival():
    frame = pd.DataFrame({"close": np.linspace(9.0, 11.0, 300), "high": np.full(300, 12.0), "low": np.full(300, 8.0)})
    analysis = SimpleNamespace(
        survival_prob=float("nan"), hurst_exponent=.4, ou_theta=0.0,
        ou_mu=2.0, ou_sigma=.03, ou_halflife=float("inf"),
        survival_theta_unclipped=-.123456789, survival_mu=4.0,
        survival_sigma=.023456789, survival_rho=1.123456789,
        survival_fit_status="nonpositive_fitted_reversion_speed",
        survival_recipe=SURVIVAL_RECIPE_VERSION,
    )
    config = SimpleNamespace(stochastic=SimpleNamespace(
        survival_horizon_bars=24, survival_mc_paths=10, hurst_max_trending=.55,
        ou_halflife_min_bars=4, ou_halflife_max_bars=48,
    ))
    checker = SimpleNamespace(analyze=lambda **kwargs: analysis)
    with patch("neutralgrid.scanner.scan.get_config", return_value=config), \
         patch("neutralgrid.scanner.scan.StochasticRegimeChecker", return_value=checker):
        result = _compute_stochastic_features(frame, None, None, None)
    assert result["survival_prob"] is None
    assert result["ou_halflife"] is None
    assert result["survival_theta_unclipped"] == -.123456789
    assert result["survival_mu"] == 4.0
    assert result["survival_sigma"] == .023456789
    assert result["survival_recipe"] == SURVIVAL_RECIPE_VERSION
