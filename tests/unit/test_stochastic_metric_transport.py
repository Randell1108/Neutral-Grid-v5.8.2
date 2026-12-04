from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from neutralgrid.validation.regime_validator import RegimeValidator


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        stochastic=SimpleNamespace(
            enable=True, survival_horizon_bars=24, survival_mc_paths=100,
            hurst_max_trending=0.55, ou_halflife_min_bars=4,
            ou_halflife_max_bars=48, ou_halflife_gate_hard=False,
        ),
        hmm=SimpleNamespace(random_state=42),
    )


@pytest.mark.parametrize("survival", [float("nan"), float("inf"), -float("inf")])
def test_unavailable_survival_is_not_an_apparently_observed_metric(survival: float):
    """Validator transport must use the same missing-value contract as half-life."""
    config = _config()
    result = SimpleNamespace(
        survival_prob=survival, hurst_exponent=0.4, hurst_significant=None,
        hurst_stability=None, hurst_stderr=None, ou_halflife=float("inf"),
        ou_theta=0.0, ou_mu=0.0, ou_sigma=0.02, hurst_ok=True,
        halflife_ok=False,
    )
    validator = object.__new__(RegimeValidator)
    with patch("neutralgrid.validation.regime_validator.get_config", return_value=config), \
         patch("neutralgrid.validation.regime_validator.StochasticRegimeChecker.analyze", return_value=result):
        check = validator.check_stochastic_regime(
            pd.DataFrame({"close": np.linspace(10, 11, 100)}), 12.0, 9.0,
        )
    assert check.executed
    assert check.metrics["survival_prob"] is None
    assert check.metrics["ou_halflife"] is None
    # The existing advisory half-life policy is not changed by serialization.
    assert check.passed


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), "bad"])
def test_nonpositive_close_is_rejected_without_compressing_time(bad):
    """Dropping a bad bar silently changes the per-bar OU time base."""
    config = _config()
    validator = object.__new__(RegimeValidator)
    closes = np.linspace(10, 11, 100).astype(object if isinstance(bad, str) else float)
    closes[50] = bad
    with patch("neutralgrid.validation.regime_validator.get_config", return_value=config):
        check = validator.check_stochastic_regime(pd.DataFrame({"close": closes}), 12.0, 9.0)
    assert not check.passed
    assert check.reason == "invalid_stochastic_prices"
