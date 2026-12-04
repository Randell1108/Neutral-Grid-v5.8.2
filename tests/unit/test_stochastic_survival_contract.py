from __future__ import annotations

import math

import numpy as np
import pytest

from neutralgrid.validation.stochastic import StochasticConfig, StochasticRegimeChecker


def checker(seed: int = 42) -> StochasticRegimeChecker:
    return StochasticRegimeChecker(
        StochasticConfig(random_state=seed, hurst_bootstrap_n=0)
    )


def test_zero_reversion_retains_brownian_diffusion() -> None:
    n = 200_000
    actual = checker().compute_survival_probability(0.0, 0.0, 0.1, 0.0, 0.1, -0.1, 1, n)
    expected = math.erf(1.0 / math.sqrt(2.0))
    assert abs(actual - expected) < 6.0 * math.sqrt(expected * (1.0 - expected) / n)


def test_zero_diffusion_retains_deterministic_drift() -> None:
    assert checker().compute_survival_probability(0.2, 2.0, 0.0, 0.0, 0.1, -0.1, 1, 20) == 0.0


def test_initial_outside_range_cannot_reenter_and_survive() -> None:
    assert checker().compute_survival_probability(1.0, 0.0, 0.01, 0.2, 0.1, -0.1, 1, 100) == 0.0


def test_both_zero_coefficients_are_static() -> None:
    assert checker().compute_survival_probability(0.0, 9.0, 0.0, 0.0, 0.1, -0.1, 10, 20) == 1.0


def test_positive_theta_path_matches_preserved_euler_contract() -> None:
    seed, n, horizon = 41, 2000, 24
    rng = np.random.default_rng(seed)
    paths = np.full(n, 0.0)
    survived = np.ones(n, dtype=bool)
    for _ in range(horizon):
        paths = paths + 0.1 * (0.03 - paths) + 0.04 * rng.standard_normal(n)
        survived &= (paths >= -0.15) & (paths <= 0.15)
    actual = checker(seed).compute_survival_probability(0.1, 0.03, 0.04, 0.0, 0.15, -0.15, horizon, n)
    assert actual == float(np.mean(survived))


@pytest.mark.parametrize("position,value", [(0, -0.1), (2, -0.1), (0, math.nan), (1, math.inf), (2, math.nan), (3, math.nan), (4, math.inf), (5, -math.inf)])
def test_invalid_process_input_is_rejected(position: int, value: float) -> None:
    args = [0.1, 0.0, 0.1, 0.0, 0.2, -0.2]
    args[position] = value
    with pytest.raises(ValueError):
        checker().compute_survival_probability(*args, horizon=2, n_paths=20)


@pytest.mark.parametrize("horizon,n_paths", [(0, 10), (-1, 10), (1, 0), (1, -1), (1.5, 10), (1, 1.5), (True, 10), (1, True)])
def test_invalid_simulation_dimensions_are_rejected(horizon, n_paths) -> None:
    with pytest.raises(ValueError):
        checker().compute_survival_probability(0.1, 0.0, 0.1, 0.0, 0.2, -0.2, horizon, n_paths)


def test_reversed_bounds_are_rejected() -> None:
    with pytest.raises(ValueError):
        checker().compute_survival_probability(0.1, 0.0, 0.1, 0.0, -0.1, 0.1)


def test_overflow_cannot_be_counted_as_survival() -> None:
    with np.errstate(all="raise"):
        assert checker().compute_survival_probability(1e308, 1e308, 0.0, 0.0, 1.0, -1.0, 2, 20) == 0.0


def test_nonstationary_fit_is_reported_without_fabricating_survival() -> None:
    prices = np.exp(np.linspace(0.0, 2.0, 100))
    before = prices.copy()
    result = checker().analyze(prices, 10.0, 0.0)
    assert result.survival_theta_unclipped is not None
    assert result.survival_rho is not None
    assert result.survival_theta_unclipped < 0.0
    assert result.survival_rho > 1.0
    assert result.survival_fit_status == "nonpositive_fitted_reversion_speed"
    raw_theta, raw_mu, raw_sigma = checker().estimate_ou_params(prices, clip_theta=False)
    assert result.survival_theta_unclipped == raw_theta
    assert result.survival_mu == raw_mu
    assert result.survival_sigma == raw_sigma
    assert math.isnan(result.survival_prob)
    assert result.ou_fit_status == "nonpositive_fitted_reversion_speed"
    assert math.isinf(result.ou_halflife)
    np.testing.assert_array_equal(prices, before)


def test_constant_sample_does_not_authorize_static_market_prediction() -> None:
    result = checker().analyze(np.ones(100), 2.0, 0.0)
    assert result.survival_fit_status == "insufficient_price_variation"
    assert math.isnan(result.survival_prob)


def test_short_sample_has_explicit_unavailable_fit() -> None:
    result = checker().analyze(np.arange(5, dtype=float), 5.0, -1.0)
    assert result.survival_fit_status == "insufficient_observations"
    assert math.isnan(result.survival_prob)


@pytest.mark.parametrize("bad", [np.array([1.0, math.nan] * 10), np.ones((10, 2)), np.array([1.0, math.inf] * 10)])
def test_invalid_fit_sample_is_rejected(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        checker().analyze(bad, 2.0, 0.0)


def test_unclipped_estimate_preserves_public_default_compatibility() -> None:
    prices = np.exp(np.linspace(0.0, 2.0, 100))
    assert checker().estimate_ou_params(prices)[0] == 0.0
    assert checker().estimate_ou_params(prices, clip_theta=False)[0] < 0.0


def test_nonfinite_half_life_parameter_is_unavailable() -> None:
    for theta in (math.nan, math.inf, -math.inf):
        assert math.isinf(checker().compute_ou_halflife(theta))
