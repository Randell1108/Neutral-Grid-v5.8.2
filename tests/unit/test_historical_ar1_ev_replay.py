from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import math
from typing import Any, cast

import numpy as np
import pytest

from neutralgrid.data.historical_ar1_ev_replay import (
    HistoricalAR1EVInputs, ar1_endpoint_survival, fit_log_ar1,
    recalculate_historical_ar1_ev,
)
from neutralgrid.data.historical_ev_replay import is_historical_analytical_ev
from neutralgrid.scanner.pnl_ranker import RankingConfig
from neutralgrid.validation.stochastic import StochasticConfig, StochasticRegimeChecker


def example() -> HistoricalAR1EVInputs:
    first = datetime(2026, 10, 1, 0, 14, 59, 999000, tzinfo=timezone.utc)
    rng = np.random.default_rng(17)
    logs = [0.0]
    for _ in range(799):
        logs.append(.001 + 1.001 * logs[-1] + .005 * rng.standard_normal())
    times = tuple(first + timedelta(minutes=15 * i) for i in range(800))
    return HistoricalAR1EVInputs(
        strategy_id="123456789", symbol="BTCUSDT", cutoff_utc=times[-1] + timedelta(seconds=70),
        closed_prices=tuple(np.exp(logs)), close_times_utc=times,
        price_range_low=.5, price_range_high=10., profit_per_grid_pct=.1,
        num_grids=20, trend_prob=.2, range_size_pct=3., leverage=10,
        funding_rate=.0001, funding_observed_at_utc=times[-1] - timedelta(hours=1),
        sources={name: "a" * 64 for name in ("canonical_workbook", "closed_15m_candles", "funding_history")},
    )


def replay(data=None, **changes) -> dict[str, Any]:
    return cast(dict[str, Any], recalculate_historical_ar1_ev(replace(data or example(), **changes),
                                        config=RankingConfig(use_empirical_alignment=False)))


def test_nonstationary_recipe_is_finite_explicit_and_quarantined():
    result = replay()
    assert result["fit"]["rho"] > 1
    assert math.isfinite(result["ev_score"])
    assert result["training_eligible"] is False
    assert is_historical_analytical_ev(result["ev_contract_fingerprint"])
    assert result["ev_contract_fingerprint"].startswith("historical_analytical_ev_ar1_v1:")
    assert result["survival_replay"]["cutoff_minus_origin_seconds"] == 70
    assert result["survival_replay"]["horizon_bars"] == 24
    assert result["survival_replay"]["paths"] == 10000
    assert result["survival_replay"]["seed"] == 42
    assert result["survival_replay"]["origin_basis"] == "last_verified_closed_candle_not_exact_bot_entry"
    assert "ou_halflife" not in result
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("rho", [.8, 1., 1.02])
def test_analytic_one_step_gaussian_probability(rho):
    # Choose bounds one innovation standard deviation around the exact mean.
    a, sigma, initial = .03, .2, 1.
    mean = a + rho * initial
    result = ar1_endpoint_survival(a, rho, sigma, initial, mean - sigma, mean + sigma,
                                   horizon=1, n_paths=200000, seed=42)
    expected = math.erf(1 / math.sqrt(2))
    assert abs(result["probability"] - expected) < 6 * math.sqrt(expected * (1-expected)/200000)


def test_positive_ou_equivalence_and_seeded_reference():
    a, rho, sigma, initial, lo, hi = .01, .98, .02, .4, .1, .8
    actual = ar1_endpoint_survival(a, rho, sigma, initial, lo, hi)
    checker = StochasticRegimeChecker(StochasticConfig())
    equivalent = checker.compute_survival_probability(1-rho, a/(1-rho), sigma, initial, hi, lo)
    assert actual["probability"] == equivalent
    rng = np.random.default_rng(42)
    paths = np.full(10000, initial)
    alive = np.ones(10000, dtype=bool)
    for _ in range(24):
        paths = a + rho * paths + sigma * rng.standard_normal(10000)
        alive &= (paths >= lo) & (paths <= hi)
    assert actual["probability"] == float(alive.mean())
    assert actual["monte_carlo_standard_error"] == math.sqrt(actual["probability"]*(1-actual["probability"])/10000)


def test_zero_noise_drift_and_initial_outside():
    assert ar1_endpoint_survival(.1, 1., 0., 0., -.1, .5)["probability"] == 0
    assert ar1_endpoint_survival(0., 1., 0., 0., -.1, .5)["probability"] == 1
    assert ar1_endpoint_survival(0., 1., 1., 2., -.1, .5)["probability"] == 0


def test_overflow_is_unavailable_not_zero():
    with pytest.raises(ValueError, match="overflow|nonfinite"):
        ar1_endpoint_survival(1e308, 1e308, 0., 1., -2., 2.)


@pytest.mark.parametrize("field,value", [
    ("strategy_id", True), ("strategy_id", "0123"), ("strategy_id", "../123"),
    ("symbol", "../BTCUSDT"), ("symbol", "btcusdt"),
    ("trend_prob", float("nan")), ("trend_prob", 1.1), ("trend_prob", np.bool_(True)),
    ("num_grids", 1.5), ("leverage", False), ("funding_rate", float("inf")),
    ("price_range_low", 0.), ("price_range_high", .1), ("range_size_pct", 0.),
    ("profit_per_grid_pct", "bad"),
    ("cutoff_utc", datetime(2026, 1, 1)), ("sources", {}),
])
def test_invalid_inputs_fail_before_ranker(monkeypatch, field, value):
    def forbidden(*args, **kwargs):
        pytest.fail("ranker constructed before admission validation")
    monkeypatch.setattr("neutralgrid.data.historical_ar1_ev_replay.PnLRanker", forbidden)
    with pytest.raises(ValueError): replay(**{field: value})


@pytest.mark.parametrize("prices", [(1.,)*800, (1.,)*799, (float("nan"),)*800, (True,)*800, (0.,)*800])
def test_degenerate_invalid_prices(prices):
    with pytest.raises(ValueError): replay(closed_prices=prices)


def test_time_and_hash_tampering():
    data = example()
    for times in (data.close_times_utc[:-1], tuple(reversed(data.close_times_utc)),
                  (*data.close_times_utc[:-1], data.cutoff_utc)):
        with pytest.raises(ValueError): replay(close_times_utc=times)
    with pytest.raises(ValueError): replay(funding_observed_at_utc=data.cutoff_utc+timedelta(seconds=1))
    with pytest.raises(ValueError): replay(sources={**data.sources, "funding_history": "x"*64})
    with pytest.raises(ValueError): replay(close_times_utc=tuple(t-timedelta(days=1) for t in data.close_times_utc))
    with pytest.raises(ValueError): replay(close_times_utc=tuple(t-timedelta(seconds=1) for t in data.close_times_utc))


def test_exact_cutoff_excludes_equal_candle_and_allows_previous_close():
    data = example()
    assert replay(cutoff_utc=data.close_times_utc[-1]+timedelta(minutes=15))["ev_score"] is not None
    assert replay(cutoff_utc=data.close_times_utc[-1]+timedelta(microseconds=1))["ev_score"] is not None
    with pytest.raises(ValueError): replay(cutoff_utc=data.close_times_utc[-1])
    with pytest.raises(ValueError): replay(cutoff_utc=data.close_times_utc[-1]+timedelta(minutes=15,microseconds=1))


def test_numerical_failure_and_ranker_error_never_return_fallback(monkeypatch):
    def fail(*args, **kwargs): raise ValueError("calculation unavailable")
    monkeypatch.setattr("neutralgrid.data.historical_ar1_ev_replay.PnLRanker.compute_score", fail)
    with pytest.raises(ValueError, match="unavailable"): replay()


def test_input_immutable_repeatable_and_numpy_json_safe():
    data = example()
    before = tuple(data.closed_prices)
    first = replay(data, leverage=np.int64(10), trend_prob=np.float64(.2))
    assert first == replay(data, leverage=np.int64(10), trend_prob=np.float64(.2))
    assert tuple(data.closed_prices) == before
    json.dumps(first, allow_nan=False)


@pytest.mark.parametrize("config", [RankingConfig(), RankingConfig(use_empirical_alignment=False,horizon_hours=7),
    RankingConfig(use_empirical_alignment=False,baseline_fills_per_hour=float("nan")),
    RankingConfig(use_empirical_alignment=False,trend_penalty_weight=2)])
def test_invalid_recipe_config(config):
    with pytest.raises(ValueError): recalculate_historical_ar1_ev(example(),config=config)


def test_cancellation_is_not_swallowed(monkeypatch):
    data = example()
    def cancel(*args, **kwargs): raise KeyboardInterrupt()
    monkeypatch.setattr(np.random, "default_rng", cancel)
    with pytest.raises(KeyboardInterrupt): replay(data)


def test_centered_fit_matches_existing_unclipped_fit():
    prices = example().closed_prices
    fit = fit_log_ar1(prices)
    theta, mu, sigma = StochasticRegimeChecker().estimate_ou_params(np.log(prices),clip_theta=False)
    assert fit["rho"] == pytest.approx(1-theta)
    assert fit["intercept"] == pytest.approx(theta*mu)
    assert fit["sigma"] == pytest.approx(sigma)


@pytest.mark.parametrize("change", [dict(rho=float("inf")), dict(sigma=-1.), dict(horizon=True),
    dict(n_paths=0), dict(seed=-1), dict(lower=1.,upper=0.), dict(initial=np.bool_(True))])
def test_invalid_simulation_prerequisites(change):
    kwargs = dict(intercept=.01,rho=1.,sigma=.01,initial=0.,lower=-1.,upper=1.)
    with pytest.raises(ValueError): ar1_endpoint_survival(**{**kwargs,**change})


def test_input_prices_snapshot_binds_fit_and_receipt(monkeypatch):
    data = example()
    values = list(data.closed_prices)
    expected = replay(data)
    original = fit_log_ar1
    def mutate_after_fit(prices):
        result = original(prices)
        values[-1] = 100.
        return result
    monkeypatch.setattr("neutralgrid.data.historical_ar1_ev_replay.fit_log_ar1", mutate_after_fit)
    actual = replay(data,closed_prices=values)
    assert actual == expected
