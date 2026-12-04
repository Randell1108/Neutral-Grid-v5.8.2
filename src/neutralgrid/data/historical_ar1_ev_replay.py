"""Quarantined finite-horizon log-AR(1) diagnostic, never observed deployment EV.

This boundary is pure: callers verify raw-source ownership and hashes. No model,
profile, workbook or network operation occurs here. A finite conditional model
is not evidence of predictive accuracy or a finite OU mean-reversion half-life.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from numbers import Real
import re
from typing import Mapping, Sequence

import numpy as np

from neutralgrid.scanner.pnl_ranker import (
    EV_CONTRACT_SCHEMA,
    EV_FORMULA_CONTRACT,
    PnLRanker,
    RankingConfig,
)
from neutralgrid.validation.stochastic import StochasticConfig


SCHEMA = "historical_analytical_ev_ar1_v2_20261107"
FINGERPRINT_PREFIX = "historical_analytical_ev_ar1_v1:"
SURVIVAL_RECIPE = "log_ar1_gaussian_endpoint_v1"
WINDOW_BARS = 800
BAR_SECONDS = 900
HORIZON_BARS = 24
MC_PATHS = 10000
RANDOM_SEED = 42


@dataclass(frozen=True)
class HistoricalAR1EVInputs:
    strategy_id: str
    symbol: str
    cutoff_utc: datetime
    closed_prices: Sequence[float]
    close_times_utc: Sequence[datetime]
    price_range_low: float
    price_range_high: float
    profit_per_grid_pct: float
    num_grids: int
    trend_prob: float
    range_size_pct: float
    leverage: int
    funding_rate: float
    funding_observed_at_utc: datetime
    sources: Mapping[str, str]


def _finite(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name}: real numeric evidence required")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name}: finite representable value required") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name}: finite evidence required")
    return result


def _integer(name: str, value: object, *, minimum: int = 1) -> int:
    number = _finite(name, value)
    if not number.is_integer() or number < minimum or int(number) != value:
        raise ValueError(f"{name}: exactly representable integer >= {minimum} required")
    return int(number)


def _utc(name: str, value: object) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name}: timezone-aware timestamp required")
    try:
        return value.astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name}: representable UTC timestamp required") from exc


def fit_log_ar1(closed_prices: Sequence[float]) -> dict[str, float]:
    """Centered OLS of log-price differences; retain intercept and unrestricted rho."""
    if isinstance(closed_prices, (str, bytes)):
        raise ValueError("800 finite positive prices required")
    try:
        values = tuple(closed_prices)
    except TypeError as exc:
        raise ValueError("800 finite positive prices required") from exc
    if len(values) != WINDOW_BARS:
        raise ValueError("exactly 800 closed prices required")
    prices = np.asarray([_finite("closed_price", value) for value in values], dtype=float)
    if bool(np.any(prices <= 0)):
        raise ValueError("closed prices must be positive")
    logs = np.log(prices)
    x, dx = logs[:-1], np.diff(logs)
    x_mean, dx_mean = float(np.mean(x)), float(np.mean(dx))
    variance = float(np.mean((x - x_mean) ** 2))
    # Retain the existing estimator's degeneracy criterion, not a tuned gate.
    if variance < 1e-12:
        raise ValueError("degenerate log-price regression variance")
    b = float(np.mean((x - x_mean) * (dx - dx_mean))) / variance
    a = dx_mean - b * x_mean
    sigma = float(np.std(dx - (a + b * x), ddof=1))
    result = {"intercept": a, "rho": 1.0 + b, "sigma": sigma,
              "delta_slope": b, "raw_theta_unclipped": -b,
              "log_price_variance": variance, "initial_log_price": float(logs[-1])}
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError("nonfinite AR(1) regression")
    return result


def ar1_endpoint_survival(
    intercept: float, rho: float, sigma: float, initial: float,
    lower: float, upper: float, *, horizon: int = HORIZON_BARS,
    n_paths: int = MC_PATHS, seed: int = RANDOM_SEED,
) -> dict[str, float | int]:
    """Conditional Gaussian endpoint containment, with numerical failure explicit.

    General arguments support mathematical regression tests. The public EV
    wrapper always pins the reviewed recipe's 24/10000/42 choices.
    """
    intercept, rho, sigma, initial, lower, upper = (
        _finite(name, value) for name, value in (
            ("intercept", intercept), ("rho", rho), ("sigma", sigma),
            ("initial", initial), ("lower", lower), ("upper", upper)))
    horizon = _integer("horizon", horizon)
    n_paths = _integer("n_paths", n_paths)
    seed = _integer("seed", seed, minimum=0)
    if sigma < 0 or lower >= upper:
        raise ValueError("nonnegative sigma and increasing bounds required")
    survived_count = 0
    if lower <= initial <= upper:
        paths = np.full(n_paths, initial, dtype=float)
        alive = np.ones(n_paths, dtype=bool)
        rng = np.random.default_rng(seed)
        for _ in range(horizon):
            with np.errstate(over="ignore", invalid="ignore"):
                noise = sigma * rng.standard_normal(n_paths) if sigma else 0.0
                paths = intercept + rho * paths + noise
            if not bool(np.all(np.isfinite(paths))):
                raise ValueError("AR(1) simulation overflow/nonfinite: diagnostic unavailable")
            alive &= (paths >= lower) & (paths <= upper)
        survived_count = int(np.count_nonzero(alive))
    probability = survived_count / n_paths
    return {"probability": probability, "survived_paths": survived_count,
            "paths": n_paths, "horizon_bars": horizon, "seed": seed,
            "fraction_finite": 1.0,
            "monte_carlo_standard_error": math.sqrt(probability * (1.0-probability) / n_paths)}


def _ranking_config(config: RankingConfig) -> RankingConfig:
    if not isinstance(config, RankingConfig):
        raise ValueError("explicit RankingConfig required")
    if not isinstance(config.use_empirical_alignment, (bool, np.bool_)) or config.use_empirical_alignment:
        raise ValueError("historical AR(1) recipe forbids empirical profile loading")
    if not isinstance(config.empirical_profile_dir, str):
        raise ValueError("empirical_profile_dir must be a string")
    numbers = {name: _finite(name, value) for name, value in asdict(config).items()
               if name not in {"use_empirical_alignment", "empirical_profile_dir", "empirical_alignment_min_samples"}}
    for name in ("horizon_hours", "baseline_fills_per_hour", "funding_interval_hours",
                 "funding_extreme_threshold", "optimal_range_min_pct"):
        if numbers[name] <= 0:
            raise ValueError(f"{name}: positive recipe parameter required")
    if numbers["horizon_hours"] != HORIZON_BARS * BAR_SECONDS / 3600:
        raise ValueError("EV and endpoint-survival horizons must agree at six hours")
    if numbers["sl_pct"] == 0:
        raise ValueError("sl_pct: nonzero signed threshold required")
    if numbers["optimal_range_max_pct"] < numbers["optimal_range_min_pct"]:
        raise ValueError("reversed optimal range bounds")
    for name in ("trend_penalty_weight", "funding_penalty_weight", "range_penalty_weight"):
        if not 0 <= numbers[name] <= 1:
            raise ValueError(f"{name}: weight outside [0,1]")
    return replace(config, **numbers, use_empirical_alignment=False,
                   empirical_alignment_min_samples=_integer(
                       "empirical_alignment_min_samples", config.empirical_alignment_min_samples, minimum=0))


def recalculate_historical_ar1_ev(
    inputs: HistoricalAR1EVInputs, *, config: RankingConfig,
) -> dict[str, object]:
    """Calculate a separately versioned diagnostic; never grant training admission.

    Callers must verify raw source hashes, symbol/ownership, OHLCV and funding
    history before constructing inputs. Hash syntax here cannot prove a source.
    """
    if not isinstance(inputs, HistoricalAR1EVInputs):
        raise ValueError("HistoricalAR1EVInputs required")
    config = _ranking_config(config)
    if not isinstance(inputs.strategy_id, str) or re.fullmatch(r"[1-9][0-9]*", inputs.strategy_id) is None:
        raise ValueError("normalized native strategy identity required")
    if not isinstance(inputs.symbol, str) or re.fullmatch(r"[A-Z0-9]+USDT", inputs.symbol) is None:
        raise ValueError("normalized USDT symbol required")
    cutoff = _utc("cutoff", inputs.cutoff_utc)
    funding_time = _utc("funding", inputs.funding_observed_at_utc)
    if funding_time > cutoff:
        raise ValueError("funding evidence after cutoff")
    try:
        close_times = tuple(_utc("close_time", stamp) for stamp in inputs.close_times_utc)
    except TypeError as exc:
        raise ValueError("closed candle timestamps required") from exc
    if len(close_times) != WINDOW_BARS or any(stamp >= cutoff for stamp in close_times):
        raise ValueError("800 candle closes strictly before cutoff required")
    if any((b-a).total_seconds() != BAR_SECONDS for a, b in zip(close_times, close_times[1:])):
        raise ValueError("unique consecutive 15-minute candle closes required")
    if any(stamp.minute % 15 != 14 or stamp.second != 59 or stamp.microsecond != 999000 for stamp in close_times):
        raise ValueError("Binance 15-minute exchange close alignment required")
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    cutoff_delta = cutoff - epoch
    cutoff_us = ((cutoff_delta.days * 86400 + cutoff_delta.seconds) * 1000000 + cutoff_delta.microseconds)
    expected_close_us = ((cutoff_us + 999) // (BAR_SECONDS * 1000000)) * BAR_SECONDS * 1000000 - 1000
    last_delta = close_times[-1] - epoch
    last_close_us = ((last_delta.days * 86400 + last_delta.seconds) * 1000000 + last_delta.microseconds)
    cutoff_lag = (cutoff-close_times[-1]).total_seconds()
    if last_close_us != expected_close_us:
        raise ValueError("latest fully closed pre-cutoff candle required")
    try:
        horizon_end = close_times[-1] + timedelta(seconds=HORIZON_BARS * BAR_SECONDS)
    except OverflowError as exc:
        raise ValueError("forecast horizon timestamp overflow") from exc
    required = {"canonical_workbook", "closed_15m_candles", "funding_history"}
    if not isinstance(inputs.sources, Mapping) or not required.issubset(inputs.sources):
        raise ValueError("complete source digest bundle required")
    sources = dict(inputs.sources)
    if any(not isinstance(k, str) or not k or not isinstance(v, str) or re.fullmatch(r"[0-9a-f]{64}", v) is None
           for k, v in sources.items()):
        raise ValueError("invalid source SHA-256 mapping")
    values = {name: _finite(name, getattr(inputs, name)) for name in (
        "price_range_low", "price_range_high", "profit_per_grid_pct", "trend_prob", "range_size_pct", "funding_rate")}
    if not 0 < values["price_range_low"] < values["price_range_high"]:
        raise ValueError("positive increasing grid bounds required")
    if not 0 <= values["trend_prob"] <= 1 or values["range_size_pct"] <= 0:
        raise ValueError("invalid HMM trend probability or grid range")
    grids, leverage = _integer("num_grids", inputs.num_grids), _integer("leverage", inputs.leverage)
    try:
        prices = tuple(inputs.closed_prices)
    except TypeError as exc:
        raise ValueError("closed prices sequence required") from exc
    fit = fit_log_ar1(prices)
    window_digest = hashlib.sha256(json.dumps({
        "close_times_utc": [stamp.isoformat() for stamp in close_times],
        "closed_prices": [float(value) for value in prices],
    }, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    default = StochasticConfig()
    if (default.survival_horizon, default.mc_paths, default.random_state) != (HORIZON_BARS, MC_PATHS, RANDOM_SEED):
        raise ValueError("stochastic defaults changed: explicit AR(1) recipe review required")
    survival = ar1_endpoint_survival(fit["intercept"], fit["rho"], fit["sigma"], fit["initial_log_price"],
                                     math.log(values["price_range_low"]), math.log(values["price_range_high"]))
    ranker = PnLRanker(config)
    components = ranker.compute_score(
        profit_per_grid_pct=values["profit_per_grid_pct"], num_grids=grids,
        survival_prob=float(survival["probability"]), trend_prob=values["trend_prob"],
        funding_rate=values["funding_rate"], range_size_pct=values["range_size_pct"],
        symbol=inputs.symbol, leverage=leverage)
    for name, value in asdict(components).items():
        if isinstance(value, Real):
            _finite(name, value)
    ranking_recipe = asdict(config)
    ranking_recipe.pop("funding_interval_hours")
    # The measured settlement period is a per-row input of this one recipe;
    # it must not change the historical contract identity.
    ranker_schema = f"{EV_CONTRACT_SCHEMA}_explicit_funding_period"
    contract = {
        "schema": SCHEMA, "survival_recipe": SURVIVAL_RECIPE,
        "fit": "centered_OLS_log_price_difference_intercept_and_slope",
        "window_bars": WINDOW_BARS, "bar_seconds": BAR_SECONDS,
        "sigma_ddof": 1, "degenerate_variance_floor_from_existing_estimator": 1e-12,
        "horizon_bars": HORIZON_BARS, "paths": MC_PATHS, "seed": RANDOM_SEED,
        "rho_policy": "unrestricted_finite_no_theta_clipping_no_OU_halflife_assignment",
        "origin_basis": "last_verified_closed_candle_not_exact_bot_entry",
        "model_assumptions": ["log_price_AR1_parameters_constant_over_forecast",
                              "independent_identically_distributed_Gaussian_innovations",
                              "estimated_parameters_conditioned_on_as_fixed"],
        "containment_basis": "all_bar_endpoints_including_origin_not_continuous_path",
        "ev_ranker_schema": ranker_schema,
        "ev_formula": dict(EV_FORMULA_CONTRACT),
        "ranking_config": ranking_recipe, "empirical_profile_fingerprint": None,
        "funding_basis": "last_settled_rate_constant_rate_and_exposure_amortization",
        "funding_period_derivation": "mean_of_observed_pre_cutoff_three_day_settlement_spacings",
        "observation_basis": "historical_recalculation_not_original_deployment_score",
    }
    digest = hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(",", ":"),allow_nan=False).encode()).hexdigest()
    result = {
        "strategy_id": inputs.strategy_id, "symbol": inputs.symbol,
        "feature_cutoff_utc": cutoff.isoformat(), "ev_score": float(components.rank_score),
        "ev_contract_fingerprint": FINGERPRINT_PREFIX + digest,
        "ranker_contract_fingerprint": ranker.ev_contract_fingerprint,
        "contract": contract, "fit": fit, "sources": sources,
        "survival_replay": {**survival, "recipe": SURVIVAL_RECIPE,
            "origin_basis": contract["origin_basis"], "origin_utc": close_times[-1].isoformat(),
            "cutoff_minus_origin_seconds": cutoff_lag, "horizon_end_utc": horizon_end.isoformat(),
            "first_close_utc": close_times[0].isoformat(), "last_close_utc": close_times[-1].isoformat(),
            "window_bars": WINDOW_BARS, "bar_seconds": BAR_SECONDS,
            "normalized_input_window_sha256": window_digest,
            "lower": values["price_range_low"], "upper": values["price_range_high"],
            "initial_price": float(prices[-1]),
            "uncertainty_basis": "plug_in_binomial_MC_SE_only_not_parameter_or_model_uncertainty;zero_SE_not_certainty"},
        "funding_observed_at_utc": funding_time.isoformat(),
        "components": asdict(components), "ranking_config": asdict(config),
        "training_eligible": False,
        "admission_reason": "requires compatible cohort and serving contract plus existing identity and feature gates",
    }
    # Fail before returning an apparently usable record if any component cannot
    # be archived faithfully. No fallback values or exception swallowing.
    json.dumps(result, allow_nan=False)
    return result
