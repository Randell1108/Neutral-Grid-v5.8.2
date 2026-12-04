"""Synthetic runtime contract checks; no model fitting or production artifacts."""
from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from neutralgrid.core.config import Config
from neutralgrid.grid import calculator as grid
from neutralgrid.models import artifacts
from neutralgrid.validation import regime_validator as rv
from neutralgrid.validation import utility


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    cfg = Config()
    cfg.cpcv = replace(cfg.cpcv, auto_threshold=False)
    cfg.hmm.soft_gating = False
    cfg.hmm.pass_mode = "utility"
    cfg.hmm.hysteresis_bars = 3
    cfg.utility.lambda_risk = None
    cfg.utility.min_threshold = 0.0
    cfg.micro_osc.enabled = False
    path = tmp_path / "utility.json"
    payload = {
        "schema_version": 2, "promotable": True,
        "data_contract": {"hmm_artifact_version": "synthetic"},
        "coefficients": {"lambda_risk": 0.1, "kappa_trend": 0.1, "horizon_hours": 6.0},
        "threshold": {"min_utility": 0.0},
    }

    def write():
        path.write_text(json.dumps(payload), encoding="utf-8")

    write()
    monkeypatch.setattr(rv, "get_config", lambda: cfg)
    monkeypatch.setattr(grid, "get_config", lambda: cfg)
    monkeypatch.setattr(artifacts, "get_active_hmm_version", lambda: "synthetic")
    monkeypatch.setattr(utility, "DEFAULT_UTILITY_ARTIFACT_PATH", path)
    monkeypatch.setattr(rv, "load_hmm_model", lambda: object())
    monkeypatch.setattr(rv, "infer_regime", lambda *args, **kwargs: {
        "range_prob": 0.99, "trend_prob": 0.01,
        "range_prob_agg": 0.99, "trend_prob_agg": 0.01,
        "range_state": 0, "trend_state": 1, "artifact_version": "synthetic",
    })
    monkeypatch.setattr(rv, "parse_klines", lambda value: value)
    validator = rv.RegimeValidator()
    monkeypatch.setattr(validator, "check_data_quality", lambda *args, **kwargs:
                        rv.CheckResult("data_quality", True, True))
    monkeypatch.setattr(validator, "check_range_quality", lambda *args, **kwargs:
                        rv.CheckResult("range", True, True, {
                            "range_high": 110.0, "range_low": 90.0, "current_price": 100.0,
                            "atr_1m": 1.0, "atr_15m": 2.0,
                        }))
    monkeypatch.setattr(validator, "check_volatility_bounds", lambda *args, **kwargs:
                        rv.CheckResult("volatility", False, True))
    monkeypatch.setattr(validator, "check_stochastic_regime", lambda *args, **kwargs:
                        rv.CheckResult("stochastic", False, True))
    frame = pd.DataFrame({"close": [100.0], "high": [101.0], "low": [99.0]})

    def validate(symbol="SYNTHUSDT"):
        return validator.validate({"symbol": symbol, "klines": {"1h": frame, "15m": frame}})

    return SimpleNamespace(cfg=cfg, path=path, payload=payload, write=write,
                           validator=validator, validate=validate)


@pytest.mark.parametrize("mode", ["utility", "hybrid"])
@pytest.mark.parametrize("failure", ["missing", "corrupt"])
@pytest.mark.parametrize("confirmations", [1, 3])
def test_loss_rejects_actual_validation_and_grid_then_requires_recovery(runtime, mode, failure, confirmations):
    runtime.cfg.hmm.pass_mode = mode
    runtime.cfg.hmm.hysteresis_bars = confirmations
    assert all(runtime.validate().is_valid for _ in range(confirmations))
    if failure == "missing":
        runtime.path.unlink()
    else:
        runtime.path.write_text("{", encoding="utf-8")
    with pytest.raises(utility.UtilityCalibratorUnavailable):
        utility.UtilityConfig.from_artifact()
    rejected = [runtime.validate() for _ in range(3)]
    assert [result.is_valid for result in rejected] == [False, False, False]
    for result in rejected:
        assert result.regime_utility is None
        assert result.tf_1h.checks["utility_passed"] is False
        params = grid.GridCalculator().generate_params(result)
        assert params.is_valid is False
        assert params.reason == "regime_validation_failed"
    runtime.write()
    recovery = [runtime.validate().is_valid for _ in range(confirmations)]
    assert recovery == [False] * (confirmations - 1) + [True]


@pytest.mark.parametrize("mode", ["hard", "dominance", "utility", "hybrid"])
@pytest.mark.parametrize("soft", [False, True])
def test_missing_calibrator_preserves_explicit_mode_policy(runtime, mode, soft):
    runtime.cfg.hmm.pass_mode = mode
    runtime.cfg.hmm.soft_gating = soft
    runtime.path.unlink()
    results = [runtime.validate() for _ in range(4)]
    expected = soft or mode in {"hard", "dominance"}
    assert [result.is_valid for result in results] == [expected] * 4
    assert all(result.regime_utility is None for result in results)


@pytest.mark.parametrize("mode", ["utility", "hybrid"])
def test_valid_low_utility_keeps_ordinary_hysteresis(runtime, mode):
    runtime.cfg.hmm.pass_mode = mode
    assert all(runtime.validate().is_valid for _ in range(3))
    runtime.payload["coefficients"]["lambda_risk"] = 10000.0
    runtime.write()
    results = [runtime.validate() for _ in range(3)]
    assert all(result.regime_utility is not None and result.regime_utility < 0 for result in results)
    assert [result.is_valid for result in results] == [True, True, False]


def test_loss_state_is_per_symbol_and_remains_lru_bounded(runtime):
    runtime.validator._hysteresis_max_size = 2
    for symbol in ("A", "B"):
        assert all(runtime.validate(symbol).is_valid for _ in range(3))
    runtime.path.unlink()
    assert runtime.validate("A").is_valid is False
    runtime.write()
    assert runtime.validate("B").is_valid is True
    assert [runtime.validate("A").is_valid for _ in range(3)] == [False, False, True]
    runtime.path.unlink()
    assert runtime.validate("C").is_valid is False
    assert set(runtime.validator._hysteresis_counts) == {"A", "C"}
    assert set(runtime.validator._hysteresis_last_gate).issubset({"A", "C"})
    runtime.write()
    assert [runtime.validate("C").is_valid for _ in range(3)] == [False, False, True]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_schema_is_typed_unavailable(runtime, value):
    runtime.payload["schema_version"] = value
    runtime.write()
    with pytest.raises(utility.UtilityCalibratorUnavailable):
        utility.UtilityConfig.from_artifact()


@pytest.mark.parametrize("field", ["lambda_risk", "kappa_trend", "horizon_hours", "min_utility"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_artifact_parameters_are_typed_unavailable(runtime, field, value):
    section = "threshold" if field == "min_utility" else "coefficients"
    runtime.payload[section][field] = value
    runtime.write()
    with pytest.raises(utility.UtilityCalibratorUnavailable):
        utility.UtilityConfig.from_artifact()


@pytest.mark.parametrize("field", ["lambda_risk", "kappa_trend", "horizon_hours"])
def test_invalid_sign_artifact_parameter_is_typed_unavailable(runtime, field):
    runtime.payload["coefficients"][field] = -1.0
    runtime.write()
    with pytest.raises(utility.UtilityCalibratorUnavailable):
        utility.UtilityConfig.from_artifact()


@pytest.mark.parametrize("failure", ["schema_nan", "coefficient_nan", "coefficient_negative"])
def test_invalid_artifact_rejects_warm_actual_validator_without_crash(runtime, failure):
    assert all(runtime.validate().is_valid for _ in range(3))
    if failure == "schema_nan":
        runtime.payload["schema_version"] = float("nan")
    elif failure == "coefficient_nan":
        runtime.payload["coefficients"]["lambda_risk"] = float("nan")
    else:
        runtime.payload["coefficients"]["lambda_risk"] = -1.0
    runtime.write()
    result = runtime.validate()
    assert result.is_valid is False
    assert result.regime_utility is None


def test_finite_override_retains_explicit_caller_precedence(runtime):
    config = utility.UtilityConfig.from_artifact(lambda_risk=0.25, min_utility=-1.0)
    assert config.lambda_risk == 0.25
    assert config.min_utility == -1.0
    assert config.kappa_trend == runtime.payload["coefficients"]["kappa_trend"]


def test_unknown_override_remains_caller_type_error(runtime):
    with pytest.raises(TypeError, match="Unknown UtilityConfig override"):
        utility.UtilityConfig.from_artifact(unsupported_policy=1.0)


@pytest.mark.parametrize("field", ["lambda_risk", "kappa_trend", "horizon_hours"])
def test_invalid_sign_override_remains_caller_value_error(runtime, field):
    with pytest.raises(ValueError):
        utility.UtilityConfig.from_artifact(**{field: -1.0})


@pytest.mark.parametrize("field", [
    "lambda_risk", "kappa_trend", "min_utility", "baseline_fills_per_hour",
    "horizon_hours", "stop_loss_pct", "take_profit_pct",
])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_override_remains_caller_value_error(runtime, field, value):
    with pytest.raises(ValueError):
        utility.UtilityConfig.from_artifact(**{field: value})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_valid_override_cannot_hide_invalid_persisted_coefficient(runtime, value):
    runtime.payload["coefficients"]["lambda_risk"] = value
    runtime.write()
    with pytest.raises(utility.UtilityCalibratorUnavailable):
        utility.UtilityConfig.from_artifact(lambda_risk=0.25)


@pytest.mark.parametrize("mode", ["utility", "hybrid"])
def test_loss_with_hysteresis_disabled_invalidates_earlier_confirmed_state(runtime, mode):
    runtime.cfg.hmm.pass_mode = mode
    assert all(runtime.validate().is_valid for _ in range(3))
    runtime.cfg.hmm.hysteresis_bars = 1
    runtime.path.unlink()
    assert runtime.validate().is_valid is False
    runtime.write()
    runtime.cfg.hmm.hysteresis_bars = 3
    assert [runtime.validate().is_valid for _ in range(3)] == [False, False, True]

