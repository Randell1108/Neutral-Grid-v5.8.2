from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone

import pytest
import numpy as np

from neutralgrid.scanner.pnl_ranker import (
    EV_CONTRACT_SCHEMA,
    EV_FORMULA_CONTRACT,
    PnLRanker,
    RankingConfig,
)
from neutralgrid.data.historical_ev_replay import HistoricalEVInputs, is_historical_analytical_ev, recalculate_historical_ev
from neutralgrid.scanner.empirical_profile_v20260302 import DEFAULT_PROFILE


def _score(ranker: PnLRanker):
    return ranker.compute_score(
        profit_per_grid_pct=0.5, num_grids=50, survival_prob=0.8,
        trend_prob=0.2, funding_rate=0.0001, range_size_pct=3.0, leverage=10,
    )


def test_explicit_four_hour_settlement_basis_matches_independent_formula():
    ranker = PnLRanker(RankingConfig(use_empirical_alignment=False, funding_interval_hours=4.0))
    result = _score(ranker)
    assert result.funding_cost_pct == pytest.approx(0.0001 * 10 * 6 / 4 * 100)
    assert result.rank_score == pytest.approx((0.8 * 6 * 0.5 * 10 / 50 - 0.15 - 2.0) * 0.9)
    assert ranker.compute_ev(0.5, 50, 0.8, 0.0001, leverage=10) == pytest.approx(result.ev)


def test_eight_hour_contract_fingerprint_is_versioned_for_margin_grid_fills():
    ranker = PnLRanker(RankingConfig(use_empirical_alignment=False))
    legacy_config = asdict(ranker.config)
    legacy_config.pop("funding_interval_hours", None)
    payload = {
        "schema": EV_CONTRACT_SCHEMA,
        "formula": EV_FORMULA_CONTRACT,
        "ranking_config": legacy_config,
        "empirical_profile_fingerprint": None,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert ranker.ev_contract_fingerprint == digest
    assert _score(ranker).funding_cost_pct == pytest.approx(0.075)


@pytest.mark.parametrize("interval", [0, -1, math.nan, math.inf, True, np.bool_(True)])
def test_invalid_funding_cadence_is_rejected(interval):
    with pytest.raises(ValueError):
        RankingConfig(funding_interval_hours=interval)


def _inputs() -> HistoricalEVInputs:
    cutoff = datetime(2026, 10, 30, 12, tzinfo=timezone.utc)
    return HistoricalEVInputs(
        strategy_id="123456789", symbol="BTCUSDT", cutoff_utc=cutoff,
        profit_per_grid_pct=0.5, num_grids=50, survival_prob=0.8,
        survival_theta_unclipped=0.1, survival_recipe="ou_euler_endpoint_v2",
        survival_horizon_hours=6.0, trend_prob=0.2, range_size_pct=3.0,
        leverage=10, funding_rate=0.0001, funding_observed_at_utc=cutoff - timedelta(hours=1),
        sources={"canonical_workbook": "a" * 64, "closed_15m_candles": "b" * 64, "funding_history": "c" * 64},
    )


def test_replay_is_explicitly_versioned_diagnostic_and_never_builds_profile(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("dynamic empirical profile load was attempted")
    monkeypatch.setattr("neutralgrid.scanner.pnl_ranker.load_empirical_profile_cached", forbidden)
    config = RankingConfig(use_empirical_alignment=False, funding_interval_hours=4)
    result = recalculate_historical_ev(_inputs(), config=config)
    assert result["ev_score"] == pytest.approx(_score(PnLRanker(config)).rank_score)
    assert result["training_eligible"] is False
    assert is_historical_analytical_ev(result["ev_contract_fingerprint"])
    assert result["ev_contract_fingerprint"] != result["ranker_contract_fingerprint"]
    assert result == recalculate_historical_ev(_inputs(), config=config)


@pytest.mark.parametrize("field,value", [
    ("funding_rate", None), ("funding_rate", math.nan), ("funding_rate", True),
    ("survival_prob", math.nan), ("survival_prob", 1.1), ("survival_prob", -0.1),
    ("survival_theta_unclipped", 0.0), ("survival_theta_unclipped", -0.1),
    ("num_grids", 2.5), ("leverage", 0), ("trend_prob", math.inf),
    ("survival_recipe", "old_clipped_fit"), ("survival_horizon_hours", 7),
    ("strategy_id", "00123"), ("symbol", "btcusdt"),
    ("range_size_pct", 0), ("sources", {}),
])
def test_invalid_replay_inputs_fail_closed(field, value):
    with pytest.raises(ValueError):
        recalculate_historical_ev(replace(_inputs(), **{field: value}), config=RankingConfig(use_empirical_alignment=False))


def test_future_and_naive_funding_evidence_rejected():
    inputs = _inputs()
    for stamp in (inputs.cutoff_utc + timedelta(seconds=1), inputs.cutoff_utc.replace(tzinfo=None)):
        with pytest.raises(ValueError):
            recalculate_historical_ev(replace(inputs, funding_observed_at_utc=stamp), config=RankingConfig(use_empirical_alignment=False))


def test_profile_alignment_cannot_turn_unavailable_survival_into_finite_score():
    ranker = PnLRanker(RankingConfig(use_empirical_alignment=False))
    ranker._empirical_profile = DEFAULT_PROFILE
    result = ranker.compute_score(0.5, 50, math.nan, 0.2, funding_rate=0.0001)
    assert math.isnan(result.ev)
    assert math.isnan(result.rank_score)


def test_historical_replay_rejects_dynamic_profile_mode():
    with pytest.raises(ValueError, match="unpinned"):
        recalculate_historical_ev(_inputs(), config=RankingConfig())


def test_negative_funding_remains_signed_evidence_but_cost_recipe_uses_magnitude():
    config = RankingConfig(use_empirical_alignment=False, funding_interval_hours=4)
    positive = recalculate_historical_ev(_inputs(), config=config)
    negative = recalculate_historical_ev(replace(_inputs(), funding_rate=-0.0001), config=config)
    assert negative["ev_score"] == positive["ev_score"]


@pytest.mark.parametrize("value", ["historical_analytical_ev_v1:bad", " HISTORICAL_ANALYTICAL_EV_V2:abc "])
def test_reserved_family_including_malformed_tags_is_quarantined(value):
    assert is_historical_analytical_ev(value)


@pytest.mark.parametrize("value", [None, math.nan, "a" * 64, "", 123])
def test_legacy_contract_values_are_not_reclassified(value):
    assert not is_historical_analytical_ev(value)


def test_measured_period_is_variable_input_under_one_historical_recipe():
    four = recalculate_historical_ev(_inputs(), config=RankingConfig(use_empirical_alignment=False, funding_interval_hours=4))
    eight = recalculate_historical_ev(_inputs(), config=RankingConfig(use_empirical_alignment=False, funding_interval_hours=8))
    assert four["ev_contract_fingerprint"] == eight["ev_contract_fingerprint"]
    assert four["ranker_contract_fingerprint"] != eight["ranker_contract_fingerprint"]
    assert four["ev_score"] != eight["ev_score"]


@pytest.mark.parametrize("interval", [4, 4.0, np.float32(4), np.int64(4)])
def test_equivalent_numpy_and_python_periods_serialize_identically(interval):
    ranker = PnLRanker(RankingConfig(use_empirical_alignment=False, funding_interval_hours=interval))
    assert type(ranker.config.funding_interval_hours) is float
    expected = PnLRanker(RankingConfig(use_empirical_alignment=False, funding_interval_hours=4.0))
    assert ranker.ev_contract_fingerprint == expected.ev_contract_fingerprint


@pytest.mark.parametrize("field,value", [
    ("profit_per_grid_pct", np.float32(0.5)), ("survival_prob", np.float32(0.8)),
    ("funding_rate", np.float32(0.0001)), ("trend_prob", np.float32(0.2)),
    ("num_grids", np.int64(50)), ("leverage", np.int64(10)),
])
def test_accepted_numpy_input_evidence_is_json_serializable(field, value):
    inputs = replace(_inputs(), **{field: value})
    result = recalculate_historical_ev(inputs, config=RankingConfig(use_empirical_alignment=False))
    assert json.loads(json.dumps(result))["ev_score"] == result["ev_score"]


@pytest.mark.parametrize("field,value", [
    ("baseline_fills_per_hour", np.float32(2)), ("empirical_alignment_min_samples", np.int64(20)),
])
def test_accepted_numpy_recipe_parameters_serialize_like_native_scalars(field, value):
    config = replace(RankingConfig(use_empirical_alignment=False), **{field: value})
    result = recalculate_historical_ev(_inputs(), config=config)
    expected = recalculate_historical_ev(_inputs(), config=RankingConfig(use_empirical_alignment=False))
    assert json.loads(json.dumps(result)) == expected


@pytest.mark.parametrize("kind", [float, np.float32, np.float64, np.longdouble])
@pytest.mark.parametrize("field", [
    "profit_per_grid_pct", "survival_prob", "survival_theta_unclipped",
    "survival_horizon_hours", "trend_prob", "range_size_pct", "funding_rate",
])
def test_all_accepted_real_input_fields_serialize(field, kind):
    original = _inputs()
    value = kind(getattr(original, field))
    result = recalculate_historical_ev(replace(original, **{field: value}), config=RankingConfig(use_empirical_alignment=False))
    native = recalculate_historical_ev(replace(original, **{field: float(value)}), config=RankingConfig(use_empirical_alignment=False))
    assert json.loads(json.dumps(result, allow_nan=False)) == native


@pytest.mark.parametrize("kind", [int, float, np.int32, np.int64, np.uint64, np.float32, np.float64])
@pytest.mark.parametrize("field", ["num_grids", "leverage"])
def test_all_integral_real_input_representations_serialize(field, kind):
    inputs = _inputs()
    result = recalculate_historical_ev(replace(inputs, **{field: kind(getattr(inputs, field))}), config=RankingConfig(use_empirical_alignment=False))
    assert json.loads(json.dumps(result, allow_nan=False)) == recalculate_historical_ev(inputs, config=RankingConfig(use_empirical_alignment=False))


@pytest.mark.parametrize("kind", [float, np.float32, np.float64, np.longdouble])
@pytest.mark.parametrize("field", [
    "horizon_hours", "sl_pct", "pnl_hurdle_pct", "funding_extreme_threshold",
    "baseline_fills_per_hour", "trend_penalty_weight", "funding_penalty_weight",
    "range_penalty_weight", "optimal_range_min_pct", "optimal_range_max_pct", "funding_interval_hours",
])
def test_all_real_recipe_fields_serialize_canonically(field, kind):
    original = RankingConfig(use_empirical_alignment=False)
    value = kind(getattr(original, field))
    result = recalculate_historical_ev(_inputs(), config=replace(original, **{field: value}))
    native = recalculate_historical_ev(_inputs(), config=replace(original, **{field: float(value)}))
    assert json.loads(json.dumps(result, allow_nan=False)) == native


@pytest.mark.parametrize("kind", [int, float, np.int32, np.int64, np.uint64, np.float32, np.float64])
def test_alignment_sample_count_serializes_canonically(kind):
    config = RankingConfig(use_empirical_alignment=False)
    result = recalculate_historical_ev(_inputs(), config=replace(config, empirical_alignment_min_samples=kind(20)))
    assert json.loads(json.dumps(result, allow_nan=False)) == recalculate_historical_ev(_inputs(), config=config)


def test_numpy_false_alignment_flag_is_normalized():
    config = RankingConfig(use_empirical_alignment=False)
    result = recalculate_historical_ev(_inputs(), config=replace(config, use_empirical_alignment=np.bool_(False)))
    assert json.loads(json.dumps(result, allow_nan=False)) == recalculate_historical_ev(_inputs(), config=config)


@pytest.mark.parametrize("field", [
    "profit_per_grid_pct", "num_grids", "survival_prob", "survival_theta_unclipped",
    "survival_horizon_hours", "trend_prob", "range_size_pct", "leverage", "funding_rate",
])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, True, np.bool_(False)])
def test_all_numeric_evidence_fields_reject_nonfinite_and_boolean(field, value):
    with pytest.raises(ValueError):
        recalculate_historical_ev(replace(_inputs(), **{field: value}), config=RankingConfig(use_empirical_alignment=False))


@pytest.mark.parametrize("field", ["survival_prob", "trend_prob"])
@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_all_probability_fields_enforce_bounds(field, value):
    with pytest.raises(ValueError):
        recalculate_historical_ev(replace(_inputs(), **{field: value}), config=RankingConfig(use_empirical_alignment=False))


def test_oversized_integral_evidence_does_not_silently_round():
    with pytest.raises(ValueError, match="exactly representable"):
        recalculate_historical_ev(replace(_inputs(), num_grids=2 ** 53 + 1), config=RankingConfig(use_empirical_alignment=False))


@pytest.mark.parametrize("field,value", [("sources", None), ("strategy_id", "１２３"), ("symbol", None)])
def test_malformed_non_numeric_evidence_gets_actionable_error(field, value):
    with pytest.raises(ValueError):
        recalculate_historical_ev(replace(_inputs(), **{field: value}), config=RankingConfig(use_empirical_alignment=False))


@pytest.mark.parametrize("field", [
    "horizon_hours", "sl_pct", "pnl_hurdle_pct", "funding_extreme_threshold",
    "baseline_fills_per_hour", "trend_penalty_weight", "funding_penalty_weight",
    "range_penalty_weight", "optimal_range_min_pct", "optimal_range_max_pct", "funding_interval_hours",
    "empirical_alignment_min_samples",
])
@pytest.mark.parametrize("value", [math.nan, math.inf, True, np.bool_(False)])
def test_every_numeric_recipe_parameter_rejects_nonfinite_or_boolean(field, value):
    with pytest.raises(ValueError):
        recalculate_historical_ev(_inputs(), config=replace(RankingConfig(use_empirical_alignment=False), **{field: value}))


@pytest.mark.parametrize("field,value", [
    ("use_empirical_alignment", 0), ("empirical_profile_dir", None),
    ("funding_extreme_threshold", 0), ("optimal_range_min_pct", 0),
    ("optimal_range_max_pct", 1), ("trend_penalty_weight", -0.1),
    ("funding_penalty_weight", 1.1), ("range_penalty_weight", -0.1),
    ("empirical_alignment_min_samples", 1.5),
])
def test_invalid_recipe_domains_are_rejected_before_calculation(field, value):
    with pytest.raises(ValueError):
        recalculate_historical_ev(_inputs(), config=replace(RankingConfig(use_empirical_alignment=False), **{field: value}))
