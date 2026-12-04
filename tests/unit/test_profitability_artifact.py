"""Profitability artifact: calibrated probability -> realized PnL.

Proves the artifact is built from calibrated holdout predictions, reports a
chronological out-of-sample mapping error, and fails closed on a small pool.
"""
from __future__ import annotations

import json

import numpy as np

from neutralgrid.models.profitability_artifact import (
    SCHEMA,
    build_profitability_artifact,
    write_profitability_artifact,
)


def _payload(n: int = 400, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, n)
    y = (rng.uniform(size=n) < p).astype(float)
    pnl = 12.0 * p - 2.0 + rng.normal(0.0, 1.0, n)
    return build_profitability_artifact(
        y=y,
        probabilities=p,
        pnl_pct=pnl,
        target_contract="fast_winner_realized_3pct_le_6h",
        horizon_hours=6.0,
        threshold_pct=3.0,
        calibration={"accepted": 1.0, "ece_calibrated": 0.02},
        model={"estimator_type": "logistic", "is_calibrated": True},
    )


def test_artifact_is_deployable_and_reports_out_of_sample_error() -> None:
    payload = _payload()
    assert payload["schema"] == SCHEMA
    assert payload["deployable"] is True
    assert payload["reasons"] == []
    assert payload["population"]["n_eval"] == 400
    assert len(payload["reliability"]) > 0
    mapping = payload["mapping"]
    assert mapping["method"] == "isotonic_on_probability"
    assert mapping["evaluation"] == "chronological_holdout"
    assert mapping["eval_rows"] == 200
    assert mapping["rank_gate_passed"] is True
    assert mapping["spearman_rank_correlation"] > 0
    assert mapping["isotonic"]["x"]
    assert np.isfinite(mapping["mae_pct"])


def test_non_monotone_mapping_is_not_deployable() -> None:
    rng = np.random.default_rng(7)
    n = 400
    p = rng.uniform(0.05, 0.95, n)
    y = (rng.uniform(size=n) < 0.4).astype(float)
    pnl = rng.normal(0.0, 5.0, n)  # no relationship with probability
    payload = build_profitability_artifact(
        y=y,
        probabilities=p,
        pnl_pct=pnl,
        target_contract="fast_winner_realized_3pct_le_6h",
        horizon_hours=6.0,
        threshold_pct=3.0,
        calibration={"accepted": 1.0},
        model={"estimator_type": "logistic"},
    )
    assert payload["deployable"] is False
    assert "mapping_not_rank_monotone" in payload["reasons"]


def test_artifact_fails_closed_on_small_pool() -> None:
    rng = np.random.default_rng(0)
    payload = build_profitability_artifact(
        y=np.zeros(10),
        probabilities=rng.uniform(size=10),
        pnl_pct=rng.normal(size=10),
        target_contract="fast_winner_realized_3pct_le_6h",
        horizon_hours=6.0,
        threshold_pct=3.0,
        calibration={"accepted": 0.0},
        model={},
    )
    assert payload["deployable"] is False
    assert "insufficient_finite_rows" in payload["reasons"]


def test_artifact_round_trips_as_strict_json(tmp_path) -> None:
    path = write_profitability_artifact(tmp_path / "profitability_artifact.json", _payload())
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["schema"] == SCHEMA
    assert loaded["mapping"]["evaluation"] == "chronological_holdout"
