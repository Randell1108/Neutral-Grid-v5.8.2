from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

import run_full_pipeline
from neutralgrid.scanner.empirical_profile_v20260302 import _analytic_ev_pct
from neutralgrid.scanner.pnl_ranker import PnLRanker, RankingConfig


BASE = dict(
    profit_per_grid_pct=0.8,
    num_grids=30,
    survival_prob=0.7,
    trend_prob=0.2,
    funding_rate=0.0001,
    range_size_pct=3.0,
)


def _score(**overrides: Any):
    params = dict(BASE)
    params.update(overrides)
    ranker = PnLRanker(RankingConfig(use_empirical_alignment=False))
    return ranker, ranker.compute_score(**params)


def test_fill_revenue_is_per_margin_and_leverage_scaled() -> None:
    _, one = _score(leverage=1)
    _, ten = _score(leverage=10)

    assert ten.fill_revenue_pct == pytest.approx(one.fill_revenue_pct * 10.0)
    assert ten.funding_cost_pct == pytest.approx(one.funding_cost_pct * 10.0)
    assert ten.boundary_loss_pct == pytest.approx(one.boundary_loss_pct)


def test_expected_fills_count_individual_grid_orders() -> None:
    _, result = _score(leverage=10)
    active_fraction = min(0.75, (30 / 50.0) ** 0.5 * 0.5)
    expected_round_trips = 2.0 * 6.0 * active_fraction
    assert result.expected_fills == pytest.approx(2.0 * expected_round_trips)

    expected_revenue = (
        0.7
        * expected_round_trips
        * (0.8 / 100.0)
        * 10.0
        / 30.0
        * 100.0
    )
    assert result.fill_revenue_pct == pytest.approx(expected_revenue)


def test_compute_ev_matches_component_ev_raw() -> None:
    ranker, result = _score(leverage=10)
    ev_inputs = {key: value for key, value in BASE.items() if key != "range_size_pct"}
    assert ranker.compute_ev(**ev_inputs, leverage=10) == pytest.approx(result.ev_raw)
    assert result.ev_horizon_pct == pytest.approx(result.ev)


def test_profile_fit_and_serving_ev_share_one_dimensioned_formula() -> None:
    _, served = _score(leverage=10)
    profiled = _analytic_ev_pct(
        profit_per_grid_pct=0.8,
        num_grids=30,
        survival_prob=0.7,
        funding_rate=0.0001,
        horizon_hours=6.0,
        leverage=10,
        sl_pct=-0.1,
        baseline_fills_per_hour=2.0,
        fill_rate_scale=1.0,
    )
    assert served.ev_raw == pytest.approx(profiled)


def test_ev_contract_fingerprint_includes_formula() -> None:
    ranker = PnLRanker(RankingConfig(use_empirical_alignment=False))
    payload = ranker.ev_contract_payload
    assert payload["schema"] == "pnl_ranker_ev_v3_margin_individual_grid_fills"
    assert payload["formula"] == {
        "fill_revenue_basis": "margin",
        "fill_count_basis": "individual_grid_order_fills",
        "fills_per_matched_pair": 2.0,
        "grid_order_notional_fraction": "1/num_grids",
        "leverage_applied_to_fill_revenue": True,
        "funding_basis": "margin",
        "boundary_loss_basis": "margin",
    }
    assert len(ranker.ev_contract_fingerprint) == 64


@pytest.mark.parametrize(
    "overrides",
    [{"num_grids": 0}, {"num_grids": -1}, {"leverage": 0}, {"leverage": -1}],
)
def test_ev_rejects_nonpositive_grid_or_leverage(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _score(**overrides)


class _DummyRanker:
    ev_contract_fingerprint = "f" * 64

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def compute_score(self, **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            rank_score=1.25,
            ev_horizon_pct=3.50,
            ev_raw=4.10,
            ev_aligned=3.00,
            expected_fills=9.30,
            fill_rate_scale=1.0,
            fill_rate_scope="global",
            fill_rate_scope_samples=50.0,
            ev_alignment_scope="global",
            ev_alignment_scope_samples=50.0,
            ev_alignment_r2=0.5,
            fill_revenue_pct=2.5,
            funding_cost_pct=0.1,
            boundary_loss_pct=0.2,
            total_penalty=0.3,
        )


class _DummyMeta:
    @staticmethod
    def load(_path: Any) -> SimpleNamespace:
        return SimpleNamespace(is_trained=False)


def _scored_frame() -> pd.DataFrame:
    rows = [
        {
            "symbol": "GOODUSDT",
            "candidate_id": "GOOD",
            "score": 90.0,
            "grid_is_valid": True,
            "profit_per_grid_pct": 0.8,
            "num_grids": 30,
            "survival_prob": 0.7,
            "trend_prob": 0.2,
            "range_size_pct": 3.0,
        },
        {
            "symbol": "MISSUSDT",
            "candidate_id": "MISS",
            "score": 80.0,
            "grid_is_valid": True,
            "profit_per_grid_pct": 0.8,
            "num_grids": 30,
            "survival_prob": float("nan"),
            "trend_prob": 0.2,
            "range_size_pct": 3.0,
        },
    ]
    with (
        patch.object(run_full_pipeline, "PnLRanker", _DummyRanker),
        patch.object(run_full_pipeline, "RankingConfig", lambda: None),
        patch.object(run_full_pipeline, "MetaLabeler", _DummyMeta),
        patch.object(run_full_pipeline, "AFML_POST_SCORING_AVAILABLE", True),
    ):
        return run_full_pipeline._apply_afml_post_scoring(pd.DataFrame(rows))


def test_missing_required_ev_inputs_fail_closed_and_are_diagnostic() -> None:
    scored = _scored_frame()

    missing = scored.loc[scored["symbol"] == "MISSUSDT"].iloc[0]
    assert bool(missing["ev_error"]) is True
    assert missing["ev_error_reason"] == "missing_required_inputs"
    assert pd.isna(missing["ev_score"])
    assert pd.isna(missing["deployment_score"])

    good = scored.loc[scored["symbol"] == "GOODUSDT"].iloc[0]
    assert bool(good["ev_error"]) is False
    assert good["ev_horizon_pct"] == pytest.approx(3.50)
    assert "ev_24h" not in scored.columns

    ready = run_full_pipeline._apply_deployment_readiness(scored)
    assert bool(ready.loc[ready["symbol"] == "GOODUSDT", "deployment_ready"].iloc[0]) is True
    assert bool(ready.loc[ready["symbol"] == "MISSUSDT", "deployment_ready"].iloc[0]) is False
    assert ready.loc[ready["symbol"] == "MISSUSDT", "deployment_status"].iloc[0] == "unranked_fail_closed"

    unranked = run_full_pipeline._build_unranked_candidates(ready)
    assert unranked["symbol"].tolist() == ["MISSUSDT"]

    override = run_full_pipeline._apply_deployment_readiness(scored, allow_unranked=True)
    assert bool(override.loc[override["symbol"] == "MISSUSDT", "deployment_ready"].iloc[0]) is True
    assert override.loc[override["symbol"] == "MISSUSDT", "deployment_status"].iloc[0] == "unranked_override"
