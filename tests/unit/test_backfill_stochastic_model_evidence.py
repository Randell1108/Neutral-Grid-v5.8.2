from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pandas as pd
import pytest

import scripts.backfill_training_features as module
from neutralgrid.scanner.pnl_ranker import PnLRanker, RankingConfig


def _row() -> pd.Series:
    return pd.Series({
        "strategy_id": "123456789", "symbol": "TESTUSDT",
        "start_time_utc": "2026-01-01T00:00:00+00:00",
        "price_range_low": 90.0, "price_range_high": 110.0,
        "grids_count": 20, "mode": "geometric", "leverage": 10,
        "survival_prob": .9, "ou_halflife": 12.0, "hurst_exponent": .4,
        "ev_score": 7.0, "ev_24h": 9.0, "ev_contract_fingerprint": "old",
        "hmm_artifact_version": "test", "profit_per_grid_pct": .5,
        "range_size_pct": 20.0, "funding_rate": .0001,
    })


def _backfiller(monkeypatch: pytest.MonkeyPatch, closes, analysis, *, hmm_only=False):
    ranker = PnLRanker(RankingConfig(use_empirical_alignment=False))
    monkeypatch.setattr(module, "PnLRanker", lambda config: ranker)
    backfiller = module.TrainingDataBackfiller(hmm_only=hmm_only)
    frame = pd.DataFrame({"close": closes})
    monkeypatch.setattr(backfiller, "client", Mock())
    monkeypatch.setattr(backfiller, "init_client", AsyncMock())
    monkeypatch.setattr(backfiller, "close_client", AsyncMock())
    monkeypatch.setattr(backfiller, "fetch_historical_klines", AsyncMock(return_value=frame))
    monkeypatch.setattr(backfiller, "fetch_historical_funding_rate", AsyncMock(return_value=.0001))
    predictor = SimpleNamespace(predict=lambda data: SimpleNamespace(
        range_prob_agg=.8, trend_prob_agg=.2, persistence_prob=.7,
        trained_at_utc="2025-12-01T00:00:00+00:00", artifact_version="test",
        pipeline_version="test", calibration_provenance={},
    ))
    monkeypatch.setattr(backfiller, "_get_hmm_predictor", lambda version: predictor)
    monkeypatch.setattr(module, "compute_features", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(module, "compute_governed_provisional_utility", lambda **kwargs: SimpleNamespace(utility_score=.5))
    checker = Mock()
    checker.analyze.return_value = analysis
    monkeypatch.setattr(backfiller, "stochastic_checker", checker)
    compute_score = Mock(wraps=ranker.compute_score)
    monkeypatch.setattr(ranker, "compute_score", compute_score)
    return backfiller, checker, compute_score


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), "bad"])
def test_actual_single_bot_rejects_bad_closes_before_stochastic_fit(monkeypatch, bad):
    closes = np.linspace(99.0, 101.0, 100).astype(object if isinstance(bad, str) else float)
    closes[50] = bad
    analysis = SimpleNamespace(survival_prob=.9, ou_halflife=12.0, hurst_exponent=.4)
    backfiller, checker, score = _backfiller(monkeypatch, closes, analysis)
    result = asyncio.run(backfiller.backfill_single_bot(_row()))
    checker.analyze.assert_not_called()
    score.assert_not_called()
    assert {"survival_prob", "ev_score", "ou_halflife"}.issubset(result["_invalidated_stochastic_fields"])


def test_valid_input_preserves_all_bar_positions(monkeypatch):
    closes = np.linspace(99.0, 101.0, 100)
    analysis = SimpleNamespace(survival_prob=.9, ou_halflife=12.0, hurst_exponent=.4)
    backfiller, checker, score = _backfiller(monkeypatch, closes, analysis)
    result = asyncio.run(backfiller.backfill_single_bot(_row()))
    np.testing.assert_array_equal(checker.analyze.call_args.kwargs["log_prices"], np.log(closes))
    score.assert_called_once()
    assert "_invalidated_stochastic_fields" not in result


def test_partial_stochastic_domain_failure_cannot_feed_new_ev(monkeypatch):
    # A later conversion error occurs after the earlier survival assignment.
    analysis = SimpleNamespace(survival_prob=.9, ou_halflife=12.0, hurst_exponent="bad")
    backfiller, _, score = _backfiller(monkeypatch, np.linspace(99.0, 101.0, 100), analysis)
    result = asyncio.run(backfiller.backfill_single_bot(_row()))
    assert "ev_score" in result["_invalidated_stochastic_fields"]
    score.assert_not_called()
    assert pd.isna(result["survival_prob"])
    assert pd.isna(result["ev_score"])


@pytest.mark.parametrize("survival", [float("nan"), float("inf"), -float("inf")])
def test_actual_backfill_all_clears_old_observations_on_invalid_fresh_survival(monkeypatch, tmp_path, survival):
    analysis = SimpleNamespace(survival_prob=survival, ou_halflife=float("inf"), hurst_exponent=.45)
    backfiller, _, score = _backfiller(monkeypatch, np.linspace(99.0, 101.0, 100), analysis)
    source, target = tmp_path / "input.csv", tmp_path / "output.csv"
    pd.DataFrame([_row()]).to_csv(source, index=False)
    asyncio.run(backfiller.backfill_all(str(source), str(target)))
    output = pd.read_csv(target)
    columns = ["survival_prob", "ou_halflife", "ev_score", "ev_24h", "ev_contract_fingerprint"]
    assert output.loc[0, columns].isna().all()
    assert output.loc[0, "hurst_exponent"] == .45
    assert "_invalidated_stochastic_fields" not in output
    score.assert_not_called()
    assert pd.read_csv(source).loc[0, "ev_score"] == 7.0


def test_hmm_only_refresh_does_not_apply_full_refresh_stochastic_invalidation(monkeypatch, tmp_path):
    backfiller, checker, score = _backfiller(monkeypatch, np.linspace(99.0, 101.0, 100), None, hmm_only=True)
    source, target = tmp_path / "input.csv", tmp_path / "output.csv"
    pd.DataFrame([_row()]).to_csv(source, index=False)
    asyncio.run(backfiller.backfill_all(str(source), str(target)))
    output = pd.read_csv(target)
    checker.analyze.assert_not_called()
    # HMM-only refresh preserves the existing EV evidence.
    score.assert_not_called()
    assert output.loc[0, "survival_prob"] == .9
    assert output.loc[0, "ou_halflife"] == 12.0
    assert output.loc[0, "hurst_exponent"] == .4
    assert output.loc[0, "ev_score"] == 7.0
    assert output.loc[0, "ev_contract_fingerprint"] == "old"
    assert "_invalidated_stochastic_fields" not in output


def test_invalidation_marker_dominates_conflicting_finite_payload(monkeypatch, tmp_path):
    backfiller, _, _ = _backfiller(monkeypatch, np.linspace(99.0, 101.0, 100), None)
    source, target = tmp_path / "input.csv", tmp_path / "output.csv"
    pd.DataFrame([_row()]).to_csv(source, index=False)
    monkeypatch.setattr(backfiller, "backfill_single_bot", AsyncMock(return_value={
        "_invalidated_stochastic_fields": ("survival_prob", "ev_score"),
        "survival_prob": .9, "ev_score": 8.0,
    }))
    asyncio.run(backfiller.backfill_all(str(source), str(target)))
    assert pd.read_csv(target).loc[0, ["survival_prob", "ev_score"]].isna().all()


def test_actual_backfill_all_clears_partial_domain_failure(monkeypatch, tmp_path):
    analysis = SimpleNamespace(survival_prob=.9, ou_halflife=12.0, hurst_exponent="bad")
    backfiller, _, score = _backfiller(monkeypatch, np.linspace(99.0, 101.0, 100), analysis)
    source, target = tmp_path / "input.csv", tmp_path / "output.csv"
    pd.DataFrame([_row()]).to_csv(source, index=False)
    asyncio.run(backfiller.backfill_all(str(source), str(target)))
    output = pd.read_csv(target)
    assert output.loc[0, ["survival_prob", "ou_halflife", "hurst_exponent", "ev_score", "ev_24h", "ev_contract_fingerprint"]].isna().all()
    assert output.loc[0, "strategy_id"] == 123456789
    assert output.loc[0, "leverage"] == 10
    score.assert_not_called()


@pytest.mark.parametrize("marker", ["ev_score", ("symbol",)])
def test_malformed_or_unrelated_invalidation_fails_before_publication(monkeypatch, tmp_path, marker):
    backfiller, _, _ = _backfiller(monkeypatch, np.linspace(99.0, 101.0, 100), None)
    source, target = tmp_path / "input.csv", tmp_path / "output.csv"
    pd.DataFrame([_row()]).to_csv(source, index=False)
    monkeypatch.setattr(backfiller, "backfill_single_bot", AsyncMock(return_value={"_invalidated_stochastic_fields": marker}))
    with pytest.raises(ValueError, match="Invalid stochastic feature invalidation"):
        asyncio.run(backfiller.backfill_all(str(source), str(target)))
    assert not target.exists()


@pytest.mark.parametrize("hmm_only", [True, False])
def test_historical_ev_tag_survives_refresh_without_recipe_replacement(monkeypatch, tmp_path, hmm_only):
    analysis = SimpleNamespace(survival_prob=.8, ou_halflife=12.0, hurst_exponent=.4)
    backfiller, _, score = _backfiller(monkeypatch, np.linspace(99.0, 101.0, 100), analysis, hmm_only=hmm_only)
    source, target = tmp_path / "input.csv", tmp_path / "output.csv"
    row = _row()
    tag = "historical_analytical_ev_v1:" + "a" * 64
    row["ev_contract_fingerprint"] = tag
    row["ev_score"] = np.nan
    pd.DataFrame([row]).to_csv(source, index=False)
    asyncio.run(backfiller.backfill_all(str(source), str(target)))
    output = pd.read_csv(target)
    assert output.loc[0, "ev_contract_fingerprint"] == tag
    assert pd.isna(output.loc[0, "ev_score"])
    assert output.loc[0, "range_prob"] == .8
    score.assert_not_called()


def test_invalid_fresh_survival_clears_historical_ev_but_keeps_quarantine_tag(monkeypatch, tmp_path):
    analysis = SimpleNamespace(survival_prob=float("nan"), ou_halflife=float("inf"), hurst_exponent=.4)
    backfiller, _, score = _backfiller(monkeypatch, np.linspace(99.0, 101.0, 100), analysis)
    source, target = tmp_path / "input.csv", tmp_path / "output.csv"
    row = _row()
    tag = "historical_analytical_ev_v1:" + "a" * 64
    row["ev_contract_fingerprint"] = tag
    pd.DataFrame([row]).to_csv(source, index=False)
    asyncio.run(backfiller.backfill_all(str(source), str(target)))
    output = pd.read_csv(target)
    assert output.loc[0, "ev_contract_fingerprint"] == tag
    assert output.loc[0, ["survival_prob", "ou_halflife", "ev_score", "ev_24h"]].isna().all()
    score.assert_not_called()
