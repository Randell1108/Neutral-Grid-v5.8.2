from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from neutralgrid.core.constants import ENGINE_VERSION, FORMULA_VERSION, LABEL_CONTRACT_VERSION
from neutralgrid.models.meta_labeler import ACTIVE_SNAPSHOT_META_FEATURES
from neutralgrid.scanner.pnl_ranker import PnLRanker, RankingConfig
from neutralgrid.training.live_outcome_ingestor import LiveOutcomeIngestor
from neutralgrid.training.unified_training_builder import UnifiedTrainingBuilder


TAG = "historical_analytical_ev_v1:" + "a" * 64


@pytest.fixture
def builder(monkeypatch) -> UnifiedTrainingBuilder:
    monkeypatch.setattr(
        "neutralgrid.scanner.pnl_ranker.load_empirical_profile_cached",
        lambda *args, **kwargs: None,
    )
    value = UnifiedTrainingBuilder()
    value._ranker = PnLRanker(RankingConfig(use_empirical_alignment=False))
    return value


def row(fingerprint: object = TAG) -> dict:
    return {
        "candidate_id": "BTCUSDT_20260101_000000_abcdef12", "symbol": "BTCUSDT",
        "start_time_utc": "2026-01-01T00:00:00Z", "ev_contract_fingerprint": fingerprint,
        "profit_per_grid_pct": .5, "num_grids": 50, "survival_prob": .8,
        "trend_prob": .2, "range_prob": .8, "range_size_pct": 3.0, "leverage": 10,
        "funding_rate": .0001, "ev_score": np.nan, "utility_score": 1.0,
        "ev_horizon_pct": np.nan, "label_contract_version": LABEL_CONTRACT_VERSION,
        "engine_version": ENGINE_VERSION, "formula_version": FORMULA_VERSION,
        "mode": "geometric", "fill_mode": "wick", "global_cooldown_bars": 0,
        "cb_enabled": False, "is_authoritative": True, "source_class": "authoritative",
    }


def test_derivation_cannot_relabel_diagnostic_score(builder: UnifiedTrainingBuilder) -> None:
    result = builder._derive_ev_contract(row())
    assert result["ev_score"] is None
    assert result["ev_horizon_pct"] is None
    assert result["ev_contract_fingerprint"] == TAG


def test_missing_diagnostic_ev_stays_missing_after_enrichment(builder: UnifiedTrainingBuilder) -> None:
    result = builder._enrich_backtest_feature_coverage(pd.DataFrame([row()]))
    assert pd.isna(result.iloc[0]["ev_score"])
    assert pd.isna(result.iloc[0]["ev_horizon_pct"])
    assert result.iloc[0]["ev_contract_fingerprint"] == TAG


def test_legacy_derivation_contract_remains_available(builder: UnifiedTrainingBuilder) -> None:
    result = builder._derive_ev_contract(row(None))
    assert result["ev_score"] is not None
    assert result["ev_contract_fingerprint"] == builder._ranker.ev_contract_fingerprint


@pytest.mark.parametrize("column", ["ev_contract_fingerprint", "scan_ev_contract_fingerprint"])
def test_diagnostic_contract_is_explicitly_non_authoritative(builder: UnifiedTrainingBuilder, column: str) -> None:
    item = row(None)
    item[column] = TAG
    result = builder._apply_ingestion_gate(pd.DataFrame([item]))
    assert bool(result.iloc[0]["version_gated"])
    assert not bool(result.iloc[0]["is_authoritative"])
    assert "historical_analytical_ev" in result.iloc[0]["version_gate_reason"]


def test_finite_live_diagnostic_is_excluded_but_legacy_twin_remains(builder: UnifiedTrainingBuilder, monkeypatch) -> None:
    diagnostic: dict[str, Any] = {feature: 1.0 for feature in ACTIVE_SNAPSHOT_META_FEATURES}
    diagnostic.update({"candidate_id": "BTCUSDT_20260101_000000_abcdef12", "symbol": "BTCUSDT", "strategy_id": "123", "match_method": "canonical_workbook", "ev_contract_fingerprint": TAG})
    legacy = {**diagnostic, "strategy_id": "124", "ev_contract_fingerprint": "b" * 64}
    monkeypatch.setattr(LiveOutcomeIngestor, "ingest", lambda self: pd.DataFrame([diagnostic, legacy]))
    result = builder._load_live_outcome_rows(expired_bots_path="unused.xlsx", linkage_dir="unused", scanner_results_dir="unused")
    assert result["strategy_id"].tolist() == ["124"]


def test_latest_diagnostic_snapshot_does_not_fall_back_to_older_snapshot(builder: UnifiedTrainingBuilder, tmp_path: Path) -> None:
    builder._snapshot_dir = tmp_path
    old = {**row(None), "ev_score": 1.0}
    recent = {**row(), "start_time_utc": "2026-01-01T00:01:00Z", "ev_score": 2.0}
    pd.DataFrame([old, recent]).to_parquet(tmp_path / "snapshots_test.parquet")
    assert builder._load_snapshots().empty


def test_snapshot_join_cannot_drop_diagnostic_feature_contract(builder: UnifiedTrainingBuilder) -> None:
    snapshot = pd.DataFrame([{**row(), "ev_score": 2.0}])
    outcome = pd.DataFrame([{**row(None), "pnl_pct": 3.0}])
    assert builder._join_snapshots_to_outcomes(snapshot, outcome).empty
