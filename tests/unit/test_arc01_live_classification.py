"""Reported live economics must not manufacture a reconciled ARC-01 target."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from neutralgrid.backtest.arc01_shadow import ShadowStore, build_shadow_request, execution_contract


START = datetime(2026, 10, 31, tzinfo=timezone.utc)


def setup(store: ShadowStore) -> dict[str, Any]:
    row = build_shadow_request({"candidate_id": "TESTUSDT_live", "symbol": "TESTUSDT",
        "grid_lower": 90., "grid_upper": 110., "num_grids": 20, "leverage": 10,
        "deploy_margin_usdt": 400., "hmm_volatility_tier_ka": "medium", "mode": "geometric",
        "active_hmm_artifact_version": "fixture"}, available_at=START, source_sha256="a" * 64)
    store.register(row)
    store.record_deployment(row["candidate_id"], "bot", START, observed_at=START)
    return {"strategy_id": "bot", "candidate_id": row["candidate_id"],
            "closed_at_utc": (START + timedelta(hours=6)).isoformat(),
            "final_equity": 410., "margin_usdt": 400., "source_sha256": "b" * 64,
            "inventory_closed": True, "orders_cancelled": True, "fees_funding_complete": True,
            "execution_contract": execution_contract(row), "exit_reason": "expiry", "tp_attained": False}


def test_conflicting_margin_is_quarantined_without_positive_target(tmp_path: Path) -> None:
    with ShadowStore(tmp_path / "evidence.db") as store:
        row = setup(store)
        store.record_live_outcome(row)
        with pytest.raises(ValueError, match="margin"):
            store.record_live_outcome(dict(row, margin_usdt=200., final_equity=300.))
        assert store.admitted_evidence() == []
        assert store.db.execute("SELECT COUNT(*) FROM observations WHERE identity='live:bot'").fetchone()[0] == 2


def test_flags_are_reported_terminal_evidence_not_independent_reconciliation(tmp_path: Path) -> None:
    with ShadowStore(tmp_path / "evidence.db") as store:
        row = setup(store);store.record_live_outcome(row)
        result = store.admitted_evidence()[0]
        assert result["terminal_status"] == "reported_closed"
        assert result["reported_profit_label"] == 1
        assert result["final_profit_label"] is None
        assert result["label_status"] == "reported_only"
        assert result["training_eligible"] is False


def test_seven_hour_close_cannot_claim_policy_execution_parity(tmp_path: Path) -> None:
    with ShadowStore(tmp_path / "evidence.db") as store:
        row = setup(store)
        row["closed_at_utc"] = (START + timedelta(hours=7)).isoformat()
        store.record_live_outcome(row)
        result = store.admitted_evidence()[0]
        assert result["declared_policy_match"] == "same_policy"
        assert result["execution_policy_status"] == "off_policy_time"
        assert result["live_policy_match"] != "same_policy"
        assert result["final_profit_label"] is None


def test_terminal_fields_and_tp_attainment_survive_dedup(tmp_path: Path) -> None:
    with ShadowStore(tmp_path / "evidence.db") as store:
        row = setup(store)
        row.update(exit_reason="take_profit",tp_attained=True,final_equity=399.,
                   trigger_time_utc=(START+timedelta(hours=2)).isoformat(),
                   closed_at_utc=(START+timedelta(hours=2)).isoformat(),trigger_equity=440.)
        assert store.record_live_outcome(row)
        assert not store.record_live_outcome(dict(row, source_sha256="c"*64))
        result=store.admitted_evidence()[0]
        assert result["exit_reason"] == "take_profit"
        assert result["tp_attained"] is True
        assert result["reported_profit_label"] == 0
        assert result["final_profit_label"] is None


def test_true_false_and_numeric_recapture_are_normalized_without_hiding_conflict(tmp_path: Path) -> None:
    with ShadowStore(tmp_path / "evidence.db") as store:
        row=setup(store);store.record_live_outcome(row)
        recapture=dict(row, final_equity="410", margin_usdt="400",source_sha256="d"*64)
        assert not store.record_live_outcome(recapture)
        with pytest.raises(ValueError,match="boolean"):
            store.record_live_outcome(dict(row,inventory_closed="True"))


def test_live_store_rejects_future_closure_even_without_pipeline_importer(tmp_path: Path) -> None:
    with ShadowStore(tmp_path / "evidence.db") as store:
        row=setup(store)
        with pytest.raises(ValueError,match="future"):
            store.record_live_outcome(row,observed_at=START+timedelta(hours=5))
