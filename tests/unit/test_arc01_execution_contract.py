"""A queued request executes its frozen economics, never future defaults."""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import pytest

from backtest.btk_label_contract import TRAINING_ENGINE_DEFAULTS
from neutralgrid.backtest.arc01_shadow import build_shadow_request, prepare_market_frame, simulate_request


START = datetime(2026, 11, 1, tzinfo=timezone.utc)


def request() -> dict[str, Any]:
    return build_shadow_request({"candidate_id": "TESTUSDT_execution", "symbol": "TESTUSDT",
        "grid_lower": 90., "grid_upper": 110., "num_grids": 20, "leverage": 10,
        "deploy_margin_usdt": 400., "hmm_volatility_tier_ka": "medium", "mode": "geometric",
        "active_hmm_artifact_version": "fixture"}, available_at=START, source_sha256="a" * 64)


def frame() -> pd.DataFrame:
    rows = []
    for i, price in enumerate([100., 101.] + [101.] * 358):
        t = int((START + timedelta(minutes=i)).timestamp() * 1000)
        rows.append([t, price, price, price, price, 1, t + 59999])
    return prepare_market_frame(rows, rows, START)


def test_future_mutable_defaults_cannot_reprice_frozen_request(monkeypatch) -> None:
    row = request()
    original = simulate_request(row, frame(), ())
    monkeypatch.setitem(TRAINING_ENGINE_DEFAULTS, "maker_fee", .009)
    monkeypatch.setitem(TRAINING_ENGINE_DEFAULTS, "order_delay_bars", 14)
    rerun = simulate_request(row, frame(), ())
    assert rerun == original
    assert rerun["execution_settings"]["maker_fee"] == .0002
    assert rerun["execution_settings"]["order_delay_bars"] == 2
    assert rerun["execution_settings_sha256"] == row["execution_settings_sha256"]


@pytest.mark.parametrize("field,value", [("maker_fee", .009), ("capital", 800.), ("fill_mode", "wick")])
def test_frozen_settings_tamper_is_rejected(field: str, value: Any) -> None:
    row = request()
    row["execution_settings"][field] = value
    with pytest.raises(ValueError, match="execution settings"):
        simulate_request(row, frame(), ())


def test_missing_frozen_economics_requires_explicit_replay() -> None:
    row = request()
    row.pop("execution_settings", None)
    with pytest.raises(ValueError, match="execution settings"):
        simulate_request(row, frame(), ())


def test_settings_snapshot_is_not_shared_mutable_state() -> None:
    first = request(); second = request()
    before = copy.deepcopy(second)
    first["execution_settings"]["maker_fee"] = .005
    assert second == before


def test_simulation_does_not_accept_retroactive_filter_override() -> None:
    row = request()
    with pytest.raises(ValueError, match="filter"):
        simulate_request(row, frame(), (), exchange_filters={"tick_size": .1, "step_size": .1, "min_notional": 5.})
