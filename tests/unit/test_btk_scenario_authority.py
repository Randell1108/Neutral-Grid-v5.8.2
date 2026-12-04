"""R1 restricted-scenario outcome-authority acceptance tests."""
from __future__ import annotations

import math
from datetime import datetime
from unittest.mock import patch

import pandas as pd
import pytest

from backtest.backtest_realistic import GridConfig, RealisticGridBacktester, Trade
from backtest.btk_scenario_authority import (
    SCENARIO_MODEL_VERSION,
    build_engine_state,
    compare_scenario_snapshots,
)
from backtest.btk_unified_runner import build_training_config, run_backtest


def _frame(bars: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=len(bars), freq="1min"),
        "open": [bar[0] for bar in bars],
        "high": [bar[1] for bar in bars],
        "low": [bar[2] for bar in bars],
        "close": [bar[3] for bar in bars],
        "volume": [1000.0] * len(bars),
    })


def _position(level: float, *, side: str = "long") -> dict:
    return {
        "entry_price": level - 1.0 if side == "long" else level + 1.0,
        "qty": 1.0,
        "side": side,
        "entry_time": pd.Timestamp("2026-01-01").to_pydatetime(),
        "entry_bar": 0,
    }


def test_inactive_order_gap_has_no_activation_or_wick_ambiguity() -> None:
    config = GridConfig(
        symbol="TESTUSDT", lower=90.0, upper=110.0, num_grids=2,
        mode="arithmetic", fill_mode="wick", order_delay_bars=2,
        funding_rate=0.0,
    )
    engine = RealisticGridBacktester(config)
    engine._level_available_bar.update({level: 2 for level in engine.grid_levels})

    result = engine.run(_frame([
        (100.0, 100.0, 100.0, 100.0),
        (89.0, 100.0, 89.0, 89.0),
    ]))

    assert result["total_trades"] == 0
    assert result["execution_ambiguous"] is False
    assert result["execution_ambiguity_reasons"] == []
    assert result["outcome_authoritative"] is True
    assert result["scenario_count"] == 0


def test_equality_wick_divergence_fails_closed() -> None:
    config = build_training_config(
        "TESTUSDT", 90.0, 110.0, 2, capital=100.0, mode="arithmetic"
    )
    result = run_backtest(config, _frame([
        (100.0, 100.0, 100.0, 100.0),
        (100.0, 101.0, 98.0, 101.0),
    ]))

    assert result["total_trades"] == 1
    assert result["execution_ambiguous"] is True
    assert result["outcome_authoritative"] is False
    assert result["is_authoritative"] is False
    assert result["scenario_count"] == 2
    assert result["scenario_merge_count"] == 0
    assert result["scenario_exclusion_count"] == 1
    assert result["scenario_receipts_valid"] is True


def test_equivalent_same_level_inventory_scenarios_merge_through_runner() -> None:
    config = build_training_config("TESTUSDT", 90.0, 110.0, 2, capital=100.0)
    engine = RealisticGridBacktester(config)
    level = engine.grid_levels[1]
    bars = [(level, level, level, level), (level, level + 1.0, level - 1.0, level)]
    original_run = RealisticGridBacktester.run

    def run_with_inventory(self: RealisticGridBacktester, frame: pd.DataFrame) -> dict:
        self.positions[level] = _position(level)
        return original_run(self, frame)

    with patch.object(RealisticGridBacktester, "run", run_with_inventory):
        result = run_backtest(config, _frame(list(bars)))

    assert result["total_trades"] == 0
    assert result["execution_ambiguous"] is True
    assert result["path_authoritative"] is False
    assert result["outcome_authoritative"] is True
    assert result["is_authoritative"] is True
    assert result["scenario_model_version"] == SCENARIO_MODEL_VERSION
    assert result["scenario_count"] == 2
    assert result["scenario_merge_count"] == 1
    assert result["scenario_exclusion_count"] == 0
    assert result["scenario_receipts_valid"] is True
    receipt = result["scenario_receipts"][0]
    assert receipt["scenario_count"] == 2
    assert receipt["merged"] is True
    assert receipt["divergence_fields"] == []
    assert len(receipt["projection_hash"]) == 64


def test_canonical_open_gap_liquidation_is_outcome_authoritative() -> None:
    config = build_training_config(
        "TESTUSDT", 90.0, 110.0, 2,
        capital=100.0, leverage=10, funding_rate=0.0,
    )
    result = run_backtest(config, _frame([
        (101.0, 101.0, 101.0, 101.0),
        (100.0, 101.0, 94.0, 94.0),
        (79.0, 95.0, 79.0, 95.0),
    ]))

    assert result["liquidated"] is True
    assert result["liquidation_reason"] == "bar_open"
    assert result["stop_exit"] is False
    assert result["execution_ambiguous"] is False
    assert result["outcome_authoritative"] is True
    assert result["is_authoritative"] is True


def test_trade_order_is_excluded_but_trade_content_is_not() -> None:
    config = build_training_config("TESTUSDT", 90.0, 110.0, 2, capital=100.0)
    first = RealisticGridBacktester(config)
    second = RealisticGridBacktester(config)
    timestamp = datetime(2026, 1, 1)
    buy = Trade(timestamp, "buy", 99.0, 1.0, -0.1)
    sell = Trade(timestamp, "sell", 100.0, 1.0, 0.2)
    first.trades = [buy, sell]
    second.trades = [sell, buy]
    projection = {"realized_net_pnl_pct": 0.1, "t1": "2026-01-01T06:00:00Z"}

    equivalent = compare_scenario_snapshots(
        build_engine_state(first), projection,
        build_engine_state(second), projection,
    )
    assert equivalent.mergeable is True

    second.trades[1] = Trade(sell.timestamp, sell.side, 101.0, sell.quantity, sell.pnl)
    different = compare_scenario_snapshots(
        build_engine_state(first), projection,
        build_engine_state(second), projection,
    )
    assert different.mergeable is False
    assert any("trade_ledger_multiset" in field for field in different.divergence_fields)


@pytest.mark.parametrize(
    "state_key,projection_key",
    [
        ("entry_bar", None),
        ("availability", None),
        (None, "fees_paid"),
        (None, "equity"),
        (None, "t1"),
        (None, "label"),
    ],
)
def test_future_state_and_consumed_outcomes_must_match(
    state_key: str | None, projection_key: str | None
) -> None:
    state = {
        "positions": {100.0: {"entry_bar": 2, "qty": 1.0}},
        "availability": {100.0: 3},
    }
    projection = {
        "fees_paid": 0.1, "equity": 100.0,
        "t1": "2026-01-01T06:00:00Z", "label": False,
    }
    other_state = {
        "positions": {100.0: {"entry_bar": 2, "qty": 1.0}},
        "availability": {100.0: 3},
    }
    other_projection = dict(projection)
    if state_key == "entry_bar":
        other_state["positions"][100.0]["entry_bar"] = 3
    elif state_key == "availability":
        other_state["availability"][100.0] = 4
    elif projection_key is not None:
        other_projection[projection_key] = (
            True if projection_key == "label" else
            "2026-01-01T05:00:00Z" if projection_key == "t1" else
            999.0
        )

    comparison = compare_scenario_snapshots(state, projection, other_state, other_projection)
    assert comparison.mergeable is False
    assert comparison.divergence_fields


def test_nonfinite_and_missing_required_values_fail_closed() -> None:
    comparison = compare_scenario_snapshots(
        {"equity": 100.0}, {"net_pnl": 0.0},
        {"equity": math.nan}, {"net_pnl": 0.0},
    )
    assert comparison.mergeable is False
    assert comparison.error is not None

    comparison = compare_scenario_snapshots(
        {"equity": 100.0, "availability": {100.0: 3}}, {"net_pnl": 0.0},
        {"equity": 100.0}, {"net_pnl": 0.0},
    )
    assert comparison.mergeable is False
    assert any("availability" in field for field in comparison.divergence_fields)


def test_active_and_legacy_projections_have_distinct_evidence() -> None:
    state = {"equity": 100.0}
    active = {"realized_net_pnl_pct": 3.1, "holding_hours": 5.0}
    legacy_a = dict(active, target_reached=True, time_to_target_hours=4.0)
    legacy_b = dict(active, target_reached=True, time_to_target_hours=5.0)

    assert compare_scenario_snapshots(state, active, state, active).mergeable is True
    legacy = compare_scenario_snapshots(state, legacy_a, state, legacy_b)
    assert legacy.mergeable is False
    assert any("time_to_target_hours" in field for field in legacy.divergence_fields)


def test_360_bar_run_reports_scenario_accounting() -> None:
    config = build_training_config("TESTUSDT", 90.0, 110.0, 2, capital=100.0)
    engine = RealisticGridBacktester(config)
    level = engine.grid_levels[1]
    engine.positions[level] = _position(level)
    bars = [(level, level, level, level)] * 359
    bars.append((level, level + 1.0, level - 1.0, level))

    result = engine.run(_frame(bars))

    assert result["duration_hours"] == 6.0
    assert result["scenario_count"] == 2
    assert result["scenario_merge_count"] == 1
    assert result["scenario_exclusion_count"] == 0
    assert result["outcome_authoritative"] is True
    assert len(result["scenario_receipts"]) == 1
