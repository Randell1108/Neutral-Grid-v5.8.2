"""Focused execution-provenance and actual-exit handoff acceptance cases."""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from backtest.backtest_realistic import GridConfig, RealisticGridBacktester
from neutralgrid.backtest.candidate_pipeline import convert_to_training_row
from neutralgrid.core.config import get_config
from neutralgrid.grid.calculator import GridParams
from neutralgrid.grid.execution_contract import (
    EXECUTION_METADATA_FIELDS,
    build_execution_provenance,
    resolve_geometric_execution_contract,
)
from neutralgrid.scanner.enrich_grid_params import _grid_params_dict
from neutralgrid.training.unified_training_builder import ALL_META_FEATURES


def _contract(lower: float = 99.0, upper: float = 101.0):
    config = get_config()
    contract = resolve_geometric_execution_contract(
        lower,
        upper,
        leverage_min=config.grid.leverage_min,
        leverage_max=config.grid.leverage_max,
    )
    assert contract.is_valid
    return contract


def test_enrichment_serializes_full_execution_provenance() -> None:
    contract = _contract()
    row = _grid_params_dict(GridParams(
        symbol="TESTUSDT",
        is_valid=True,
        grid_lower=contract.grid_lower,
        grid_upper=contract.grid_upper,
        num_grids=10,
        leverage=contract.leverage,
        execution_contract=contract,
    ))

    expected = build_execution_provenance(contract)
    for field, value in expected.items():
        assert row[field] == value


def test_actual_early_stop_sets_exit_metadata_and_truncates_t1() -> None:
    contract = _contract()
    config = GridConfig(
        symbol="TESTUSDT",
        lower=contract.grid_lower,
        upper=contract.grid_upper,
        num_grids=2,
        capital=100.0,
        leverage=10,
        maker_fee=0.0,
        taker_fee=0.0,
        slippage_bps=0.0,
        funding_rate=0.0,
        max_holding_bars=0,
    )
    backtester = RealisticGridBacktester(config)
    backtester.positions[100.0] = {
        "entry_price": 100.0,
        "qty": 1.0,
        "side": "long",
        "entry_time": datetime(2025, 12, 31, 23, 59),
        "entry_bar": -1,
    }
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=1, freq="1min"),
        "open": [100.0],
        "high": [100.0],
        "low": [93.0],
        "close": [94.0],
        "volume": [1000.0],
    })
    result = backtester.run(frame)
    candidate_row = {
        "symbol": "TESTUSDT",
        "candidate_id": "TESTUSDT_20260101_000000",
        "candidate_available_ts_utc": "2026-01-01T00:00:00+00:00",
    }

    row = convert_to_training_row(result, candidate_row)

    assert result["stop_exit"] is True
    assert row["stop_exit"] is True
    assert row["exit_reason"] == "execution_stop"
    assert row["actual_exit_time_utc"] == result["stop_time_utc"]
    assert row["actual_exit_bar"] == result["stop_bar"] == 0
    assert row["t1_truncated"] is True
    assert row["t1"] == "2026-01-01T00:01:00+00:00"
    assert row["terminal_pnl_sl_hit"] is False
    assert row["sl_hit"] is False


def test_scanner_policy_survives_backtest_research_diagnostic() -> None:
    metadata = build_execution_provenance(_contract())
    result = {
        "net_pnl_pct": 5.0,
        "label_positive_by_horizon": True,
        "duration_hours": 6.0,
        **metadata,
        # Explicit leverage is a research diagnostic, not scanner readiness.
        "execution_leverage_policy_enforced": False,
    }
    candidate_row = {
        "symbol": "TESTUSDT",
        "candidate_id": "TESTUSDT_20260101_000000",
        **metadata,
    }

    row = convert_to_training_row(result, candidate_row)

    assert result["execution_leverage_policy_enforced"] is False
    assert row["execution_leverage_policy_enforced"] is True
    for field in EXECUTION_METADATA_FIELDS:
        assert field not in ALL_META_FEATURES
    for field in (
        "stop_exit", "exit_reason", "actual_exit_time_utc",
        "liquidation_raw_settlement", "liquidation_shortfall",
    ):
        assert field not in ALL_META_FEATURES
