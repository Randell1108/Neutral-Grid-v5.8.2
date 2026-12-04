"""Focused D2 geometric leverage and execution-stop acceptance cases."""
from __future__ import annotations

from datetime import datetime
import math
from typing import Any

import pandas as pd
import pytest

from backtest.backtest_realistic import GridConfig, RealisticGridBacktester
from neutralgrid.grid.execution_contract import (
    POLICY_C_WIDTH_TOLERANCE,
    resolve_geometric_execution_contract,
)


def _bounds_at_geometric_width(width: float, midpoint: float = 100.0) -> tuple[float, float]:
    ratio_root = (width + math.sqrt(width * width + 4.0)) / 2.0
    return midpoint / ratio_root, midpoint * ratio_root


def _config(**overrides: Any) -> GridConfig:
    values: dict[str, Any] = {
        "symbol": "TESTUSDT",
        "lower": 80.0,
        "upper": 120.0,
        "num_grids": 2,
        "capital": 100.0,
        "leverage": 10,
        "maintenance_margin_rate": 0.004,
        "maker_fee": 0.0,
        "taker_fee": 0.0,
        "slippage_bps": 0.0,
        "funding_rate": 0.0,
        "funding_mode": "continuous",
        "max_holding_bars": 0,
    }
    values.update(overrides)
    return GridConfig(**values)


def _frame(open_: float, high: float, low: float, close: float) -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=1, freq="1min"),
        "open": [open_],
        "high": [high],
        "low": [low],
        "close": [close],
        "volume": [1000.0],
    })


def _seed(
    config: GridConfig,
    positions: list[tuple[float, str, float, float]],
) -> RealisticGridBacktester:
    backtester = RealisticGridBacktester(config)
    for level, side, entry_price, quantity in positions:
        backtester.positions[level] = {
            "entry_price": entry_price,
            "qty": quantity,
            "side": side,
            "entry_time": datetime(2025, 12, 31, 23, 59),
            "entry_bar": -1,
        }
    return backtester


def test_geometric_midpoint_margin_and_stops_exact_fixture() -> None:
    contract = resolve_geometric_execution_contract(
        90.0, 110.0, leverage_min=10, leverage_max=10
    )

    assert contract.midpoint_g == pytest.approx(99.498743710662)
    assert contract.arithmetic_midpoint_a == 100.0
    assert contract.reference_error_e == pytest.approx(0.005037815259212051)
    assert contract.grid_width_w == pytest.approx(0.20100756305184242)
    assert contract.stop_long == pytest.approx(93.52881908802227)
    assert contract.stop_short == pytest.approx(105.46866833330174)
    assert contract.adverse_distance_d == pytest.approx(0.06)
    assert contract.is_valid is True
    assert contract.reason == "ok"
    assert contract.leverage == 10
    assert contract.max_safe_leverage == 10


def test_policy_c_boundaries_and_no_upward_leverage_clamp() -> None:
    lower, upper = _bounds_at_geometric_width(0.02)
    admitted = resolve_geometric_execution_contract(
        lower, upper, leverage_min=10, leverage_max=10, stop_fraction=0.06
    )
    rejected = resolve_geometric_execution_contract(
        lower, upper, leverage_min=10, leverage_max=10, stop_fraction=0.07
    )
    wider_band = resolve_geometric_execution_contract(
        lower, upper, leverage_min=8, leverage_max=20, stop_fraction=0.07
    )

    assert admitted.is_valid is True
    assert admitted.leverage == 10
    assert admitted.max_safe_leverage == 10
    assert rejected.is_valid is False
    assert rejected.reason == "leverage_band_infeasible"
    assert rejected.leverage is None
    assert rejected.max_safe_leverage == 9
    assert wider_band.is_valid is True
    assert wider_band.leverage == 9


def test_policy_c_width_tolerance_is_numerical_only() -> None:
    boundary = resolve_geometric_execution_contract(
        *_bounds_at_geometric_width(0.70), leverage_min=10, leverage_max=10
    )
    excessive = resolve_geometric_execution_contract(
        *_bounds_at_geometric_width(0.700001), leverage_min=10, leverage_max=10
    )

    assert POLICY_C_WIDTH_TOLERANCE == pytest.approx(3.552713678800501e-15)
    assert boundary.grid_width_w <= 0.70 + POLICY_C_WIDTH_TOLERANCE
    assert boundary.is_valid is True
    assert excessive.grid_width_w > 0.70 + POLICY_C_WIDTH_TOLERANCE
    assert excessive.is_valid is False
    assert excessive.reason == "grid_width_exceeds_policy"


def test_continuous_stop_closes_inventory_at_taker_cost_without_liquidation() -> None:
    config = _config(taker_fee=0.001)
    backtester = _seed(config, [(100.0, "long", 100.0, 1.0)])
    stop_price = backtester.execution_contract.stop_long
    result = backtester.run(_frame(100.0, 100.0, stop_price - 0.1, 99.0))

    assert result["stop_exit"] is True
    assert result["exit_reason"] == "execution_stop"
    assert result["liquidated"] is False
    assert result["stop_price"] == pytest.approx(stop_price)
    assert result["stop_reference_price"] == pytest.approx(stop_price)
    assert result["stop_execution_prices"] == {100.0: pytest.approx(stop_price)}
    assert result["stop_taker_cost"] == pytest.approx(stop_price * 0.001)
    assert result["final_equity"] == pytest.approx(
        100.0 + (stop_price - 100.0) - stop_price * 0.001
    )
    assert result["round_trips"] == 1
    assert result["open_positions_at_end"] == 0
    assert result["outcome_authoritative"] is True
    assert result["total_profit_identity_residual_usdt"] == pytest.approx(0.0)
    assert result["duration_hours"] == pytest.approx(1.0 / 60.0)
    assert result["stop_bar"] == 0
    assert result["stop_time_utc"]


def test_open_maintenance_breach_precedes_stop_gap() -> None:
    config = _config(maintenance_margin_rate=0.05)
    backtester = _seed(config, [(100.0, "long", 100.0, 10.0)])
    result = backtester.run(_frame(90.0, 90.0, 90.0, 90.0))

    assert result["liquidated"] is True
    assert result["liquidation_reason"] == "bar_open"
    assert result["stop_exit"] is False
    assert result["exit_reason"] == ""


def test_open_stop_gap_executes_at_open_with_adverse_slippage() -> None:
    config = _config(taker_fee=0.001, slippage_bps=100.0)
    backtester = _seed(config, [(100.0, "long", 100.0, 1.0)])
    result = backtester.run(_frame(90.0, 91.0, 89.0, 90.0))

    assert result["liquidated"] is False
    assert result["stop_exit"] is True
    assert result["stop_reference_price"] == 90.0
    assert result["stop_execution_prices"] == {100.0: pytest.approx(89.1)}
    assert result["stop_slippage"] == pytest.approx(0.9)
    assert result["stop_taker_cost"] == pytest.approx(0.0891)
    assert result["final_equity"] == pytest.approx(89.0109)
    assert result["liquidation_shortfall"] == 0.0
    assert result["total_profit_identity_residual_usdt"] == pytest.approx(0.0)


def test_same_bar_stop_and_grid_touch_fail_closed() -> None:
    config = _config(lower=90.0, upper=110.0, fill_mode="wick")
    backtester = _seed(config, [(100.0, "long", 100.0, 1.0)])
    result = backtester.run(_frame(100.0, 101.0, 93.0, 100.0))

    assert result["stop_exit"] is True
    assert result["execution_ambiguous"] is True
    assert result["outcome_authoritative"] is False
    assert "execution_stop_intrabar_order" in {
        item["reason"] for item in result["execution_ambiguity_reasons"]
    }


def test_flat_and_net_zero_inventory_do_not_directionally_stop() -> None:
    frame = _frame(100.0, 200.0, 1.0, 100.0)
    flat_result = RealisticGridBacktester(_config()).run(frame)

    hedged = _seed(_config(), [
        (80.0, "long", 100.0, 1.0),
        (120.0, "short", 100.0, 1.0),
    ])
    hedged_result = hedged.run(frame)

    assert flat_result["stop_exit"] is False
    assert flat_result["liquidated"] is False
    assert hedged_result["stop_exit"] is False
    assert hedged_result["liquidated"] is False
    assert hedged_result["open_positions_at_end"] == 2
