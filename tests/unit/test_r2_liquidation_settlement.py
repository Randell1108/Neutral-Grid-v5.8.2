"""Focused R2 residual-inventory liquidation settlement acceptance cases."""
from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import pytest

from backtest.backtest_realistic import GridConfig, RealisticGridBacktester


def _config(**overrides: Any) -> GridConfig:
    values: dict[str, Any] = {
        "symbol": "TESTUSDT",
        "lower": 80.0,
        "upper": 120.0,
        "num_grids": 2,
        "capital": 100.0,
        "leverage": 10,
        "maintenance_margin_rate": 0.05,
        "execution_stop_price_fraction": 0.99,
        "maker_fee": 0.0,
        "taker_fee": 0.0,
        "slippage_bps": 0.0,
        "funding_rate": 0.0,
        "funding_mode": "continuous",
        "funding_interval_bars": 480,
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


def _seeded_long(config: GridConfig) -> RealisticGridBacktester:
    backtester = RealisticGridBacktester(config)
    backtester.positions[90.0] = {
        "entry_price": 100.0,
        "qty": 10.0,
        "side": "long",
        "entry_time": datetime(2025, 12, 31, 23, 59),
        "entry_bar": -1,
    }
    return backtester


def test_positive_raw_settlement_preserves_residual_equity() -> None:
    result = _seeded_long(_config()).run(_frame(100.0, 100.0, 94.0, 100.0))

    assert result["liquidated"] is True
    assert result["liquidation_reason"] == "adverse_low"
    assert result["liquidation_reference_equity"] == pytest.approx(40.0)
    assert result["liquidation_raw_settlement"] == pytest.approx(40.0)
    assert result["liquidation_equity"] == pytest.approx(40.0)
    assert result["final_equity"] == pytest.approx(40.0)
    assert result["liquidation_shortfall"] == 0.0
    assert result["round_trips"] == 1
    assert result["open_positions_at_end"] == 0
    assert result["total_profit_identity_residual_usdt"] == pytest.approx(0.0)
    assert result["max_drawdown_pct"] == pytest.approx(60.0)


def test_gap_open_charges_slippage_once_and_reports_shortfall() -> None:
    config = _config(slippage_bps=100.0, taker_fee=0.001)
    backtester = _seeded_long(config)
    result = backtester.run(_frame(90.0, 90.0, 90.0, 90.0))

    assert result["liquidation_reason"] == "bar_open"
    assert result["liquidation_price"] == 90.0
    assert result["liquidation_execution_prices"] == {90.0: pytest.approx(89.1)}
    assert backtester.trades[-1].price == pytest.approx(89.1)
    assert backtester.trades[-1].pnl == pytest.approx(-109.891)
    assert result["liquidation_reference_equity"] == pytest.approx(0.0)
    assert result["liquidation_slippage"] == pytest.approx(9.0)
    assert result["liquidation_taker_cost"] == pytest.approx(0.891)
    assert result["liquidation_raw_settlement"] == pytest.approx(-9.891)
    assert result["liquidation_equity"] == 0.0
    assert result["final_equity"] == 0.0
    assert result["liquidation_shortfall"] == pytest.approx(9.891)
    assert result["net_pnl_pct"] == pytest.approx(-100.0)
    assert result["total_profit_identity_residual_usdt"] == pytest.approx(0.0)


def test_cross_margin_fails_closed_before_mutation() -> None:
    backtester = _seeded_long(_config(margin_mode="cross"))
    original_positions = {level: dict(pos) for level, pos in backtester.positions.items()}

    with pytest.raises(ValueError, match="requires isolated margin"):
        backtester._settle_forced_close(
            bar_idx=0,
            cash=100.0,
            reference_price=90.0,
            timestamp=datetime(2026, 1, 1),
            apply_isolated_floor=True,
        )

    assert backtester.positions == original_positions
    assert backtester.trades == []
    assert backtester._hold_durations == []


def test_fees_funding_shortfall_and_drawdown_reconcile() -> None:
    config = _config(
        slippage_bps=100.0,
        taker_fee=0.001,
        funding_rate=0.0008,
        funding_interval_bars=1,
    )
    result = _seeded_long(config).run(_frame(90.0, 90.0, 90.0, 90.0))

    assert result["funding_fees"] == pytest.approx(0.72)
    assert result["fees_paid"] == pytest.approx(9.891)
    assert result["gross_realized_profit_usdt"] == pytest.approx(-100.0)
    assert result["liquidation_shortfall"] == pytest.approx(10.611)
    assert result["net_realized_profit_usdt"] == pytest.approx(-99.28)
    assert result["realized_net_pnl"] == pytest.approx(-100.0)
    assert result["total_profit_usdt"] == pytest.approx(-100.0)
    assert result["total_profit_identity_residual_usdt"] == pytest.approx(0.0)
    assert result["final_equity"] == 0.0
    assert result["max_drawdown_pct"] == pytest.approx(100.0)
    assert result["avg_hold_bars"] == pytest.approx(1.0)
