"""Unit tests for P0-A: Liquidation modeling in the realistic backtester."""
from __future__ import annotations

import sys
import os

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from backtest.backtest_realistic import GridConfig, RealisticGridBacktester


def _make_klines(closes, start="2026-01-01"):
    n = len(closes)
    timestamps = pd.date_range(start, periods=n, freq="1min")
    return pd.DataFrame({
        "timestamp": timestamps,
        "open": closes,
        "high": [c + 0.5 for c in closes],
        "low": [c - 0.5 for c in closes],
        "close": closes,
        "volume": [1000.0] * n,
    })


def _oscillating_config(**overrides):
    defaults = dict(
        symbol="TESTUSDT",
        lower=95.0,
        upper=105.0,
        num_grids=10,
        capital=400.0,
        leverage=10,
        order_delay_bars=0,
        funding_rate=0.0001,
        funding_interval_bars=480,
        funding_mode="continuous",
        max_holding_bars=0,
        maintenance_margin_rate=0.004,
        execution_stop_price_fraction=0.99,
    )
    defaults.update(overrides)
    return GridConfig(**defaults)


class TestNoLiquidationNormalRun:
    def test_no_liquidation_normal_run(self):
        """Oscillating klines within range, equity stays positive."""
        t = np.linspace(0, 4 * np.pi, 200)
        closes = 100.0 + 4.0 * np.sin(t)
        df = _make_klines(closes.tolist())
        cfg = _oscillating_config()
        bt = RealisticGridBacktester(cfg)
        result = bt.run(df)
        assert result["liquidated"] is False
        assert result["liquidation_bar"] == -1
        assert result["liquidation_equity"] == 0.0


class TestLiquidationOnCrash:
    def test_liquidation_on_crash(self):
        """Price drops drastically below grid — equity hits maintenance margin."""
        # Start in range so positions get opened, then crash
        closes = [100.0] * 10
        for i in range(10):
            closes.append(100.0 + (i + 1) * 0.6)  # Up through levels to open positions
        # Then crash to very low price
        for i in range(50):
            closes.append(100.0 - (i + 1) * 1.5)
        df = _make_klines(closes)
        cfg = _oscillating_config(leverage=20, capital=100.0, maintenance_margin_rate=0.01)
        bt = RealisticGridBacktester(cfg)
        result = bt.run(df)
        assert result["liquidated"] is True
        assert result["liquidation_bar"] > 0


class TestLiquidationStopsSimulation:
    def test_liquidation_stops_simulation(self):
        """After liquidation bar, no more trades are recorded."""
        closes = [100.0] * 5
        for i in range(10):
            closes.append(100.0 + (i + 1) * 0.6)
        for i in range(50):
            closes.append(100.0 - (i + 1) * 1.5)
        df = _make_klines(closes)
        cfg = _oscillating_config(leverage=20, capital=100.0, maintenance_margin_rate=0.01)
        bt = RealisticGridBacktester(cfg)
        result = bt.run(df)
        if result["liquidated"]:
            liq_bar = result["liquidation_bar"]
            # Equity curve: one entry per bar up to and including liquidation bar
            assert len(bt.equity_curve) == liq_bar + 1


class TestLiquidationLabelAlwaysFalse:
    def test_liquidation_label_always_false(self):
        """Liquidated result always has label_positive_by_horizon == False."""
        closes = [100.0] * 5
        for i in range(10):
            closes.append(100.0 + (i + 1) * 0.6)
        for i in range(50):
            closes.append(100.0 - (i + 1) * 1.5)
        df = _make_klines(closes)
        cfg = _oscillating_config(leverage=20, capital=100.0, maintenance_margin_rate=0.01)
        bt = RealisticGridBacktester(cfg)
        result = bt.run(df)
        if result["liquidated"]:
            assert result["label_positive_by_horizon"] is False


class TestMaintenanceMarginRateConfigurable:
    def test_maintenance_margin_rate_configurable(self):
        """Custom rate triggers liquidation at different equity levels."""
        closes = [100.0] * 5
        for i in range(10):
            closes.append(100.0 + (i + 1) * 0.6)
        for i in range(50):
            closes.append(100.0 - (i + 1) * 1.5)
        df = _make_klines(closes)

        # With high MMR, liquidation should happen sooner
        cfg_high = _oscillating_config(leverage=20, capital=100.0, maintenance_margin_rate=0.05)
        bt_high = RealisticGridBacktester(cfg_high)
        result_high = bt_high.run(df)

        cfg_low = _oscillating_config(leverage=20, capital=100.0, maintenance_margin_rate=0.001)
        bt_low = RealisticGridBacktester(cfg_low)
        result_low = bt_low.run(df)

        # Higher MMR should trigger liquidation earlier (lower bar index) if both liquidate
        if result_high["liquidated"] and result_low["liquidated"]:
            assert result_high["liquidation_bar"] <= result_low["liquidation_bar"]


class TestDefaultMMR:
    def test_default_mmr_is_0_004(self):
        assert GridConfig(symbol="X", lower=1, upper=2, num_grids=1).maintenance_margin_rate == 0.004


class TestZeroCapitalNotLiquidatedErr072:
    """ERR-072: zero-notional books are non-deployments, never liquidations."""

    def test_zero_capital_fraction_not_liquidated(self):
        """capital_fraction=0 -> no positions, no trades, liquidated=False."""
        t = np.linspace(0, 4 * np.pi, 200)
        closes = 100.0 + 4.0 * np.sin(t)
        df = _make_klines(closes.tolist())
        cfg = _oscillating_config(capital_fraction=0.0)
        bt = RealisticGridBacktester(cfg)
        result = bt.run(df)
        assert result["liquidated"] is False
        assert result["liquidation_bar"] == -1
        assert result["net_pnl_pct"] == 0.0
        assert result["total_trades"] == 0
        assert result["round_trips"] == 0
        assert result["capital_used"] == 0.0
        assert result["label_positive_by_horizon"] is False

    def test_step_size_rounds_qty_to_zero_not_liquidated(self):
        """Tiny capital whose qty rounds to 0 via step_size opens nothing."""
        t = np.linspace(0, 4 * np.pi, 200)
        closes = 100.0 + 4.0 * np.sin(t)
        df = _make_klines(closes.tolist())
        cfg = _oscillating_config(capital=0.5, leverage=1, step_size=1.0)
        bt = RealisticGridBacktester(cfg)
        result = bt.run(df)
        assert result["liquidated"] is False
        assert result["total_trades"] == 0
        assert result["net_pnl_pct"] == 0.0

    def test_genuine_liquidation_still_fires_with_guard(self):
        """Regression: the position_notional>0 guard must not disarm real liquidations."""
        closes = [100.0] * 10
        for i in range(10):
            closes.append(100.0 + (i + 1) * 0.6)
        for i in range(50):
            closes.append(100.0 - (i + 1) * 1.5)
        df = _make_klines(closes)
        cfg = _oscillating_config(leverage=20, capital=100.0, maintenance_margin_rate=0.01)
        bt = RealisticGridBacktester(cfg)
        result = bt.run(df)
        assert result["liquidated"] is True
        assert result["liquidation_bar"] > 0


@pytest.mark.parametrize(
    "fee_rate,expected_entry_fees",
    [(0.0002, 0.18949874371067), (0.0, 0.0)],
)
def test_adverse_low_liquidates_before_close_recovery(fee_rate, expected_entry_fees):
    from backtest.btk_unified_runner import build_training_config

    bars = [
        (101.0, 101.0, 101.0, 101.0),
        (100.0, 101.0, 90.0, 90.0),
        (90.0, 95.0, 80.0, 95.0),
    ]
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=3, freq="1min"),
        "open": [bar[0] for bar in bars],
        "high": [bar[1] for bar in bars],
        "low": [bar[2] for bar in bars],
        "close": [bar[3] for bar in bars],
        "volume": [1000.0] * 3,
    })
    cfg = build_training_config(
        "TESTUSDT", 90.0, 110.0, 2,
        capital=100.0, leverage=10, funding_rate=0.0,
        maker_fee=fee_rate, taker_fee=fee_rate,
        execution_stop_price_fraction=0.99,
    )

    result = RealisticGridBacktester(cfg).run(frame)

    expected_reference_equity = -47.49371855331006 - expected_entry_fees
    expected_taker_cost = 800.0 * fee_rate
    expected_raw_settlement = expected_reference_equity - expected_taker_cost
    assert result["liquidated"] is True
    assert result["liquidation_bar"] == 2
    assert result["liquidation_price"] == 80.0
    assert result["liquidation_reason"] == "adverse_low"
    assert result["liquidation_reference_equity"] == pytest.approx(expected_reference_equity)
    assert result["liquidation_raw_settlement"] == pytest.approx(expected_raw_settlement)
    assert result["liquidation_equity"] == 0.0
    assert result["final_equity"] == 0.0
    assert result["liquidation_shortfall"] == pytest.approx(-expected_raw_settlement)
    assert result["net_pnl_pct"] == pytest.approx(-100.0)
    assert result["total_profit_identity_residual_usdt"] == pytest.approx(0.0)
    assert result["open_positions_at_end"] == 0
    assert result["label_positive_by_horizon"] is False
