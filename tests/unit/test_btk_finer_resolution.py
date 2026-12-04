from __future__ import annotations

import json
from pathlib import Path

from backtest.btk_finer_resolution import AggTrade, MinuteBar, resolve_stop_vs_grid

EVIDENCE = Path(
    "data/production_readiness_20261112/fresh_pool_20261111_full_day_run1/finer_resolution_nxpc"
)


def _nxpc_case() -> tuple[MinuteBar, list[AggTrade]]:
    klines = json.loads((EVIDENCE / "klines_1m.json").read_text(encoding="utf-8"))
    raw_trades = json.loads((EVIDENCE / "agg_trades.json").read_text(encoding="utf-8"))
    row = klines[1]
    bar = MinuteBar(
        open_ms=int(row[0]),
        close_ms=int(row[6]) + 1,
        open=float(row[1]),
        high=float(row[2]),
        low=float(row[3]),
        close=float(row[4]),
    )
    trades = [
        AggTrade(
            trade_id=int(item["a"]),
            timestamp_ms=int(item["T"]),
            price=float(item["p"]),
        )
        for item in raw_trades
    ]
    return bar, trades


def _bar(open_: float = 100.0, high: float = 110.0, low: float = 90.0, close: float = 105.0) -> MinuteBar:
    return MinuteBar(
        open_ms=0, close_ms=60_000, open=open_, high=high, low=low, close=close
    )


def _trades(prices: list[float]) -> list[AggTrade]:
    return [
        AggTrade(trade_id=index + 1, timestamp_ms=index * 1000, price=price)
        for index, price in enumerate(prices)
    ]


def test_nxpc_short_stop_first_worked_case() -> None:
    bar, trades = _nxpc_case()

    result = resolve_stop_vs_grid(
        bar,
        trades,
        stop_price=0.15466174910332545,
        grid_price=0.154885,
        stop_side="above",
        grid_side="above",
    )

    assert result.status == "stop_first"
    assert result.inventory_side == "net_short"
    assert result.stop_trade_id == 71008494
    assert result.grid_trade_id == 71008501
    assert result.stop_timestamp_ms == 1794411289012
    assert result.grid_timestamp_ms == 1794411291076
    assert result.lead_ms == 2064
    assert result.trade_count == 66


def test_long_stop_first() -> None:
    result = resolve_stop_vs_grid(
        _bar(),
        _trades([100.0, 95.0, 90.0, 110.0, 105.0]),
        stop_price=95.0,
        grid_price=110.0,
        stop_side="below",
        grid_side="above",
    )
    assert result.status == "stop_first"
    assert result.stop_trade_id == 2
    assert result.grid_trade_id == 4


def test_short_grid_first() -> None:
    result = resolve_stop_vs_grid(
        _bar(open_=100.0, high=110.0, low=100.0, close=105.0),
        _trades([100.0, 105.0, 108.5, 110.0, 105.0]),
        stop_price=109.0,
        grid_price=108.0,
        stop_side="above",
        grid_side="above",
    )
    assert result.status == "grid_first"
    assert result.stop_trade_id == 4
    assert result.grid_trade_id == 3


def test_equal_timestamp_is_unresolved() -> None:
    result = resolve_stop_vs_grid(
        _bar(open_=100.0, high=110.0, low=100.0, close=105.0),
        [
            AggTrade(1, 0, 100.0),
            AggTrade(2, 1000, 105.0),
            AggTrade(3, 1000, 110.0),
            AggTrade(4, 2000, 105.0),
        ],
        stop_price=105.0,
        grid_price=110.0,
        stop_side="above",
        grid_side="above",
    )
    assert result.status == "unresolved"
    assert result.reason == "unresolved_equal_timestamp"


def test_conflicting_duplicate_is_unresolved() -> None:
    result = resolve_stop_vs_grid(
        _bar(open_=100.0, high=110.0, low=100.0, close=105.0),
        [
            AggTrade(1, 0, 100.0),
            AggTrade(2, 1000, 105.0),
            AggTrade(2, 2000, 106.0),
            AggTrade(3, 3000, 110.0),
            AggTrade(4, 4000, 105.0),
        ],
        stop_price=105.0,
        grid_price=110.0,
        stop_side="above",
        grid_side="above",
    )
    assert result.status == "unresolved"
    assert result.reason == "unresolved_conflicting_duplicate"


def test_ohlc_mismatch_is_unresolved() -> None:
    result = resolve_stop_vs_grid(
        _bar(open_=100.0, high=111.0, low=100.0, close=105.0),
        _trades([100.0, 105.0, 110.0, 105.0]),
        stop_price=105.0,
        grid_price=110.0,
        stop_side="above",
        grid_side="above",
    )
    assert result.status == "unresolved"
    assert result.reason == "unresolved_ohlc_mismatch"


def test_missing_stop_is_unresolved() -> None:
    result = resolve_stop_vs_grid(
        _bar(open_=100.0, high=104.0, low=100.0, close=104.0),
        _trades([100.0, 102.0, 103.0, 104.0]),
        stop_price=95.0,
        grid_price=110.0,
        stop_side="below",
        grid_side="above",
    )
    assert result.status == "unresolved"
    assert result.reason == "unresolved_missing_stop"

