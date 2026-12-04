"""Direction-aware finer-resolution stop/grid ordering resolver.

Research/audit reference. It does not wire into the engine or alter authority.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Literal

import numpy as np

Side = Literal["above", "below"]
STATUS_STOP_FIRST = "stop_first"
STATUS_GRID_FIRST = "grid_first"
STATUS_UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class AggTrade:
    trade_id: int
    timestamp_ms: int
    price: float


@dataclass(frozen=True)
class MinuteBar:
    open_ms: int
    close_ms: int
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class ResolutionResult:
    status: str
    reason: str
    inventory_side: str
    stop_trade_id: int | None
    grid_trade_id: int | None
    stop_timestamp_ms: int | None
    grid_timestamp_ms: int | None
    lead_ms: int | None
    trade_count: int


def _finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and math.isfinite(float(value))
    )


def _unresolved(reason: str, side: str, count: int = 0) -> ResolutionResult:
    return ResolutionResult(
        status=STATUS_UNRESOLVED,
        reason=reason,
        inventory_side=side,
        stop_trade_id=None,
        grid_trade_id=None,
        stop_timestamp_ms=None,
        grid_timestamp_ms=None,
        lead_ms=None,
        trade_count=count,
    )


def _valid_bar(bar: MinuteBar) -> bool:
    values = (bar.open, bar.high, bar.low, bar.close)
    if not all(_finite_number(v) and float(v) > 0.0 for v in values):
        return False
    if not isinstance(bar.open_ms, (int, np.integer)) or not isinstance(
        bar.close_ms, (int, np.integer)
    ):
        return False
    if bar.open_ms >= bar.close_ms:
        return False
    high = float(bar.high)
    low = float(bar.low)
    open_ = float(bar.open)
    close = float(bar.close)
    if high < max(open_, close) or low > min(open_, close):
        return False
    return high >= low


def _canonical_trades(
    trades: Iterable[AggTrade], bar: MinuteBar
) -> tuple[list[AggTrade], str]:
    by_id: dict[int, AggTrade] = {}
    for trade in trades:
        if (
            not isinstance(trade.trade_id, (int, np.integer))
            or isinstance(trade.trade_id, (bool, np.bool_))
            or trade.trade_id <= 0
        ):
            return [], "unresolved_invalid_trade_id"
        if not _finite_number(trade.price) or float(trade.price) <= 0.0:
            return [], "unresolved_invalid_trade_price"
        if not isinstance(trade.timestamp_ms, (int, np.integer)):
            return [], "unresolved_invalid_trade_timestamp"
        previous = by_id.get(int(trade.trade_id))
        if previous is not None and previous != trade:
            return [], "unresolved_conflicting_duplicate"
        by_id[int(trade.trade_id)] = trade
    if not by_id:
        return [], "unresolved_no_trades"
    ordered = sorted(by_id.values(), key=lambda item: (item.timestamp_ms, item.trade_id))
    if ordered[0].timestamp_ms < bar.open_ms or ordered[-1].timestamp_ms >= bar.close_ms:
        return [], "unresolved_window_coverage"
    ids = np.asarray([item.trade_id for item in ordered], dtype=np.int64)
    if len(ids) > 1 and not np.array_equal(np.diff(ids), np.ones(len(ids) - 1)):
        return [], "unresolved_noncontiguous_ids"
    by_id_order = sorted(by_id.values(), key=lambda item: item.trade_id)
    timestamps = np.asarray([item.timestamp_ms for item in by_id_order], dtype=np.int64)
    if len(timestamps) > 1 and np.any(np.diff(timestamps) < 0):
        return [], "unresolved_timestamp_order"
    return ordered, ""


def _first_crossing(prices: np.ndarray, level: float, side: Side) -> int | None:
    matches = (
        np.flatnonzero(prices >= level)
        if side == "above"
        else np.flatnonzero(prices <= level)
    )
    return int(matches[0]) if matches.size else None


def resolve_stop_vs_grid(
    bar: MinuteBar,
    trades: Iterable[AggTrade],
    *,
    stop_price: float,
    grid_price: float,
    stop_side: Side,
    grid_side: Side,
    inventory_side: str | None = None,
    price_tolerance: float = 1e-9,
) -> ResolutionResult:
    side = inventory_side or ("net_short" if stop_side == "above" else "net_long")
    if stop_side not in ("above", "below") or grid_side not in ("above", "below"):
        return _unresolved("unresolved_invalid_side", side)
    if not _valid_bar(bar):
        return _unresolved("unresolved_invalid_bar", side)
    if not _finite_number(stop_price) or float(stop_price) <= 0.0:
        return _unresolved("unresolved_invalid_stop", side)
    if not _finite_number(grid_price) or float(grid_price) <= 0.0:
        return _unresolved("unresolved_invalid_grid", side)
    if not _finite_number(price_tolerance) or float(price_tolerance) < 0.0:
        return _unresolved("unresolved_invalid_tolerance", side)
    if float(stop_price) == float(grid_price):
        return _unresolved("unresolved_equal_threshold", side)
    ordered, reason = _canonical_trades(trades, bar)
    if reason:
        return _unresolved(reason, side, len(ordered))
    prices = np.asarray([float(item.price) for item in ordered], dtype=np.float64)
    checks = (
        math.isclose(float(prices[0]), float(bar.open), rel_tol=0.0, abs_tol=float(price_tolerance)),
        math.isclose(float(prices[-1]), float(bar.close), rel_tol=0.0, abs_tol=float(price_tolerance)),
        math.isclose(float(np.max(prices)), float(bar.high), rel_tol=0.0, abs_tol=float(price_tolerance)),
        math.isclose(float(np.min(prices)), float(bar.low), rel_tol=0.0, abs_tol=float(price_tolerance)),
    )
    if not all(checks):
        return _unresolved("unresolved_ohlc_mismatch", side, len(ordered))
    stop_idx = _first_crossing(prices, float(stop_price), stop_side)
    grid_idx = _first_crossing(prices, float(grid_price), grid_side)
    if stop_idx is None:
        return _unresolved("unresolved_missing_stop", side, len(ordered))
    if grid_idx is None:
        return _unresolved("unresolved_missing_grid", side, len(ordered))
    if stop_idx == grid_idx:
        return _unresolved("unresolved_equal_event", side, len(ordered))
    stop_trade = ordered[stop_idx]
    grid_trade = ordered[grid_idx]
    if stop_trade.timestamp_ms == grid_trade.timestamp_ms:
        return _unresolved("unresolved_equal_timestamp", side, len(ordered))
    return ResolutionResult(
        status=STATUS_STOP_FIRST if stop_idx < grid_idx else STATUS_GRID_FIRST,
        reason="",
        inventory_side=side,
        stop_trade_id=stop_trade.trade_id,
        grid_trade_id=grid_trade.trade_id,
        stop_timestamp_ms=stop_trade.timestamp_ms,
        grid_timestamp_ms=grid_trade.timestamp_ms,
        lead_ms=abs(grid_trade.timestamp_ms - stop_trade.timestamp_ms),
        trade_count=len(ordered),
    )

