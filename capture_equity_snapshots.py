#!/usr/bin/env python3
"""Capture signed Binance USD-M account equity snapshots for live pilot symbols.

The script stores an immutable account snapshot, raw response hashes, per-symbol
position views, and a JSONL index. It never changes orders, positions, model
artifacts, or training data.

Usage:
  python capture_equity_snapshots.py --symbols BTCUSDT,ETHUSDT --phase pre --once
  python capture_equity_snapshots.py --symbols BTCUSDT --phase during --interval-seconds 60
  python capture_equity_snapshots.py --symbols BTCUSDT --phase post --once
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import logging
import os
from pathlib import Path
import signal
import sys
import tempfile
from typing import Any, Mapping, Sequence
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neutralgrid.api.binance_client import BinanceClient  # noqa: E402
from neutralgrid.live.capital_basis import (  # noqa: E402
    CapitalBasis,
    load_capital_basis_map,
)

logger = logging.getLogger("capture_equity_snapshots")

SNAPSHOT_SCHEMA = "neutralgrid_equity_snapshot_v1"
VALID_PHASES = ("pre", "during", "post", "terminal")


class EquityCaptureError(RuntimeError):
    """A required account/equity field is missing or inconsistent."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(value: datetime | None = None) -> str:
    return (value or _utc_now()).replace(microsecond=0).isoformat()


def _decimal(value: Any, field: str, *, positive: bool = False) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise EquityCaptureError(f"{field} must be a finite decimal")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise EquityCaptureError(f"{field} is not a decimal") from exc
    if not parsed.is_finite():
        raise EquityCaptureError(f"{field} must be finite")
    if positive and parsed <= 0:
        raise EquityCaptureError(f"{field} must be positive")
    return parsed


def _canonical_json(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _local_date(captured_at: datetime) -> str:
    from zoneinfo import ZoneInfo

    return captured_at.astimezone(ZoneInfo("America/Lima")).date().isoformat()


def _account_metrics(account: Mapping[str, Any]) -> dict[str, str]:
    wallet = _decimal(account.get("totalWalletBalance"), "totalWalletBalance")
    unrealized = _decimal(account.get("totalUnrealizedProfit"), "totalUnrealizedProfit")
    calculated = wallet + unrealized
    reported_raw = account.get("totalMarginBalance")
    reported = _decimal(reported_raw, "totalMarginBalance") if reported_raw is not None else calculated
    residual = calculated - reported
    return {
        "total_wallet_balance_usdt": str(wallet),
        "total_unrealized_pnl_usdt": str(unrealized),
        "total_margin_balance_usdt": str(reported),
        "calculated_equity_usdt": str(calculated),
        "equity_residual_usdt": str(residual),
        "equity_source": "totalMarginBalance" if reported_raw is not None else "calculated_wallet_plus_unrealized",
    }


def _position_view(
    position: Mapping[str, Any],
    *,
    mark_prices: Mapping[str, Decimal],
) -> dict[str, Any]:
    symbol = str(position.get("symbol", "")).strip().upper()
    if not symbol:
        raise EquityCaptureError("position symbol is missing")
    amount = _decimal(position.get("positionAmt", "0"), f"{symbol}.positionAmt")
    entry = _decimal(position.get("entryPrice", "0"), f"{symbol}.entryPrice")
    unrealized_raw = position.get("unRealizedProfit", position.get("unrealizedProfit"))
    unrealized = _decimal(unrealized_raw, f"{symbol}.unRealizedProfit") if unrealized_raw is not None else Decimal(0)
    position_mark_raw = position.get("markPrice")
    position_mark = _decimal(position_mark_raw, f"{symbol}.markPrice") if position_mark_raw is not None else None
    used_position_mark = position_mark is not None and position_mark > 0
    if not used_position_mark:
        position_mark = mark_prices.get(symbol)
    leverage = position.get("leverage")
    margin_type = position.get("marginType")
    isolated_wallet = position.get("isolatedWallet")
    notional = abs(amount) * position_mark if position_mark is not None else None
    if amount > 0:
        side = "long"
    elif amount < 0:
        side = "short"
    else:
        side = "flat"
    return {
        "symbol": symbol,
        "side": side,
        "position_amt": str(amount),
        "entry_price": str(entry),
        "mark_price": str(position_mark) if position_mark is not None else None,
        "mark_price_source": "account_position" if used_position_mark else ("premium_index" if position_mark is not None else None),
        "unrealized_pnl_usdt": str(unrealized),
        "notional_usdt": str(notional) if notional is not None else None,
        "leverage": str(leverage) if leverage is not None else None,
        "margin_type": str(margin_type) if margin_type is not None else None,
        "isolated_wallet_usdt": str(isolated_wallet) if isolated_wallet is not None else None,
    }


def build_snapshot(
    *,
    account: Mapping[str, Any],
    positions: Sequence[Mapping[str, Any]],
    mark_prices: Mapping[str, Any],
    symbols: Sequence[str],
    phase: str,
    deployment_id: str | None,
    captured_at: datetime | None = None,
    equity_tolerance_usdt: Decimal = Decimal("0.01"),
    source_hashes: Mapping[str, str] | None = None,
    capital_basis: Mapping[str, CapitalBasis] | None = None,
    require_capital_basis: bool = False,
) -> dict[str, Any]:
    """Build a deterministic snapshot from already-fetched exchange payloads."""
    if phase not in VALID_PHASES:
        raise EquityCaptureError(f"phase must be one of {VALID_PHASES}")
    normalized_symbols = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
    if not normalized_symbols:
        raise EquityCaptureError("at least one symbol is required")
    marks = {str(k).upper(): _decimal(v, f"markPrice.{k}", positive=True) for k, v in mark_prices.items()}
    metrics = _account_metrics(account)
    by_symbol: dict[str, Mapping[str, Any]] = {}
    for position in positions:
        symbol = str(position.get("symbol", "")).strip().upper()
        if symbol:
            by_symbol[symbol] = position
    views: list[dict[str, Any]] = []
    for symbol in normalized_symbols:
        position = by_symbol.get(symbol, {"symbol": symbol, "positionAmt": "0", "entryPrice": "0", "unRealizedProfit": "0"})
        views.append(_position_view(position, mark_prices=marks))
    requested = set(normalized_symbols)
    other_open = []
    for symbol, position in by_symbol.items():
        if symbol in requested:
            continue
        amount = _decimal(position.get("positionAmt", "0"), f"{symbol}.positionAmt")
        if amount != 0:
            other_open.append(symbol)
    residual = abs(Decimal(metrics["equity_residual_usdt"]))
    status = "complete"
    reasons: list[str] = []
    if other_open:
        status = "mixed_account"
        reasons.append("other_open_positions:" + ",".join(sorted(other_open)))
    if residual > equity_tolerance_usdt:
        status = "equity_reconciliation_failed"
        reasons.append(f"equity_residual_exceeds_tolerance:{residual}>{equity_tolerance_usdt}")
    if any(view["mark_price"] is None for view in views):
        status = "missing_mark_price"
        reasons.append("missing_mark_price")
    basis_by_symbol: dict[str, dict[str, str]] = {}
    if capital_basis is not None:
        for symbol in normalized_symbols:
            basis = capital_basis.get(symbol)
            if basis is None:
                if require_capital_basis:
                    raise EquityCaptureError(f"capital basis missing for {symbol}")
                status = "capital_basis_missing"
                reasons.append(f"capital_basis_missing:{symbol}")
                continue
            basis.validate()
            basis_by_symbol[symbol] = basis.to_dict()
    elif require_capital_basis:
        raise EquityCaptureError("capital basis is required for this capture")
    now = captured_at or _utc_now()
    return {
        "schema_version": SNAPSHOT_SCHEMA,
        "snapshot_id": uuid4().hex,
        "captured_at_utc": _utc_iso(now),
        "phase": phase,
        "deployment_id": deployment_id,
        "symbols": normalized_symbols,
        "account": metrics,
        "positions": views,
        "other_open_positions": sorted(other_open),
        "mark_prices": {symbol: str(price) for symbol, price in marks.items()},
        "status": status,
        "status_reasons": reasons,
        "equity_tolerance_usdt": str(equity_tolerance_usdt),
        "source_hashes": dict(source_hashes or {}),
        "capital_basis": basis_by_symbol,
        "eligibility": {"certificate": False, "training": False, "promotion": False},
    }


def _exclusive_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            raise
        except OSError:
            if path.exists():
                raise FileExistsError(str(path))
            os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def store_snapshot(
    *,
    root: Path,
    snapshot: Mapping[str, Any],
    raw_account: Any,
    raw_positions: Any,
    raw_marks: Any,
) -> dict[str, Any]:
    """Persist snapshot, raw responses, and an append-only index entry."""
    if snapshot.get("schema_version") != SNAPSHOT_SCHEMA:
        raise EquityCaptureError("snapshot schema mismatch")
    captured = datetime.fromisoformat(str(snapshot["captured_at_utc"]).replace("Z", "+00:00"))
    base = Path(root) / _local_date(captured) / "_account" / "equity_snapshots"
    snapshot_id = str(snapshot["snapshot_id"])
    snapshot_path = base / f"{snapshot_id}.json"
    raw_dir = base / "raw" / snapshot_id
    raw_payloads = {
        "account.json": _canonical_json(raw_account),
        "positions.json": _canonical_json(raw_positions),
        "mark_prices.json": _canonical_json(raw_marks),
    }
    raw_hashes = {name: _sha256(payload) for name, payload in raw_payloads.items()}
    if snapshot.get("source_hashes") and dict(snapshot["source_hashes"]) != raw_hashes:
        raise EquityCaptureError("snapshot source hashes do not match raw payloads")
    for name, payload in raw_payloads.items():
        _exclusive_write(raw_dir / name, payload)
    snapshot_payload = _canonical_json(snapshot)
    _exclusive_write(snapshot_path, snapshot_payload)
    entry = {
        "snapshot_id": snapshot_id,
        "captured_at_utc": snapshot["captured_at_utc"],
        "phase": snapshot["phase"],
        "deployment_id": snapshot.get("deployment_id"),
        "status": snapshot["status"],
        "snapshot_path": str(snapshot_path),
        "snapshot_sha256": _sha256(snapshot_payload),
        "raw_sha256": raw_hashes,
    }
    index_path = base / "index.jsonl"
    with index_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
    return {"snapshot_path": str(snapshot_path), "index_path": str(index_path), "entry": entry}


async def capture_once(
    client: Any,
    *,
    symbols: Sequence[str],
    root: Path,
    phase: str,
    deployment_id: str | None,
    equity_tolerance_usdt: Decimal = Decimal("0.01"),
    capital_basis_json: Path | None = None,
    require_capital_basis: bool = False,
) -> dict[str, Any]:
    capital_basis = (
        load_capital_basis_map(capital_basis_json) if capital_basis_json else None
    )
    account = await client.get_account_info()
    positions = await client.get_positions()
    marks: dict[str, Any] = {}
    for symbol in symbols:
        payload = await client.get_premium_index(symbol)
        marks[str(symbol).upper()] = payload.get("markPrice")
    source_hashes = {
        "account.json": _sha256(_canonical_json(account)),
        "positions.json": _sha256(_canonical_json(positions)),
        "mark_prices.json": _sha256(_canonical_json(marks)),
    }
    snapshot = build_snapshot(
        account=account,
        positions=positions,
        mark_prices=marks,
        symbols=symbols,
        phase=phase,
        deployment_id=deployment_id,
        equity_tolerance_usdt=equity_tolerance_usdt,
        source_hashes=source_hashes,
        capital_basis=capital_basis,
        require_capital_basis=require_capital_basis,
    )
    stored = store_snapshot(
        root=root,
        snapshot=snapshot,
        raw_account=account,
        raw_positions=positions,
        raw_marks=marks,
    )
    return {"snapshot": snapshot, **stored}


async def run(args: argparse.Namespace) -> int:
    client = BinanceClient()
    if not client.is_authenticated:
        logger.error("Binance API credentials are not configured")
        return 2
    symbols = [item.strip().upper() for item in str(args.symbols).split(",") if item.strip()]
    if not symbols:
        logger.error("--symbols must contain at least one symbol")
        return 2
    root = Path(args.root)
    stop = asyncio.Event()

    def _stop(*_: Any) -> None:
        stop.set()

    try:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, _stop)
            except (NotImplementedError, RuntimeError):
                pass
    except RuntimeError:
        pass
    count = 0
    while not stop.is_set():
        try:
            result = await capture_once(
                client,
                symbols=symbols,
                root=root,
                phase=args.phase,
                deployment_id=args.deployment_id,
                equity_tolerance_usdt=Decimal(str(args.equity_tolerance_usdt)),
                capital_basis_json=Path(args.capital_basis_json) if args.capital_basis_json else None,
                require_capital_basis=bool(args.require_capital_basis),
            )
            snapshot = result["snapshot"]
            logger.info(
                "snapshot id=%s phase=%s status=%s equity=%s path=%s",
                snapshot["snapshot_id"],
                snapshot["phase"],
                snapshot["status"],
                snapshot["account"]["total_margin_balance_usdt"],
                result["snapshot_path"],
            )
            count += 1
        except Exception as exc:
            logger.exception("equity snapshot capture failed: %s", type(exc).__name__)
            if args.once:
                return 1
        if args.once or (args.max_snapshots and count >= args.max_snapshots):
            break
        try:
            await asyncio.wait_for(stop.wait(), timeout=max(1.0, float(args.interval_seconds)))
        except asyncio.TimeoutError:
            pass
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", required=True, help="Comma-separated live symbols")
    parser.add_argument("--root", default="Live", help="Evidence root (default: Live)")
    parser.add_argument("--phase", choices=VALID_PHASES, required=True)
    parser.add_argument("--deployment-id", default=None)
    parser.add_argument("--once", action="store_true", help="Capture exactly one snapshot")
    parser.add_argument("--interval-seconds", type=float, default=60.0)
    parser.add_argument("--max-snapshots", type=int, default=0)
    parser.add_argument("--equity-tolerance-usdt", default="0.01")
    parser.add_argument("--capital-basis-json", default=None)
    parser.add_argument("--require-capital-basis", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = parse_args(argv)
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
