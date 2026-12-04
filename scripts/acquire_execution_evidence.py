"""Acquire aggregate-trade evidence for ambiguous intrabar bars.

Reads a backtest-results CSV, extracts every (symbol, minute) that a candidate
recorded as a non-mergeable scenario comparison, downloads the Binance Vision
daily aggTrades archive for that symbol-day, and resolves the observed intrabar
direction (which extreme was visited first).

Writes an append-only JSONL bundle:

    {"symbol": str, "bar_open_ms": int, "direction_up": bool | null,
     "reason": str, "trade_count": int, "first_touch_ms": int | null,
     "archive_url": str, "archive_sha256": str, "bar": {...}, "trades": [...]}

The bundle is evidence only: it never marks a row authoritative. Authority is
recomputed by the engine from a full candidate replay with this evidence
attached.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import logging
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger("acquire_execution_evidence")

VISION = "https://data.binance.vision/data/futures/um/daily/aggTrades"
FAPI = "https://fapi.binance.com/fapi/v1"
COLUMNS = ["agg_trade_id", "price", "qty", "first_id", "last_id", "transact_time", "is_buyer_maker"]
ROW_COLUMNS = ["symbol", "is_authoritative", "scenario_receipts"]


def _get(url: str, *, timeout: int = 60, retries: int = 3) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except Exception as exc:  # noqa: BLE001 - retried below
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"download failed after {retries} attempts: {url}: {last}")


def _needed_minutes(results_csv: Path) -> dict[tuple[str, str], set[int]]:
    """Map (symbol, YYYY-MM-DD) -> set of bar open epoch-ms with divergences."""
    frame = pd.read_csv(results_csv, low_memory=False, usecols=ROW_COLUMNS)
    authoritative = frame["is_authoritative"].map(lambda v: str(v).strip().lower() == "true")
    needed: dict[tuple[str, str], set[int]] = {}
    for symbol, raw in zip(frame.loc[~authoritative, "symbol"], frame.loc[~authoritative, "scenario_receipts"]):
        try:
            receipts = ast.literal_eval(raw) if isinstance(raw, str) else []
        except (ValueError, SyntaxError):
            continue
        for receipt in receipts:
            if not isinstance(receipt, dict) or receipt.get("merged") is not False:
                continue
            stamp = str(receipt.get("timestamp"))
            try:
                moment = pd.Timestamp(stamp, tz="UTC")
            except (TypeError, ValueError):
                continue
            key = (str(symbol), moment.strftime("%Y-%m-%d"))
            needed.setdefault(key, set()).add(int(moment.timestamp() * 1000))
    return needed


def _resolve_direction(trades: pd.DataFrame, bar: list[float]) -> tuple[bool | None, str, int | None]:
    """Return (direction_up, reason, first_touch_ms) from the trade order.

    ``direction_up`` is True when the bar's high was reached before its low.
    Fail closed: OHLC must be reproduced and both extremes must be observed.
    """
    open_, high, low, close = bar
    prices = trades["price"].astype(float).to_numpy()
    stamps = trades["transact_time"].astype("int64").to_numpy()
    if prices.size == 0:
        return None, "no_trades", None
    if abs(float(prices[0]) - open_) > 1e-9 or abs(float(prices[-1]) - close) > 1e-9:
        return None, "ohlc_open_close_mismatch", None
    if abs(float(prices.max()) - high) > 1e-9 or abs(float(prices.min()) - low) > 1e-9:
        return None, "ohlc_extreme_mismatch", None
    high_hits = stamps[prices >= high - 1e-9]
    low_hits = stamps[prices <= low + 1e-9]
    if high_hits.size == 0 or low_hits.size == 0:
        return None, "missing_extreme_touch", None
    high_first_ms = int(high_hits[0])
    low_first_ms = int(low_hits[0])
    if high_first_ms == low_first_ms:
        return None, "equal_extreme_timestamp", high_first_ms
    return high_first_ms < low_first_ms, "", min(high_first_ms, low_first_ms)


def _parse_archive(raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        raw = archive.read(archive.namelist()[0])
    header = raw[:200].decode("utf-8", "replace").splitlines()[0].lower()
    frame = pd.read_csv(io.BytesIO(raw), header=0 if "price" in header else None,
                        names=None if "price" in header else COLUMNS)
    frame.columns = COLUMNS
    frame["transact_time"] = pd.to_numeric(frame["transact_time"], errors="coerce")
    frame = frame.dropna(subset=["transact_time", "price"])
    return frame


def _process_symbol_day(
    symbol: str, day: str, stamps: set[int]
) -> tuple[list[dict], int, str]:
    """Download one archive and resolve every requested minute of it."""
    url = f"{VISION}/{symbol}/{symbol}-aggTrades-{day}.zip"
    raw = _get(url, timeout=180)
    trades = _parse_archive(raw)
    day_start = int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)
    klines = json.loads(_get(
        f"{FAPI}/klines?symbol={symbol}&interval=1m&startTime={day_start}"
        f"&endTime={day_start + 86_400_000 - 1}&limit=1500", timeout=60))
    digest = hashlib.sha256(raw).hexdigest()
    bars = {int(row[0]): row for row in klines if row}
    output: list[dict] = []
    unresolved = 0
    for stamp in sorted(stamps):
        row = bars.get(stamp)
        if row is None:
            unresolved += 1
            continue
        bar = [float(row[1]), float(row[2]), float(row[3]), float(row[4])]
        window = trades[(trades["transact_time"] >= stamp)
                        & (trades["transact_time"] < stamp + 60_000)]
        direction, reason, touch = _resolve_direction(window, bar)
        if direction is None:
            unresolved += 1
        output.append({
            "symbol": symbol,
            "bar_open_ms": stamp,
            "direction_up": direction,
            "reason": reason,
            "trade_count": int(len(window)),
            "first_touch_ms": touch,
            "archive_url": url,
            "archive_sha256": digest,
            "bar": {"open": bar[0], "high": bar[1], "low": bar[2], "close": bar[3]},
            "trades": [
                [int(t), int(p)] for t, p in
                zip(window["transact_time"].tolist(), window["price"].tolist())
            ],
        })
    return output, unresolved, ""


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit-symbol-days", type=int, default=0)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")

    needed = _needed_minutes(args.results)
    keys = sorted(needed)
    if args.limit_symbol_days:
        keys = keys[: args.limit_symbol_days]
    total_bars = sum(len(needed[key]) for key in keys)
    LOGGER.info("symbol-days=%d bars=%d workers=%d", len(keys), total_bars, args.workers)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundle = args.output_dir / "evidence.jsonl"
    done: set[tuple[str, int]] = set()
    if bundle.exists():
        with bundle.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                done.add((str(record.get("symbol")), int(record.get("bar_open_ms", 0))))

    queue = []
    for symbol, day in keys:
        pending = {stamp for stamp in needed[(symbol, day)] if (symbol, stamp) not in done}
        if pending:
            queue.append((symbol, day, pending))
    LOGGER.info("pending symbol-days=%d (already covered=%d)", len(queue), len(keys) - len(queue))

    written = unresolved = failed_days = 0
    completed = 0
    from concurrent.futures import ThreadPoolExecutor, as_completed

    with bundle.open("a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_process_symbol_day, symbol, day, pending): (symbol, day)
                   for symbol, day, pending in queue}
        for future in as_completed(futures):
            symbol, day = futures[future]
            completed += 1
            try:
                records, day_unresolved, _ = future.result()
            except Exception as exc:  # noqa: BLE001 - one bad symbol-day must not stop the run
                failed_days += 1
                LOGGER.warning("skip %s %s: %s", symbol, day, str(exc)[:140])
                continue
            unresolved += day_unresolved
            for record in records:
                out.write(json.dumps(record, separators=(",", ":")) + "\n")
                written += 1
            out.flush()
            if completed % 50 == 0 or completed == len(queue):
                LOGGER.info("progress %d/%d symbol-days | records=%d unresolved=%d failed=%d",
                            completed, len(queue), written, unresolved, failed_days)

    LOGGER.info("done: records=%d unresolved=%d failed_days=%d", written, unresolved, failed_days)
    return 0


if __name__ == "__main__":
    sys.exit(main())
