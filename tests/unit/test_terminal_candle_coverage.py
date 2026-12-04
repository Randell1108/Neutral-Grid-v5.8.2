from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, cast

import pytest

import _bot_data_extractor_core as core


ENTRY = datetime(2026, 10, 28, 12, 0, tzinfo=timezone.utc)
STEPS = {"1h": 3_600_000, "15m": 900_000, "5m": 300_000, "1m": 60_000}


def candles(interval: str, count: int = 60) -> list[list[Any]]:
    step = STEPS[interval]
    cutoff = int(ENTRY.timestamp() * 1000)
    return [[opened, "100", "102", "99", str(100 + i / 100), "10",
             opened + step - 1, "1000", 2, "5", "500", "0"]
            for i, opened in enumerate(range(cutoff - count * step, cutoff, step))]


class Client:
    def __init__(self, mutation: str = "valid") -> None:
        self.mutation = mutation
        self.requests: list[dict[str, Any]] = []

    async def _request(self, endpoint: str, *, params: dict[str, Any]) -> Any:
        self.requests.append(params)
        rows = candles(params["interval"])
        step = STEPS[params["interval"]]
        if self.mutation == "gap":
            del rows[20]
        elif self.mutation == "stale":
            rows = [[r[0] - step, *r[1:6], r[6] - step, *r[7:]] for r in rows]
        elif self.mutation == "span":
            rows[20][6] -= 1
        elif self.mutation == "alignment":
            rows = [[r[0] - 1, *r[1:6], r[6] - 1, *r[7:]] for r in rows]
        elif self.mutation == "short":
            rows = rows[-49:]
        elif self.mutation == "empty":
            rows = []
        elif self.mutation == "duplicate":
            rows = list(reversed(rows + [rows[10].copy()]))
        elif self.mutation == "future":
            row = rows[-1].copy()
            row[0] += step
            row[6] += step
            rows.append(row)
        elif self.mutation == "error":
            raise TimeoutError("simulated unavailable API")
        return rows


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["gap", "stale", "span", "alignment", "empty", "error"])
async def test_unusable_history_never_becomes_indicators(mutation: str) -> None:
    frames = await core.fetch_historical_klines(cast(Any, Client(mutation)), "CVXUSDT", ENTRY)
    for frame in frames.values():
        assert frame.empty
        assert frame.attrs.get("unavailable_reason")


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["valid", "duplicate", "future"])
async def test_valid_contiguous_history_survives_filtering(mutation: str) -> None:
    client = Client(mutation)
    frames = await core.fetch_historical_klines(cast(Any, client), "CVXUSDT", ENTRY)
    cutoff = int(ENTRY.timestamp() * 1000)
    for interval, frame in frames.items():
        assert len(frame) == 60
        assert frame["close_time"].iloc[-1] == cutoff - 1
        assert bool(frame["open_time"].diff().dropna().eq(STEPS[interval]).all())
        assert not frame.attrs.get("unavailable_reason")
    assert all(request["endTime"] == cutoff - 1 for request in client.requests)


@pytest.mark.asyncio
async def test_short_contiguous_history_records_existing_indicator_minimum() -> None:
    frames = await core.fetch_historical_klines(cast(Any, Client("short")), "CVXUSDT", ENTRY)
    for tf, frame in frames.items():
        assert len(frame) == 49
        if tf != "1m":
            assert "insufficient" in frame.attrs.get("unavailable_reason", "").lower()


@pytest.mark.asyncio
async def test_naive_entry_is_rejected_before_request() -> None:
    client = Client()
    with pytest.raises(ValueError, match="timezone"):
        await core.fetch_historical_klines(cast(Any, client), "CVXUSDT", ENTRY.replace(tzinfo=None))
    assert client.requests == []


@pytest.mark.asyncio
async def test_entry_equal_to_close_does_not_use_that_candle() -> None:
    entry = ENTRY.replace(minute=59, second=59, microsecond=999000)
    frames = await core.fetch_historical_klines(cast(Any, Client()), "CVXUSDT", entry)
    # The mocked 1h series ends at 11:59:59.999, the latest closed bar
    # strictly before 12:59:59.999. Shorter timeframes are genuinely stale.
    assert len(frames["1h"]) == 60
    assert all(frames[tf].empty for tf in ("15m", "5m", "1m"))


@pytest.mark.asyncio
@pytest.mark.parametrize("offset_us", [-1001, -1000, -999, -1, 0, 1])
async def test_cutoff_microsecond_boundaries(offset_us: int) -> None:
    entry = ENTRY + timedelta(microseconds=offset_us)
    requests: list[dict[str, Any]] = []

    class BoundaryClient:
        async def _request(self, endpoint: str, *, params: dict[str, Any]) -> Any:
            requests.append(params)
            return candles(params["interval"])

    frames = await core.fetch_historical_klines(cast(Any, BoundaryClient()), "CVXUSDT", entry)
    for request in requests:
        step = STEPS[request["interval"]]
        # Independent datetime comparison: find the latest eligible actual
        # close from the returned source rows, without using the production formula.
        eligible = [row for row in candles(request["interval"])
                    if datetime.fromtimestamp(row[6] // 1000, timezone.utc)
                    + timedelta(milliseconds=row[6] % 1000) < entry]
        frame = frames[request["interval"]]
        assert len(frame) == len(eligible)
        assert request["endTime"] == eligible[-1][6]
        assert frame["close_time"].iloc[-1] == eligible[-1][6]
        assert bool(frame["open_time"].diff().dropna().eq(step).all())


@pytest.mark.asyncio
async def test_verified_historical_binance_responses() -> None:
    evidence_root = os.environ.get("NEUTRALGRID_CANDLE_REPLAY_EVIDENCE")
    if not evidence_root:
        pytest.skip("Optional immutable historical receipt corpus not supplied")
    corpus = Path(evidence_root)
    records = json.loads((corpus / "recalculations.json").read_text(encoding="utf-8"))["records"]
    verified = 0
    for record in records:
        receipt = record.get("candle_receipt")
        if receipt is None:
            continue
        source = corpus / "sources" / f'{record["strategy_id"]}_15m.json'
        body = source.read_bytes()
        assert hashlib.sha256(body).hexdigest() == receipt["sha256"]
        assert receipt["status"] == 200
        raw = json.loads(body)
        requests: list[dict[str, Any]] = []

        class ReplayClient:
            async def _request(self, endpoint: str, *, params: dict[str, Any]) -> Any:
                if params["interval"] != "15m":
                    return []  # This corpus makes no claim about other intervals.
                requests.append(params)
                return [row for row in raw if row[0] <= params["endTime"]][-params["limit"]:]

        entry = datetime.fromisoformat(record["cutoff_utc"])
        frames = await core.fetch_historical_klines(cast(Any, ReplayClient()), record["symbol"], entry)
        frame = frames["15m"]
        assert len(frame) >= 50
        assert not frame.attrs.get("unavailable_reason")
        assert frame["close_time"].iloc[-1] == record["last_selected_close_ms"]
        assert len(frame) == requests[0]["limit"]
        verified += 1
    assert verified == 52  # Frozen source inventory, not a new acquisition claim.
