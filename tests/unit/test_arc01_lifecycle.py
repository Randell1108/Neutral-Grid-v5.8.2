"""Regression evidence for ARC-01 queue progress and runner authority."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from backtest.btk_unified_runner import build_training_config, run_backtest
from neutralgrid.backtest.arc01_shadow import ShadowStore, build_shadow_request, run_pipeline_shadow


START = datetime(2026, 11, 1, tzinfo=timezone.utc)
MATURE = START + timedelta(hours=7)
EXCHANGE = {"symbols": [{"symbol": "TESTUSDT", "filters": [
    {"filterType": "PRICE_FILTER", "tickSize": "0.001"},
    {"filterType": "LOT_SIZE", "stepSize": "0.001"},
    {"filterType": "MIN_NOTIONAL", "notional": "5"},
]}]}


def candidate(identity: str) -> dict[str, Any]:
    return {"candidate_id": "TESTUSDT_" + identity, "symbol": "TESTUSDT",
            "grid_lower": 90., "grid_upper": 110., "num_grids": 20, "leverage": 10,
            "deploy_margin_usdt": 400., "hmm_volatility_tier_ka": "medium",
            "mode": "geometric", "active_hmm_artifact_version": "fixture"}


def request(identity: str, *, filters: bool = True) -> dict[str, Any]:
    return build_shadow_request(candidate(identity), available_at=START, source_sha256="a" * 64,
                                exchange_info_snapshot=EXCHANGE if filters else None,
                                exchange_info_observed_at=START if filters else None)


class Client:
    def __init__(self, *, fail: bool = False):
        self.calls: list[str] = []
        self.fail = fail

    async def get_klines(self, *args: Any, **kwargs: Any) -> list[list[Any]]:
        self.calls.append("last")
        if self.fail:
            raise TimeoutError("synthetic timeout")
        return [[int(START.timestamp() * 1000) + i * 60000, 100, 100, 100, 100, 1,
                 int(START.timestamp() * 1000) + i * 60000 + 59999] for i in range(360)]

    async def get_mark_price_klines_all(self, *args: Any, **kwargs: Any) -> list[list[Any]]:
        self.calls.append("mark")
        return [[int(START.timestamp() * 1000) + i * 60000, 100, 100, 100, 100, 1,
                 int(START.timestamp() * 1000) + i * 60000 + 59999] for i in range(360)]

    async def get_funding_rate(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append("funding")
        return []


async def run_queue(root: Path, client: Client, *, now: datetime = MATURE,
                    max_simulations: int = 20) -> dict[str, Any]:
    source = root / "input.csv"
    source.write_text("candidate_id,symbol\n", encoding="utf-8")
    return await run_pipeline_shadow(pd.DataFrame(), available_at=START, source_path=source,
                                    output_dir=root / "diagnostics", client=client,
                                    linkage_path=root / "missing.csv", now=now,
                                    max_simulations=max_simulations)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["missing_filters", "old_engine"])
async def test_permanent_incompatibilities_never_starve_valid_work(tmp_path: Path, failure: str) -> None:
    path = tmp_path / "diagnostics/evidence.sqlite3"
    with ShadowStore(path) as store:
        for i in range(20):
            row = request(str(i), filters=failure != "missing_filters")
            if failure == "old_engine":
                row["engine_source_sha256"] = "old"
            store.register(row)
        valid = request("good")
        store.register(valid)
    client = Client()
    first = await run_queue(tmp_path, client)
    assert first["simulated"] == 1
    assert first["blocked"] == 20
    assert client.calls == ["last", "mark", "funding"]
    second = await run_queue(tmp_path, client, now=MATURE + timedelta(minutes=1))
    assert second["simulated"] == 0
    assert second["blocked"] == 20
    assert len(client.calls) == 3
    with ShadowStore(path) as store:
        assert store.has_simulation(valid["request_id"])
        assert store.db.execute("SELECT COUNT(*) FROM request_lifecycle WHERE state='blocked'").fetchone()[0] == 20
        # Blocking is a state transition, not an endlessly repeated failed attempt.
        assert store.db.execute("SELECT COUNT(*) FROM attempts WHERE status='blocked'").fetchone()[0] == 20


@pytest.mark.asyncio
async def test_transient_backoff_survives_restart_and_allows_new_work(tmp_path: Path) -> None:
    path = tmp_path / "diagnostics/evidence.sqlite3"
    with ShadowStore(path) as store:
        store.register(request("timeout"))
    failing = Client(fail=True)
    first = await run_queue(tmp_path, failing, max_simulations=1)
    assert first["simulated"] == 0
    assert failing.calls == ["last"]
    with ShadowStore(path) as store:
        store.register(request("new"))
    working = Client()
    second = await run_queue(tmp_path, working, now=MATURE + timedelta(seconds=1), max_simulations=1)
    assert second["simulated"] == 1
    with ShadowStore(path) as store:
        assert store.has_simulation(request("new")["request_id"])
        assert not store.has_simulation(request("timeout")["request_id"])
    third = await run_queue(tmp_path, working, now=MATURE + timedelta(minutes=2))
    assert third["simulated"] == 1


def test_queue_claims_are_exclusive_and_stale_owner_cannot_finish(tmp_path: Path) -> None:
    path = tmp_path / "evidence.sqlite3"
    with ShadowStore(path) as first, ShadowStore(path) as second:
        row = request("claim")
        first.register(row)
        token = first.queue.claim(row["request_id"], MATURE)
        assert token is not None
        assert second.queue.claim(row["request_id"], MATURE) is None
        replacement = second.queue.claim(row["request_id"], MATURE + timedelta(hours=1))
        assert replacement is not None and replacement != token
        assert not first.queue.finish(row["request_id"], token, MATURE)
        assert second.queue.finish(row["request_id"], replacement, MATURE + timedelta(hours=1))


@pytest.mark.parametrize("holding", [0, 1, 1440])
def test_holding_age_override_is_non_authoritative_at_actual_runner(holding: int) -> None:
    cfg = build_training_config("TESTUSDT", 90., 110., 20, capital=400., max_holding_bars=holding)
    assert getattr(cfg, "_physics_overridden") is True
    assert "max_holding_bars" in getattr(cfg, "_overridden_fields")
    prices = [100., 101.] + [101.] * 8
    frame = pd.DataFrame({"timestamp": pd.date_range(START, periods=10, freq="1min"),
                          "open": prices, "high": prices, "low": prices, "close": prices, "volume": 1.})
    # The runner must check actual settings, even if caller metadata lies.
    object.__setattr__(cfg, "_physics_overridden", False)
    assert run_backtest(cfg, frame)["is_authoritative"] is False
