from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest.btk_label_contract import TRAINING_ENGINE_DEFAULTS


_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "full_pool,argv_hours,expected_hours,expected_bars,expected_holding,expected_authority",
    [
        # --fastwin-full-pool overrides the observation window to the declared
        # 6h event interval, regardless of the 7h/420-bar CLI request.
        (True, 7, 6, 360, 360, True),
        # Without the flag the observation window still sizes the holding cap,
        # which is not the training physics and is therefore non-authoritative.
        (False, 7, 7, 420, 420, False),
    ],
)
def test_observation_window_does_not_override_full_pool_holding_limit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    full_pool: bool,
    argv_hours: int,
    expected_hours: int,
    expected_bars: int,
    expected_holding: int,
    expected_authority: bool,
) -> None:
    spec = importlib.util.spec_from_file_location(
        "backtest_holding_entry", _ROOT / "backtest_candidates.py"
    )
    assert spec is not None and spec.loader is not None
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)

    times = pd.date_range("2026-02-21T00:00:00Z", periods=expected_bars, freq="min")
    close = 100 + 0.1 * np.sin(np.arange(expected_bars) / 10)
    # No intrabar wick: the training physics uses fill_mode="wick", and a bar
    # that wicks through a level without closing through it is genuinely
    # ambiguous. This test isolates the holding-limit contract.
    market = pd.DataFrame({
        "timestamp": times, "open": close, "high": close,
        "low": close, "close": close, "volume": 100.0,
    })
    candidate = {
        "symbol": "BTCUSDT", "candidate_id": "BTCUSDT_20260221_000000_12345678",
        "score": 80.0, "grid_lower": 99.0, "grid_upper": 101.0, "num_grids": 10,
        "backtest_start_ts_utc": "2026-02-21T00:00:00+00:00", "scan_file": "fixture.csv",
    }
    source = tmp_path / "scanner"
    source.mkdir()
    output = tmp_path / "output"
    argv = [
        "backtest_candidates.py", "--results-dir", str(source), "--output", str(output),
        "--pool-start-date", "2026-02-15", "--pool-end-date", "2026-02-22",
        "--hours", str(argv_hours), "--min-bars", "420", "--delay", "0",
    ]
    if full_pool:
        argv.append("--fastwin-full-pool")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(entry, "_load_authoritative_candidate_ids", lambda *a, **k: set())
    monkeypatch.setattr(entry, "load_all_scanner_csvs", lambda *a, **k: pd.DataFrame([candidate]))
    monkeypatch.setattr(entry, "filter_backtest_candidates", lambda frame, **kwargs: frame.copy())

    class OfflineClient:
        async def close(self):
            return None

    monkeypatch.setattr(entry, "BinanceClient", OfflineClient)
    requested_hours = []

    async def fetch(client, symbol, start, hours=6, **kwargs):
        requested_hours.append(hours)
        assert symbol == "BTCUSDT" and hours == expected_hours
        return market.copy()

    monkeypatch.setattr(entry, "fetch_historical_klines", fetch)
    actual_run = entry.run_single_backtest
    calls = []

    def run_and_record(**kwargs):
        result = actual_run(**kwargs)
        calls.append((kwargs["max_holding_bars"], len(kwargs["klines_df"]), result))
        return result

    monkeypatch.setattr(entry, "run_single_backtest", run_and_record)
    asyncio.run(entry.main())

    manifest = json.loads((output / "backtest_run_manifest.json").read_text())
    training = pd.read_csv(manifest["training_file"])
    assert requested_hours == [expected_hours]
    assert manifest["hours"] == expected_hours and manifest["min_bars"] == expected_bars
    assert manifest["full_pool"] is full_pool
    assert len(calls) == len(training) == 1
    holding_argument, received_bars, result = calls[0]
    assert received_bars == expected_bars
    assert holding_argument == result["max_holding_bars"] == expected_holding
    assert result["duration_hours"] == float(expected_hours)
    assert bool(result["is_authoritative"]) is expected_authority
    assert bool(training.iloc[0]["is_authoritative"]) is expected_authority
    if full_pool:
        assert holding_argument == int(TRAINING_ENGINE_DEFAULTS["max_holding_bars"])
        assert manifest["generation_mode"] == "fresh_full_pool"
