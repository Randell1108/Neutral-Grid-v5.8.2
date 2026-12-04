"""Tests for the focused manual-input extractor."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import new_bot_data_extractor as nbde
from new_bot_data_extractor import TechnicalIndicators


SAMPLE_TEXT = """STEEMUSDT neutral grid bot data:
-    Est. Liq. Price (Long): 0.044707
-    Est. Liq. Price (Short): 0.086145

Canceled
Isolated
Neutral 10x
Time Ended
2026-03-08 14:30:57
,
Duration
17h 21m

PNL
Total Profit (USDT)
4.99 (1.86%)
Invested Margin (USDT)
269.00
Matched Profit (USDT)
6.26 (2.32%)
Unmatched PNL (USDT)
0.00 (0.00%)
Funding Fee (USDT)
-1.27 (-0.47%)
Annualized Yield
1,175.18%

PnL Curve:
18.    0.00000
19.    0.00000
20.    0.00000
21.    0.00000
22.    0.00000
23.    1.869701
24.    4.990441
25.    4.990441
26.    4.990441
27.    4.990441
28.    4.990441
29.    4.990441
30.    4.990441
31.    4.990441
32.    4.990441
33.    4.990441
34.    4.990441

Grid Details
Realized Profit
+4.99 USDT
Mode
Arithmetic
Price Range
0.05506 - 0.06236 USDT
Number of Grids
6
Profit Per Grid
1.94% - 2.16%
Invested Margin
269.00 USDT
Qty Per Order
5236 STEEM
Initial Leverage
10x
Grid Start Price
0.05932 USDT
Initial Buy Qty
--
Position Margin
--
Margin used by open orders
--
Total Current Margin
--
Strategy Number
410514600
Time Created
2026-03-07 21:07:49
Advanced (Optional)
Trailing Up
Disabled
Trailing Down
Disabled
Trigger Price
0.059450 USDT
Mark
Stop Loss
-32.28 USDT ≈ -12% (Last)
Take Profit
+40.35 USDT ≈ +15% (Last)
Close all positions on stop
Enabled
Close all positions on TP/SL stop
Enabled

History
Total Matched Profit
6.26 USDT
24H Matched Trades
0
Total Matched Trades
1

Trade list
Time    Matched Profits
2026-03-08 03:22:28    6.26114598 USDT
Time    Side    Order Type    Avg. Price    Executed    Total    Fee
2026-03-08 03:22:28    Buy    Limit    0.059920 USDT    5236 STEEM    313.74112000 USDT    0.06274822 USDT
2026-03-08 02:42:56    Sell    Limit    0.061140 USDT    5236 STEEM    320.12904000 USDT    0.0640258 USDT
"""


def test_plain_time_trade_export_is_localized_to_lima_before_filtering():
    trades = pd.DataFrame(
        {
            "Time": ["2026-09-09 18:41:33", "2026-09-09 18:41:32"],
            "Symbol": ["RENDERUSDT", "RENDERUSDT"],
        }
    )
    start = datetime(2026, 9, 9, 23, 41, 33, tzinfo=timezone.utc)

    filtered = nbde.filter_trades_by_symbol_and_time(
        trades,
        "RENDERUSDT",
        start,
        start + timedelta(seconds=1),
    )

    assert len(filtered) == 1
    assert filtered.iloc[0]["parsed_time"] == pd.Timestamp(start)


def test_explicit_utc_trade_export_time_is_not_shifted():
    trades = pd.DataFrame(
        {
            "Time(UTC)": ["2026-09-09 23:41:33"],
            "Symbol": ["RENDERUSDT"],
        }
    )
    start = datetime(2026, 9, 9, 23, 41, 33, tzinfo=timezone.utc)

    filtered = nbde.filter_trades_by_symbol_and_time(
        trades,
        "RENDERUSDT",
        start,
        start,
    )

    assert len(filtered) == 1
    assert filtered.iloc[0]["parsed_time"] == pd.Timestamp(start)


def test_plain_time_transaction_export_is_localized_to_lima():
    transactions = pd.DataFrame(
        {
            "Time": ["2026-09-09 18:41:33"],
            "Type": ["FUNDING_FEE"],
            "Amount": [-0.25],
            "Symbol": ["RENDERUSDT"],
        }
    )
    timestamp = datetime(2026, 9, 9, 23, 41, 33, tzinfo=timezone.utc)

    events = nbde.extract_funding_fee_events_from_transactions(
        transactions,
        "RENDERUSDT",
        timestamp,
        timestamp,
    )

    assert events == [{"time": int(timestamp.timestamp() * 1000), "income": -0.25}]


class DummyClient:
    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_original_funding_receipt_reaches_workbook_and_separate_audit(workspace_tmp_dir, monkeypatch):
    import json
    from neutralgrid.data.funding_observation import persist_funding_observation

    bot, _, _ = nbde.build_bot_data_from_text(SAMPLE_TEXT)
    assert bot.start_time_utc is not None
    entry = bot.start_time_utc
    receipt = persist_funding_observation(
        {"symbol": "STEEMUSDT", "time": int(entry.timestamp()*1000)-500,
         "nextFundingTime": int((entry+timedelta(hours=1)).timestamp()*1000),
         "lastFundingRate": "-0.0002"},
        symbol="STEEMUSDT", received_at=entry-timedelta(milliseconds=100),
        live_root=workspace_tmp_dir / "Live", strategy_id=str(bot.strategy_id),
    )
    async def history(*args, **kwargs):
        return {key: pd.DataFrame() for key in ("1h", "15m", "5m", "1m")}
    async def marks(*args, **kwargs):
        return []
    monkeypatch.setattr(nbde, "BinanceClient", DummyClient)
    monkeypatch.setattr(nbde, "fetch_historical_klines", history)
    monkeypatch.setattr(nbde, "fetch_session_mark_klines", marks)
    monkeypatch.setattr(nbde, "compute_indicators", lambda *a, **kw: TechnicalIndicators())
    monkeypatch.setattr(nbde, "search_candidate_match", lambda **kw: None)
    output = workspace_tmp_dir / "receipt_test.xlsx"
    row = await nbde.process_manual_text(
        SAMPLE_TEXT, output_path=output, verify=False,
        funding_observation=receipt, funding_max_age_seconds=1,
    )
    assert row["funding_carry_expected_next_7h"] == pytest.approx(-0.02)
    frame = pd.read_excel(output, sheet_name=0)
    assert frame.loc[0, "funding_carry_expected_next_7h"] == pytest.approx(-0.02)
    assert "funding_observation_path" not in frame.columns
    proof_files = list((workspace_tmp_dir / "data/manual_input").rglob("validation_*.json"))
    assert len(proof_files) == 1
    proof = json.loads(proof_files[0].read_text())["sources"]["funding_forecast"]
    assert proof["cutoff_utc"] == entry.isoformat()
    assert proof["observed_at_ms"] == int(entry.timestamp()*1000)-500


@pytest.mark.asyncio
async def test_funding_input_requires_explicit_age_before_any_client_or_write(workspace_tmp_dir, monkeypatch):
    monkeypatch.setattr(nbde, "BinanceClient", lambda: pytest.fail("Must validate before network"))
    output = workspace_tmp_dir / "untouched.xlsx"
    with pytest.raises(ValueError, match="both"):
        await nbde.process_manual_text(SAMPLE_TEXT, output_path=output, verify=False,
                                      funding_observation=workspace_tmp_dir / "missing.json")
    assert not output.exists()


@pytest.mark.asyncio
async def test_expired_ingest_never_uses_future_funding_as_forecast(workspace_tmp_dir, monkeypatch):
    calls = []

    class FundingClient(DummyClient):
        async def get_funding_rate(self, **kwargs):
            calls.append(kwargs)
            return [{"fundingTime": kwargs["start_time"] + 3600000, "fundingRate": "0.75"}]

    async def historical(*args, **kwargs):
        return {key: pd.DataFrame() for key in ("1h", "15m", "5m", "1m")}

    async def marks(*args, **kwargs):
        return []

    observed = []
    def profile(**kwargs):
        observed.append(kwargs["funding_carry_expected_next_7h"])
        return {"parkinson_vol_ratio_4h_24h_pre": 1.25,
                "funding_carry_expected_next_7h": kwargs["funding_carry_expected_next_7h"]}

    monkeypatch.setattr(nbde, "BinanceClient", FundingClient)
    monkeypatch.setattr(nbde, "fetch_historical_klines", historical)
    monkeypatch.setattr(nbde, "fetch_session_mark_klines", marks)
    monkeypatch.setattr(nbde, "compute_indicators", lambda *a, **kw: TechnicalIndicators())
    monkeypatch.setattr(nbde, "search_candidate_match", lambda **kw: None)
    monkeypatch.setattr(nbde, "compute_profile_feature_block", profile)
    row = await nbde.process_manual_text(SAMPLE_TEXT, output_path=workspace_tmp_dir/'unused.xlsx', verify=False, dry_run=True)
    assert calls == []
    assert observed == [None]
    assert row['funding_carry_expected_next_7h'] is None
    assert row['funding_fee_usdt'] == pytest.approx(-1.27)
    assert row['parkinson_vol_ratio_4h_24h_pre'] == 1.25


@pytest.fixture
def workspace_tmp_dir(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture(autouse=True)
def isolated_ingestion_paths(workspace_tmp_dir, monkeypatch):
    """Tests must never publish sample evidence to the real manual/Live trees."""
    monkeypatch.setattr(nbde, "project_path", lambda path: path if path.is_absolute() else workspace_tmp_dir / path)


def test_parse_matched_profit_events_extracts_manual_history():
    events = nbde.parse_matched_profit_events(SAMPLE_TEXT)
    assert len(events) == 1
    assert events[0].profit_usdt == pytest.approx(6.26114598)
    assert events[0].timestamp == datetime(2026, 3, 8, 8, 22, 28, tzinfo=timezone.utc)


def test_manual_ui_bot_timestamps_are_converted_from_local_time_to_utc():
    parsed = nbde.parse_user_text(
        """DOGEUSDT
Ended on 2026-05-14 10:00:00
Time Created
2026-05-14 08:00:00
"""
    )

    assert parsed["start_time_utc"] == datetime(2026, 5, 14, 13, 0, 0, tzinfo=timezone.utc)
    assert parsed["end_time_utc"] == datetime(2026, 5, 14, 15, 0, 0, tzinfo=timezone.utc)


def test_manual_ocr_end_timestamp_is_converted_from_local_time_to_utc():
    parsed = nbde.parse_screenshot_text(
        """DOGEUSDT
Ended on: 2026-05-14 10:00:00
"""
    )

    assert parsed["end_time_utc"] == datetime(2026, 5, 14, 15, 0, 0, tzinfo=timezone.utc)


def test_manual_trade_fill_timestamps_are_converted_from_local_time_to_utc():
    fills = nbde.parse_trade_fills_from_text(
        """Time    Side    Order Type    Avg. Price    Executed    Total    Fee
2026-05-14 08:00:00    Buy    Limit    0.170000 USDT    100 DOGE    17.00000000 USDT    0.00340000 USDT
"""
    )

    assert len(fills) == 1
    assert fills[0].timestamp == datetime(2026, 5, 14, 13, 0, 0, tzinfo=timezone.utc)


def test_parse_matched_profit_events_skips_unmatched_blocks_and_keeps_later_matches():
    text = """Trade list
Time    Matched Profits
2026-03-08 23:44:37    Unmatched Sell
Time    Side    Order Type    Avg. Price    Executed    Total    Fee
2026-03-08 23:44:37    Sell    Limit    0.371100 USDT    1405.0 KAITO    521.39550000 USDT    0.10427909 USDT

2026-03-08 22:39:14    5.69362201 USDT
Time    Side    Order Type    Avg. Price    Executed    Total    Fee
2026-03-08 22:39:14    Buy    Limit    0.366900 USDT    1405.0 KAITO    515.49450000 USDT    0.10309889 USDT
2026-03-08 22:12:28    Sell    Limit    0.371100 USDT    1405.0 KAITO    521.39550000 USDT    0.1042791 USDT

2026-03-08 20:15:46    5.69834280 USDT
"""
    events = nbde.parse_matched_profit_events(text)
    assert [event.profit_usdt for event in events] == pytest.approx([5.69362201, 5.6983428])


def test_filter_row_to_schema_drops_unapproved_keys():
    row = {column: idx for idx, column in enumerate(nbde.DEFAULT_WORKBOOK_COLUMNS)}
    row["coherence_ok"] = 0
    filtered = nbde.filter_row_to_schema(row, nbde.DEFAULT_WORKBOOK_COLUMNS)
    assert list(filtered.keys()) == nbde.DEFAULT_WORKBOOK_COLUMNS
    assert "coherence_ok" not in filtered


def test_deduplication_treats_equivalent_missing_values_as_equal():
    first = {"strategy_id": 410514600, "symbol": "STEEMUSDT", "ev_score": float("nan")}
    second = {"strategy_id": "410514600", "symbol": "STEEMUSDT", "ev_score": None}
    assert nbde.deduplicate_rows_by_strategy_id([first, second]) == [first]


def test_resolve_workbook_columns_accepts_current_training_schema(workspace_tmp_dir):
    from openpyxl import Workbook

    output_path = workspace_tmp_dir / "new_expired_bots.xlsx"
    workbook = Workbook()
    worksheet = workbook.active
    assert worksheet is not None
    worksheet.append(nbde.DEFAULT_WORKBOOK_COLUMNS)
    workbook.save(output_path)
    workbook.close()

    columns = nbde.resolve_workbook_columns(output_path, read_only=True)

    assert columns == nbde.DEFAULT_WORKBOOK_COLUMNS
    assert "hmm_artifact_version" in columns
    assert "range_prob" in columns
    assert "utility_score" in columns
    assert columns[-15:] == [
        "prior_hmm_artifact_version", "prior_hmm_trained_at_utc",
        "prior_hmm_pipeline_version", "prior_hmm_feature_source",
        "prior_hmm_replay_scope", "prior_hmm_feature_cutoff_utc",
        "hmm_rebackfill_utc", "hmm_rebackfill_source",
        "prior_total_profit_usdt", "prior_pnl_pct", "prior_duration_hours",
        "prior_invested_margin_usdt", "prior_realized_pnl_usdt",
        "prior_unrealized_pnl_usdt", "prior_funding_fee_usdt",
    ]


def test_resolve_workbook_columns_still_rejects_unknown_columns(workspace_tmp_dir):
    from openpyxl import Workbook

    output_path = workspace_tmp_dir / "new_expired_bots.xlsx"
    workbook = Workbook()
    worksheet = workbook.active
    assert worksheet is not None
    worksheet.append([*nbde.DEFAULT_WORKBOOK_COLUMNS, "unexpected_training_field"])
    workbook.save(output_path)
    workbook.close()

    with pytest.raises(ValueError, match="Workbook schema drift detected"):
        nbde.resolve_workbook_columns(output_path, read_only=True)


def test_extractor_targets_general_when_pnl_sheet_is_active(workspace_tmp_dir):
    from openpyxl import Workbook, load_workbook

    output_path = workspace_tmp_dir / "new_expired_bots.xlsx"
    workbook = Workbook()
    general = workbook.active
    assert general is not None
    general.title = "General"
    general.append(nbde.DEFAULT_WORKBOOK_COLUMNS)
    pnl = workbook.create_sheet("PnL Curve Features")
    pnl.append(nbde._PNL_CURVE_SHEET_COLUMNS)
    workbook.active = 1
    workbook.save(output_path)
    workbook.close()

    columns = nbde.resolve_workbook_columns(output_path, read_only=True)
    assert columns == nbde.DEFAULT_WORKBOOK_COLUMNS
    assert nbde.append_row_preserving_schema(
        output_path, {"strategy_id": 123, "symbol": "BTCUSDT", "status": "canceled"}, columns
    )
    result = load_workbook(output_path)
    try:
        assert result["General"]["A2"].value == 123
        assert result["PnL Curve Features"].max_row == 1
    finally:
        result.close()


def test_pnl_curve_sheet_columns_defined():
    assert nbde._PNL_CURVE_SHEET == "PnL Curve Features"
    assert nbde._PNL_CURVE_SHEET_COLUMNS[0] == "strategy_id"
    assert nbde._PNL_CURVE_SHEET_COLUMNS[1] == "symbol"
    assert len(nbde._PNL_CURVE_SHEET_COLUMNS) == 10  # 2 keys + 8 features


def test_append_row_expands_canonical_table_reference(workspace_tmp_dir):
    from openpyxl import Workbook, load_workbook
    from openpyxl.worksheet.table import Table

    output_path = workspace_tmp_dir / "new_expired_bots.xlsx"
    workbook = Workbook()
    worksheet = workbook.active
    assert worksheet is not None
    worksheet.title = "General"
    columns = ["strategy_id", "symbol", "status"]
    worksheet.append(columns)
    worksheet.append([1, "BTCUSDT", "canceled"])
    worksheet.add_table(Table(displayName="GeneralCanonicalTable", ref="A1:C2"))
    workbook.save(output_path)
    workbook.close()

    appended = nbde.append_row_preserving_schema(
        output_path,
        {"strategy_id": 2, "symbol": "ETHUSDT", "status": "canceled"},
        columns,
    )

    assert appended is True
    verified = load_workbook(output_path)
    try:
        table = verified["General"].tables["GeneralCanonicalTable"]
        assert table.ref == "A1:C3"
    finally:
        verified.close()


@pytest.mark.asyncio
async def test_process_manual_text_writes_current_schema(workspace_tmp_dir, monkeypatch):
    output_path = workspace_tmp_dir / "new_expired_bots.xlsx"

    async def fake_fetch_historical_klines(*args, **kwargs):
        empty = pd.DataFrame()
        return {"1h": empty, "15m": empty, "5m": empty, "1m": empty}

    async def fake_fetch_session_mark_klines(*args, **kwargs):
        return []

    monkeypatch.setattr(nbde, "BinanceClient", DummyClient)
    monkeypatch.setattr(nbde, "fetch_historical_klines", fake_fetch_historical_klines)
    monkeypatch.setattr(nbde, "fetch_session_mark_klines", fake_fetch_session_mark_klines)
    monkeypatch.setattr(nbde, "compute_indicators", lambda *args, **kwargs: TechnicalIndicators())
    monkeypatch.setattr(nbde, "search_candidate_match", lambda **kwargs: None)

    row = await nbde.process_manual_text(
        SAMPLE_TEXT,
        output_path=output_path,
        verify=False,
    )

    workbook_df = pd.read_excel(output_path)
    assert list(workbook_df.columns) == nbde.DEFAULT_WORKBOOK_COLUMNS
    assert "coherence_ok" not in workbook_df.columns
    assert row["strategy_id"] == 410514600
    assert workbook_df.loc[0, "strategy_id"] == 410514600
    # A partial manual UI history cannot establish complete profit factor.
    assert pd.isna(workbook_df.loc[0, "profit_factor"])

    curve_df = pd.read_excel(output_path, sheet_name=nbde._PNL_CURVE_SHEET)
    assert list(curve_df.columns) == nbde._PNL_CURVE_SHEET_COLUMNS
    assert curve_df.loc[0, "strategy_id"] == 410514600
    assert curve_df.loc[0, "symbol"] == "STEEMUSDT"
    assert curve_df.loc[0, "pnl_curve_points"] == 17


@pytest.mark.asyncio
async def test_matched_grid_count_does_not_become_execution_count(workspace_tmp_dir, monkeypatch):
    output_path = workspace_tmp_dir / "new_expired_bots.xlsx"
    text = SAMPLE_TEXT.replace("Total Matched Trades\n1", "Total Matched Trades\n0")
    text = text.replace("2026-03-08 03:22:28    6.26114598 USDT", "2026-03-08 03:22:28    Unmatched Sell")

    async def fake_fetch_historical_klines(*args, **kwargs):
        empty = pd.DataFrame()
        return {"1h": empty, "15m": empty, "5m": empty, "1m": empty}

    async def fake_fetch_session_mark_klines(*args, **kwargs):
        return []

    monkeypatch.setattr(nbde, "BinanceClient", DummyClient)
    monkeypatch.setattr(nbde, "fetch_historical_klines", fake_fetch_historical_klines)
    monkeypatch.setattr(nbde, "fetch_session_mark_klines", fake_fetch_session_mark_klines)
    monkeypatch.setattr(nbde, "compute_indicators", lambda *args, **kwargs: TechnicalIndicators())
    monkeypatch.setattr(nbde, "search_candidate_match", lambda **kwargs: None)

    result = await nbde.process_manual_text_result(
        text,
        output_path=output_path,
        verify=False,
    )

    assert result.row["total_trades"] is None
    assert result.reported["matched_trades"] == 0
    assert result.sources["matched_trades"]["measurement_basis"] == "reported_matched_grid_trades"


@pytest.mark.asyncio
async def test_process_manual_text_rejects_unresolved_coherence(workspace_tmp_dir, monkeypatch):
    output_path = workspace_tmp_dir / "new_expired_bots.xlsx"

    async def fake_fetch_historical_klines(*args, **kwargs):
        empty = pd.DataFrame()
        return {"1h": empty, "15m": empty, "5m": empty, "1m": empty}

    async def fake_fetch_session_mark_klines(*args, **kwargs):
        return []

    monkeypatch.setattr(nbde, "BinanceClient", DummyClient)
    monkeypatch.setattr(nbde, "fetch_historical_klines", fake_fetch_historical_klines)
    monkeypatch.setattr(nbde, "fetch_session_mark_klines", fake_fetch_session_mark_klines)
    monkeypatch.setattr(nbde, "compute_indicators", lambda *args, **kwargs: TechnicalIndicators())
    monkeypatch.setattr(nbde, "search_candidate_match", lambda **kwargs: None)
    monkeypatch.setattr(nbde, "validate_data_coherence", lambda *args, **kwargs: ["Grid spacing non-positive: -1.0%"])
    monkeypatch.setattr(
        nbde,
        "auto_repair_coherence",
        lambda *args, **kwargs: ([], ["Grid spacing non-positive: -1.0%"]),
    )

    with pytest.raises(ValueError, match="Refusing to write unresolved coherence issues"):
        await nbde.process_manual_text(
            SAMPLE_TEXT,
            output_path=output_path,
            verify=False,
        )

    assert not output_path.exists()
