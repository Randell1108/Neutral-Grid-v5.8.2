"""Negative controls for terminal ingestion; all persistence is disposable."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib
import json
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook, load_workbook

import new_bot_data_extractor as extractor
import _bot_data_extractor_core as core
from neutralgrid.data import terminal_bot_ingestion as admission
from neutralgrid.data import terminal_workbook as storage


UTC = timezone.utc
START = datetime(2026, 1, 1, 12, tzinfo=UTC)
TEXT = """BTCUSDT
Perp
Futures Grid
Expired
Time Created
2026-01-01 07:00:00
Time Ended
2026-01-01 08:00:00
Duration
1h 0m
Strategy Number
123456789
Invested Margin (USDT)
100.00
Total Profit (USDT)
2.00 (2.00%)
Mode
Geometric
Price Range
90.00 - 110.00
Number of Grids
10
"""


def test_matched_grid_count_has_its_own_measurement_basis():
    text = TEXT + "\nTotal Matched Trades\n21\nTotal Trades\n69\n"
    fields = admission.exact_report_fields(text)
    assert fields["matched_trades"] == 21
    assert fields["total_trades"] == 69
    assert "total_trades" not in core.parse_user_text("Total Matched Trades: 21")


@pytest.mark.parametrize("change", [
    {"status": "running"}, {"duration_hours": -1},
    {"end_time_utc": START - timedelta(hours=1)},
    {"invested_margin_usdt": -1}, {"pnl_pct": np.inf},
])
def test_required_fields_reject_invalid_evidence(change):
    fields: dict[str, Any] = dict(symbol="BTCUSDT", strategy_id=123456789, status="expired",
                  start_time_utc=START, end_time_utc=START + timedelta(hours=1),
                  duration_hours=1, invested_margin_usdt=100,
                  total_profit_usdt=2, pnl_pct=2)
    fields.update(change)
    with pytest.raises(ValueError):
        extractor.validate_required_fields(extractor.ExtractedBotData(**fields))


def test_excursion_fallback_recomputes_both_units():
    bot = extractor.ExtractedBotData(invested_margin_usdt=100)
    metrics = extractor.TradeMetrics(mae=2, mfe=3, mae_pct_initial=2, mfe_pct_initial=3)
    extractor.apply_pnl_curve_fallback(bot, metrics, [0, -10, 20])
    assert (metrics.mae, metrics.mae_pct_initial) == (10, 10)
    assert (metrics.mfe, metrics.mfe_pct_initial) == (30, 30)


def test_zero_trade_observations_are_not_replaced():
    bot = extractor.ExtractedBotData(total_trades=0)
    metrics = extractor.TradeMetrics(profit_factor=0, gross_pnl=0)
    extractor.enrich_trade_metrics_from_manual_sections(
        metrics, [extractor.MatchedProfitEvent(START, 3)], bot)
    assert bot.total_trades == 0
    assert metrics.profit_factor == 0
    assert metrics.gross_pnl == 0


def test_bad_trade_numbers_do_not_become_zero():
    with pytest.raises(ValueError):
        extractor.compute_trade_metrics(pd.DataFrame({
            "Quantity": ["bad"], "Fee": ["bad"], "Realized Profit": ["bad"]}))


def test_boolean_trade_quantity_is_not_one():
    with pytest.raises(ValueError):
        extractor.compute_trade_metrics(pd.DataFrame({"Quantity": [True]}))


def test_displayed_precision_allows_truncation_but_not_conflicts():
    admission.validate_reported_arithmetic({"invested_margin_usdt": "1000.00",
                                            "total_profit_usdt": "3.88", "pnl_pct": "0.38"})
    with pytest.raises(admission.TerminalIngestionError, match="outcome_conflict"):
        admission.validate_reported_arithmetic({"invested_margin_usdt": "1000.00",
                                                "total_profit_usdt": "3.88", "pnl_pct": "0.50"})


def test_untimed_fills_remain_untimed():
    frame = extractor.text_fills_to_dataframe([
        extractor.ParsedTradeFill(side="BUY", price=100, quantity=1)], START)
    assert pd.isna(frame.iloc[0]["parsed_time"])


def test_symbol_less_funding_is_rejected():
    frame = pd.DataFrame({"Time": ["2026-01-01 07:00:00"],
                          "Type": ["FUNDING_FEE"], "Amount": ["9 USDT"]})
    with pytest.raises(ValueError):
        extractor.extract_funding_fee_events_from_transactions(
            frame, "BTCUSDT", START, START + timedelta(hours=1))


def test_numeric_and_text_strategy_ids_are_duplicate(tmp_path):
    output = tmp_path / "bots.xlsx"
    columns = ["strategy_id", "symbol", "status"]
    assert extractor.append_row_preserving_schema(
        output, {"strategy_id": "123456789", "symbol": "BTCUSDT", "status": "canceled"}, columns)
    assert not extractor.append_row_preserving_schema(
        output, {"strategy_id": 123456789, "symbol": "BTCUSDT", "status": "canceled"}, columns)


def test_serialized_new_row_values_are_verified(tmp_path, monkeypatch):
    output = tmp_path / "bots.xlsx"
    _six_sheet_book(output)
    before = output.read_bytes()
    original = Workbook.save
    def corrupted(workbook, path):
        original(workbook, path)
        wb = load_workbook(path)
        try:
            wb["General"].cell(wb["General"].max_row, 2, "WRONGUSDT")
            original(wb, path)
        finally:
            wb.close()
    monkeypatch.setattr(Workbook, "save", corrupted)
    with pytest.raises(admission.TerminalIngestionError, match="duplicate_conflict"):
        storage.commit_workbook(output, {"strategy_id": 123456789, "symbol": "BTCUSDT"}, ["strategy_id", "symbol"])
    assert output.read_bytes() == before
    assert not list(tmp_path.glob(".ingest-*"))


def test_fractional_elapsed_hours_survive_excel_serialization(tmp_path):
    row = {"strategy_id": 123456789, "symbol": "BTCUSDT", "duration_hours": 49727 / 3600, "candidate_id": ""}
    output = tmp_path / "bots.xlsx"
    assert storage.commit_workbook(output, row, list(row))
    assert not storage.commit_workbook(output, row, list(row))


def test_float_tail_serialization_does_not_block_publication(tmp_path):
    # openpyxl writes at most 16 significant digits, so this value reads back as
    # a neighbouring double; its 15-digit form disagreed with the written value
    # and previously aborted post-write verification with duplicate_conflict.
    row = {"strategy_id": 415596220, "symbol": "PUMPUSDT",
           "variance_ratio_1m_15m_pre_2h": 1.3084256325932748}
    output = tmp_path / "bots.xlsx"
    assert storage.commit_workbook(output, row, list(row))
    assert not storage.commit_workbook(output, row, list(row))


@pytest.mark.parametrize("columns", [
    ["strategy_id", None, "symbol"], ["strategy_id", "symbol", "symbol"],
])
def test_invalid_headers_are_rejected(tmp_path, columns):
    output = tmp_path / "bots.xlsx"
    workbook = Workbook()
    assert workbook.active is not None
    workbook.active.append(columns)
    workbook.save(output)
    workbook.close()
    with pytest.raises(ValueError):
        extractor.resolve_workbook_columns(output)


def test_source_revisions_are_preserved(tmp_path):
    a = extractor._persist_manual_input_text("first", "BTCUSDT", 123456789, base_dir=tmp_path)
    b = extractor._persist_manual_input_text("changed", "BTCUSDT", 123456789, base_dir=tmp_path)
    assert a != b
    assert a is not None and a.read_text() == "first"
    assert b is not None and b.read_text() == "changed"


@pytest.mark.asyncio
async def test_historical_candles_exclude_future_close():
    cutoff = int(START.timestamp() * 1000)

    class Client:
        async def _request(self, *args, **kwargs):
            return [[cutoff - 60_000, "100", "101", "99", "100", "1",
                     cutoff + 1, "100", 1, "1", "100", "0"]]

    result = await core.fetch_historical_klines(cast(Any, Client()), "BTCUSDT", START)
    assert all(frame.empty for frame in result.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["conflict", "nonfinite", "fractional_time", "api_error"])
async def test_bad_candle_evidence_is_explicitly_unavailable(bad):
    cutoff = int(START.timestamp() * 1000)
    row = [cutoff - 60000, "100", "101", "99", "100", "1", cutoff - 1, "100", 1, "1", "100", "0"]
    class Client:
        async def _request(self, *args, **kwargs):
            if bad == "api_error":
                raise OSError("offline")
            altered = list(row)
            if bad == "conflict":
                altered[4] = "100.5"
            elif bad == "nonfinite":
                altered[5] = "NaN"
            else:
                altered[0] = cutoff - 60000.5
            return [row, altered]
    result = await core.fetch_historical_klines(cast(Any, Client()), "BTCUSDT", START)
    assert all(frame.empty and frame.attrs["unavailable_reason"] for frame in result.values())


@pytest.mark.asyncio
async def test_candles_sort_deduplicate_and_exclude_equal_cutoff():
    cutoff = int(START.timestamp() * 1000)
    steps = {"1h": 3600000, "15m": 900000, "5m": 300000, "1m": 60000}
    def candle(closed, step):
        return [closed - step + 1, "100", "101", "99", "100", "1", closed, "100", 1, "1", "100", "0"]
    class Client:
        async def _request(self, *args, **kwargs):
            step = steps[kwargs["params"]["interval"]]
            return [candle(cutoff - 1, step), candle(cutoff - step - 1, step),
                    candle(cutoff - 1, step), candle(cutoff, step)]
    result = await core.fetch_historical_klines(cast(Any, Client()), "BTCUSDT", START)
    for tf, frame in result.items():
        assert frame["close_time"].tolist() == [cutoff - steps[tf] - 1, cutoff - 1]


def test_reader_selects_general_not_first_sheet(tmp_path):
    from neutralgrid.training.live_outcome_ingestor import LiveOutcomeIngestor
    output = tmp_path / "bots.xlsx"
    wb = Workbook()
    assert wb.active is not None
    wb.active.title = "Auxiliary"
    wb.active.append(["other"])
    wb.active.append(["value"])
    ws = wb.create_sheet("General")
    ws.append(["strategy_id", "symbol"])
    ws.append([123456789, "BTCUSDT"])
    wb.save(output)
    wb.close()
    result = LiveOutcomeIngestor(expired_bots_path=output)._load_bots()
    assert result["symbol"].tolist() == ["BTCUSDT"]


@pytest.fixture
def offline(tmp_path, monkeypatch):
    calls = []

    class Client:
        async def close(self):
            calls.append("close")

    async def history(*args, **kwargs):
        calls.append("history")
        return {tf: pd.DataFrame() for tf in ("1h", "15m", "5m", "1m")}

    monkeypatch.setattr(extractor, "project_path", lambda path: path if path.is_absolute() else tmp_path / path)
    monkeypatch.setattr(extractor, "BinanceClient", Client)
    monkeypatch.setattr(extractor, "fetch_historical_klines", history)
    return calls


@pytest.mark.asyncio
async def test_terminal_commit_and_identical_retry_are_one_event(tmp_path, offline):
    text = TEXT + "\nPnL Curve:\n1. 0\n2. -1\n3. 2\n"
    output = tmp_path / "bots.xlsx"
    first = await extractor.process_manual_text_result(text, output_path=output, verify=False)
    before = output.read_bytes()
    assert first.disposition == "validated_terminal"
    assert first.row["profit_factor"] is None
    assert first.row["commission_usdt"] is None
    candles = first.sources["entry_candles"]
    assert admission.digest_file(Path(candles["path"])) == candles["sha256"]
    assert json.loads(Path(candles["path"]).read_text())["cutoff_utc"] == START.isoformat()
    second = await extractor.process_manual_text_result(text, output_path=output, verify=False)
    assert second.disposition == "duplicate"
    assert offline == ["history", "close"]
    assert output.read_bytes() == before
    wb = load_workbook(output)
    try:
        assert wb["General"].max_row == 2
        assert wb["PnL Curve Features"].max_row == 2
        assert wb["Canonical Audit"].max_row == 2
    finally:
        wb.close()
    assert not list(tmp_path.glob(".ingest-*"))


@pytest.mark.asyncio
async def test_changed_curve_cannot_attach_to_existing_row(tmp_path, offline):
    output = tmp_path / "bots.xlsx"
    await extractor.process_manual_text(TEXT, output_path=output, verify=False)
    before = output.read_bytes()
    with pytest.raises(admission.TerminalIngestionError, match="duplicate_conflict"):
        await extractor.process_manual_text(TEXT + "\nPnL Curve:\n1. 0\n2. 1\n3. 2\n", output_path=output, verify=False)
    assert output.read_bytes() == before
    assert offline == ["history", "close"]


@pytest.mark.asyncio
async def test_duplicate_changed_geometry_is_conflict(tmp_path, offline):
    output = tmp_path / "bots.xlsx"
    await extractor.process_manual_text(TEXT, output_path=output, verify=False)
    before = output.read_bytes()
    with pytest.raises(admission.TerminalIngestionError, match="duplicate_conflict"):
        await extractor.process_manual_text(TEXT.replace("90.00 - 110.00", "89.00 - 110.00"),
                                            output_path=output, verify=False)
    assert output.read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["unrelated\n123\n", "unrelated\n"])
async def test_duplicate_still_validates_supplied_csv(tmp_path, offline, content):
    output = tmp_path / "bots.xlsx"
    await extractor.process_manual_text(TEXT, output_path=output, verify=False)
    before = output.read_bytes()
    csv = tmp_path / "invalid.csv"
    csv.write_text(content)
    with pytest.raises(admission.TerminalIngestionError):
        await extractor.process_manual_text(TEXT, output_path=output, trade_csv=csv, verify=False)
    assert output.read_bytes() == before
    assert offline == ["history", "close"]


@pytest.mark.asyncio
async def test_owned_partial_export_cannot_populate_lifetime_metrics(tmp_path, offline, monkeypatch):
    csv = tmp_path / "partial.csv"
    csv.write_text("Symbol,Time,Order ID,Trade ID,Quantity,Price,Fee,Realized Profit\n"
                   "BTCUSDT,2026-01-01 07:30:00,10,21,1,100,0.01 USDT,1\n")
    fact = SimpleNamespace(kind="order_ownership", fields={"order_id": "10"},
                           model_dump=lambda **kwargs: {"test": "verified ownership fixture"})
    monkeypatch.setattr(extractor, "exact_private_facts", lambda *args, **kwargs: [fact])
    result = await extractor.process_manual_text_result(TEXT, output_path=tmp_path / "bots.xlsx",
                                                       trade_csv=csv, verify=False)
    assert result.row["profit_factor"] is None
    assert result.row["executed_qty"] is None
    assert result.row["commission_usdt"] is None
    assert result.enrichment["executions"]["observed_aggregates"]["executed_qty"] == 1
    assert result.enrichment["executions"]["training_eligible"] is False


@pytest.mark.asyncio
async def test_zero_matched_count_with_events_is_quarantined(tmp_path, offline):
    text = TEXT + "\nTotal Matched Trades\n0\nTime Matched Profits\n2026-01-01 07:30:00 1.00 USDT\n"
    with pytest.raises(admission.TerminalIngestionError, match="history_conflict"):
        await extractor.process_manual_text(text, output_path=tmp_path / "bots.xlsx", verify=False)
    assert offline == []


@pytest.mark.asyncio
@pytest.mark.parametrize("change,reason", [
    (lambda t: t.replace("Expired", "Working"), "terminal_required"),
    (lambda t: t + "\nStrategy Number\n123456789", "identity_ambiguous"),
    (lambda t: t.replace("2.00 (2.00%)", "2.00 (12.00%)"), "outcome_conflict"),
    (lambda t: t.replace("2.00 (2.00%)", "NaN (2.00%)"), "numeric_invalid"),
    (lambda t: t.replace("Time Created\n2026-01-01 07:00:00\n", ""), "lifetime_missing"),
])
async def test_invalid_reports_fail_before_network(tmp_path, offline, change, reason):
    with pytest.raises(admission.TerminalIngestionError, match=reason):
        await extractor.process_manual_text(change(TEXT), output_path=tmp_path / "bots.xlsx", verify=False)
    assert offline == []
    assert not (tmp_path / "bots.xlsx").exists()
    if reason in {"terminal_required", "identity_ambiguous"}:
        assert not (tmp_path / "data").exists()
    else:
        receipts = list(tmp_path.rglob("validation_*.json"))
        assert receipts
        assert json.loads(receipts[-1].read_text())["disposition"] in {"quarantined", "conflict"}


@pytest.mark.asyncio
async def test_bypass_flag_still_quarantines(tmp_path, offline):
    with pytest.raises(admission.TerminalIngestionError, match="outcome_conflict"):
        await extractor.process_manual_text(TEXT.replace("2.00 (2.00%)", "2.00 (12.00%)"),
                                            output_path=tmp_path / "bots.xlsx", verify=False,
                                            allow_unresolved_coherence=True)
    assert not (tmp_path / "bots.xlsx").exists()


@pytest.mark.asyncio
async def test_missing_supplied_csv_fails_before_network(tmp_path, offline):
    with pytest.raises(admission.TerminalIngestionError, match="input_missing"):
        await extractor.process_manual_text(TEXT, output_path=tmp_path / "bots.xlsx",
                                            trade_csv=tmp_path / "missing.csv", verify=False)
    assert offline == []


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [TEXT, TEXT.replace("2.00 (2.00%)", "missing")])
async def test_dry_run_has_no_filesystem_side_effects(tmp_path, offline, text):
    before = list(tmp_path.rglob("*"))
    try:
        await extractor.process_manual_text(text, output_path=tmp_path / "bots.xlsx", verify=False, dry_run=True)
    except admission.TerminalIngestionError:
        assert text != TEXT
    assert list(tmp_path.rglob("*")) == before


@pytest.mark.asyncio
async def test_client_cleanup_failure_blocks_publication(tmp_path, offline, monkeypatch):
    class Broken:
        async def close(self):
            raise OSError("injected cleanup failure")
    monkeypatch.setattr(extractor, "BinanceClient", Broken)
    with pytest.raises(admission.TerminalIngestionError, match="client_cleanup"):
        await extractor.process_manual_text(TEXT, output_path=tmp_path / "bots.xlsx", verify=False)
    assert not (tmp_path / "bots.xlsx").exists()


def _six_sheet_book(path):
    wb = Workbook()
    assert wb.active is not None
    ws = wb.active
    ws.title = "General"
    ws.append(["strategy_id", "symbol"])
    ws.append([111, "ETHUSDT"])
    from openpyxl.styles import Font
    ws["B2"].font = Font(bold=True, color="112233")
    for name in ["PnL Curve Features", "Meta Features", "Last Features", "Canonical Audit", "FASTWIN Simulations"]:
        sheet = wb.create_sheet(name)
        if name == "PnL Curve Features":
            sheet.append(extractor._PNL_CURVE_SHEET_COLUMNS)
        elif name == "Canonical Audit":
            sheet.append(storage.AUDIT_COLUMNS)
        else:
            sheet.append(["unrelated"])
            sheet.append(["=1+1"])
            sheet.column_dimensions["A"].width = 27
    wb.save(path)
    wb.close()


@pytest.mark.parametrize("fault", ["save", "fsync", "replace", "verify"])
def test_commit_faults_leave_original_bytes(tmp_path, monkeypatch, fault):
    output = tmp_path / "bots.xlsx"
    _six_sheet_book(output)
    before = output.read_bytes()
    # Fault injection targets publication, not first-use lock initialization.
    with storage.workbook_lock(output):
        pass
    def fail(*args, **kwargs):
        raise OSError("injected publication failure")
    if fault == "save":
        monkeypatch.setattr(Workbook, "save", fail)
    elif fault == "fsync":
        monkeypatch.setattr(storage.os, "fsync", fail)
    elif fault == "replace":
        monkeypatch.setattr(storage.os, "replace", fail)
    else:
        original = storage.openpyxl.load_workbook
        def load(path, *args, **kwargs):
            if Path(path).name.startswith(".ingest-"):
                fail()
            return original(path, *args, **kwargs)
        monkeypatch.setattr(storage.openpyxl, "load_workbook", load)
    with pytest.raises(OSError, match="injected"):
        storage.commit_workbook(output, {"strategy_id": 123456789, "symbol": "BTCUSDT"}, ["strategy_id", "symbol"])
    assert output.read_bytes() == before
    assert not list(tmp_path.glob(".ingest-*"))
    assert not list(tmp_path.glob(".tmp-*"))


def test_six_sheet_commit_preserves_unrelated_cells(tmp_path):
    output = tmp_path / "bots.xlsx"
    _six_sheet_book(output)
    wb = load_workbook(output)
    before = storage._snapshot(wb)
    wb.close()
    assert storage.commit_workbook(output, {"strategy_id": 123456789, "symbol": "BTCUSDT"}, ["strategy_id", "symbol"])
    wb = load_workbook(output)
    after = storage._snapshot(wb)
    wb.close()
    for name in before:
        if name != "General":
            assert before[name] == after[name]
    for key, value in before["General"]["cells"].items():
        assert after["General"]["cells"][key] == value


def test_competing_writer_is_rejected(tmp_path):
    output = tmp_path / "bots.xlsx"
    with storage.workbook_lock(output):
        with pytest.raises(admission.TerminalIngestionError, match="workbook_busy"):
            with storage.workbook_lock(output):
                pytest.fail("second lock acquired")


def test_destination_changed_during_save_is_not_overwritten(tmp_path, monkeypatch):
    output = tmp_path / "bots.xlsx"
    _six_sheet_book(output)
    original_save = Workbook.save
    def save(workbook, filename):
        original_save(workbook, filename)
        output.write_bytes(b"concurrent owner's replacement")
    monkeypatch.setattr(Workbook, "save", save)
    with pytest.raises(admission.TerminalIngestionError, match="workbook_changed"):
        storage.commit_workbook(output, {"strategy_id": 123456789, "symbol": "BTCUSDT"}, ["strategy_id", "symbol"])
    assert output.read_bytes() == b"concurrent owner's replacement"
    assert not list(tmp_path.glob(".ingest-*"))


def test_archive_uses_lima_date_and_content_identity(tmp_path):
    path = admission.archive_text("report", "BTCUSDT", 123456789, base_dir=tmp_path,
                                  ingested_at=datetime(2026, 1, 2, 2, tzinfo=UTC))
    assert path.relative_to(tmp_path).parts[:2] == ("2026-01-01", "BTCUSDT_123456789")
    assert path.parent.name == hashlib.sha256(b"report").hexdigest()


def test_explicit_chart_axes_are_not_a_verified_curve():
    assert extractor._explicit_curve("PnL Curve\n0\n10\n20\n30", [0, 10, 20, 30]) == []


@pytest.mark.parametrize("bad", [True, np.bool_(True), 1.5, np.inf, "1.0", "../1", None])
def test_bad_strategy_identity_is_rejected(bad):
    with pytest.raises(admission.TerminalIngestionError):
        admission.strategy_key(bad)


def _native_terminal(tmp_path, *, total="2.00 (2.00%)", date="2026-01-02"):
    from neutralgrid.live.decision.native_sar import NativeRecord
    from neutralgrid.live.decision.state_action_reward import SourceRef
    from neutralgrid.live.decision.terminal_outcomes import capture_terminal_outcome
    live = tmp_path / "Live"
    source = live / date / "BTCUSDT" / "verdict_audit_123456789" / "strategy_detail.json"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(json.dumps({"text": TEXT.replace("2.00 (2.00%)", total),
                                  "display_timezone": "UTC-5", "captured_at_utc": "2026-01-02T12:00:00Z"}))
    ref = SourceRef(path=str(source), sha256=admission.digest_file(source))
    target, _ = capture_terminal_outcome(NativeRecord(ref), live_root=live,
                                         ingested_at=datetime(2026, 1, 3, tzinfo=UTC))
    return source, target


@pytest.mark.asyncio
async def test_exact_live_terminal_evidence_fills_missing_outcome_read_only(tmp_path, offline):
    source, target = _native_terminal(tmp_path)
    before = (source.read_bytes(), target.read_bytes())
    report = TEXT.replace("Total Profit (USDT)\n2.00 (2.00%)\n", "")
    result = await extractor.process_manual_text_result(report, output_path=tmp_path / "bots.xlsx", verify=False)
    assert result.row["pnl_pct"] == 2
    assert result.sources["pnl_pct"]["training_eligible"] is False
    assert (source.read_bytes(), target.read_bytes()) == before


@pytest.mark.asyncio
async def test_tampered_live_evidence_quarantines(tmp_path, offline):
    source, _ = _native_terminal(tmp_path)
    source.write_text(source.read_text() + " ")
    report = TEXT.replace("Total Profit (USDT)\n2.00 (2.00%)\n", "")
    with pytest.raises(admission.TerminalIngestionError):
        await extractor.process_manual_text(report, output_path=tmp_path / "bots.xlsx", verify=False)
    assert offline == []
    assert not (tmp_path / "bots.xlsx").exists()


@pytest.mark.asyncio
async def test_conflicting_live_terminal_evidence_never_selects_newest(tmp_path, offline):
    # Simulate a legacy competing record without weakening the native writer,
    # which correctly refuses to create conflicting economics itself.
    from neutralgrid.live.decision.native_sar import NativeRecord
    from neutralgrid.live.decision.state_action_reward import SourceRef
    from neutralgrid.live.decision.terminal_outcomes import parse_terminal_capture
    source, target = _native_terminal(tmp_path)
    other = tmp_path / "Live/2026-01-03/BTCUSDT/verdict_audit_123456789/strategy_detail.json"
    other.parent.mkdir(parents=True)
    other.write_text(source.read_text().replace("2.00 (2.00%)", "3.00 (3.00%)"))
    observation = parse_terminal_capture(NativeRecord(SourceRef(path=str(other), sha256=admission.digest_file(other))),
                                         live_root=tmp_path / "Live")
    duplicate = tmp_path / "Live/2026-01-03/BTCUSDT/terminal_outcomes" / target.name
    duplicate.parent.mkdir(parents=True)
    duplicate.write_text(observation.model_dump_json())
    report = TEXT.replace("Total Profit (USDT)\n2.00 (2.00%)\n", "")
    with pytest.raises(admission.TerminalIngestionError, match="live_conflict"):
        await extractor.process_manual_text(report, output_path=tmp_path / "bots.xlsx", verify=False)
    assert offline == []


def test_geometry_result_cannot_create_authoritative_candidate(tmp_path):
    bot = core.ExtractedBotData(symbol="BTCUSDT", strategy_id=123456789, start_time_utc=START)
    pd.DataFrame([{"candidate_id": "BTCUSDT_20990101_000000_12345678", "symbol": "BTCUSDT",
                   "strategy_id": 123456789, "deploy_time_utc": START.isoformat()}]).to_csv(tmp_path / "link.csv", index=False)
    with pytest.raises(admission.TerminalIngestionError, match="follows deployment"):
        admission.exact_candidate(bot, tmp_path / "link.csv")


@pytest.mark.parametrize("provenance", [
    {"notes": "linkage_basis=forensic_geometry;match_method=geometry"},
    {"linkage_basis": "forensic_geometry"},
])
def test_forensic_ledger_provenance_is_not_exact_candidate_identity(tmp_path, provenance):
    bot = core.ExtractedBotData(symbol="BTCUSDT", strategy_id=123456789, start_time_utc=START)
    pd.DataFrame([{
        "candidate_id": "BTCUSDT_20260101_000000_12345678", "symbol": "BTCUSDT",
        "strategy_id": 123456789, "deploy_time_utc": START.isoformat(), **provenance,
    }]).to_csv(tmp_path / "link.csv", index=False)
    assert admission.exact_candidate(bot, tmp_path / "link.csv") is None


def test_trade_ownership_deduplicates_native_ids_and_excludes_other_bot():
    frame = pd.DataFrame([
        {"Order ID": "10", "Trade ID": "21", "parsed_time": START, "Quantity": 1},
        {"Order ID": "10", "Trade ID": "21", "parsed_time": START, "Quantity": 1},
        {"Order ID": "11", "Trade ID": "22", "parsed_time": START, "Quantity": 4},
    ])
    facts = [SimpleNamespace(kind="order_ownership", fields={"order_id": "10"})]
    assert admission.owned_trade_frame(frame, None, facts)["Trade ID"].tolist() == ["21"]
    frame.loc[1, "Quantity"] = 2
    with pytest.raises(admission.TerminalIngestionError, match="execution_conflict"):
        admission.owned_trade_frame(frame, None, facts)


@pytest.mark.parametrize("old,new,reason", [
    ("Number of Grids\n10", "Number of Grids\n10.5", "count_invalid"),
    ("Mode\nGeometric", "Mode\nUnknown", "mode_invalid"),
    ("Price Range\n90.00 - 110.00", "Price Range\n90.00 - 110.00garbage", "geometry_invalid"),
    ("Time Created\n2026-01-01 07:00:00", "Time Created\n2026-01-01 07:00:00\nTime Created\n2026-01-01 07:00:00", "timestamp_ambiguous"),
])
def test_source_tokens_cannot_be_truncated_or_ambiguous(old, new, reason):
    with pytest.raises(admission.TerminalIngestionError, match=reason):
        admission.exact_report_fields(TEXT.replace(old, new))


@pytest.mark.asyncio
async def test_new_terminal_without_features_remains_outside_training(tmp_path, offline):
    from neutralgrid.training.unified_training_builder import UnifiedTrainingBuilder
    path = tmp_path / "bots.xlsx"
    await extractor.process_manual_text(TEXT, output_path=path, verify=False)
    result = UnifiedTrainingBuilder()._load_live_outcome_rows(
        expired_bots_path=str(path), linkage_dir=str(tmp_path / "linkage"),
        scanner_results_dir=str(tmp_path / "results"))
    assert result.empty


def test_formula_cache_preserved_in_changed_and_unchanged_sheets(tmp_path):
    import zipfile
    import xml.etree.ElementTree as ET
    path = tmp_path / "bots.xlsx"
    wb = Workbook()
    assert wb.active is not None
    wb.active.title = "General"
    wb.active.append(["strategy_id", "symbol", "computed"])
    wb.active.append([111, "ETHUSDT", "=1+1"])
    aux = wb.create_sheet("Auxiliary")
    aux.append(["=1+1"])
    wb.save(path)
    wb.close()
    with zipfile.ZipFile(path) as z:
        parts = {name: z.read(name) for name in z.namelist()}
    for name in ("xl/worksheets/sheet1.xml", "xl/worksheets/sheet2.xml"):
        xml = ET.fromstring(parts[name])
        ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        for cell in xml.iter(ns + "c"):
            if cell.find(ns + "f") is not None:
                cached = cell.find(ns + "v")
                assert cached is not None
                cached.text = "2"
        parts[name] = ET.tostring(xml)
    with zipfile.ZipFile(path, "w") as z:
        for name, data in parts.items():
            z.writestr(name, data)
    seeded = load_workbook(path, data_only=True)
    try:
        assert seeded["General"]["C2"].value == 2
        assert seeded["Auxiliary"]["A1"].value == 2
    finally:
        seeded.close()
    storage.commit_workbook(path, {"strategy_id": 123456789, "symbol": "BTCUSDT"}, ["strategy_id", "symbol", "computed"])
    wb = load_workbook(path, data_only=True)
    try:
        assert wb["General"]["C2"].value == 2
        assert wb["Auxiliary"]["A1"].value == 2
    finally:
        wb.close()
