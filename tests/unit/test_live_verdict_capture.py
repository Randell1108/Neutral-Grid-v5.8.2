from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.live_verdict_capture import CaptureValidationError, validate_capture


NOW = datetime(2026, 11, 4, 22, 2, tzinfo=timezone.utc)
ATTEMPT = "a" * 32
RUN = "recurring_20261104220000000_1234abcd"


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(root: Path):
    helper = root / "scripts/capture_recurring_drawers.mjs"
    helper.parent.mkdir(parents=True)
    helper.write_text("// isolated fixture", encoding="utf-8")
    directory = root / "outputs/audits/live_data_scanner_verdict/runs" / ATTEMPT
    request_path = directory / "request.json"
    receipt_path = directory / "capture_receipt.json"
    request = {"schema_version": "neutralgrid_live_verdict_request_v1", "attempt_id": ATTEMPT,
               "prepared_at_utc": "2026-11-04T21:59:00Z", "workspace_root": str(root),
               "receipt_path": str(receipt_path), "helper_sha256": _sha(helper),
               "acquisition_budget_ms": 600000, "browser_timeout_ms": 660000,
               "browser_family": "brave", "browser_id": "3", "tab_id": "101"}
    _write(request_path, request)
    rows, captures = [], []
    for index in range(2):
        created = f"2026-11-04 10:00:0{index}"
        raw = root / "Live/2026-11-04/ONUSDT/drawer_captures" / RUN / f"drawer_{index}.txt"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(f"ONUSDT\nStrategy Number\n{100 + index}\nTime Created\n{created}", encoding="utf-8")
        rows.append({"symbol": "ONUSDT", "created": created, "status": "Working"})
        captures.append({"symbol": "ONUSDT", "strategy_id": str(100 + index),
                         "deployment_time_lima": created, "working_status": "Working",
                         "capture_status": "complete", "captured_at_utc": "2026-11-04T22:00:30Z",
                         "raw_text_path": str(raw), "raw_text_sha256": _sha(raw)})
    bundle = {"schema_version": "neutralgrid_brave_plugin_capture_bundle_v1", "status": "complete",
              "source": "brave_plugin", "authenticated": True, "run_id": RUN,
              "source_url": "https://www.binance.com/en/trading-bots/futures/grid/ONUSDT",
              "cycle_started_at_utc": "2026-11-04T22:00:00Z", "cycle_completed_at_utc": "2026-11-04T22:01:00Z",
              "working_row_count": 2, "roster_before_rows": rows,
              "roster_after_rows": [dict(row) for row in rows], "captures": captures,
              "roster_before_symbols": ["ONUSDT", "ONUSDT"], "roster_after_symbols": ["ONUSDT", "ONUSDT"]}
    bundle_path = root / "outputs/runtime/brave_plugin_capture" / RUN / "capture_bundle.json"
    _write(bundle_path, bundle)
    receipt = {"schema_version": "neutralgrid_live_verdict_capture_receipt_v1", "attempt_id": ATTEMPT,
               "request_sha256": _sha(request_path), "helper_sha256": _sha(helper),
               "status": "complete", "terminal": True, "started_at_utc": "2026-11-04T21:59:59Z",
               "completed_at_utc": "2026-11-04T22:01:01Z", "bundle_sha256": _sha(bundle_path),
               "returned": {"status": "complete", "bundlePath": str(bundle_path), "runId": RUN,
                            "symbols": ["ONUSDT", "ONUSDT"]}}
    _write(receipt_path, receipt)
    return request, receipt_path, receipt, bundle_path, bundle


def test_same_symbol_distinct_ids_admitted_without_writes(tmp_path):
    request, receipt_path, _, bundle_path, _ = _fixture(tmp_path)
    before = {p: _sha(p) for p in tmp_path.rglob("*") if p.is_file()}
    assert validate_capture(request, receipt_path, workspace=tmp_path, now=NOW) == bundle_path
    assert {p: _sha(p) for p in tmp_path.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("mutation", [
    "filtered", "missing_fence", "changed_fence", "duplicate_id", "same_creation", "non_working",
    "raw_hash", "raw_outside", "wrong_date", "stale_drawer", "future_drawer", "over_budget",
    "partial_count", "wrong_return_id", "wrong_return_symbols", "bad_source", "bundle_hash",
    "started", "not_terminal", "request_hash", "helper_hash", "receipt_attempt", "malformed_path",
])
def test_invalid_capture_blocks_before_ingestion(tmp_path, mutation):
    request, receipt_path, receipt, bundle_path, bundle = _fixture(tmp_path)
    if mutation == "filtered": bundle["capture_scope"] = {"type": "symbols", "symbols": ["ONUSDT"]}
    elif mutation == "missing_fence": bundle.pop("roster_before_rows")
    elif mutation == "changed_fence": bundle["roster_after_rows"][1]["created"] = "2026-11-04 10:01:00"
    elif mutation == "duplicate_id": bundle["captures"][1]["strategy_id"] = "100"
    elif mutation == "same_creation":
        bundle["roster_before_rows"][1]["created"] = bundle["roster_before_rows"][0]["created"]
        bundle["roster_after_rows"][1]["created"] = bundle["roster_before_rows"][0]["created"]
    elif mutation == "non_working":
        bundle["roster_before_rows"][0]["status"] = "Pending"
        bundle["roster_after_rows"][0]["status"] = "Pending"
    elif mutation == "raw_hash": bundle["captures"][0]["raw_text_sha256"] = "0" * 64
    elif mutation == "raw_outside": bundle["captures"][0]["raw_text_path"] = str(bundle_path)
    elif mutation == "wrong_date":
        original = Path(bundle["captures"][0]["raw_text_path"])
        replacement = Path(str(original).replace("2026-11-04", "2026-11-03"))
        replacement.parent.mkdir(parents=True)
        replacement.write_bytes(original.read_bytes())
        bundle["captures"][0]["raw_text_path"] = str(replacement)
    elif mutation == "stale_drawer": bundle["captures"][0]["captured_at_utc"] = "2026-11-04T21:00:30Z"
    elif mutation == "future_drawer": bundle["captures"][0]["captured_at_utc"] = "2026-11-04T22:10:30Z"
    elif mutation == "over_budget":
        receipt["completed_at_utc"] = "2026-11-04T22:10:02Z"
        bundle["cycle_completed_at_utc"] = "2026-11-04T22:10:01Z"
    elif mutation == "partial_count": bundle["working_row_count"] = 3
    elif mutation == "wrong_return_id": receipt["returned"]["runId"] = "recurring_20261104220000000_9999abcd"
    elif mutation == "wrong_return_symbols": receipt["returned"]["symbols"] = ["ONUSDT"]
    elif mutation == "bad_source": bundle["source_url"] = "https://example.invalid/trading-bots/futures/grid/ONUSDT"
    elif mutation == "started": receipt["status"] = "started"
    elif mutation == "not_terminal": receipt["terminal"] = False
    elif mutation == "request_hash": receipt["request_sha256"] = "0" * 64
    elif mutation == "helper_hash": receipt["helper_sha256"] = "0" * 64
    elif mutation == "receipt_attempt": receipt["attempt_id"] = "b" * 32
    elif mutation == "malformed_path": receipt["returned"]["bundlePath"] = {"secret": "must not be emitted"}
    _write(bundle_path, bundle)
    receipt["bundle_sha256"] = "0" * 64 if mutation == "bundle_hash" else _sha(bundle_path)
    _write(receipt_path, receipt)
    with pytest.raises(CaptureValidationError) as error:
        validate_capture(request, receipt_path, workspace=tmp_path, now=NOW)
    assert "must not be emitted" not in str(error.value)


def test_receipt_from_other_attempt_cannot_substitute(tmp_path):
    request, _, receipt, _, _ = _fixture(tmp_path)
    other = tmp_path / "outputs/audits/other/capture_receipt.json"
    _write(other, receipt)
    with pytest.raises(CaptureValidationError, match="receipt_path_mismatch"):
        validate_capture(request, other, workspace=tmp_path, now=NOW)


def test_new_helper_bytes_invalidate_prior_capture(tmp_path):
    request, receipt, _, _, _ = _fixture(tmp_path)
    (tmp_path / "scripts/capture_recurring_drawers.mjs").write_text("// changed")
    with pytest.raises(CaptureValidationError, match="helper_changed"):
        validate_capture(request, receipt, workspace=tmp_path, now=NOW)


def test_naive_clock_and_corrupt_receipt_are_safe_failures(tmp_path):
    request, receipt, _, _, _ = _fixture(tmp_path)
    with pytest.raises(CaptureValidationError, match="clock_naive"):
        validate_capture(request, receipt, workspace=tmp_path, now=NOW.replace(tzinfo=None))
    receipt.write_text("{broken")
    with pytest.raises(CaptureValidationError, match="metadata_unreadable"):
        validate_capture(request, receipt, workspace=tmp_path, now=NOW)


def test_longer_whole_workflow_timeout_does_not_relax_capture_deadline(tmp_path):
    request, receipt_path, receipt, _, _ = _fixture(tmp_path)
    request["browser_timeout_ms"] = 1200000
    request_path = receipt_path.with_name("request.json")
    _write(request_path, request)
    receipt["request_sha256"] = _sha(request_path)
    receipt["completed_at_utc"] = "2026-11-04T22:11:00Z"
    _write(receipt_path, receipt)
    with pytest.raises(CaptureValidationError, match="execution_budget_exceeded"):
        validate_capture(request, receipt_path, workspace=tmp_path,
                         now=datetime(2026, 11, 4, 22, 12, tzinfo=timezone.utc))


@pytest.mark.parametrize("target", ["request", "receipt", "bundle"])
@pytest.mark.parametrize("suffix,code", [
    ('"schema_version":"duplicate"', "capture_metadata_duplicate_key"),
    ('"extra":{"nested":1,"nested":2}', "capture_metadata_duplicate_key"),
    ('"extra":NaN', "capture_metadata_nonfinite"),
    ('"extra":Infinity', "capture_metadata_nonfinite"),
    ('"extra":-Infinity', "capture_metadata_nonfinite"),
    ('"extra":1e9999', "capture_metadata_nonfinite"),
])
def test_current_metadata_rejects_ambiguous_or_nonfinite_json(tmp_path, target, suffix, code):
    request, receipt_path, receipt, bundle_path, _ = _fixture(tmp_path)
    path = {"request": receipt_path.with_name("request.json"),
            "receipt": receipt_path, "bundle": bundle_path}[target]
    path.write_text(path.read_text(encoding="utf-8")[:-1] + "," + suffix + "}", encoding="utf-8")
    if target == "request":
        receipt["request_sha256"] = _sha(path)
        _write(receipt_path, receipt)
    elif target == "bundle":
        receipt["bundle_sha256"] = _sha(path)
        _write(receipt_path, receipt)
    with pytest.raises(CaptureValidationError, match=code):
        validate_capture(request, receipt_path, workspace=tmp_path, now=NOW)
