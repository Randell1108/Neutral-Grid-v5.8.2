"""Validate one exact browser return before current full-roster ingestion.

This admission layer deliberately requires stronger current-cycle evidence than
the historical-compatible ingestion reader. It never acquires browser data.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, NoReturn, cast
from urllib.parse import urlsplit


REQUEST_SCHEMA = "neutralgrid_live_verdict_request_v1"
RECEIPT_SCHEMA = "neutralgrid_live_verdict_capture_receipt_v1"
LIMA = timezone(timedelta(hours=-5))


class CaptureValidationError(ValueError):
    """A safe fixed-code failure suitable for an operational report."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise CaptureValidationError(code)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        _require(key not in result, "capture_metadata_duplicate_key")
        result[key] = value
    return result


def _finite_float(value: str) -> float:
    parsed = float(value)
    _require(math.isfinite(parsed), "capture_metadata_nonfinite")
    return parsed


def _reject_constant(_value: str) -> NoReturn:
    raise CaptureValidationError("capture_metadata_nonfinite")


def _object_and_sha(path: Path) -> tuple[dict[str, Any], str]:
    try:
        data = path.read_bytes()
        value = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique_object,
                           parse_float=_finite_float, parse_constant=_reject_constant)
    except CaptureValidationError:
        raise
    except (OSError, UnicodeError, ValueError) as exc:
        raise CaptureValidationError("capture_metadata_unreadable") from exc
    _require(isinstance(value, dict), "capture_metadata_not_object")
    return value, hashlib.sha256(data).hexdigest()


def _time(value: Any) -> datetime:
    try:
        _require(isinstance(value, str), "capture_timestamp_invalid")
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise CaptureValidationError("capture_timestamp_invalid") from exc
    _require(parsed.tzinfo is not None, "capture_timestamp_naive")
    return parsed.astimezone(timezone.utc)


def _sha(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise CaptureValidationError("capture_file_unreadable") from exc


def _inside(value: Any, root: Path) -> Path:
    _require(isinstance(value, (str, Path)), "capture_path_invalid")
    try:
        path = Path(value).resolve(strict=True)
        base = root.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise CaptureValidationError("capture_path_unavailable") from exc
    _require(path.is_relative_to(base) and path.is_file(), "capture_path_escaped")
    return path


def _validate_capture(
    request: dict[str, Any],
    receipt_path: Path,
    *,
    workspace: Path,
    now: datetime,
) -> Path:
    """Return only the contained bundle named by a successful exact receipt.

    Native-text parsing remains owned by ingest_capture_bundle, which must run
    immediately after this admission check. Exact native identity uniqueness is
    distinct from symbol uniqueness because multiple strategies may share one.
    """
    _require(now.tzinfo is not None, "validation_clock_naive")
    workspace = workspace.resolve(strict=True)
    _require(request.get("schema_version") == REQUEST_SCHEMA, "capture_request_schema")
    attempt_id = request.get("attempt_id")
    _require(isinstance(attempt_id, str) and re.fullmatch(r"[0-9a-f]{32}", attempt_id) is not None,
             "capture_attempt_id_invalid")
    attempt_id = cast(str, attempt_id)
    run_dir = workspace / "outputs/audits/live_data_scanner_verdict/runs" / attempt_id
    request_path = _inside(run_dir / "request.json", workspace)
    request_record, request_hash = _object_and_sha(request_path)
    _require(request_record == request, "capture_request_changed")
    _require(Path(request.get("workspace_root", "")).resolve() == workspace,
             "capture_workspace_mismatch")
    expected_receipt = (run_dir / "capture_receipt.json").resolve()
    receipt_file = _inside(receipt_path, workspace)
    _require(receipt_file == expected_receipt, "capture_receipt_path_mismatch")
    _require(Path(request.get("receipt_path", "")).resolve() == expected_receipt,
             "capture_request_receipt_mismatch")
    _require(request.get("acquisition_budget_ms") == 600000, "capture_budget_changed")
    _require(request.get("browser_family") == "brave"
             and isinstance(request.get("browser_id"), str) and bool(request["browser_id"])
             and isinstance(request.get("tab_id"), str) and bool(request["tab_id"]),
             "capture_browser_identity_missing")
    browser_budget = request.get("browser_timeout_ms")
    _require(isinstance(browser_budget, int) and not isinstance(browser_budget, bool)
             and browser_budget >= 660000, "browser_execution_budget_insufficient")
    browser_budget = cast(int, browser_budget)
    helper_path = _inside(workspace / "scripts/capture_recurring_drawers.mjs", workspace)
    helper_hash = _sha(helper_path)
    _require(request.get("helper_sha256") == helper_hash, "capture_helper_changed")
    receipt, _ = _object_and_sha(receipt_file)
    _require(receipt.get("schema_version") == RECEIPT_SCHEMA, "capture_receipt_schema")
    _require(receipt.get("attempt_id") == attempt_id, "capture_receipt_attempt_mismatch")
    _require(receipt.get("request_sha256") == request_hash, "capture_request_hash_mismatch")
    _require(receipt.get("helper_sha256") == helper_hash, "capture_receipt_helper_mismatch")
    _require(receipt.get("status") == "complete" and receipt.get("terminal") is True,
             "capture_outcome_unresolved_or_failed")
    prepared = _time(request.get("prepared_at_utc"))
    started = _time(receipt.get("started_at_utc"))
    completed = _time(receipt.get("completed_at_utc"))
    _require(prepared <= started <= completed, "capture_receipt_time_order")
    _require((completed - started).total_seconds() <= 660,
             "capture_receipt_execution_budget_exceeded")
    _require(-5 <= (now - completed).total_seconds() <= 900, "capture_receipt_stale_or_future")
    returned = receipt.get("returned")
    _require(isinstance(returned, dict) and returned.get("status") == "complete",
             "capture_return_not_successful")
    returned = cast(dict[str, Any], returned)
    run_id = returned.get("runId")
    _require(isinstance(run_id, str) and re.fullmatch(r"recurring_[0-9]+_[0-9a-f]{8}", run_id) is not None,
             "capture_run_id_invalid")
    run_id = cast(str, run_id)
    staging = workspace / "outputs/runtime/brave_plugin_capture" / run_id
    bundle_path = _inside(returned.get("bundlePath"), staging)
    _require(bundle_path == (staging / "capture_bundle.json").resolve(), "capture_bundle_path_mismatch")
    bundle, bundle_hash = _object_and_sha(bundle_path)
    _require(receipt.get("bundle_sha256") == bundle_hash, "capture_bundle_hash_mismatch")
    _require(bundle.get("schema_version") == "neutralgrid_brave_plugin_capture_bundle_v1"
             and bundle.get("status") == "complete" and bundle.get("source") == "brave_plugin"
             and bundle.get("authenticated") is True, "capture_bundle_contract")
    _require(bundle.get("run_id") == run_id and "capture_scope" not in bundle,
             "capture_run_or_full_roster_mismatch")
    source = urlsplit(str(bundle.get("source_url", "")))
    _require(source.scheme == "https" and source.hostname in {
        "binance.com", "www.binance.com", "binance.bh", "www.binance.bh"
    } and "/trading-bots/futures/grid/" in source.path and not source.username
             and not source.password and not source.query and not source.fragment,
             "capture_page_identity_invalid")
    cycle_start = _time(bundle.get("cycle_started_at_utc"))
    cycle_end = _time(bundle.get("cycle_completed_at_utc"))
    _require(started <= cycle_start <= cycle_end <= completed, "capture_bundle_time_order")
    _require((cycle_end - cycle_start).total_seconds() <= 600, "capture_acquisition_budget_exceeded")
    count = bundle.get("working_row_count")
    _require(isinstance(count, int) and not isinstance(count, bool) and count > 0,
             "capture_roster_count_invalid")
    before, after = bundle.get("roster_before_rows"), bundle.get("roster_after_rows")
    captures = bundle.get("captures")
    _require(isinstance(before, list) and isinstance(after, list) and isinstance(captures, list)
             and len(before) == len(after) == len(captures) == count and before == after,
             "capture_complete_fences_missing_or_changed")
    before = cast(list[dict[str, Any]], before)
    captures = cast(list[dict[str, Any]], captures)
    symbols: list[str] = []
    native_ids: set[str] = set()
    deployment_keys: set[tuple[str, str]] = set()
    raw_paths: set[Path] = set()
    live_date = cycle_start.astimezone(LIMA).date().isoformat()
    for row, capture in zip(before, captures):
        _require(isinstance(row, dict) and isinstance(capture, dict), "capture_row_invalid")
        symbol, created = row.get("symbol"), row.get("created")
        _require(isinstance(symbol, str) and re.fullmatch(r"[A-Z0-9]+USDT", symbol) is not None
                 and isinstance(created, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", created) is not None
                 and row.get("status") == "Working", "capture_working_identity_invalid")
        symbol, created = cast(str, symbol), cast(str, created)
        identity = capture.get("strategy_id")
        _require(isinstance(identity, str) and re.fullmatch(r"[1-9][0-9]*", identity) is not None
                 and identity not in native_ids and (symbol, created) not in deployment_keys,
                 "capture_duplicate_or_invalid_native_identity")
        identity = cast(str, identity)
        _require(capture.get("symbol") == symbol and capture.get("deployment_time_lima") == created
                 and capture.get("working_status") == "Working" and capture.get("capture_status") == "complete",
                 "capture_native_deployment_mismatch")
        captured_at = _time(capture.get("captured_at_utc"))
        _require(cycle_start <= captured_at <= cycle_end and -5 <= (now - captured_at).total_seconds() <= 900,
                 "capture_drawer_stale_future_or_outside_cycle")
        raw_root = workspace / "Live" / live_date / symbol / "drawer_captures" / run_id
        raw_path = _inside(capture.get("raw_text_path"), raw_root)
        _require(raw_path not in raw_paths and _sha(raw_path) == capture.get("raw_text_sha256"),
                 "capture_raw_duplicate_or_hash_mismatch")
        native_ids.add(identity)
        deployment_keys.add((symbol, created))
        raw_paths.add(raw_path)
        symbols.append(symbol)
    _require(symbols == bundle.get("roster_before_symbols") == bundle.get("roster_after_symbols")
             == returned.get("symbols"), "capture_symbol_fence_mismatch")
    return bundle_path


def validate_capture(
    request: dict[str, Any],
    receipt_path: Path,
    *,
    workspace: Path,
    now: datetime,
) -> Path:
    """Reject malformed or inaccessible evidence with a credential-safe code."""
    try:
        return _validate_capture(request, receipt_path, workspace=workspace, now=now)
    except CaptureValidationError:
        raise
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, OverflowError) as exc:
        raise CaptureValidationError("capture_evidence_invalid_or_inaccessible") from exc
