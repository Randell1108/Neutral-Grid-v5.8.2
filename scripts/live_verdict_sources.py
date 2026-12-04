"""Read-only, fail-closed source readiness for a fresh observational verdict."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

from neutralgrid.data.private_user_stream import (
    PRIVATE_CONTROL_SCHEMA_VERSION,
    PRIVATE_EVENT_MANIFEST_SCHEMA_VERSION,
)
from scripts.collect_diff_depth import DEFAULT_REST_BASE
from scripts import verify_binance_websocket_services as verifier


HEARTBEAT_MAX_SECONDS = 30.0
FUTURE_TOLERANCE_SECONDS = 5.0
MAX_MANIFEST_BYTES = 2 * 1024 * 1024
MAX_CONTROL_BYTES = 16 * 1024 * 1024
LIMA = ZoneInfo("America/Lima")


class SourceValidationError(RuntimeError):
    """A fixed diagnostic code, with no source/server exception text."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise SourceValidationError(code)


def _json(path: Path) -> dict[str, Any]:
    _require(path.stat().st_size <= MAX_MANIFEST_BYTES, "source_manifest_too_large")
    return verifier._strict_json(path)


def _stamp(value: Any) -> datetime:
    return verifier._parse_utc(value, field="source_time")


def _fresh(payload: Mapping[str, Any], now: datetime) -> None:
    age = (now - _stamp(payload.get("updated_at_utc"))).total_seconds()
    _require(-FUTURE_TOLERANCE_SECONDS <= age <= HEARTBEAT_MAX_SECONDS, "source_heartbeat_stale_or_future")


def _contained(value: Any, root: Path) -> Path:
    _require(isinstance(value, (str, Path)) and bool(str(value)), "source_path_invalid")
    path = Path(value).resolve()
    _require(path.is_relative_to(root.resolve()), "source_path_outside_workspace")
    return path


def _targets(values: list[tuple[str, str]]) -> set[tuple[str, str]]:
    _require(bool(values), "source_targets_empty")
    result: set[tuple[str, str]] = set()
    ids: set[str] = set()
    for symbol, strategy_id in values:
        _require(
            isinstance(symbol, str) and re.fullmatch(r"[A-Z0-9_]+", symbol) is not None
            and isinstance(strategy_id, str) and strategy_id.isascii() and strategy_id.isdecimal(),
            "source_target_invalid",
        )
        _require(strategy_id not in ids, "source_target_duplicate_identity")
        ids.add(strategy_id)
        result.add((symbol, strategy_id))
    return result


def _identity(payload: Mapping[str, Any], pid_field: str) -> None:
    identity = payload.get("process_identity")
    pid = payload.get(pid_field)
    if not isinstance(identity, Mapping) or type(pid) is not int or pid <= 0:
        raise SourceValidationError("source_identity_missing")
    _require(identity.get("pid") == pid, "source_identity_pid_mismatch")
    _require(verifier.matches_identity(verifier.query_process(pid), identity), "source_identity_unverified")


def _controls(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as handle:
        data = handle.read(MAX_CONTROL_BYTES + 1)
    _require(len(data) <= MAX_CONTROL_BYTES, "private_control_capacity_exceeded")
    _require(bool(data) and data.endswith(b"\n"), "private_control_incomplete")

    def reject_constant(_value: str) -> None:
        raise SourceValidationError("private_control_nonfinite")

    rows = [json.loads(line, parse_constant=reject_constant) for line in data.splitlines() if line.strip()]
    _require(all(isinstance(row, dict) for row in rows), "private_control_invalid")
    _require(all(row.get("record_type") == "control" and row.get("schema_version") == PRIVATE_CONTROL_SCHEMA_VERSION for row in rows), "private_control_invalid")
    return rows


def _nonnegative_count(payload: Mapping[str, Any], key: str) -> int:
    value = payload.get(key)
    if type(value) is not int or value < 0:
        raise SourceValidationError("private_counter_invalid")
    return value


def _auth_failure(value: Any) -> bool:
    return isinstance(value, Mapping) and (
        value.get("method") == "userDataStream.start"
        and value.get("failure_kind") == "response_rejected"
        and type(value.get("response_status")) is int
        and value["response_status"] == 401
        and type(value.get("binance_error_code")) is int
        and value["binance_error_code"] == -2015
        and value.get("frame_type") is None
        and value.get("close_code") is None
    )


def _private_connection(runtime: Mapping[str, Any], folder: Path, now: datetime) -> dict[str, Any]:
    _require(runtime.get("event_completeness") == "unknown", "private_completeness_contract_invalid")
    _require(runtime.get("runtime_effect") == "observational_only", "private_runtime_effect_invalid")
    counters = runtime.get("service_counters")
    if not isinstance(counters, Mapping):
        raise SourceValidationError("private_counters_missing")
    counts = {key: _nonnegative_count(counters, key) for key in ("connections", "wire_events", "canonical_records")}
    controls = _controls(folder / "control.jsonl")
    lifecycle = [row for row in controls if row.get("kind") in {"connection_established", "connection_ended", "connection_exception"}]
    _require(bool(lifecycle), "private_connection_unproven")
    times = [_stamp(row.get("at_utc")) for row in lifecycle]
    _require(times == sorted(times), "private_control_time_order_invalid")
    _require(all((now - stamp).total_seconds() >= -FUTURE_TOLERANCE_SECONDS for stamp in times), "private_control_future")
    current = runtime.get("current_connection_id")
    latest = lifecycle[-1]
    if (
        isinstance(current, str) and bool(current)
        and runtime.get("listen_key_present_in_memory") is True
        and latest.get("kind") == "connection_established"
        and latest.get("connection_id") == current
        and counts["connections"] > 0
    ):
        return {
            "status": "ACTIVE_AUTHENTICATED_CONNECTION",
            "connection_identity_sha256": hashlib.sha256(current.encode()).hexdigest(),
            "established_at_utc": times[-1].isoformat(),
            "service_counters": counts,
        }
    # Only structured, current lifecycle evidence can establish this exception.
    # Old free-text authentication errors never substitute for a fresh response.
    if (
        current is None and runtime.get("listen_key_present_in_memory") is False
        and counts["connections"] == 0
        and latest.get("kind") == "connection_exception"
        and _auth_failure(latest.get("lifecycle_failure"))
        and _auth_failure(runtime.get("last_lifecycle_failure"))
        and latest.get("lifecycle_failure") == runtime.get("last_lifecycle_failure")
        and (now - times[-1]).total_seconds() <= HEARTBEAT_MAX_SECONDS
    ):
        return {
            "status": "BLOCKED_HTTP401_BINANCE_MINUS2015",
            "failure_observed_at_utc": times[-1].isoformat(),
            "service_counters": counts,
        }
    raise SourceValidationError("private_connection_unproven")


def _validate_sources(
    *, workspace: Path, service_audit_root: Path, targets: list[tuple[str, str]], now: datetime
) -> dict[str, Any]:
    _require(isinstance(now, datetime) and now.tzinfo is not None, "source_now_timezone_required")
    now = now.astimezone(timezone.utc)
    workspace = workspace.resolve()
    audit = _contained(service_audit_root, workspace / "outputs" / "audits")
    expected = _targets(targets)
    symbols = {symbol for symbol, _strategy_id in expected}
    owner = _json(audit / "manifest.json")
    _require(owner.get("schema_version") == verifier.SUPERVISOR_SCHEMA_VERSION, "source_owner_schema_invalid")
    _require(owner.get("status") == "running", "source_owner_not_running")
    _require(owner.get("runtime_effect") == "observational_only", "source_owner_effect_invalid")
    _fresh(owner, now)
    _identity(owner, "supervisor_pid")
    identity_records: list[tuple[str, Mapping[str, Any], str]] = [("supervisor", owner, "supervisor_pid")]
    date = now.astimezone(LIMA).date().isoformat()
    _require(owner.get("ingestion_date_lima") == date and owner.get("ingestion_timezone") == "America/Lima", "source_session_date_mismatch")
    live_root = workspace / "Live"
    _require(_contained(owner.get("live_root"), workspace) == live_root, "source_live_root_mismatch")
    target_csv = _contained(owner.get("target_csv"), workspace)
    target_bytes = target_csv.read_bytes()
    _require(hashlib.sha256(target_bytes).hexdigest() == owner.get("target_sha256"), "source_target_hash_mismatch")
    configured = [(item.symbol, item.strategy_id) for item in verifier.load_private_targets(target_csv)]
    _require(_targets(configured) == expected and set(verifier._manifest_targets(owner)) == expected, "source_targets_mismatch")
    services = owner.get("services")
    if not isinstance(services, Mapping) or set(services) != {"public", "market", "private"}:
        raise SourceValidationError("source_services_invalid")
    pids = {owner["supervisor_pid"]}
    manifests: dict[str, dict[str, Any]] = {}
    private_rows: list[dict[str, Any]] = []
    fingerprints: dict[Path, tuple[Any, ...]] = {}
    for name in ("public", "market", "private"):
        launcher = services[name]
        _require(isinstance(launcher, Mapping) and launcher.get("running") is True and not launcher.get("blocked_reason"), "source_launcher_not_running")
        _identity(launcher, "pid")
        identity_records.append((f"{name}_launcher", launcher, "pid"))
        _require(_contained(launcher.get("manifest_path"), audit) == audit / name / "manifest.json", "source_launcher_manifest_mismatch")
        _require(_contained(launcher.get("audit_dir"), audit) == audit / name, "source_launcher_directory_mismatch")
        payload = _json(audit / name / "manifest.json")
        manifests[name] = payload
        _require(payload.get("status") == "running", "source_collector_not_running")
        _identity(payload, "collector_pid")
        identity_records.append((f"{name}_collector", payload, "collector_pid"))
        pids.update((launcher["pid"], payload["collector_pid"]))
        _fresh(payload, now)
        _require(payload.get("live_date_lima") == date and payload.get("ingestion_timezone") == "America/Lima", "source_session_date_mismatch")
        _require(_contained(payload.get("live_root"), workspace) == live_root, "source_live_root_mismatch")
        run_id = payload.get("run_id")
        _require(isinstance(run_id, str) and re.fullmatch(r"[A-Za-z0-9_-]+", run_id) is not None, "source_run_identity_invalid")
        private = name == "private"
        expected_targets = expected if private else {(symbol, None) for symbol in symbols}
        actual_targets = verifier._manifest_targets(payload)
        _require(len(actual_targets) == len(expected_targets) and set(actual_targets) == expected_targets, "source_collector_targets_mismatch")
        directories = payload.get("symbol_strategy_run_dirs" if private else "symbol_run_dirs")
        keys = {f"{symbol}:{strategy_id}" for symbol, strategy_id in expected} if private else symbols
        if not isinstance(directories, Mapping) or set(directories) != keys:
            raise SourceValidationError("source_directory_targets_mismatch")
        for key, value in directories.items():
            symbol, strategy_id = key.split(":", 1) if private else (key, None)
            relative = Path("private_user_stream") / str(strategy_id) if private else Path("diff_depth" if name == "public" else "market_stream")
            expected_dir = live_root / date / symbol / relative / run_id
            folder = _contained(value, live_root)
            _require(folder == expected_dir, "source_run_directory_mismatch")
            runtime_path = folder / "manifest.json"
            runtime = _json(runtime_path)
            schema = PRIVATE_EVENT_MANIFEST_SCHEMA_VERSION if private else payload.get("schema_version")
            _require(runtime.get("schema_version") == schema, "source_runtime_schema_mismatch")
            _require(runtime.get("symbol") == symbol and runtime.get("run_id") == run_id, "source_runtime_identity_mismatch")
            _require(runtime.get("status") == "running" and runtime.get("traffic_class") == name, "source_runtime_not_running")
            _fresh(runtime, now)
            fingerprints[runtime_path] = (runtime.get("run_id"), runtime.get("status"), runtime.get("current_connection_id"), runtime.get("listen_key_present_in_memory"))
            if private:
                _require(str(runtime.get("strategy_id")) == strategy_id, "source_runtime_strategy_mismatch")
                private_rows.append(_private_connection(runtime, folder, now))
            elif name == "market":
                _require(runtime.get("subscription_acknowledged") is True, "market_subscription_unproven")
                _require(runtime.get("ws_base") == verifier.DEFAULT_MARKET_WS_BASE, "source_runtime_route_mismatch")
                _require(runtime.get("collect_agg_trades") is True and runtime.get("collect_mark_prices") is True, "market_scope_missing")
                _require(runtime.get("intervals") == payload.get("intervals") and bool(runtime.get("intervals")), "market_interval_configuration_mismatch")
            else:
                _require(runtime.get("ws_base") == verifier.DEFAULT_PUBLIC_WS_BASE and runtime.get("rest_base") == DEFAULT_REST_BASE, "source_runtime_route_mismatch")
                _require(runtime.get("collect_agg_trades") is False and runtime.get("collect_mark_price_updates") is False, "public_market_scope_crossed")
    _require(len(pids) == 7, "source_process_ownership_not_exclusive")
    public = manifests["public"]
    public_counters = public.get("symbol_counters")
    if not isinstance(public_counters, Mapping) or set(public_counters) != symbols:
        raise SourceValidationError("public_counter_targets_mismatch")
    for counters in public_counters.values():
        _require(
            isinstance(counters, Mapping)
            and type(counters.get("public_agg_trades")) is int and counters["public_agg_trades"] == 0
            and type(counters.get("public_mark_price_updates")) is int and counters["public_mark_price_updates"] == 0,
            "public_market_scope_crossed",
        )
    states = {row["status"] for row in private_rows}
    _require(len(states) == 1, "private_connection_state_inconsistent")
    _require(len({json.dumps(row, sort_keys=True) for row in private_rows}) == 1, "private_connection_evidence_inconsistent")
    connection = private_rows[0]
    auth_only = connection["status"] == "BLOCKED_HTTP401_BINANCE_MINUS2015"
    # Use the retained owner's exact CSV path. Membership equality above proves
    # compatibility with a new capture even when its CSV has a different path.
    try:
        checks = verifier._validate_live_once(
            target_csv=target_csv, audit_root=audit, max_age_seconds=HEARTBEAT_MAX_SECONDS,
            allow_nonproduction_endpoints=False,
        )
    except verifier.ServiceVerificationError as exc:
        expected_failure = str(exc).startswith("private collector has not established a user-data connection")
        if not (auth_only and expected_failure):
            raise SourceValidationError("full_service_verifier_failed") from None
        full_service_status = "FAIL_PRIVATE_AUTHENTICATION_ONLY"
    else:
        _require(all(check.status == "PASS" for check in checks), "full_service_verifier_failed")
        _require(not auth_only, "private_connection_verifier_inconsistent")
        full_service_status = "PASS"
    # A collector may rotate while its control receipt is being read. Reject a
    # changed connection/status instead of combining evidence across lifecycles.
    for path, fingerprint in fingerprints.items():
        current = _json(path)
        _require((current.get("run_id"), current.get("status"), current.get("current_connection_id"), current.get("listen_key_present_in_memory")) == fingerprint, "source_changed_during_validation")
    owner_after = _json(audit / "manifest.json")
    for field in ("process_identity", "target_sha256", "target_csv", "status", "services"):
        _require(owner_after.get(field) == owner.get(field), "source_owner_changed_during_validation")
    identities = []
    for role, payload, pid_field in identity_records:
        _identity(payload, pid_field)
        expected_identity = payload["process_identity"]
        identities.append({
            "role": role, "pid": payload[pid_field],
            "creation_token": expected_identity["creation_token"],
            "executable": expected_identity["executable"],
            "strict_identity_matches": True,
        })
    for name, payload in manifests.items():
        current = _json(audit / name / "manifest.json")
        for field in ("process_identity", "collector_pid", "status", "run_id", "targets", "symbol_run_dirs", "symbol_strategy_run_dirs"):
            _require(current.get(field) == payload.get(field), "source_collector_changed_during_validation")
    _require(target_csv.read_bytes() == target_bytes, "source_targets_changed_during_validation")
    return {
        "status": "PASS_SNAPSHOT_L2_SOURCE_READINESS",
        "observed_at_utc": now.isoformat(),
        "full_service_verifier_status": full_service_status,
        "private_connection": connection,
        "private_event_completeness": "unknown",
        "private_event_delivery_verified": False,
        "private_strategy_product_coverage": "unverified",
        "private_events_attached_to_scanner": False,
        "private_event_attachment_status": "PRIVATE EVENTS NOT ATTACHED TO SCANNER",
        "strict_identity_count": 7,
        "strict_identities": identities,
        "run_ids": {name: payload["run_id"] for name, payload in manifests.items()},
        "target_count": len(expected),
        "symbol_count": len(symbols),
        "session_date_lima": date,
        "public_manifest": str(audit / "public" / "manifest.json"),
        "target_csv_sha256": owner["target_sha256"],
        "training_eligible": False,
    }


def validate_sources(
    *, workspace: Path, service_audit_root: Path, targets: list[tuple[str, str]], now: datetime
) -> dict[str, Any]:
    """Validate retained source ownership and safe private health without I/O mutations."""
    try:
        return _validate_sources(workspace=workspace, service_audit_root=service_audit_root, targets=targets, now=now)
    except SourceValidationError:
        raise
    except (OSError, ValueError, TypeError, KeyError, verifier.ServiceVerificationError):
        raise SourceValidationError("source_evidence_unreadable_or_invalid") from None
