from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from neutralgrid.core.process_identity import ProcessObservation
from scripts import live_verdict_sources as sources


NOW = datetime(2026, 11, 4, 22, 30, tzinfo=timezone.utc)
TARGETS = [("ONUSDT", "415000001"), ("ONUSDT", "415000002")]


def write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def change(path: Path, **updates: Any) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(updates)
    write(path, payload)


def identity(pid: int) -> dict[str, Any]:
    return {"pid": pid, "creation_token": f"birth-{pid}", "executable": "python.exe"}


def control(folder: Path, rows: list[dict[str, Any]]) -> None:
    (folder / "control.jsonl").write_text(
        "".join(json.dumps({"record_type": "control", "schema_version": sources.PRIVATE_CONTROL_SCHEMA_VERSION, **row}) + "\n" for row in rows),
        encoding="utf-8",
    )


@pytest.fixture
def setup_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    verifier = sources.verifier
    monkeypatch.setattr(verifier, "_utc_now", lambda: NOW)
    monkeypatch.setattr(
        verifier, "query_process",
        lambda pid: ProcessObservation(pid, "running", f"birth-{pid}", "python.exe"),
    )
    audit = tmp_path / "outputs" / "audits" / "services"
    live = tmp_path / "Live"
    csv = tmp_path / "outputs" / "audits" / "retained_targets.csv"
    csv.parent.mkdir(parents=True)
    csv.write_text("symbol,strategy_id\nONUSDT,415000001\nONUSDT,415000002\n", encoding="utf-8")
    exact = [{"symbol": symbol, "strategy_id": strategy} for symbol, strategy in TARGETS]
    common = {
        "status": "running", "updated_at_utc": NOW.isoformat(),
        "ingestion_timezone": "America/Lima", "live_date_lima": "2026-11-04",
        "live_root": str(live), "runtime_effect": "observational_only",
    }
    services = {}
    paths: dict[str, list[Path]] = {}
    for offset, name in enumerate(("public", "market", "private")):
        launcher_pid = 102 + offset * 2
        collector_pid = launcher_pid + 1
        services[name] = {
            "pid": launcher_pid, "process_identity": identity(launcher_pid), "running": True,
            "blocked_reason": None, "manifest_path": str(audit / name / "manifest.json"),
            "audit_dir": str(audit / name),
        }
        run_id = f"{name}_run"
        private = name == "private"
        pairs = TARGETS if private else [("ONUSDT", None)]
        directories = {}
        paths[name] = []
        for symbol, strategy in pairs:
            route = Path("private_user_stream") / str(strategy) if private else Path("diff_depth" if name == "public" else "market_stream")
            folder = live / "2026-11-04" / symbol / route / run_id
            paths[name].append(folder)
            key = f"{symbol}:{strategy}" if private else symbol
            directories[key] = str(folder)
            write(folder / "manifest.json", {
                "schema_version": sources.PRIVATE_EVENT_MANIFEST_SCHEMA_VERSION if private else (
                    verifier.PUBLIC_MANIFEST_SCHEMA_VERSION if name == "public" else verifier.MARKET_MANIFEST_SCHEMA_VERSION
                ),
                "status": "running", "updated_at_utc": NOW.isoformat(), "symbol": symbol,
                "strategy_id": strategy, "run_id": run_id, "traffic_class": name,
                "runtime_effect": "observational_only", "current_connection_id": "connection-one",
                "event_completeness": "unknown", "listen_key_present_in_memory": True,
                "last_error": "SENSITIVE historical status=401, code=-2015",
                "service_counters": {"connections": 1, "wire_events": 0, "canonical_records": 0},
                "subscription_acknowledged": True,
                "ws_base": verifier.DEFAULT_PUBLIC_WS_BASE if name == "public" else verifier.DEFAULT_MARKET_WS_BASE,
                "rest_base": sources.DEFAULT_REST_BASE, "collect_agg_trades": name == "market",
                "collect_mark_price_updates": False, "collect_mark_prices": True, "intervals": ["1m", "5m", "15m", "1h"],
            })
            if private:
                control(folder, [{"kind": "connection_established", "connection_id": "connection-one", "at_utc": (NOW - timedelta(minutes=20)).isoformat()}])
        schema = {
            "public": verifier.PUBLIC_MANIFEST_SCHEMA_VERSION,
            "market": verifier.MARKET_MANIFEST_SCHEMA_VERSION,
            "private": verifier.PRIVATE_SERVICE_MANIFEST_SCHEMA_VERSION,
        }[name]
        payload = {
            **common, "schema_version": schema, "service": "public_diff_depth" if name == "public" else name,
            "traffic_class": name, "collector_pid": collector_pid, "process_identity": identity(collector_pid),
            "run_id": run_id, "targets": exact if private else [{"symbol": "ONUSDT", "strategy_id": None}],
            "symbol_strategy_run_dirs" if private else "symbol_run_dirs": directories,
            "symbol_counters": {"ONUSDT": {"public_agg_trades": 0, "public_mark_price_updates": 0}},
            "event_completeness": "unknown", "collect_agg_trades": False,
            "collect_mark_price_updates": False,
            "intervals": ["1m", "5m", "15m", "1h"],
        }
        if private:
            payload.update(ws_route=verifier.DEFAULT_PRIVATE_WS_BASE, lifecycle_ws_url=verifier.DEFAULT_LIFECYCLE_WS_URL)
        else:
            payload["ws_base"] = verifier.DEFAULT_PUBLIC_WS_BASE if name == "public" else verifier.DEFAULT_MARKET_WS_BASE
        write(audit / name / "manifest.json", payload)
    write(audit / "manifest.json", {
        "schema_version": verifier.SUPERVISOR_SCHEMA_VERSION, "status": "running",
        "updated_at_utc": NOW.isoformat(), "supervisor_pid": 101, "process_identity": identity(101),
        "target_csv": str(csv), "target_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
        "targets": exact, "ingestion_date_lima": "2026-11-04", "ingestion_timezone": "America/Lima",
        "live_root": str(live), "runtime_effect": "observational_only", "services": services,
    })
    return {"workspace": tmp_path, "audit": audit, "paths": paths, "csv": csv}


def validate(fixture: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    args = {"workspace": fixture["workspace"], "service_audit_root": fixture["audit"], "targets": TARGETS, "now": NOW}
    args.update(overrides)
    return sources.validate_sources(**args)


def test_retained_csv_and_duplicate_symbol_exact_ids_pass(setup_sources: dict[str, Any]) -> None:
    result = validate(setup_sources, targets=list(reversed(TARGETS)))
    assert result["full_service_verifier_status"] == "PASS"
    assert result["target_count"] == 2 and result["symbol_count"] == 1
    assert result["strict_identity_count"] == 7
    assert result["private_connection"]["status"] == "ACTIVE_AUTHENTICATED_CONNECTION"
    assert result["private_events_attached_to_scanner"] is False
    assert result["training_eligible"] is False
    assert "SENSITIVE" not in json.dumps(result)
    assert "connection-one" not in json.dumps(result)


@pytest.mark.parametrize("state", ["unknown", "exited"])
def test_uncertain_or_exited_identity_blocks(setup_sources: dict[str, Any], monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    monkeypatch.setattr(sources.verifier, "query_process", lambda pid: ProcessObservation(pid, state))
    with pytest.raises(sources.SourceValidationError, match="source_identity_unverified"):
        validate(setup_sources)


def test_reused_pid_blocks(setup_sources: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sources.verifier, "query_process", lambda pid: ProcessObservation(pid, "running", "different-birth", "python.exe"))
    with pytest.raises(sources.SourceValidationError, match="source_identity_unverified"):
        validate(setup_sources)


@pytest.mark.parametrize("offset", [-31, 6])
def test_stale_or_future_heartbeat_blocks(setup_sources: dict[str, Any], offset: int) -> None:
    change(setup_sources["audit"] / "market/manifest.json", updated_at_utc=(NOW + timedelta(seconds=offset)).isoformat())
    with pytest.raises(sources.SourceValidationError, match="source_heartbeat_stale_or_future"):
        validate(setup_sources)


def test_previous_lima_session_blocks(setup_sources: dict[str, Any]) -> None:
    change(setup_sources["audit"] / "manifest.json", ingestion_date_lima="2026-11-03")
    with pytest.raises(sources.SourceValidationError, match="source_session_date_mismatch"):
        validate(setup_sources)


def test_missing_native_target_blocks(setup_sources: dict[str, Any]) -> None:
    with pytest.raises(sources.SourceValidationError, match="source_targets_mismatch"):
        validate(setup_sources, targets=TARGETS[:1])


def test_duplicate_native_target_blocks(setup_sources: dict[str, Any]) -> None:
    with pytest.raises(sources.SourceValidationError, match="source_target_duplicate_identity"):
        validate(setup_sources, targets=[TARGETS[0], TARGETS[0]])


def test_tampered_retained_csv_blocks(setup_sources: dict[str, Any]) -> None:
    with setup_sources["csv"].open("a", encoding="utf-8") as handle:
        handle.write("OTHERUSDT,999999999\n")
    with pytest.raises(sources.SourceValidationError, match="source_target_hash_mismatch"):
        validate(setup_sources)


def test_run_directory_path_escape_blocks(setup_sources: dict[str, Any]) -> None:
    change(setup_sources["audit"] / "market/manifest.json", symbol_run_dirs={"ONUSDT": str(setup_sources["workspace"].parent / "elsewhere")})
    with pytest.raises(sources.SourceValidationError, match="source_path_outside_workspace"):
        validate(setup_sources)


def test_wrong_market_route_blocks_without_emitting_source_text(setup_sources: dict[str, Any]) -> None:
    change(setup_sources["audit"] / "market/manifest.json", ws_base="wss://SENSITIVE.invalid")
    with pytest.raises(sources.SourceValidationError) as caught:
        validate(setup_sources)
    assert str(caught.value) == "full_service_verifier_failed"


def test_matching_connection_end_blocks(setup_sources: dict[str, Any]) -> None:
    folder = setup_sources["paths"]["private"][0]
    with (folder / "control.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"record_type": "control", "schema_version": sources.PRIVATE_CONTROL_SCHEMA_VERSION, "kind": "connection_ended", "connection_id": "connection-one", "at_utc": NOW.isoformat()}) + "\n")
    with pytest.raises(sources.SourceValidationError, match="private_connection_unproven"):
        validate(setup_sources)


def authentication_blocked(fixture: dict[str, Any], *, kind: str = "response_rejected", seconds_old: int = 1) -> None:
    failure = {"method": "userDataStream.start", "failure_kind": kind, "response_status": 401,
               "binance_error_code": -2015, "frame_type": None, "close_code": None}
    for folder in fixture["paths"]["private"]:
        change(folder / "manifest.json", current_connection_id=None, listen_key_present_in_memory=False,
               last_lifecycle_failure=failure, service_counters={"connections": 0, "wire_events": 0, "canonical_records": 0})
        control(folder, [{"kind": "connection_exception", "connection_id": "failed-connection",
                          "at_utc": (NOW - timedelta(seconds=seconds_old)).isoformat(), "lifecycle_failure": failure}])


def test_fresh_structured_401_sole_failure_allows_snapshot_only(setup_sources: dict[str, Any]) -> None:
    authentication_blocked(setup_sources)
    result = validate(setup_sources)
    assert result["status"] == "PASS_SNAPSHOT_L2_SOURCE_READINESS"
    assert result["full_service_verifier_status"] == "FAIL_PRIVATE_AUTHENTICATION_ONLY"
    assert result["private_connection"]["status"] == "BLOCKED_HTTP401_BINANCE_MINUS2015"


@pytest.mark.parametrize("kind", ["non_text_frame", "timeout", "transport_error"])
def test_other_private_failures_block(setup_sources: dict[str, Any], kind: str) -> None:
    authentication_blocked(setup_sources, kind=kind)
    with pytest.raises(sources.SourceValidationError, match="private_connection_unproven"):
        validate(setup_sources)


def test_old_auth_failure_is_not_current_authority(setup_sources: dict[str, Any]) -> None:
    authentication_blocked(setup_sources, seconds_old=31)
    with pytest.raises(sources.SourceValidationError, match="private_connection_unproven"):
        validate(setup_sources)


def test_auth_failure_does_not_hide_market_cross_scope(setup_sources: dict[str, Any]) -> None:
    authentication_blocked(setup_sources)
    change(setup_sources["audit"] / "public/manifest.json", symbol_counters={"ONUSDT": {"public_agg_trades": 1, "public_mark_price_updates": 0}})
    with pytest.raises(sources.SourceValidationError, match="public_market_scope_crossed"):
        validate(setup_sources)


def test_auth_failure_does_not_hide_bad_route(setup_sources: dict[str, Any]) -> None:
    authentication_blocked(setup_sources)
    change(setup_sources["audit"] / "private/manifest.json", lifecycle_ws_url="wss://wrong.invalid")
    with pytest.raises(sources.SourceValidationError, match="full_service_verifier_failed"):
        validate(setup_sources)


def test_partial_control_tail_blocks(setup_sources: dict[str, Any]) -> None:
    path = setup_sources["paths"]["private"][0] / "control.jsonl"
    with path.open("ab") as handle:
        handle.write(b'{"kind":"connection_ended"')
    with pytest.raises(sources.SourceValidationError, match="private_control_incomplete"):
        validate(setup_sources)


def test_changed_connection_during_validation_blocks(setup_sources: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    original = sources.verifier._validate_live_once
    def rotate(**kwargs: Any) -> Any:
        result = original(**kwargs)
        change(setup_sources["paths"]["private"][0] / "manifest.json", current_connection_id="new-connection")
        return result
    monkeypatch.setattr(sources.verifier, "_validate_live_once", rotate)
    with pytest.raises(sources.SourceValidationError, match="source_changed_during_validation"):
        validate(setup_sources)


def test_malformed_json_is_sanitized(setup_sources: dict[str, Any]) -> None:
    (setup_sources["audit"] / "manifest.json").write_text("SENSITIVE malformed", encoding="utf-8")
    with pytest.raises(sources.SourceValidationError) as caught:
        validate(setup_sources)
    assert str(caught.value) == "source_evidence_unreadable_or_invalid"


def test_control_capacity_is_bounded(setup_sources: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sources, "MAX_CONTROL_BYTES", 1)
    with pytest.raises(sources.SourceValidationError, match="private_control_capacity_exceeded"):
        validate(setup_sources)


def test_identity_is_rechecked_after_verifier(setup_sources: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    original = sources.verifier._validate_live_once
    def disappear(**kwargs: Any) -> Any:
        result = original(**kwargs)
        monkeypatch.setattr(sources.verifier, "query_process", lambda pid: ProcessObservation(pid, "unknown"))
        return result
    monkeypatch.setattr(sources.verifier, "_validate_live_once", disappear)
    with pytest.raises(sources.SourceValidationError, match="source_identity_unverified"):
        validate(setup_sources)


def test_target_csv_change_during_validation_blocks(setup_sources: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    original = sources.verifier._validate_live_once
    def mutate(**kwargs: Any) -> Any:
        result = original(**kwargs)
        setup_sources["csv"].write_text("symbol,strategy_id\nONUSDT,415000001\n", encoding="utf-8")
        return result
    monkeypatch.setattr(sources.verifier, "_validate_live_once", mutate)
    with pytest.raises(sources.SourceValidationError, match="source_targets_changed_during_validation"):
        validate(setup_sources)


def test_private_exact_runtime_id_required(setup_sources: dict[str, Any]) -> None:
    change(setup_sources["paths"]["private"][0] / "manifest.json", strategy_id="415000002")
    with pytest.raises(sources.SourceValidationError, match="source_runtime_strategy_mismatch"):
        validate(setup_sources)


def test_market_subscription_required(setup_sources: dict[str, Any]) -> None:
    change(setup_sources["paths"]["market"][0] / "manifest.json", subscription_acknowledged=False)
    with pytest.raises(sources.SourceValidationError, match="market_subscription_unproven"):
        validate(setup_sources)


def test_boolean_counter_is_rejected(setup_sources: dict[str, Any]) -> None:
    change(setup_sources["paths"]["private"][0] / "manifest.json", service_counters={"connections": True, "wire_events": 0, "canonical_records": 0})
    with pytest.raises(sources.SourceValidationError, match="private_counter_invalid"):
        validate(setup_sources)


def test_stopped_sources_cannot_be_historical_authority(setup_sources: dict[str, Any]) -> None:
    change(setup_sources["audit"] / "manifest.json", status="complete")
    with pytest.raises(sources.SourceValidationError, match="source_owner_not_running"):
        validate(setup_sources)


def test_verifier_exception_context_is_suppressed(setup_sources: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import traceback

    def fail(**kwargs: Any) -> Any:
        raise sources.verifier.ServiceVerificationError("SENSITIVE server text")
    monkeypatch.setattr(sources.verifier, "_validate_live_once", fail)
    with pytest.raises(sources.SourceValidationError) as caught:
        validate(setup_sources)
    rendered = "".join(traceback.format_exception(caught.type, caught.value, caught.tb))
    assert "SENSITIVE server text" not in rendered
