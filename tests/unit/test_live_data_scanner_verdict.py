from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import live_data_scanner_verdict as command


NOW = datetime(2026, 11, 4, 22, 30, tzinfo=timezone.utc)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(command, "ROOT", tmp_path)
    monkeypatch.setattr(command, "utc_now", lambda: NOW)
    helper = tmp_path / "scripts/capture_recurring_drawers.mjs"
    helper.parent.mkdir()
    helper.write_text("export async function captureDrawers() {}", encoding="utf-8")
    authority = {"operator_stop_current": False, "fetch_authorized": True,
                 "snapshot_l2_advisory_authorized": True, "all_previous_commands_terminal": True}
    command.write_json(tmp_path / "outputs/runtime/collection_operator_stop.json", authority)
    return tmp_path


def prepare(workspace: Path) -> dict:
    return command.prepare(argparse.Namespace(service_audit_root=workspace / "outputs/audits/services",
                                             browser_id="3", tab_id="123", previous_report_sha256=None,
                                             delivery_reference=None))


def ready_capture(workspace: Path) -> Path:
    prepared = prepare(workspace)
    path = Path(prepared["request_path"])
    command.check_capture(path)
    request = command.read_json(path)
    command.write_json(Path(request["receipt_path"]), {"status": "complete", "attempt_id": request["attempt_id"],
                                                       "completed_at_utc": NOW.isoformat()}, exclusive=True)
    return path


def result() -> dict:
    return {"status": "validated", "as_of_utc": NOW.isoformat(), "training_eligible": False,
            "verdicts": [{"symbol": "ONUSDT", "strategy_id": "1", "verdict": "CONTINUE", "reasons": []},
                         {"symbol": "ONUSDT", "strategy_id": "2", "verdict": "END", "reasons": ["validated_test_reason"]}]}


def test_help_has_no_heavy_dependency_imports():
    import ast
    source = Path(command.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert all(not isinstance(node, ast.ImportFrom) or not (node.module or "").startswith(("scripts", "neutralgrid", "pandas")) for node in imports)


def test_prepare_records_current_helper_and_quarantined_data_class(workspace):
    prepared = prepare(workspace)
    request = command.read_json(Path(prepared["request_path"]))
    assert request["helper_sha256"] == command.sha256(workspace / "scripts/capture_recurring_drawers.mjs")
    assert request["acquisition_budget_ms"] == 600000
    assert request["training_eligible"] is False
    assert request["data_class"] == "live_bot_telemetry"
    assert command.external_reservation_active(workspace)


@pytest.mark.parametrize("field,value", [("operator_stop_current", True), ("fetch_authorized", False),
                                        ("snapshot_l2_advisory_authorized", False), ("all_previous_commands_terminal", False)])
def test_authority_and_unknown_foreground_block_before_request(workspace, field, value):
    path = workspace / "outputs/runtime/collection_operator_stop.json"
    state = command.read_json(path)
    state[field] = value
    command.write_json(path, state)
    with pytest.raises(command.WorkflowError):
        prepare(workspace)
    assert not (command.audit_root() / "manifest.json").exists()


def test_early_wake_preserves_state_without_capture_or_tick(workspace):
    path = workspace / "outputs/runtime/collection_operator_stop.json"
    state = command.read_json(path)
    state["latest_audit_command_terminal_completion_utc"] = (NOW - timedelta(seconds=599)).isoformat()
    command.write_json(path, state)
    before = path.read_bytes()
    with pytest.raises(command.WorkflowError, match="cadence_not_eligible"):
        prepare(workspace)
    assert path.read_bytes() == before
    assert not list((command.audit_root() / "runs").glob("*/request.json"))


def test_exact_cadence_boundary_passes(workspace):
    path = workspace / "outputs/runtime/collection_operator_stop.json"
    state = command.read_json(path)
    state["last_completed_evaluation_completion_utc"] = (NOW - timedelta(seconds=600)).isoformat()
    command.write_json(path, state)
    assert prepare(workspace)["status"] == "prepared"


def test_later_legacy_controller_completion_controls_cadence(workspace):
    command.write_json(command.consumer_root() / "controller/manifest.json",
                       {"status": "complete", "completed_at_utc": (NOW - timedelta(seconds=5)).isoformat()})
    with pytest.raises(command.WorkflowError, match="cadence_not_eligible"):
        prepare(workspace)


@pytest.mark.parametrize("status", ["started", "running"])
def test_unknown_legacy_evaluation_blocks(workspace, status):
    command.write_json(command.consumer_root() / "manifest.json", {"status": status})
    with pytest.raises(command.WorkflowError, match="outcome_unknown"):
        prepare(workspace)


def test_pending_capture_prevents_second_prepare(workspace):
    prepare(workspace)
    with pytest.raises(command.WorkflowError, match="unclosed"):
        prepare(workspace)


def test_check_capture_rechecks_stop_and_is_single_use(workspace):
    path = Path(prepare(workspace)["request_path"])
    assert command.check_capture(path)["status"] == "eligible"
    with pytest.raises(command.WorkflowError, match="already_authorized"):
        command.check_capture(path)


def test_stop_after_prepare_blocks_browser_permission(workspace):
    path = Path(prepare(workspace)["request_path"])
    authority_path = workspace / "outputs/runtime/collection_operator_stop.json"
    authority = command.read_json(authority_path)
    authority["operator_stop_current"] = True
    command.write_json(authority_path, authority)
    with pytest.raises(command.WorkflowError, match="operator_stop"):
        command.check_capture(path)
    assert not (path.parent / "capture_receipt.json").exists()


def test_check_capture_writes_exact_external_authorization(workspace):
    path = Path(prepare(workspace)["request_path"])
    outcome = command.check_capture(path)
    receipt_path = path.parent / "capture_authorization.json"
    receipt = command.read_json(receipt_path)
    request = command.read_json(path)
    assert receipt["schema_version"] == "neutralgrid_live_capture_authorization_v1"
    assert receipt["attempt_id"] == request["attempt_id"]
    assert receipt["request_sha256"] == command.sha256(path)
    assert receipt["helper_sha256"] == request["helper_sha256"]
    assert receipt["operator_state_sha256"] == command.sha256(
        workspace / "outputs/runtime/collection_operator_stop.json"
    )
    assert receipt["eligibility"]["status"] == "eligible"
    assert command.parse_time(receipt["authorized_at_utc"]) == NOW
    assert outcome["capture_authorization_sha256"] == command.sha256(receipt_path)


def test_existing_external_authorization_is_never_replaced(workspace):
    path = Path(prepare(workspace)["request_path"])
    receipt_path = path.parent / "capture_authorization.json"
    receipt_path.write_text('{"existing":true}', encoding="utf-8")
    with pytest.raises(command.WorkflowError, match="authorization_already_exists"):
        command.check_capture(path)
    assert receipt_path.read_text(encoding="utf-8") == '{"existing":true}'
    assert command.status()["status"] == "awaiting_capture"


def test_request_tamper_is_rejected(workspace):
    path = Path(prepare(workspace)["request_path"])
    request = command.read_json(path)
    request["helper_sha256"] = "0" * 64
    command.write_json(path, request)
    with pytest.raises(command.WorkflowError, match="reservation_mismatch"):
        command.check_capture(path)


def test_helper_change_after_prepare_blocks_capture(workspace):
    path = Path(prepare(workspace)["request_path"])
    (workspace / "scripts/capture_recurring_drawers.mjs").write_text("changed", encoding="utf-8")
    with pytest.raises(command.WorkflowError, match="helper_changed"):
        command.check_capture(path)


def test_success_keeps_duplicate_symbols_separate_and_requires_delivery(workspace, monkeypatch):
    path = ready_capture(workspace)
    monkeypatch.setattr(command, "_pipeline", lambda *a: result())
    published = command.run(path)
    assert len(published["verdicts"]) == 2
    assert published["report_delivery"] == "acknowledgment_required"
    assert command.status()["status"] == "report_pending"
    assert command.status()["verdicts"] == []
    with pytest.raises(command.WorkflowError):
        prepare(workspace)
    assert command.acknowledge(path, published["report_sha256"], "chat-message-123")["status"] == "closed"
    assert not command.external_reservation_active(workspace)
    with pytest.raises(command.WorkflowError):
        command.run(path)


@pytest.mark.parametrize("error", [OSError("secret-server-text"), ValueError("signed-url-secret"), RuntimeError("listen-key-secret")])
def test_failures_are_terminal_reported_and_never_replayed(workspace, monkeypatch, error):
    path = ready_capture(workspace)
    calls = []
    def fail(*args):
        calls.append(1)
        raise error
    monkeypatch.setattr(command, "_pipeline", fail)
    published = command.run(path)
    assert published["status"] == "blocked"
    assert published["verdicts"] == []
    assert "secret" not in json.dumps(published)
    with pytest.raises(command.WorkflowError):
        command.run(path)
    assert calls == [1]


def test_interrupt_keeps_unknown_state_and_prevents_acknowledgment(workspace, monkeypatch):
    path = ready_capture(workspace)
    def interrupted(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(command, "_pipeline", interrupted)
    with pytest.raises(command.WorkflowError, match="interrupted"):
        command.run(path)
    assert command.status()["status"] == "uncertain"
    with pytest.raises(command.WorkflowError):
        command.acknowledge(path, "0" * 64, "chat")
    with pytest.raises(command.WorkflowError):
        command.close_without_evaluation(path)


def test_disk_failure_during_report_does_not_close_reservation(workspace, monkeypatch):
    path = ready_capture(workspace)
    monkeypatch.setattr(command, "_pipeline", lambda *a: result())
    original = command.write_json
    def fail_result(target, value, **kwargs):
        if target.name == "result.json":
            raise OSError("disk-full")
        original(target, value, **kwargs)
    monkeypatch.setattr(command, "write_json", fail_result)
    with pytest.raises(OSError):
        command.run(path)
    assert command.status()["status"] == "processing"
    assert command.external_reservation_active(workspace)


def test_unknown_capture_cannot_be_closed_or_consumed(workspace):
    path = Path(prepare(workspace)["request_path"])
    command.check_capture(path)
    request = command.read_json(path)
    command.write_json(Path(request["receipt_path"]), {"status": "started", "attempt_id": request["attempt_id"]})
    with pytest.raises(command.WorkflowError, match="unknown"):
        command.run(path)
    with pytest.raises(command.WorkflowError, match="unknown"):
        command.close_without_evaluation(path)


def test_cancelled_prepare_gets_report_then_ack(workspace):
    path = Path(prepare(workspace)["request_path"])
    published = command.close_without_evaluation(path)
    assert published["status"] == "blocked"
    with pytest.raises(command.WorkflowError, match="hash_mismatch"):
        command.acknowledge(path, "0" * 64, "chat")
    command.acknowledge(path, published["report_sha256"], "chat")
    assert command.status()["status"] == "closed"


def test_malformed_json_and_nonfinite_are_rejected(workspace):
    path = workspace / "bad.json"
    for content in ('{"x":1,"x":2}', '{"x":NaN}', '[]'):
        path.write_text(content, encoding="utf-8")
        with pytest.raises(command.WorkflowError):
            command.read_json(path)


def test_controller_lock_is_never_deleted_by_failed_prepare(workspace):
    path = command.consumer_root() / "controller/controller.lock"
    path.parent.mkdir(parents=True)
    path.write_text("unknown owner", encoding="utf-8")
    with pytest.raises(command.WorkflowError, match="terminal_review"):
        prepare(workspace)
    assert path.read_text(encoding="utf-8") == "unknown owner"


def test_same_process_exclusion(workspace):
    with command.workflow_guard():
        with pytest.raises(command.WorkflowError, match="already_running"):
            prepare(workspace)


def test_safe_main_error_excludes_exception_text(workspace, monkeypatch, capsys):
    monkeypatch.setattr(command, "status", lambda: (_ for _ in ()).throw(ValueError("SECRET")))
    assert command.main(["status"]) == 2
    assert "SECRET" not in capsys.readouterr().out


def test_hidden_started_claim_blocks_even_with_complete_latest(workspace):
    old = NOW - timedelta(seconds=900)
    command.write_json(command.consumer_root() / "manifest.json", {"status": "complete", "completed_at_utc": old.isoformat()})
    command.write_json(command.consumer_root() / "receipts/hidden.json", {"status": "started"})
    with pytest.raises(command.WorkflowError, match="unresolved_claimed"):
        prepare(workspace)


def test_terminal_false_capture_cannot_be_closed(workspace):
    path = Path(prepare(workspace)["request_path"])
    command.check_capture(path)
    request, state = command.load_request(path)
    command.write_json(Path(request["receipt_path"]), {
        "schema_version": "neutralgrid_live_verdict_capture_receipt_v1", "attempt_id": request["attempt_id"],
        "request_sha256": state["request_sha256"], "helper_sha256": request["helper_sha256"],
        "status": "blocked", "terminal": False, "started_at_utc": NOW.isoformat(), "completed_at_utc": NOW.isoformat()})
    with pytest.raises(command.WorkflowError, match="outcome_unknown"):
        command.close_without_evaluation(path)


def test_legacy_status_blocks_while_new_report_is_pending(workspace, monkeypatch, capsys):
    from scripts import run_drawer_verdict_cycle as legacy
    prepare(workspace)
    monkeypatch.setattr(legacy, "ROOT", workspace)
    monkeypatch.setattr(legacy, "health", lambda *a: pytest.fail("unvalidated legacy health must not publish"))
    assert legacy.main(["--status", "--audit-dir", str(command.consumer_root())]) == 2
    assert json.loads(capsys.readouterr().out)["verdicts"] == []


def test_known_browser_blocker_overrides_old_terminal_flag(workspace):
    path = workspace / "outputs/runtime/collection_operator_stop.json"
    state = command.read_json(path)
    state["acquisition_blocked_by_uncertain_browser_attempt"] = {"blocked": True}
    command.write_json(path, state)
    with pytest.raises(command.WorkflowError, match="unresolved_acquisition"):
        prepare(workspace)
