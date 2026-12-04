"""Guarded Brave capture handoff and single-consumption advisory pipeline.

Prepare a request, await captureForVerdict in the authenticated browser runtime,
then deliver and acknowledge the generated report. Imports for evaluation are
lazy so help, status, eligibility and report acknowledgment stay lightweight.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import re
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

ROOT = Path(__file__).resolve().parent
SCHEMA = "neutralgrid_live_verdict_request_v1"
STATE_SCHEMA = "neutralgrid_live_verdict_state_v1"
SPACING_SECONDS = 600
logger = logging.getLogger(__name__)


class WorkflowError(RuntimeError):
    """Fixed, credential-safe failure code at the command boundary."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def audit_root() -> Path:
    return ROOT / "outputs/audits/live_data_scanner_verdict"


def consumer_root() -> Path:
    return ROOT / "outputs/audits/recurring_drawer_verdict"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_time(value: Any) -> datetime:
    if not isinstance(value, str):
        raise WorkflowError("timestamp_missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise WorkflowError("timestamp_invalid") from exc
    if parsed.tzinfo is None:
        raise WorkflowError("timestamp_timezone_missing")
    return parsed.astimezone(timezone.utc)


def contained(value: str | Path, directory: Path, *, exists: bool = True) -> Path:
    path = Path(value).resolve()
    if not path.is_relative_to(directory.resolve()) or (exists and not path.is_file()):
        raise WorkflowError("path_outside_contract_or_missing")
    return path


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise WorkflowError("duplicate_json_key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise WorkflowError("nonfinite_json")


def read_json(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8-sig"),
                        object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(result, dict):
        raise WorkflowError("json_object_required")
    return result


def write_json(path: Path, value: dict[str, Any], *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if exclusive:
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        return
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextlib.contextmanager
def file_guard(path: Path) -> Iterator[None]:
    """OS-owned exclusion, using the legacy consumer's same byte lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise WorkflowError("operation_already_running") from exc
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise WorkflowError("operation_already_running") from exc
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def workflow_guard() -> Iterator[None]:
    with file_guard(audit_root() / "operation.guard"):
        with file_guard(consumer_root() / "consumer.guard"):
            yield


@contextlib.contextmanager
def reserve_controller() -> Iterator[None]:
    """Reserve the existing controller namespace without deleting stale locks."""
    path = consumer_root() / "controller/controller.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise WorkflowError("controller_lock_requires_terminal_review") from exc
    try:
        os.write(descriptor, f"{os.getpid()}\n{utc_now().isoformat()}\n".encode("ascii"))
        yield
    finally:
        os.close(descriptor)
        path.unlink(missing_ok=True)


def external_reservation_active(workspace: Path) -> bool:
    """Legacy entry points honor a new command's pending capture/report."""
    path = workspace / "outputs/audits/live_data_scanner_verdict/manifest.json"
    if not path.exists():
        return False
    try:
        state = read_json(path)
        return state.get("schema_version") != STATE_SCHEMA or state.get("phase") != "closed"
    except (OSError, ValueError, WorkflowError):
        return True


def operator_authority() -> dict[str, Any]:
    state = read_json(ROOT / "outputs/runtime/collection_operator_stop.json")
    if (state.get("operator_stop_current") is not False
            or state.get("fetch_authorized") is not True
            or state.get("snapshot_l2_advisory_authorized") is not True):
        raise WorkflowError("operator_stop_or_missing_authority")
    for field in ("acquisition_blocked_by_uncertain_browser_attempt", "acquisition_blocked_by_required_source_failure"):
        blocker = state.get(field)
        if isinstance(blocker, dict) and blocker.get("blocked") is True:
            raise WorkflowError("operator_recorded_unresolved_acquisition_blocker")
    return state


def eligibility(*, now: datetime, current_request: Path | None = None,
                own_consumer: bool = False) -> dict[str, Any]:
    """Read only, bounded to current state and its exact referenced last audit."""
    operator = operator_authority()
    if operator.get("all_previous_commands_terminal") is not True:
        raise WorkflowError("prior_foreground_terminal_proof_missing")
    boundaries: list[datetime] = []
    for key, value in operator.items():
        if value and ("completion" in key or "terminal" in key) and key.endswith("_utc"):
            boundaries.append(parse_time(value))
    manifest = audit_root() / "manifest.json"
    if manifest.exists():
        state = read_json(manifest)
        if state.get("schema_version") != STATE_SCHEMA:
            raise WorkflowError("workflow_state_schema_invalid")
        if state.get("phase") != "closed":
            active = contained(state["request_path"], audit_root())
            if current_request is None or active != current_request.resolve():
                raise WorkflowError("prior_operation_or_report_unclosed")
        if state.get("terminal_at_utc"):
            boundaries.append(parse_time(state["terminal_at_utc"]))
        launch = contained(state["request_path"], audit_root()).parent / "consumer_launch_receipt.json"
        if launch.exists() and not own_consumer:
            child = read_json(launch)
            if child.get("terminal") is not True:
                raise WorkflowError("consumer_foreground_outcome_unknown")
            boundaries.append(parse_time(child.get("completed_at_utc")))
    # The legacy wrapper's latest receipt and controller manifest are authoritative
    # even if an operator-state update was interrupted after evaluation.
    for path in (consumer_root() / "manifest.json", consumer_root() / "controller/manifest.json"):
        if path.exists():
            data = read_json(path)
            if data.get("status") in {"started", "running"}:
                raise WorkflowError("prior_evaluation_outcome_unknown")
            if data.get("completed_at_utc"):
                boundaries.append(parse_time(data["completed_at_utc"]))
    # Read receipt metadata only. An interrupted claim must not disappear merely
    # because a later manifest replaced the latest-status pointer.
    for path in (consumer_root() / "receipts").glob("*.json"):
        receipt = read_json(path)
        if receipt.get("status") not in {"complete", "blocked"}:
            raise WorkflowError("unresolved_claimed_evaluation")
        boundaries.append(parse_time(receipt.get("completed_at_utc")))
    previous = operator.get("last_cycle_audit")
    if previous:
        previous_dir = Path(previous).resolve()
        if not previous_dir.is_relative_to((ROOT / "outputs/audits").resolve()) or not previous_dir.is_dir():
            raise WorkflowError("previous_audit_path_invalid")
        # Only this explicitly referenced audit is inspected. No historical scan.
        for path in previous_dir.glob("*.json"):
            data = read_json(path)
            if path.name in {"capture_attempt_receipt.json", "scanner_receipt.json", "ingestion.json", "startup_launcher.json"} and data.get("status") in {"started", "running"}:
                raise WorkflowError("prior_command_outcome_unknown")
            for key in ("completed_at_utc", "terminal_observed_at_utc", "command_completed_at_utc"):
                if data.get(key):
                    boundaries.append(parse_time(data[key]))
    if any(boundary > now + timedelta(seconds=5) for boundary in boundaries):
        raise WorkflowError("completion_boundary_in_future")
    boundary = max(boundaries) if boundaries else None
    eligible_at = boundary + timedelta(seconds=SPACING_SECONDS) if boundary else now
    if now < eligible_at:
        raise WorkflowError("cadence_not_eligible")
    return {"status": "eligible", "checked_at_utc": now.isoformat(),
            "completion_boundary_utc": boundary.isoformat() if boundary else None,
            "eligible_at_utc": eligible_at.isoformat()}


def load_request(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    path = contained(path, audit_root() / "runs")
    state = read_json(audit_root() / "manifest.json")
    if (state.get("schema_version") != STATE_SCHEMA
            or contained(state["request_path"], audit_root()) != path
            or state.get("request_sha256") != sha256(path)):
        raise WorkflowError("request_reservation_mismatch")
    request = read_json(path)
    attempt = request.get("attempt_id")
    if (request.get("schema_version") != SCHEMA or not isinstance(attempt, str)
            or re.fullmatch(r"[a-f0-9]{32}", attempt) is None
            or path != audit_root().resolve() / "runs" / attempt / "request.json"
            or request.get("workspace_root") != str(ROOT.resolve())):
        raise WorkflowError("request_identity_invalid")
    return request, state


def save_state(state: dict[str, Any]) -> None:
    run_dir = contained(state["request_path"], audit_root()).parent
    write_json(run_dir / "state.json", state)
    write_json(audit_root() / "manifest.json", state)


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    with workflow_guard(), reserve_controller():
        eligible = eligibility(now=utc_now())
        existing = audit_root() / "manifest.json"
        if not existing.exists():
            operator = operator_authority()
            previous = operator.get("last_cycle_audit")
            if previous:
                report = contained(Path(previous) / "report.md", ROOT / "outputs/audits")
                if args.previous_report_sha256 != sha256(report) or not args.delivery_reference:
                    raise WorkflowError("previous_chat_report_acknowledgment_required")
                if operator.get("previous_report_delivered_in_chat") is not True:
                    raise WorkflowError("previous_report_delivery_unverified")
                # The first handoff requires the exact legacy evaluation/archive
                # closure. A legacy failed/uncertain operation requires review.
                previous_dir = report.parent
                capture = read_json(previous_dir / "capture_attempt_receipt.json")
                evaluation = read_json(previous_dir / "scanner_receipt.json")
                proof = read_json(previous_dir / "immutable_registry_proof.json")
                archive = contained(proof["immutable_copy"], previous_dir)
                if (capture.get("status") != "complete" or evaluation.get("exit_code") != 0
                        or evaluation.get("result", {}).get("status") != "complete"
                        or sha256(archive) != proof.get("sha256")):
                    raise WorkflowError("previous_evaluation_archive_unclosed")
        else:
            if read_json(existing).get("phase") != "closed":
                raise WorkflowError("prior_report_not_acknowledged")
        service_root = args.service_audit_root.resolve()
        if not service_root.is_relative_to((ROOT / "outputs/audits").resolve()):
            raise WorkflowError("service_audit_root_outside_workspace_outputs")
        for value in (args.browser_id, args.tab_id):
            if re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value) is None:
                raise WorkflowError("browser_metadata_invalid")
        helper = ROOT / "scripts/capture_recurring_drawers.mjs"
        attempt = uuid.uuid4().hex
        run_dir = audit_root() / "runs" / attempt
        request_path = run_dir / "request.json"
        request = {
            "schema_version": SCHEMA, "attempt_id": attempt,
            "prepared_at_utc": utc_now().isoformat(), "workspace_root": str(ROOT.resolve()),
            "receipt_path": str(run_dir / "capture_receipt.json"),
            "helper_sha256": sha256(helper), "acquisition_budget_ms": 600000,
            "browser_timeout_ms": 1200000,
            "python_executable": str(ROOT / ".venv/Scripts/python.exe"),
            "service_audit_root": str(service_root),
            "browser_family": "brave", "browser_id": args.browser_id, "tab_id": args.tab_id,
            "browser_identity_basis": "caller_verified_documented_inventory",
            "data_class": "live_bot_telemetry", "training_eligible": False,
            "observational_only": True,
        }
        write_json(request_path, request, exclusive=True)
        state = {"schema_version": STATE_SCHEMA, "phase": "awaiting_capture",
                 "request_path": str(request_path), "request_sha256": sha256(request_path),
                 "attempt_id": attempt, "eligibility": eligible,
                 "prior_report_delivery_reference": args.delivery_reference,
                 "training_eligible": False}
        save_state(state)
        return {"status": "prepared", "request_path": str(request_path),
                "request_sha256": state["request_sha256"], "browser_timeout_ms": 1200000,
                "capture_module": str(ROOT / "scripts/capture_live_verdict.mjs"),
                "next_action": "await captureForVerdict(claimedBraveTab, {requestPath})"}


def check_capture(path: Path) -> dict[str, Any]:
    with workflow_guard():
        request, state = load_request(path)
        if state["phase"] != "awaiting_capture":
            raise WorkflowError("capture_already_authorized_or_attempted")
        eligible = eligibility(now=utc_now(), current_request=path)
        if Path(request["receipt_path"]).exists():
            raise WorkflowError("capture_receipt_already_exists")
        authorization_path = path.resolve().parent / "capture_authorization.json"
        if authorization_path.exists():
            raise WorkflowError("capture_authorization_already_exists")
        if request["helper_sha256"] != sha256(ROOT / "scripts/capture_recurring_drawers.mjs"):
            raise WorkflowError("capture_helper_changed")
        state.update(phase="capture_authorized", capture_authorized_at_utc=utc_now().isoformat())
        save_state(state)
        # A browser runtime may read/write evidence but lack permission to launch
        # the checkout interpreter. Preserve this real gate result for its exact,
        # single-use browser handoff; never fabricate child-process success.
        write_json(authorization_path, {
            "schema_version": "neutralgrid_live_capture_authorization_v1",
            "attempt_id": request["attempt_id"], "request_sha256": state["request_sha256"],
            "helper_sha256": request["helper_sha256"],
            "authorized_at_utc": state["capture_authorized_at_utc"],
            "operator_state_sha256": sha256(ROOT / "outputs/runtime/collection_operator_stop.json"),
            "eligibility": eligible,
        }, exclusive=True)
        return {**eligible, "capture_authorization_path": str(authorization_path),
                "capture_authorization_sha256": sha256(authorization_path)}


@contextlib.contextmanager
def quiet_dependencies() -> Iterator[None]:
    """Only this command's allowlisted result crosses the console boundary."""
    previous = logging.root.manager.disable
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            logging.disable(logging.CRITICAL)
            try:
                yield
            finally:
                logging.disable(previous)


def _pipeline(request: dict[str, Any], run_dir: Path, state: dict[str, Any]) -> dict[str, Any]:
    from scripts import ingest_brave_plugin_telemetry_cycle as ingestion
    from scripts import run_drawer_verdict_cycle as consumer
    from scripts import run_live_telemetry_controller as controller
    from scripts.live_verdict_capture import validate_capture
    from scripts.live_verdict_evidence import validate_evaluation
    from scripts.live_verdict_sources import validate_sources

    timings: dict[str, float] = {}

    @contextlib.contextmanager
    def stage(name: str) -> Iterator[None]:
        state["stage"] = name
        save_state(state)
        start = time.monotonic()
        try:
            yield
        finally:
            timings[name] = round(time.monotonic() - start, 6)
            state["timings_seconds"] = timings.copy()
            save_state(state)

    with stage("validate_capture"):
        bundle_path = validate_capture(request, Path(request["receipt_path"]), workspace=ROOT, now=utc_now())
        capture_receipt_hash = sha256(Path(request["receipt_path"]))
        bundle = read_json(bundle_path)
        targets = [(row["symbol"], str(row["strategy_id"])) for row in bundle["captures"]]
    # Qualify current sources before canonical persistence. A roster mismatch
    # gets a blocked report for supported owner reconciliation, with no restart.
    with stage("sources_before"):
        before = validate_sources(workspace=ROOT, service_audit_root=Path(request["service_audit_root"]),
                                  targets=targets, now=utc_now())
        write_json(run_dir / "sources_before.json", before, exclusive=True)
        if (before["private_connection"]["status"] == "BLOCKED_HTTP401_BINANCE_MINUS2015"
                and operator_authority().get("private_authentication_only_advisory_exception_authorized") is not True):
            raise WorkflowError("private_authentication_exception_not_authorized")
    with stage("ingest_once"):
        write_json(run_dir / "ingestion_started.json", {"status": "started", "bundle_sha256": sha256(bundle_path)}, exclusive=True)
        cycle_path = ingestion.ingest_capture_bundle(bundle_path, workspace_root=ROOT, live_root=ROOT / "Live",
                                                     audit_dir=ROOT / "outputs/audits/brave_plugin_telemetry")
        state["cycle_manifest"] = str(cycle_path)
        write_json(run_dir / "ingestion_complete.json", {"status": "complete", "cycle_manifest": str(cycle_path),
                                                       "sha256": sha256(cycle_path)}, exclusive=True)
        if sha256(Path(request["receipt_path"])) != capture_receipt_hash:
            raise WorkflowError("capture_receipt_changed_during_ingestion")
        validate_capture(request, Path(request["receipt_path"]), workspace=ROOT, now=utc_now())
    with stage("evaluate_once"):
        eligibility(now=utc_now(), current_request=Path(state["request_path"]), own_consumer=True)
        args = consumer.parse_args(["--cycle-manifest", str(cycle_path), "--diff-depth-manifest",
                                   str(Path(request["service_audit_root"]) / "public/manifest.json"),
                                   "--audit-dir", str(consumer_root()), "--live-root", str(ROOT / "Live")])
        state["evaluation_attempted"] = True
        save_state(state)
        receipt = consumer.consume(args)
        state["evaluation_completed_at_utc"] = utc_now().isoformat()
        # Save the exact returned object, even when it is blocked or duplicated.
        write_json(run_dir / "evaluation_receipt.json", receipt, exclusive=True)
        if receipt.get("status") != "complete":
            raise WorkflowError("evaluation_blocked_or_already_claimed")
    with stage("archive_and_independent_validation"):
        evidence = validate_evaluation(receipt, workspace=ROOT, consumer_audit=consumer_root(), output_dir=run_dir)
        write_json(run_dir / "validation.json", evidence, exclusive=True)
    with stage("sources_final"):
        final_sources = validate_sources(workspace=ROOT, service_audit_root=Path(request["service_audit_root"]),
                                        targets=targets, now=utc_now())
        write_json(run_dir / "sources_final.json", final_sources, exclusive=True)
        for key in ("strict_identities", "run_ids", "target_csv_sha256", "session_date_lima"):
            if before.get(key) != final_sources.get(key):
                raise WorkflowError("source_ownership_changed_during_cycle")
        for key in ("status", "connection_identity_sha256"):
            if before["private_connection"].get(key) != final_sources["private_connection"].get(key):
                raise WorkflowError("private_connection_changed_during_cycle")
        if (final_sources["private_connection"]["status"] == "BLOCKED_HTTP401_BINANCE_MINUS2015"
                and operator_authority().get("private_authentication_only_advisory_exception_authorized") is not True):
            raise WorkflowError("private_authentication_exception_not_authorized")
    cycle = controller.load_complete_cycle(cycle_path, allowed_live_root=ROOT / "Live")
    operator_authority()
    as_of = utc_now()
    controller.validate_cycle_freshness(cycle, now=as_of, max_age_seconds=900)
    health = consumer.health(consumer_root(), now=as_of)
    if (health.get("status") != "current" or health.get("receipt_capture_key") != receipt.get("capture_key")
            or health.get("verdicts") != receipt.get("verdicts")):
        raise WorkflowError("final_status_not_current_or_identity_mismatch")
    return {"status": "validated", "as_of_utc": as_of.isoformat(),
            "capture_key": receipt["capture_key"], "verdicts": receipt["verdicts"],
            "oldest_source_age_seconds": health["oldest_capture_age_seconds"],
            "timings_seconds": timings, "source_validation": final_sources,
            "independent_validation": evidence, "cycle_manifest": str(cycle_path),
            "private_events": "PRIVATE EVENTS NOT ATTACHED TO SCANNER",
            "training_eligible": False, "data_class": "live_bot_telemetry",
            "training_readiness": "not_admitted_active_telemetry",
            "forecast_coverage": "not_requested_by_this_command",
            "exchange_tick_order_entry_validation": "not_performed",
            "observational_only": True}


def publish_report(result: dict[str, Any], run_dir: Path, state: dict[str, Any]) -> dict[str, Any]:
    result["attempt_id"] = state["attempt_id"]
    result["completed_at_utc"] = utc_now().isoformat()
    result_path = run_dir / "result.json"
    write_json(result_path, result, exclusive=True)
    lines = ["Live data scanner advisory report", "", f"Status {result['status']}",
             f"As of UTC {result.get('as_of_utc', result['completed_at_utc'])}", ""]
    if "oldest_source_age_seconds" in result:
        lines.extend([f"Oldest drawer source age {result['oldest_source_age_seconds']:.3f} seconds", ""])
    if "source_validation" in result:
        sources = result["source_validation"]
        lines.extend(["Full-service verifier " + sources["full_service_verifier_status"],
                      "Private connection " + sources["private_connection"]["status"], ""])
    for row in result.get("verdicts", []):
        lines.append(f"{row['symbol']} / {row['strategy_id']} — {row['verdict']}")
        lines.append("Reasons " + "; ".join(row.get("reasons", [])))
        if row.get("suggested_grid_lower") is not None:
            lines.append(f"Model-policy bounds {row['suggested_grid_lower']}–{row['suggested_grid_upper']}")
        lines.append("")
    if result.get("error_code"):
        lines.append("Blocked stage " + result.get("failed_stage", "unknown"))
        lines.append("Error code " + result["error_code"])
    lines.extend(["PRIVATE EVENTS NOT ATTACHED TO SCANNER", "training_eligible=false",
                  "Exchange tick and order-entry validation unavailable.",
                  "Event-complete lifetime history and training admission unverified.",
                  "Advisories authorize no trading action.", "",
                  "Exact validation and timing evidence", str(result_path), ""])
    report = run_dir / "report.md"
    with report.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
        stream.flush()
        os.fsync(stream.fileno())
    state.update(phase="report_pending", result_status=result["status"], report_path=str(report),
                 report_sha256=sha256(report), result_sha256=sha256(result_path),
                 terminal_at_utc=utc_now().isoformat())
    save_state(state)
    summary_keys = ("status", "as_of_utc", "completed_at_utc", "attempt_id", "verdicts",
                    "oldest_source_age_seconds", "timings_seconds", "error_code", "failed_stage",
                    "failure_class", "training_eligible", "private_events", "observational_only")
    return {**{key: result[key] for key in summary_keys if key in result},
            "report_path": str(report), "report_sha256": state["report_sha256"],
            "result_path": str(result_path), "report_delivery": "acknowledgment_required"}


def run(path: Path) -> dict[str, Any]:
    with workflow_guard():
        request, state = load_request(path)
        if state["phase"] != "capture_authorized":
            raise WorkflowError("operation_already_attempted_or_capture_unapproved")
        receipt_path = contained(request["receipt_path"], path.resolve().parent)
        capture = read_json(receipt_path)
        if capture.get("status") == "started":
            raise WorkflowError("capture_outcome_unknown")
        # The companion's child is this foreground command. Its started receipt
        # is expected until this process exits, and is checked at acknowledgment.
        eligibility(now=utc_now(), current_request=path, own_consumer=True)
        state.update(phase="processing", processing_started_at_utc=utc_now().isoformat())
        save_state(state)
        descriptor: int | None = None
        lock_path = consumer_root() / "controller/controller.lock"
        try:
            with quiet_dependencies():
                from scripts import run_live_telemetry_controller as controller
                descriptor = controller._acquire_lock(lock_path)
                result = _pipeline(request, path.resolve().parent, state)
            return publish_report(result, path.resolve().parent, state)
        except (KeyboardInterrupt, SystemExit):
            if descriptor is not None:
                invalidate_publication(state)
            state.update(phase="uncertain", error_code="interrupted_outcome_requires_review")
            save_state(state)
            raise WorkflowError("interrupted_outcome_requires_review") from None
        except Exception as exc:
            if descriptor is not None:
                invalidate_publication(state)
            trusted = type(exc).__module__ in {
                "scripts.live_verdict_capture", "scripts.live_verdict_sources", "scripts.live_verdict_evidence"}
            code = str(exc) if isinstance(exc, WorkflowError) or (trusted and re.fullmatch(r"[A-Za-z0-9_]{1,160}", str(exc))) else "stage_failed"
            result = {"status": "blocked", "error_code": code, "failed_stage": state.get("stage", "lock"),
                      "failure_class": type(exc).__name__, "verdicts": [], "training_eligible": False,
                      "timings_seconds": state.get("timings_seconds", {}), "observational_only": True}
            # Report persistence failure must leave a durable unresolved phase.
            return publish_report(result, path.resolve().parent, state)
        finally:
            if descriptor is not None:
                os.close(descriptor)
                lock_path.unlink(missing_ok=True)


def invalidate_publication(state: dict[str, Any]) -> None:
    """Clear only the mutable publication pointer, preserving every claim."""
    if state.get("cycle_manifest"):
        if state.get("evaluation_attempted"):
            from scripts.live_verdict_evidence import archive_failed_evaluation
            proof = archive_failed_evaluation(Path(state["cycle_manifest"]), workspace=ROOT,
                                              consumer_audit=consumer_root(),
                                              output_dir=Path(state["request_path"]).parent)
            write_json(Path(state["request_path"]).parent / "failed_evaluation_archive.json", proof, exclusive=True)
        retire_unconsumed_cycle(Path(state["cycle_manifest"]))
    write_json(consumer_root() / "manifest.json", {
        "schema_version": "neutralgrid_drawer_verdict_receipt_v1", "status": "blocked",
        "error": "live_verdict_independent_validation_incomplete",
        "attempt_id": state["attempt_id"], "verdicts": [],
        "completed_at_utc": utc_now().isoformat(), "training_eligible": False,
    })


def retire_unconsumed_cycle(path: Path) -> None:
    """Reserve exact observations after a failure between ingestion and claim."""
    from scripts import run_drawer_verdict_cycle as consumer
    from scripts import run_live_telemetry_controller as controller
    cycle = controller.load_complete_cycle(path, allowed_live_root=ROOT / "Live")
    key = consumer.capture_key(cycle)
    receipt = consumer_root() / "receipts" / f"{key}.json"
    if receipt.exists():
        existing = read_json(receipt)
        if (existing.get("schema_version") != consumer.SCHEMA or existing.get("capture_key") != key):
            raise WorkflowError("retirement_receipt_identity_mismatch")
        if existing.get("reason") != "unconsumed_cycle_retired":
            return
        if (existing.get("status") != "blocked" or existing.get("telemetry_manifest") != str(path)
                or existing.get("training_eligible") is not False):
            raise WorkflowError("retirement_receipt_contract_invalid")
    else:
        write_json(receipt, {"schema_version": consumer.SCHEMA, "capture_key": key,
                         "status": "blocked", "reason": "unconsumed_cycle_retired",
                         "completed_at_utc": utc_now().isoformat(), "telemetry_manifest": str(path),
                         "training_eligible": False, "observational_only": True, "verdicts": []}, exclusive=True)
    for observation in consumer._observations(cycle):
        digest = hashlib.sha256(json.dumps(observation).encode("utf-8")).hexdigest()
        marker = consumer_root() / "observations" / f"{digest}.json"
        if not marker.exists():
            write_json(marker, {"capture_key": key, "receipt_path": str(receipt)}, exclusive=True)


def acknowledge(path: Path, report_hash: str, delivery_reference: str) -> dict[str, Any]:
    with workflow_guard():
        _, state = load_request(path)
        if state["phase"] != "report_pending":
            raise WorkflowError("report_not_ready_for_acknowledgment")
        launch = path.resolve().parent / "consumer_launch_receipt.json"
        if launch.exists():
            receipt = read_json(launch)
            if receipt.get("terminal") is not True or receipt.get("attempt_id") != state["attempt_id"]:
                raise WorkflowError("consumer_foreground_outcome_unknown")
            state["terminal_at_utc"] = max(parse_time(state["terminal_at_utc"]),
                                            parse_time(receipt.get("completed_at_utc"))).isoformat()
        report = contained(state["report_path"], path.resolve().parent)
        if report_hash != state["report_sha256"] or sha256(report) != report_hash:
            raise WorkflowError("report_hash_mismatch")
        if not delivery_reference.strip() or len(delivery_reference) > 256:
            raise WorkflowError("delivery_reference_required")
        record = {"status": "acknowledged", "report_sha256": report_hash,
                  "delivery_reference": delivery_reference, "acknowledged_at_utc": utc_now().isoformat(),
                  "basis": "caller_attestation_of_chat_delivery"}
        write_json(path.resolve().parent / "delivery_acknowledgment.json", record, exclusive=True)
        state.update(phase="closed", delivery_acknowledged_at_utc=record["acknowledged_at_utc"])
        save_state(state)
        return {"status": "closed", "attempt_id": state["attempt_id"]}


def close_without_evaluation(path: Path) -> dict[str, Any]:
    """Close a cancelled prepare or a proven terminal capture without ingestion."""
    with workflow_guard():
        request, state = load_request(path)
        if state["phase"] == "capture_authorized":
            receipt = read_json(contained(request["receipt_path"], path.resolve().parent))
            if (receipt.get("schema_version") != "neutralgrid_live_verdict_capture_receipt_v1"
                    or receipt.get("attempt_id") != request["attempt_id"]
                    or receipt.get("request_sha256") != state["request_sha256"]
                    or receipt.get("helper_sha256") != request["helper_sha256"]
                    or receipt.get("terminal") is not True
                    or receipt.get("status") not in {"complete", "failed", "blocked"}):
                raise WorkflowError("capture_outcome_unknown")
            started = parse_time(receipt.get("started_at_utc"))
            ended = parse_time(receipt.get("completed_at_utc"))
            if not parse_time(request["prepared_at_utc"]) <= started <= ended <= utc_now() + timedelta(seconds=5):
                raise WorkflowError("capture_terminal_time_invalid")
        elif state["phase"] != "awaiting_capture":
            raise WorkflowError("operation_outcome_requires_review")
        return publish_report({"status": "blocked", "error_code": "closed_without_evaluation",
                               "verdicts": [], "training_eligible": False, "observational_only": True},
                              path.resolve().parent, state)


def status() -> dict[str, Any]:
    manifest = audit_root() / "manifest.json"
    if not manifest.exists():
        return {"status": "not_started", "verdicts": []}
    state = read_json(manifest)
    result = {"status": state.get("phase", "unknown"), "attempt_id": state.get("attempt_id"),
              "stage": state.get("stage"), "report_path": state.get("report_path"), "verdicts": []}
    # Status never refreshes a historical verdict or advances persistence.
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparing = commands.add_parser("prepare", help="Reserve one eligible browser capture")
    preparing.add_argument("--service-audit-root", required=True, type=Path)
    preparing.add_argument("--browser-id", required=True)
    preparing.add_argument("--tab-id", required=True)
    preparing.add_argument("--previous-report-sha256")
    preparing.add_argument("--delivery-reference")
    for name in ("check-capture", "run", "close"):
        commands.add_parser(name).add_argument("--request", type=Path, required=True)
    acknowledging = commands.add_parser("acknowledge", help="Attest that this exact report was delivered")
    acknowledging.add_argument("--request", required=True, type=Path)
    acknowledging.add_argument("--report-sha256", required=True)
    acknowledging.add_argument("--delivery-reference", required=True)
    commands.add_parser("status", help="Read phase only, without publishing historical verdicts")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare(args)
        elif args.command == "check-capture":
            result = check_capture(args.request)
        elif args.command == "run":
            result = run(args.request)
        elif args.command == "close":
            result = close_without_evaluation(args.request)
        elif args.command == "acknowledge":
            result = acknowledge(args.request, args.report_sha256, args.delivery_reference)
        else:
            result = status()
    except (Exception, KeyboardInterrupt) as exc:
        code = str(exc) if isinstance(exc, WorkflowError) else "command_failed"
        result = {"status": "blocked", "error_code": code, "failure_class": type(exc).__name__, "verdicts": []}
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 2 if result["status"] in {"blocked", "uncertain"} else 0


if __name__ == "__main__":
    raise SystemExit(main())
