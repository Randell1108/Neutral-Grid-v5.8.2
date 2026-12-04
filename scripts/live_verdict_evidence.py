"""Immutable evidence and pure decision verification for observational cycles.

This module never evaluates models, fetches data or writes scanner history.
The caller owns the consumer/controller locks through validation/publication.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import types
from dataclasses import asdict, fields, is_dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Union, cast, get_args, get_origin, get_type_hints

from neutralgrid.live.decision.loader import LiveBotSpec, load_bot_specs
from neutralgrid.live.decision.recommender import BotEvaluation, RecommenderConfig, decide
from neutralgrid.live.decision.renderer import ScanResult, _to_jsonl_record
from neutralgrid.live.decision.state_store import BotHistory, state_path


SCHEMA = "neutralgrid_live_decision_provenance_v1"
_CODE_ROOT = Path(__file__).resolve().parents[1]
_SOURCE_PATHS = (
    "live_decision_scanner.py",
    "scripts/live_verdict_evidence.py",
    "src/neutralgrid/live/decision/recommender.py",
    "src/neutralgrid/live/decision/renderer.py",
    "src/neutralgrid/live/decision/state_store.py",
    "src/neutralgrid/live/decision/loader.py",
    "src/neutralgrid/live/decision/capital_policy.py",
)


class EvidenceError(RuntimeError):
    """Sanitized evidence code suitable for a blocked result."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise EvidenceError(code)


def _date(value: Any) -> datetime:
    _require(isinstance(value, str), "evidence_timestamp_type")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    _require(parsed.tzinfo is not None, "evidence_timestamp_timezone")
    return parsed.astimezone(timezone.utc)


def _json_default(value: Any) -> str:
    if isinstance(value, datetime) and value.tzinfo is not None:
        return value.astimezone(timezone.utc).isoformat()
    raise EvidenceError("evidence_value_not_serializable")


def _canonical(value: Any) -> str:
    # Preserve the existing JSONL treatment of unavailable numerical outputs,
    # including NaN. Their exact representation is covered by the digest.
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decision_source_hashes() -> dict[str, str]:
    """Fingerprint decision and serialization implementations once per tick."""
    return {relative: _sha(_CODE_ROOT / relative) for relative in _SOURCE_PATHS}


def decision_provenance(
    spec: LiveBotSpec,
    evaluation: BotEvaluation,
    history: BotHistory,
    config: RecommenderConfig,
    new_history: BotHistory,
    *,
    source_hashes: Mapping[str, str],
) -> dict[str, Any]:
    """Record the actual loaded history and exact pure-decision inputs."""
    payload = {
        "schema_version": SCHEMA,
        "symbol": spec.symbol,
        "strategy_id": spec.strategy_id,
        "deploy_ts": spec.deploy_ts,
        "evaluation": asdict(evaluation),
        "history_before": history.to_dict(),
        "config": asdict(config),
        "history_after": new_history.to_dict(),
        "source_hashes": dict(source_hashes),
    }
    normalized = json.loads(_canonical(payload))
    normalized["sha256"] = _digest(normalized)
    return normalized


def _decode(value: Any, annotation: Any) -> Any:
    """Restore only declared dataclass fields, without executing input code."""
    if annotation is Any:
        return value
    if annotation is type(None):
        _require(value is None, "evidence_expected_null")
        return None
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin in (Union, types.UnionType):
        for option in arguments:
            try:
                return _decode(value, option)
            except (EvidenceError, TypeError, ValueError):
                continue
        raise EvidenceError("evidence_union_type")
    if annotation is datetime:
        return _date(value)
    if is_dataclass(annotation):
        _require(isinstance(value, dict), "evidence_dataclass_type")
        hints = get_type_hints(annotation)
        _require(set(value) == {field.name for field in fields(annotation)}, "evidence_dataclass_fields")
        _require(isinstance(annotation, type), "evidence_dataclass_constructor")
        return cast(type[Any], annotation)(**{key: _decode(item, hints[key]) for key, item in value.items()})
    if origin in (tuple, list):
        _require(isinstance(value, list), "evidence_sequence_type")
        decoded = [_decode(item, arguments[0]) for item in value]
        return tuple(decoded) if origin is tuple else decoded
    if origin is dict:
        _require(isinstance(value, dict), "evidence_mapping_type")
        return {_decode(key, arguments[0]): _decode(item, arguments[1]) for key, item in value.items()}
    if annotation is float:
        _require(isinstance(value, (int, float)) and not isinstance(value, bool), "evidence_numeric_type")
        return value
    _require(type(value) is annotation, "evidence_scalar_type")
    return value


def _model_coverage(evaluation: BotEvaluation) -> dict[str, Any]:
    numerical: dict[str, Any] = {}
    for name in ("utility_score", "meta_proba", "range_prob", "trend_prob", "persistence_prob"):
        value = getattr(evaluation, name)
        numerical[name] = ({"availability": "missing"} if value is None else
                           {"availability": "nonfinite"} if not math.isfinite(value) else
                           {"availability": "finite", "value": value})
    return {"numerical": numerical, "meta_authoritative": evaluation.meta_authoritative,
            "meta_full_fidelity": evaluation.meta_full_fidelity,
            "meta_missing_features": list(evaluation.meta_missing_features),
            "active_hmm_version": evaluation.active_hmm_version,
            "linked_hmm_version": evaluation.linked_hmm_version,
            "hmm_artifact_missing": evaluation.hmm_artifact_missing,
            "basis": "verified_exact_decision_input", "training_eligible": False}


def validate_decision_row(
    row: Mapping[str, Any], spec: LiveBotSpec, *, source_hashes: Mapping[str, str],
    expected_config: RecommenderConfig | None = None,
) -> dict[str, Any]:
    """Recompute pure recommendation logic without advancing state or inference."""
    provenance = row.get("decision_provenance")
    if not isinstance(provenance, dict):
        raise EvidenceError("decision_provenance_missing")
    payload = {key: value for key, value in provenance.items() if key != "sha256"}
    _require(provenance.get("sha256") == _digest(payload), "decision_provenance_hash")
    _require(payload.get("schema_version") == SCHEMA, "decision_provenance_schema")
    _require(payload.get("source_hashes") == dict(source_hashes), "decision_source_changed")
    _require((payload.get("symbol"), payload.get("strategy_id")) == (spec.symbol, spec.strategy_id), "decision_identity")
    _require(_date(payload.get("deploy_ts")) == spec.deploy_ts, "decision_deployment")
    evaluation = _decode(payload.get("evaluation"), BotEvaluation)
    history = _decode(payload.get("history_before"), BotHistory)
    config = _decode(payload.get("config"), RecommenderConfig)
    if expected_config is not None:
        _require(config == expected_config, "decision_config_mismatch")
    _require(evaluation.symbol == spec.symbol and evaluation.deploy_ts == spec.deploy_ts, "evaluation_identity")
    _require(evaluation.execution_telemetry == spec.execution_telemetry, "evaluation_telemetry")
    _require(evaluation.grid_lower == spec.grid_lower and evaluation.grid_upper == spec.grid_upper, "evaluation_grid")
    decision = decide(evaluation, history, config, evaluation.evaluated_at_utc)
    expected = _to_jsonl_record(
        ScanResult(spec, evaluation, decision.recommendation, decision.should_emit),
        _date(row.get("ts")),
    )
    expected.pop("decision_provenance", None)
    observed = {key: value for key, value in row.items() if key != "decision_provenance"}
    _require(_canonical(expected) == _canonical(observed), "decision_output_mismatch")
    _require(_canonical(decision.new_history.to_dict()) == _canonical(payload.get("history_after")), "decision_history_mismatch")
    return {
        "symbol": spec.symbol,
        "strategy_id": spec.strategy_id,
        "deploy_ts": spec.deploy_ts.isoformat(),
        "evaluated_at_utc": evaluation.evaluated_at_utc.isoformat(),
        "verdict": decision.recommendation.verdict.value,
        "reasons": list(decision.recommendation.reasons),
        "suggested_grid_lower": decision.recommendation.suggested_grid_lower,
        "suggested_grid_upper": decision.recommendation.suggested_grid_upper,
        "provenance_sha256": provenance["sha256"],
        "config": payload["config"],
        "history_before": payload["history_before"],
        "history_after": payload["history_after"],
        "pure_decision_verified": True,
        "model_coverage": _model_coverage(evaluation),
        "exchange_tick_order_entry_validation": "NOT_PERFORMED",
    }


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    _require(isinstance(value, dict), "evidence_object_required")
    return value


def _contained(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    _require(resolved.is_relative_to(root.resolve()), "evidence_path_outside_scope")
    return resolved


def _write_new(path: Path, content: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def _indexed(rows: Any) -> dict[tuple[str, str], dict[str, Any]]:
    _require(isinstance(rows, list) and bool(rows), "evidence_rows_required")
    _require(all(isinstance(row, dict) for row in rows), "evidence_row_type")
    pairs = [(row.get("symbol"), row.get("strategy_id")) for row in rows]
    _require(all(isinstance(symbol, str) and isinstance(strategy, str) and bool(strategy) for symbol, strategy in pairs), "evidence_row_identity_type")
    _require(len(set(pairs)) == len(rows), "evidence_duplicate_identity")
    return dict(zip(pairs, rows))


def _strict_report(value: Any) -> Any:
    """Keep missing numerical evidence explicit in standards-compliant reports."""
    if isinstance(value, float) and not math.isfinite(value):
        return {"availability": "unavailable_nonfinite", "representation": str(value)}
    if isinstance(value, dict):
        return {key: _strict_report(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_strict_report(item) for item in value]
    return value


def validate_evaluation(
    receipt: dict[str, Any], *, workspace: Path, consumer_audit: Path, output_dir: Path,
) -> dict[str, Any]:
    """Archive first, then independently validate exact consumed evidence.

    All output files are new-only. Any failure leaves its archive available for
    investigation and raises a sanitized EvidenceError. The cycle is never replayed.
    """
    try:
        return _validate_evaluation(receipt, workspace=workspace, consumer_audit=consumer_audit, output_dir=output_dir)
    except EvidenceError:
        raise
    except Exception as exc:
        raise EvidenceError("evidence_validation_failed_" + type(exc).__name__) from None


def archive_failed_evaluation(
    cycle_path: Path, *, workspace: Path, consumer_audit: Path, output_dir: Path,
) -> dict[str, Any]:
    """Preserve an exactly linked registry without claiming evaluation success.

    The caller holds both consumer and controller locks. A missing registry is
    explicitly unavailable; ambiguous linkage or conflicting retained evidence
    raises a sanitized error and must keep the operation blocked.
    """
    try:
        import yaml
        from scripts import run_live_telemetry_controller as controller

        consumer = _contained(consumer_audit, workspace / "outputs/audits")
        output = _contained(output_dir, workspace / "outputs/audits")
        registry = _contained(consumer / "runtime/active_bots_current.yaml", consumer / "runtime")
        if not registry.exists():
            return {"status": "archive_unavailable", "reason": "current_registry_missing",
                    "evaluation_outcome": "unknown", "training_eligible": False}
        manifest = _contained(cycle_path, workspace / "outputs/audits")
        manifest_hash = _sha(manifest)
        cycle = controller.load_complete_cycle(manifest, allowed_live_root=workspace / "Live")
        original_bytes = registry.read_bytes()
        entries = _indexed(yaml.safe_load(original_bytes)["bots"])
        pairs = {(bot.symbol, bot.strategy_id) for bot in cycle.bots}
        _require(set(entries) == pairs and len(entries) == len(cycle.bots), "failed_archive_roster_mismatch")
        for bot in cycle.bots:
            entry = entries[(bot.symbol, bot.strategy_id)]
            # Every canonical base field must agree. Source attachments may have
            # been added by the controller, but cannot substitute another capture.
            for key, value in bot.scanner_entry.items():
                _require(_canonical(entry.get(key)) == _canonical(value), "failed_archive_cycle_mismatch")
        _require(_sha(manifest) == manifest_hash, "failed_archive_cycle_changed")
        _require(registry.read_bytes() == original_bytes, "failed_archive_registry_changed")
        output.mkdir(parents=True, exist_ok=True)
        archive = output / "original_scanner_registry.yaml"
        proof_path = output / "original_registry_proof.json"
        proof = {"original_path": str(registry), "archive_path": str(archive),
                 "sha256": hashlib.sha256(original_bytes).hexdigest()}
        if archive.exists() or proof_path.exists():
            _require(archive.is_file() and proof_path.is_file(), "failed_archive_partial_existing_proof")
            _require(archive.read_bytes() == original_bytes and _read(proof_path) == proof,
                     "failed_archive_existing_proof_mismatch")
        else:
            _write_new(archive, original_bytes)
            _require(archive.read_bytes() == original_bytes, "failed_archive_copy_mismatch")
            _write_new(proof_path, (_canonical(proof) + "\n").encode())
        _require(registry.read_bytes() == original_bytes and _sha(manifest) == manifest_hash,
                 "failed_archive_evidence_changed")
        return {"status": "archived", "original_registry": proof,
                "cycle_manifest_sha256": manifest_hash, "exact_cycle_linkage_validated": True,
                "evaluation_outcome": "unknown", "training_eligible": False}
    except EvidenceError:
        raise
    except Exception as exc:
        raise EvidenceError("failed_archive_validation_" + type(exc).__name__) from None


def _validate_evaluation(
    receipt: dict[str, Any], *, workspace: Path, consumer_audit: Path, output_dir: Path,
) -> dict[str, Any]:
    # The original registry must be copied before imports or later status work.
    consumer = _contained(consumer_audit, workspace / "outputs/audits")
    output = _contained(output_dir, workspace / "outputs/audits")
    output.mkdir(parents=True, exist_ok=True)
    report = receipt.get("controller_report")
    if not isinstance(report, dict):
        raise EvidenceError("controller_report_missing")
    registry = _contained(Path(str(report.get("registry_path", ""))), consumer / "runtime")
    _require(registry == consumer / "runtime/active_bots_current.yaml", "registry_path_mismatch")
    original_bytes = registry.read_bytes()
    archive = output / "original_scanner_registry.yaml"
    _write_new(archive, original_bytes)
    registry_hash = hashlib.sha256(original_bytes).hexdigest()
    _require(archive.read_bytes() == original_bytes, "registry_archive_mismatch")
    archive_proof = {"original_path": str(registry), "archive_path": str(archive), "sha256": registry_hash}
    _write_new(output / "original_registry_proof.json", (_canonical(archive_proof) + "\n").encode())

    import yaml
    from scripts import run_drawer_verdict_cycle as wrapper
    from scripts import run_live_telemetry_controller as controller
    from neutralgrid.live.decision.pnl_history import build_pnl_observation, validate_pnl_observation

    _require(receipt.get("status") == "complete" and receipt.get("required_evidence_validated") is True, "receipt_not_complete")
    _require(receipt.get("training_eligible") is False and receipt.get("observational_only") is True, "receipt_classification")
    _require(report.get("status") == "complete" and report.get("observational_only") is True and report.get("required_evidence_validated") is True, "controller_not_observational_complete")
    _require(report.get("scanner_returncode") == 0, "scanner_exit_failure")
    _require(all(item.get("runtime_effect") == "none" and item.get("executed") is not True for item in report.get("action_outcomes", [])), "action_effect_present")
    cycle_path = _contained(Path(str(receipt.get("telemetry_manifest", ""))), workspace / "outputs/audits")
    _require(_sha(cycle_path) == receipt.get("telemetry_manifest_sha256"), "cycle_manifest_hash")
    cycle = controller.load_complete_cycle(cycle_path, allowed_live_root=workspace / "Live")
    _require(wrapper.capture_key(cycle) == receipt.get("capture_key"), "capture_key_mismatch")
    entries = _indexed(yaml.safe_load(original_bytes)["bots"])
    pairs = {(bot.symbol, bot.strategy_id) for bot in cycle.bots}
    _require(set(entries) == pairs and len(entries) == len(cycle.bots), "registry_roster_mismatch")
    iteration = report.get("iteration_id")
    if not isinstance(iteration, str) or Path(iteration).name != iteration:
        raise EvidenceError("iteration_identity")
    log_dir = _contained(consumer / "controller/scanner" / iteration, consumer / "controller/scanner")
    process_path = log_dir / "process.json"
    process_bytes = process_path.read_bytes()
    process = json.loads(process_bytes)
    command = process.get("command")
    _require(isinstance(command, list) and len(command) in (10, 12), "scanner_command_shape")
    _require(command[1:4] == ["live_decision_scanner.py", "--bots", str(registry)], "scanner_command_registry")
    _require(command[4:8] == ["--once", "--no-discord", "--logs-dir", str(log_dir)], "scanner_command_mode")
    _require(command[8:10] == ["--state-dir", str(consumer / "state")], "scanner_command_state")
    _require(type(process.get("returncode")) is int and process["returncode"] == 0, "scanner_command_exit")
    config_path = None
    config_hash = None
    config = RecommenderConfig()
    if len(command) == 12:
        _require(command[10] == "--config-file", "scanner_command_configuration")
        config_path = _contained(Path(command[11]), workspace)
        config_hash = _sha(config_path)
        config = RecommenderConfig.from_file(config_path)
    files = list(log_dir.glob("live_decisions_*.jsonl"))
    _require(len(files) == 1, "decision_file_count")
    decision_path = _contained(files[0], log_dir)
    decision_bytes = decision_path.read_bytes()
    rows = [json.loads(line) for line in decision_bytes.decode("utf-8").splitlines() if line.strip()]
    by_pair = _indexed(rows)
    _require(set(by_pair) == pairs, "decision_roster_mismatch")
    _require(_indexed(report.get("verdicts")) == _indexed(receipt.get("verdicts")), "receipt_verdict_mismatch")
    verdicts = _indexed(report.get("verdicts"))
    _require(set(verdicts) == pairs, "controller_verdict_roster")
    outcomes = _indexed(report.get("pnl_history"))
    _require(set(outcomes) == pairs, "pnl_roster_mismatch")
    spec_list, warnings = load_bot_specs(archive, now=controller._parse_datetime(receipt["completed_at_utc"], field="receipt_completion"))
    _require(not warnings and len(spec_list) == len(pairs), "archived_registry_loader_warning")
    specs = {(spec.symbol, str(spec.strategy_id)): spec for spec in spec_list}
    _require(set(specs) == pairs, "archived_spec_identity")
    source_hashes = decision_source_hashes()
    verified_rows = []
    archived_bots = []
    pnl_proofs = []
    for bot in cycle.bots:
        pair = (bot.symbol, bot.strategy_id)
        entry, row, spec = entries[pair], by_pair[pair], specs[pair]
        _require(_date(entry.get("deploy_ts")) == _date(bot.scanner_entry.get("deploy_ts")), "registry_deployment_mismatch")
        _require(_canonical(entry.get("execution_telemetry")) == _canonical(bot.scanner_entry.get("execution_telemetry")), "registry_telemetry_mismatch")
        l2 = entry.get("l2_stream")
        _require(isinstance(l2, dict) and type(l2.get("max_age_seconds")) in (int, float)
                 and 0 < l2["max_age_seconds"] <= 15, "original_l2_age_limit")
        archived_bots.append(replace(bot, scanner_entry=entry))
        verified = validate_decision_row(row, spec, source_hashes=source_hashes, expected_config=config)
        expected_verdict = {key: row.get(key) for key in ("symbol", "strategy_id", "verdict", "reasons", "suggested_grid_lower", "suggested_grid_upper")}
        _require(expected_verdict == verdicts[pair], "controller_verdict_mismatch")
        _require(_canonical(_read(state_path(spec.state_key, consumer / "state"))) == _canonical(verified["history_after"]), "persisted_history_mismatch")
        observation_path = _contained(Path(str(outcomes[pair].get("path", ""))), workspace / "Live")
        observation = _read(observation_path)
        validate_pnl_observation(observation)
        expected_observation = build_pnl_observation(
            row, deploy_ts=spec.deploy_ts, source_cycle_manifest=str(cycle.manifest_path),
            source_snapshot_path=str(bot.raw_text_path), source_snapshot_sha256=_sha(bot.raw_text_path),
        )
        _require(_canonical(observation) == _canonical(expected_observation), "pnl_observation_mismatch")
        _require(outcomes[pair].get("observation_id") == observation["observation_id"] and outcomes[pair].get("bot_identity") == observation["bot_identity"], "pnl_receipt_identity")
        verified_rows.append(verified)
        pnl_proofs.append({"symbol": bot.symbol, "strategy_id": bot.strategy_id, "path": str(observation_path), "sha256": _sha(observation_path)})
    controller.validate_required_l2_evidence(replace(cycle, bots=tuple(archived_bots)), rows)
    _require(_sha(registry) == registry_hash and _sha(archive) == registry_hash, "registry_changed_during_validation")
    _require(decision_path.read_bytes() == decision_bytes, "decision_file_changed")
    _require(process_path.read_bytes() == process_bytes, "scanner_process_receipt_changed")
    _require(_sha(cycle_path) == receipt["telemetry_manifest_sha256"] and wrapper.capture_key(cycle) == receipt["capture_key"], "canonical_evidence_changed")
    _require(decision_source_hashes() == source_hashes, "decision_source_changed_during_validation")
    if config_path is not None:
        _require(_sha(config_path) == config_hash, "decision_configuration_changed")
    result = {
        "status": "PASS", "capture_key": receipt["capture_key"], "iteration_id": iteration,
        "original_registry": archive_proof,
        "decision_file": str(decision_path), "decision_file_sha256": hashlib.sha256(decision_bytes).hexdigest(),
        "source_hashes": source_hashes, "required_original_l2_validated": True,
        "scanner_process_sha256": hashlib.sha256(process_bytes).hexdigest(),
        "configuration_sha256": config_hash,
        "exact_pnl_validated": pnl_proofs, "decisions": verified_rows,
        "scanner_replayed": False, "training_eligible": False,
        "data_class": "live_bot_telemetry",
    }
    result = _strict_report(result)
    _write_new(output / "evaluation_validation.json", (json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode())
    return result
