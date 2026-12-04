"""Shared HMM retrain orchestration helpers.

This module keeps entrypoint behavior aligned without changing the core
trainer. Both retrain entrypoints should source promotion, eval artifact
materialization, scaler policy, and trial logging from here.
"""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, TypeGuard

from neutralgrid.models.hmm.contracts import verify_bundle_files
from neutralgrid.models.hmm.schema import FEATURE_NAMES

logger = logging.getLogger(__name__)

MIN_PASS_RATE = 0.50


def trained_symbol_count(metadata: Mapping[str, Any]) -> int | None:
    """Count actual trained identities, never fetched or accepted candidates."""
    symbols = metadata.get("symbols_used")
    if not isinstance(symbols, list) or not symbols:
        return None
    if any(not isinstance(symbol, str) or not symbol.strip() for symbol in symbols):
        return None
    return len(symbols) if len(set(symbols)) == len(symbols) else None


def _finite_number(value: Any) -> TypeGuard[int | float]:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _convergence_record_valid(monitor: Any) -> bool:
    """Check the recorded objective-tolerance rule, not a PASS boolean alone."""
    if not isinstance(monitor, dict) or monitor.get("converged") is not True:
        return False
    if monitor.get("termination_reason") != "objective_tolerance":
        return False
    history, tolerance = monitor.get("objective_history"), monitor.get("tolerance")
    improvement = monitor.get("final_improvement")
    iterations = monitor.get("n_iter")
    if (not isinstance(history, list) or len(history) < 2
            or not all(_finite_number(value) for value in history)
            or not _finite_number(tolerance) or tolerance <= 0
            or not _finite_number(improvement)
            or type(iterations) is not int or iterations < 2):
        return False
    delta = history[-1] - history[-2]
    return 0 <= delta < tolerance and math.isclose(delta, improvement, rel_tol=1e-12, abs_tol=1e-12)


def observed_training_window_days(metadata: Mapping[str, Any]) -> float | None:
    """Minimum actual fitted-symbol span; this is not a gap-coverage estimate."""
    manifest = metadata.get("training_manifest")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("symbols"), dict):
        return None
    symbols = metadata.get("symbols_used")
    if not isinstance(symbols, list) or trained_symbol_count(metadata) is None:
        return None
    spans: list[float] = []
    for symbol in symbols:
        evidence = manifest["symbols"].get(symbol)
        if not isinstance(evidence, dict):
            return None
        try:
            start = datetime.fromisoformat(str(evidence["used_start_utc"]))
            end = datetime.fromisoformat(str(evidence["completed_end_utc"]))
            if start.utcoffset() is None or end.utcoffset() is None or end <= start:
                return None
        except (KeyError, TypeError, ValueError):
            return None
        spans.append((end - start).total_seconds() / 86400.0)
    return min(spans) if spans else None


def evaluation_evidence_errors(metrics: Mapping[str, Any]) -> list[str]:
    """Validate observed admission diagnostics, without calling them accuracy."""
    errors: list[str] = []
    for key in ("mean_pass_rate", "mean_range_prob", "mean_trend_prob"):
        value = metrics.get(key)
        if not _finite_number(value) or not 0 <= value <= 1:
            errors.append(f"evaluation_invalid:{key}")
    deviation = metrics.get("std_pass_rate")
    if not _finite_number(deviation) or not 0 <= deviation <= 1:
        errors.append("evaluation_invalid:std_pass_rate")
    splits = metrics.get("splits")
    count = metrics.get("num_splits")
    if (type(count) is not int or count <= 0 or not isinstance(splits, list)
            or not splits or len(splits) != count):
        errors.append("evaluation_invalid:nonempty_split_evidence")
        return errors
    for index, split in enumerate(splits):
        prefix = f"evaluation_invalid:split[{index}]"
        if not isinstance(split, dict):
            errors.append(prefix)
            continue
        for key in ("pass_rate", "mean_range_prob", "mean_trend_prob"):
            value = split.get(key)
            if not _finite_number(value) or not 0 <= value <= 1:
                errors.append(f"{prefix}:{key}")
        for key in ("n_train", "n_test"):
            if type(split.get(key)) is not int or split[key] <= 0:
                errors.append(f"{prefix}:{key}")
        monitor = split.get("convergence_monitor")
        if not _convergence_record_valid(monitor):
            errors.append(f"{prefix}:convergence")
        try:
            train_end = datetime.fromisoformat(str(split["train_end_utc"]))
            test_start = datetime.fromisoformat(str(split["test_start_utc"]))
            if (train_end.utcoffset() is None or test_start.utcoffset() is None
                    or train_end >= test_start):
                raise ValueError("fold ordering")
        except (KeyError, TypeError, ValueError):
            errors.append(f"{prefix}:chronology")
    if not errors:
        for summary, field in (("mean_pass_rate", "pass_rate"),
                               ("mean_range_prob", "mean_range_prob"),
                               ("mean_trend_prob", "mean_trend_prob")):
            observed = sum(split[field] for split in splits) / count
            if not math.isclose(metrics[summary], observed, rel_tol=1e-12, abs_tol=1e-12):
                errors.append(f"evaluation_invalid:{summary}:fold_mismatch")
        observed_mean = sum(split["pass_rate"] for split in splits) / count
        observed_std = math.sqrt(sum((split["pass_rate"] - observed_mean) ** 2 for split in splits) / count)
        if not math.isclose(metrics["std_pass_rate"], observed_std, rel_tol=1e-12, abs_tol=1e-12):
            errors.append("evaluation_invalid:std_pass_rate:fold_mismatch")
    return errors


def load_hmm_metadata(artifact_path: Path) -> dict[str, Any]:
    """Load HMM artifact metadata from disk."""
    metadata_path = Path(artifact_path) / "metadata.json"
    with open(metadata_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid metadata payload at {metadata_path}")
    return data


def sync_eval_json_from_metadata(artifact_path: Path) -> dict[str, Any]:
    """Verify sealed modern evaluation; materialize legacy diagnostics only."""
    artifact_path = Path(artifact_path)
    metadata = load_hmm_metadata(artifact_path)
    eval_metrics = metadata.get("eval_metrics")
    if not isinstance(eval_metrics, dict) or not eval_metrics:
        raise ValueError(f"No eval_metrics in {artifact_path / 'metadata.json'}")
    eval_path = artifact_path / "eval.json"
    if verify_bundle_files(artifact_path, metadata) is not None:
        if json.loads(eval_path.read_text(encoding="utf-8")) != eval_metrics:
            raise ValueError("eval.json differs from metadata eval_metrics")
        return dict(eval_metrics)
    eval_path.write_text(json.dumps(eval_metrics, indent=2), encoding="utf-8")
    return dict(eval_metrics)


def disable_temperature_scaling_artifact(
    artifact_path: Path,
    *,
    status: str = "disabled_self_supervised",
    label_source: str = "self_argmax",
) -> Path:
    """Write an identity temperature scaler with explicit non-runtime provenance."""
    from neutralgrid.calibration.temperature_scaling_v20260311 import TemperatureScaler

    artifact_path = Path(artifact_path)
    metadata = load_hmm_metadata(artifact_path)
    if verify_bundle_files(artifact_path, metadata) is not None:
        if status != "disabled_self_supervised" or label_source != "self_argmax":
            raise ValueError("Cannot rewrite a sealed HMM temperature scaler")
        return artifact_path / "temperature_scaler.json"
    scaler = TemperatureScaler()
    scaler.set_metadata(
        runtime_validated=False,
        status=status,
        label_source=label_source,
        calibration_target="disabled",
        notes="Self-labeled temperature scaling disabled; identity scaler retained for provenance.",
    )
    ts_path = artifact_path / "temperature_scaler.json"
    scaler.save(ts_path)
    return ts_path


def evaluate_promotion_eligibility(
    metadata: Mapping[str, Any],
    *,
    requested_symbols: int,
    window_days: int,
    actual_window_days: float | None,
    canonical_mode: bool = False,
    accepted_count: int | None = None,
    trained_count: int | None = None,
    probe_count: int | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Pure retained admission policy shared by retraining and direct promotion.

    Passing authorizes the existing deployment policy; admission frequency is
    not a predictive-accuracy measurement. This helper never writes artifacts.
    """
    recorded = metadata.get("eval_metrics")
    eval_metrics = dict(recorded) if isinstance(recorded, dict) else {}
    reasons = evaluation_evidence_errors(eval_metrics)
    mean_pass_rate = eval_metrics.get("mean_pass_rate")
    actual_trained_count = trained_symbol_count(metadata)
    manifest = metadata.get("training_manifest")
    monitor = manifest.get("convergence_monitor") if isinstance(manifest, dict) else None
    if not _convergence_record_valid(monitor):
        reasons.append("training_convergence_evidence_missing_or_invalid")
    if actual_trained_count is None or (
        trained_count is not None and trained_count != actual_trained_count
    ):
        reasons.append("trained_symbol_evidence_missing_or_inconsistent")
    trained_count = actual_trained_count

    if canonical_mode:
        # ── Strict canonical gates ────────────────────────────────
        if accepted_count != 50 or trained_count != 50:
            reasons.append(
                f"canonical_symbol_coverage: accepted_count={accepted_count}, "
                f"trained_count={trained_count} (both must be 50)"
            )
        logger.info(
            "Canonical promotion check: probe_count=%s, accepted_count=%s, "
            "trained_count=%s",
            probe_count, accepted_count, trained_count,
        )
    else:
        # ── Legacy / backward-compatible gate ─────────────────────
        min_symbols = max(3, requested_symbols // 2)
        if trained_count is None or trained_count < min_symbols:
            reasons.append(
                f"trained_symbol_coverage={trained_count}/{requested_symbols} "
                f"< {min_symbols}"
            )

    if window_days != 180:
        reasons.append(f"window_days={window_days} != 180")
    if actual_window_days is None or not _finite_number(actual_window_days) or actual_window_days < 0:
        reasons.append("actual_window_days_missing_or_invalid")
    elif actual_window_days < (window_days * 0.90):
        reasons.append(
            f"actual_window_days={actual_window_days:.1f} < required_min={window_days * 0.90:.1f}"
        )
    recorded_window_days = observed_training_window_days(metadata)
    if recorded_window_days is None:
        reasons.append("actual_window_days_evidence_missing")
    elif not _finite_number(actual_window_days) or not math.isclose(
        actual_window_days, recorded_window_days, rel_tol=1e-12, abs_tol=1e-12
    ):
        reasons.append("actual_window_days_evidence_mismatch")
    if _finite_number(mean_pass_rate) and mean_pass_rate < MIN_PASS_RATE:
        reasons.append(
            f"gate_admission_rate={mean_pass_rate:.4f} < existing_minimum={MIN_PASS_RATE:.2f}"
        )

    # ── Record canonical counters in eval_metrics for audit ───────
    eval_metrics["canonical_mode"] = canonical_mode
    eval_metrics["probe_count"] = probe_count
    eval_metrics["accepted_count"] = accepted_count
    eval_metrics["trained_count"] = trained_count

    eval_metrics["admission_eligible"] = not reasons
    eval_metrics["eligibility_scope"] = "admission_diagnostics_coverage_convergence_not_predictive_quality"
    eval_metrics["predictive_quality_status"] = "not_established"
    eval_metrics["mean_pass_rate_semantics"] = "gate_admission_frequency_not_predictive_accuracy"
    return eval_metrics, reasons


def evaluate_and_maybe_promote(
    *,
    version: str,
    artifact_path: Path,
    requested_symbols: int,
    fetched_datasets: Mapping[str, Any],
    window_days: int,
    actual_window_days: float | None = None,
    canonical_mode: bool = False,
    accepted_count: int | None = None,
    trained_count: int | None = None,
    probe_count: int | None = None,
) -> tuple[dict[str, Any], bool, list[str]]:
    """Apply retained admission gates, then strictly verify and promote.

    Canonical promotion requires exactly 50 accepted and trained symbols.
    The direct manifest writer independently repeats the same admission policy
    against sealed metadata, so calling it directly cannot bypass these gates.
    """
    metadata: dict[str, Any] = {}
    load_errors: list[str] = []
    try:
        metadata = load_hmm_metadata(artifact_path)
        metadata["eval_metrics"] = sync_eval_json_from_metadata(artifact_path)
    except (OSError, ValueError) as exc:
        load_errors.append(f"evaluation_invalid:{exc}")
    eval_metrics, reasons = evaluate_promotion_eligibility(
        metadata, requested_symbols=requested_symbols, window_days=window_days,
        actual_window_days=actual_window_days, canonical_mode=canonical_mode,
        accepted_count=accepted_count, trained_count=trained_count,
        probe_count=probe_count,
    )
    reasons = load_errors + reasons
    eval_metrics["admission_eligible"] = not reasons
    if reasons:
        return eval_metrics, False, reasons
    from neutralgrid.models.artifacts import promote_hmm_version

    promote_hmm_version(version, artifact_path)
    return eval_metrics, True, []


def log_hmm_training_trial(
    *,
    artifact_path: Path,
    version: str,
    requested_symbols: int,
    fetched_datasets: Mapping[str, Any],
    bars_per_symbol: int,
    n_components: int,
    n_iter: int,
    window_days: int,
    promoted: bool,
    promotion_reasons: list[str],
) -> None:
    """Write a consistent trial log record for HMM retrains."""
    from neutralgrid.training.trial_tracker import TrialRecord, TrialTracker

    metadata = load_hmm_metadata(artifact_path)
    eval_metrics = metadata.get("eval_metrics") or {}
    model_params = metadata.get("model_params") or {}
    admission_rate = eval_metrics.get("mean_pass_rate")
    if not _finite_number(admission_rate) or not 0 <= admission_rate <= 1:
        raise ValueError("Cannot log invalid HMM gate-admission rate as a trial score")

    ts = datetime.now(timezone.utc)
    notes_parts = [
        f"artifact_version={version}",
        f"artifact_path={Path(artifact_path)}",
        f"promoted={promoted}",
        f"evaluation_source=metadata_eval_metrics",
        "cv_score_semantics=gate_admission_frequency_not_predictive_accuracy",
        f"window_days={window_days}",
    ]
    if promotion_reasons:
        notes_parts.append("promotion_reasons=" + ",".join(promotion_reasons))

    trial = TrialRecord(
        trial_id=f"hmm_{ts.strftime('%Y%m%d_%H%M%S')}",
        timestamp=ts,
        model_type="hmm",
        hyperparameters={
            "n_components": model_params.get("n_components", n_components),
            "n_components_requested": n_components,
            "n_iter": model_params.get("n_iter", n_iter),
            "n_iter_requested": n_iter,
            "tol": model_params.get("tol"),
            "random_state": model_params.get("random_state"),
            "n_symbols_requested": requested_symbols,
            "n_symbols_fetched": len(fetched_datasets),
            "n_symbols_trained": trained_symbol_count(metadata),
            "cv_score_semantics": "gate_admission_frequency_not_predictive_accuracy",
            "bars_per_symbol": bars_per_symbol,
            "window_days": window_days,
            "covariance_type": model_params.get("covariance_type", "diag"),
            "artifact_version": version,
            "promoted": promoted,
        },
        cv_score=float(admission_rate),
        feature_set=list(FEATURE_NAMES),
        notes="; ".join(notes_parts),
    )
    TrialTracker().log_trial(trial)
    logger.info("Trial logged: %s", trial.trial_id)


def check_threshold_artifact_compatibility(
    artifact_dir: Path,
    hmm_version: str,
) -> tuple[bool, str]:
    """Verify that a CPCV threshold artifact is compatible with the HMM version.

    Checks:
    1. ``cpcv_selected_threshold.json`` exists in *artifact_dir*.
    2. If present, ``hmm_version`` recorded inside matches *hmm_version*.
    3. ``pass_mode`` matches the current runtime config (already enforced by
       ``regime_validator._load_cpcv_auto_threshold``, but verified here for
       promotion-time audit).

    Returns:
        ``(True, "ok")`` if compatible or absent (no threshold artifact is
        acceptable — runtime falls back to config defaults).
        ``(False, reason)`` if a threshold artifact exists but is
        incompatible with the specified HMM version.
    """
    from neutralgrid.core.config import get_config

    artifact_dir = Path(artifact_dir)
    threshold_path = artifact_dir / "cpcv_selected_threshold.json"

    if not threshold_path.exists():
        logger.info(
            "No cpcv_selected_threshold.json in %s — compatible (absent).",
            artifact_dir,
        )
        return (True, "ok")

    try:
        with open(threshold_path, "r", encoding="utf-8") as f:
            artifact = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        reason = f"Failed to read {threshold_path}: {exc}"
        logger.warning(reason)
        return (False, reason)

    # ── HMM version lineage check ────────────────────────────────
    artifact_hmm_version = artifact.get("hmm_version")
    if artifact_hmm_version is not None and str(artifact_hmm_version) != hmm_version:
        reason = (
            f"Threshold artifact hmm_version={artifact_hmm_version!r} does not "
            f"match promoted hmm_version={hmm_version!r}"
        )
        logger.warning(reason)
        return (False, reason)

    # ── pass_mode compatibility check ────────────────────────────
    _cfg = get_config()
    runtime_pass_mode = str(_cfg.hmm.pass_mode).lower()
    artifact_pass_mode = artifact.get("pass_mode")

    if (
        artifact_pass_mode is not None
        and str(artifact_pass_mode).lower() != runtime_pass_mode
    ):
        reason = (
            f"Threshold artifact pass_mode={artifact_pass_mode!r} does not "
            f"match runtime HMM_PASS_MODE={runtime_pass_mode!r}"
        )
        logger.warning(reason)
        return (False, reason)

    logger.info(
        "Threshold artifact in %s is compatible with HMM version %s.",
        artifact_dir,
        hmm_version,
    )
    return (True, "ok")
