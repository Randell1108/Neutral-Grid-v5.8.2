"""Versioned HMM bundle integrity; legacy compatibility never invents provenance.

Hashes detect mismatched/changed components, not malicious replacement of a whole
unsigned bundle. Only trusted local joblib artifacts may be deserialized.
"""
from __future__ import annotations

import hashlib
import json
import stat
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import numpy as np

CONTRACT_VERSION = 1
CONTRACT_FILE = "bundle_contract.json"
PREDICTIVE_QUALITY_BLOCK = "predictive_quality_policy_not_approved"
REQUIRED_FILES = (
    "model.joblib", "scaler.joblib", "metadata.json", "feature_schema.json",
    "state_means.npy", "eval.json", "temperature_scaler.json",
)
# Explicit nonsecret allowlists. Do not serialize the account/application config.
HMM_CONFIG_FIELDS = (
    "vol_window", "ema_period", "feature_schema", "infer_limit",
    "smooth_k", "smooth_alpha", "adaptive_transitions", "adaptive_transition_window",
    "adaptive_transition_weight", "direction_aware", "tail_correction_enabled",
    "tail_correction_threshold_sigma", "tail_correction_max_weight",
    "range_prob_min", "trend_prob_max", "range_dominance_min", "dominance_eps",
    "pass_mode", "hysteresis_bars", "soft_gating", "soft_gate_lower",
    "soft_gate_upper", "soft_gate_spread", "exogenous_signal_columns",
)
INDICATOR_CONFIG_FIELDS = ("adx_period", "bb_period", "bb_std_dev")
RUNTIME_LIBRARIES = ("numpy", "pandas", "scikit-learn", "hmmlearn", "scipy", "joblib")


def _json_value(value: Any) -> Any:
    """Canonical finite JSON values; also freezes mutable tuples/lists."""
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def snapshot_hmm_runtime_config(config: Any) -> dict[str, Any]:
    return _json_value({
        "hmm": {key: getattr(config.hmm, key) for key in HMM_CONFIG_FIELDS},
        "indicators": {key: getattr(config.indicators, key) for key in INDICATOR_CONFIG_FIELDS},
        "temperature_scaling_enabled": config.temperature_scaling_enabled,
    })


def validate_runtime_config(expected: Any, config: Any) -> None:
    if not isinstance(expected, dict) or expected != snapshot_hmm_runtime_config(config):
        raise ValueError("HMM runtime configuration differs from frozen bundle contract")


def runtime_source_hashes() -> dict[str, str]:
    """Bind feature and posterior formula implementations, without reading config."""
    package = Path(__file__).resolve().parents[2]
    relative = (
        "data/features.py", "indicators/technical.py", "models/hmm/schema.py",
        "models/hmm/inference.py", "models/hmm/uncertainty.py", "models/hmm/contracts.py",
        "models/hmm/sequences.py", "data/binance_vision/store.py", "data/binance_vision/validate.py",
        "calibration/temperature_scaling_v20260311.py",
    )
    return {name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in relative}


def bundle_contract_digest(contract: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def runtime_library_versions() -> dict[str, str]:
    return {name: package_version(name) for name in RUNTIME_LIBRARIES}


def training_source_hashes() -> dict[str, str]:
    package = Path(__file__).resolve().parents[2]
    relative = (
        "models/hmm/train.py", "models/hmm/sequences.py", "models/hmm/canonical_retrain.py",
        "data/binance_vision/store.py", "data/binance_vision/validate.py",
        "data/binance_vision/ingest.py", "data/binance_vision/pipeline.py", "core/config.py",
    )
    return {name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in relative}


def validate_training_receipt(metadata: Any, schema: dict[str, Any], sources: dict[str, str]) -> None:
    receipt, stats = metadata.training_manifest, schema.get("training_stats")
    if not isinstance(receipt, dict) or receipt.get("version") != 1 or receipt.get("timeframe") != "15m" or not isinstance(stats, dict):
        raise ValueError("HMM modern training receipt missing or unsupported")
    if receipt.get("runtime_config") != schema.get("runtime_config") or stats.get("runtime_config") != schema.get("runtime_config"):
        raise ValueError("HMM training receipt runtime configuration mismatch")
    if receipt.get("runtime_sources") != sources:
        raise ValueError("HMM training receipt runtime source mismatch")
    if receipt.get("training_sources") != training_source_hashes():
        raise ValueError("HMM training receipt fitting source mismatch")
    if receipt.get("library_versions") != runtime_library_versions():
        raise ValueError("HMM training receipt runtime library mismatch")
    if stats.get("training_manifest") != receipt:
        raise ValueError("HMM schema and metadata training receipts differ")
    lengths = receipt.get("sequence_lengths")
    if not isinstance(lengths, list) or not lengths or any(type(n) is not int or n <= 0 for n in lengths):
        raise ValueError("HMM training receipt sequence lengths invalid")
    if lengths != stats.get("sequence_lengths") or sum(lengths) != metadata.total_samples or receipt.get("total_samples") != metadata.total_samples or stats.get("total_samples") != metadata.total_samples or len(lengths) != metadata.num_sequences:
        raise ValueError("HMM training receipt sample/sequence counts mismatch")
    symbols = receipt.get("trained_symbols")
    if not isinstance(symbols, list) or not symbols or len(set(symbols)) != len(symbols) or symbols != metadata.symbols_used:
        raise ValueError("HMM training receipt symbol identity mismatch")


def _file_hash(path: Path) -> str:
    # lstat rejects directories and links, including dangling links.
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"HMM bundle component is not a regular file: {path.name}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_bundle_files(
    directory: Path, metadata: dict[str, Any], *, require_modern: bool = False,
) -> dict[str, Any] | None:
    """Verify all modern file hashes before unpickling; never downgrade errors."""
    path = directory / CONTRACT_FILE
    marker = metadata.get("hmm_contract_version")
    # A contract file without its metadata marker is a damaged modern bundle.
    try:
        path.lstat()
        contract_present = True
    except FileNotFoundError:
        contract_present = False
    if "hmm_contract_version" not in metadata and not contract_present:
        schema_path = directory / "feature_schema.json"
        if schema_path.is_file():
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            if isinstance(schema, dict) and "hmm_contract_version" in schema:
                raise ValueError("HMM modern contract metadata/file missing")
        if require_modern:
            raise ValueError("HMM modern bundle contract required; legacy is inference-only")
        return None
    if type(marker) is not int or marker != CONTRACT_VERSION or not contract_present:
        raise ValueError("HMM bundle contract version/marker missing or unsupported")
    _file_hash(path)
    contract = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(contract, dict) or type(contract.get("version")) is not int or contract["version"] != CONTRACT_VERSION:
        raise ValueError("HMM bundle contract version unsupported")
    if contract.get("artifact_version") != metadata.get("artifact_version"):
        raise ValueError("HMM bundle contract artifact version mismatch")
    if directory.name != metadata.get("artifact_version"):
        raise ValueError("HMM bundle directory/version mismatch")
    hashes = contract.get("files")
    if not isinstance(hashes, dict) or set(hashes) != set(REQUIRED_FILES):
        raise ValueError("HMM bundle contract component set mismatch")
    for name in REQUIRED_FILES:
        if _file_hash(directory / name) != hashes[name]:
            raise ValueError(f"HMM bundle hash mismatch: {name}")
    if contract.get("runtime_sources") != runtime_source_hashes():
        raise ValueError("HMM runtime source differs from frozen bundle contract")
    if contract.get("runtime_libraries") != runtime_library_versions():
        raise ValueError("HMM runtime libraries differ from frozen bundle contract")
    temperature = json.loads((directory / "temperature_scaler.json").read_text(encoding="utf-8"))
    if contract.get("temperature_policy") != "disabled_identity_v1" or not isinstance(temperature, dict) or temperature.get("temperature") != 1.0 or temperature.get("fitted") is not False or temperature.get("runtime_validated") is not False or temperature.get("calibration_target") != "disabled":
        raise ValueError("HMM modern temperature policy requires disabled identity calibration")
    return contract


def validate_hmm_components(
    model: Any, scaler: Any, metadata: Any, schema: Any, state_means: Any,
    *, modern: bool,
) -> dict[str, Any]:
    """Check actual deserialized components, not just filenames or JSON claims."""
    from hmmlearn.hmm import GaussianHMM
    from sklearn.preprocessing import RobustScaler
    from neutralgrid.models.hmm.schema import (
        FEATURE_NAMES, compute_state_groups, infer_state_mapping, infer_state_mapping_directional,
    )

    if not isinstance(model, GaussianHMM) or not isinstance(scaler, RobustScaler):
        raise ValueError("HMM bundle requires GaussianHMM and fitted RobustScaler")
    if modern and (metadata.model_type != "GaussianHMM" or metadata.timeframes_used != ["15m"]):
        raise ValueError("HMM modern model type/timeframe metadata mismatch")
    n, d = model.n_components, len(FEATURE_NAMES)
    if type(n) is not int or n < 2:
        raise ValueError("HMM bundle requires at least two states")
    means = np.asarray(model.means_, dtype=float)
    start, trans = np.asarray(model.startprob_, dtype=float), np.asarray(model.transmat_, dtype=float)
    if means.shape != (n, d) or not np.isfinite(means).all():
        raise ValueError("HMM model feature dimension/nonfinite means")
    if start.shape != (n,) or trans.shape != (n, n) or not np.isfinite(start).all() or not np.isfinite(trans).all():
        raise ValueError("HMM transition dimensions/nonfinite probabilities")
    if (start < 0).any() or (trans < 0).any() or not np.isclose(start.sum(), 1, rtol=0, atol=1e-8) or not np.allclose(trans.sum(axis=1), 1, rtol=0, atol=1e-8):
        raise ValueError("HMM transition probabilities not normalized")
    covariance = np.asarray(model.covars_, dtype=float)
    if covariance.shape != (n, d, d) or not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.swapaxes(1, 2), rtol=0, atol=1e-12) or (np.linalg.eigvalsh(covariance) <= 0).any():
        raise ValueError("HMM covariance invalid")
    if getattr(scaler, "n_features_in_", None) != d or not scaler.with_centering or not scaler.with_scaling or scaler.unit_variance:
        raise ValueError("HMM scaler dimensions/configuration invalid")
    center, scale = np.asarray(scaler.center_, dtype=float), np.asarray(scaler.scale_, dtype=float)
    if center.shape != (d,) or scale.shape != (d,) or not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("HMM scaler parameters invalid")
    if metadata.features != list(FEATURE_NAMES) or not isinstance(schema, dict) or schema.get("features") != list(FEATURE_NAMES):
        raise ValueError("HMM ordered feature schema mismatch")
    if metadata.feature_schema not in ("v1", "v2") or schema.get("feature_schema") != metadata.feature_schema or schema.get("timeframe") != "15m":
        raise ValueError("HMM feature transform schema mismatch")
    params = metadata.model_params
    if not isinstance(params, dict) or params.get("n_components") != n or params.get("covariance_type") != model.covariance_type:
        raise ValueError("HMM model metadata dimensions/covariance mismatch")
    transform = metadata.transform_params
    if metadata.transform_type != "RobustScaler" or not isinstance(transform, dict) or list(scaler.quantile_range) != transform.get("quantile_range"):
        raise ValueError("HMM scaler metadata mismatch")
    unscaled = np.asarray(state_means, dtype=float)
    if unscaled.shape != (n, d) or not np.isfinite(unscaled).all() or not np.allclose(unscaled, scaler.inverse_transform(means), rtol=1e-10, atol=1e-12):
        raise ValueError("HMM state means do not match model/scaler")
    trend, range_state = infer_state_mapping(unscaled, transmat=trans)
    mapping = metadata.state_mapping
    if not isinstance(mapping, dict) or set(mapping) != {"trend", "range"} or any(type(v) is not int or not 0 <= v < n for v in mapping.values()) or mapping["trend"] == mapping["range"]:
        raise ValueError("HMM state mapping invalid or ambiguous")
    if modern and mapping != {"trend": trend, "range": range_state}:
        raise ValueError("HMM semantic mapping differs from model/scaler state means")
    groups = compute_state_groups(unscaled)
    range_group, trend_group = groups["range_states"], groups["trend_states"]
    if not range_group or not trend_group or set(range_group) & set(trend_group) or set(range_group) | set(trend_group) != set(range(n)):
        raise ValueError("HMM state groups invalid")
    if modern and schema.get("hmm_contract_version") != CONTRACT_VERSION:
        raise ValueError("HMM schema contract marker missing")
    if modern:
        validate_training_receipt(metadata, schema, runtime_source_hashes())
    return _json_value({
        "mapping": mapping, "groups": groups,
        "directional": infer_state_mapping_directional(unscaled),
    })


def write_bundle_contract(directory: Path, metadata: Any, schema: dict[str, Any], semantics: dict[str, Any]) -> None:
    """Called only inside save staging, after every component is complete."""
    from neutralgrid.core.config import get_config
    sources = runtime_source_hashes()
    validate_training_receipt(metadata, schema, sources)
    validate_runtime_config(schema["runtime_config"], get_config())
    contract = {
        "version": CONTRACT_VERSION,
        "artifact_version": metadata.artifact_version,
        "files": {name: _file_hash(directory / name) for name in REQUIRED_FILES},
        "runtime_config": schema["runtime_config"],
        "runtime_sources": sources,
        "runtime_libraries": runtime_library_versions(),
        "state_semantics": semantics,
        "temperature_policy": "disabled_identity_v1",
    }
    (directory / CONTRACT_FILE).write_text(json.dumps(contract, indent=2, allow_nan=False), encoding="utf-8")
