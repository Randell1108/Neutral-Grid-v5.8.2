"""Normalized, additive provenance records for sealed HMM bundles.

The HMM bundle contract (``bundle_contract.json``) is immutable: adding fields
to it would require a contract version bump and invalidate every frozen
artifact. This module therefore writes a separate sidecar OUTSIDE the sealed
artifact directory. It copies the provenance the bundle already records
(pipeline version, code commit, training window, component and source hashes)
into one comparable record, and can be run over existing artifacts without
retraining.

Dedup: the record is deterministic. If the target sidecar already carries the
same ``content_sha256`` the write is skipped. The index is rebuilt from the
sidecars and keyed by ``artifact_version``.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping

PROVENANCE_SCHEMA = "neutralgrid_hmm_provenance_v1"
INDEX_SCHEMA = "neutralgrid_hmm_provenance_index_v1"
PROVENANCE_SUFFIX = ".provenance.json"
INDEX_FILE = "index.json"
COMPONENT_FILES = (
    "model.joblib",
    "scaler.joblib",
    "metadata.json",
    "feature_schema.json",
    "state_means.npy",
    "eval.json",
    "temperature_scaler.json",
)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    return _sha256_bytes(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    )


def _read_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return payload


def _atomic_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            try:
                os.remove(name)
            except OSError:
                pass


def _environment() -> Dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }



def build_hmm_provenance(
    artifact_dir: Path,
    *,
    capture_environment: bool = False,
) -> Dict[str, Any]:
    """Build one deterministic provenance record from a sealed HMM bundle.

    Only reads files that already exist in the artifact. ``capture_environment``
    is set by the training hook (the process that trained the model); the
    backfill leaves it null because the original environment is unrecoverable.
    """
    artifact_dir = Path(artifact_dir)
    metadata_path = artifact_dir / "metadata.json"
    contract_path = artifact_dir / "bundle_contract.json"
    if not metadata_path.is_file():
        raise ValueError(f"HMM artifact has no metadata.json: {artifact_dir}")
    metadata = _read_json(metadata_path)
    contract = _read_json(contract_path) if contract_path.is_file() else {}
    training_manifest = metadata.get("training_manifest")
    if not isinstance(training_manifest, dict):
        training_manifest = {}

    components: Dict[str, str] = {}
    missing_components: list[str] = []
    for name in COMPONENT_FILES:
        candidate = artifact_dir / name
        if candidate.is_file():
            components[name] = _sha256_file(candidate)
        else:
            missing_components.append(name)
    contract_files = contract.get("files")
    components_verified: bool | None = None
    if isinstance(contract_files, dict):
        components_verified = all(
            components.get(name) == digest for name, digest in contract_files.items()
        )

    symbols = metadata.get("symbols_used")
    symbol_list = [str(item) for item in symbols] if isinstance(symbols, list) else []

    recorded: Dict[str, Any] = {
        "pipeline_version": metadata.get("pipeline_version"),
        "code_commit": metadata.get("code_commit"),
        "trained_at_utc": metadata.get("trained_at_utc"),
        "training_start_utc": metadata.get("training_start_utc"),
        "training_end_utc": metadata.get("training_end_utc"),
        "model_type": metadata.get("model_type"),
        "model_params": metadata.get("model_params"),
        "features": metadata.get("features"),
        "feature_schema": metadata.get("feature_schema"),
        "timeframes_used": metadata.get("timeframes_used"),
        "hmm_contract_version": metadata.get("hmm_contract_version"),
        "total_samples": metadata.get("total_samples"),
        "num_sequences": metadata.get("num_sequences"),
        "symbol_count": len(symbol_list) or None,
        "symbols_sha256": (
            _canonical_sha256({"symbols": sorted(symbol_list)})
            if symbol_list else None
        ),
        "fit_feature_sha256": training_manifest.get("fit_feature_sha256"),
        "training_sources_sha256": (
            _canonical_sha256(training_manifest["training_sources"])
            if isinstance(training_manifest.get("training_sources"), dict) else None
        ),
        "runtime_sources_sha256": (
            _canonical_sha256(contract["runtime_sources"])
            if isinstance(contract.get("runtime_sources"), dict) else None
        ),
        "runtime_libraries_sha256": (
            _canonical_sha256(contract["runtime_libraries"])
            if isinstance(contract.get("runtime_libraries"), dict) else None
        ),
        "runtime_config_sha256": (
            _canonical_sha256(contract["runtime_config"])
            if isinstance(contract.get("runtime_config"), dict) else None
        ),
    }

    record: Dict[str, Any] = {
        "schema": PROVENANCE_SCHEMA,
        "artifact_version": metadata.get("artifact_version") or artifact_dir.name,
        "artifact_kind": "hmm",
        "bundle_contract_sha256": (
            _sha256_file(contract_path) if contract_path.is_file() else None
        ),
        "component_sha256": components,
        "recorded": recorded,
        "capture": {
            "method": "train_time_hook" if capture_environment else "materialized_backfill",
            "captured_at_training": bool(capture_environment),
            "environment": _environment() if capture_environment else None,
            "components_verified": components_verified,
            "missing_components": missing_components,
            "evidence": {
                "verified": [
                    name for name, ok in (
                        ("bundle_contract", bool(contract)),
                        ("component_files", components_verified is True),
                    ) if ok
                ],
                "unavailable": [
                    item for item, unavailable in (
                        ("training_environment", not capture_environment),
                        ("missing_components", bool(missing_components)),
                    ) if unavailable
                ],
            },
        },
    }
    record["content_sha256"] = _canonical_sha256(record)
    return record


def provenance_path(provenance_root: Path, artifact_version: str) -> Path:
    return Path(provenance_root) / f"{artifact_version}{PROVENANCE_SUFFIX}"


def write_hmm_provenance(
    artifact_dir: Path,
    *,
    provenance_root: Path | None = None,
    capture_environment: bool = False,
) -> Path:
    """Write the sidecar atomically; skip when the content is unchanged."""
    artifact_dir = Path(artifact_dir)
    record = build_hmm_provenance(
        artifact_dir, capture_environment=capture_environment
    )
    root = Path(provenance_root) if provenance_root is not None else (
        artifact_dir.parent.parent / "provenance" / "hmm"
    )
    target = provenance_path(root, str(record["artifact_version"]))
    if target.is_file():
        try:
            existing = _read_json(target)
        except (OSError, ValueError):
            existing = None
        if isinstance(existing, dict) and existing.get("content_sha256") == record["content_sha256"]:
            return target
    _atomic_write(target, record)
    return target


def _current_sources() -> Dict[str, Any]:
    try:
        from neutralgrid.models.hmm.contracts import (
            runtime_library_versions,
            runtime_source_hashes,
            training_source_hashes,
        )

        return {
            "training_sources": training_source_hashes(),
            "runtime_sources": runtime_source_hashes(),
            "runtime_libraries": runtime_library_versions(),
        }
    except Exception:
        return {}


def _digest_match(recorded_digest: Any, current: Any) -> bool | None:
    if not isinstance(recorded_digest, str) or not isinstance(current, dict):
        return None
    return recorded_digest == _canonical_sha256(current)


def write_provenance_index(
    provenance_root: Path,
    hmm_root: Path,
    *,
    current_sources: Mapping[str, Any] | None = None,
) -> Path:
    """Rebuild the comparison index from the sidecars (dedup by version)."""
    root = Path(provenance_root)
    rows: Dict[str, Dict[str, Any]] = {}
    for path in sorted(root.glob(f"*{PROVENANCE_SUFFIX}")):
        try:
            record = _read_json(path)
        except (OSError, ValueError):
            continue
        recorded = record.get("recorded") or {}
        version = str(record.get("artifact_version") or path.name.removesuffix(PROVENANCE_SUFFIX))
        rows[version] = {
            "artifact_version": version,
            "trained_at_utc": recorded.get("trained_at_utc"),
            "pipeline_version": recorded.get("pipeline_version"),
            "code_commit": recorded.get("code_commit"),
            "model_type": recorded.get("model_type"),
            "feature_schema": recorded.get("feature_schema"),
            "total_samples": recorded.get("total_samples"),
            "content_sha256": record.get("content_sha256"),
            "recorded": recorded,
        }
    sources = dict(current_sources) if current_sources is not None else _current_sources()
    for row in rows.values():
        recorded = row.pop("recorded", {})
        row["source_match"] = {
            "training_sources": _digest_match(
                recorded.get("training_sources_sha256"),
                sources.get("training_sources"),
            ),
            "runtime_sources": _digest_match(
                recorded.get("runtime_sources_sha256"),
                sources.get("runtime_sources"),
            ),
            "runtime_libraries": _digest_match(
                recorded.get("runtime_libraries_sha256"),
                sources.get("runtime_libraries"),
            ),
        }
    payload = {
        "schema": INDEX_SCHEMA,
        "hmm_root": str(Path(hmm_root)),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "record_count": len(rows),
        "records": [rows[key] for key in sorted(rows)],
    }
    target = root / INDEX_FILE
    _atomic_write(target, payload)
    return target


def materialize_hmm_provenance(
    hmm_root: Path,
    provenance_root: Path,
    *,
    capture_environment: bool = False,
) -> Dict[str, int]:
    """Write sidecars for every sealed bundle under ``hmm_root``."""
    written = 0
    unchanged = 0
    skipped = 0
    for candidate in sorted(Path(hmm_root).iterdir()):
        if not candidate.is_dir() or not candidate.name.startswith("rolling_180d_"):
            continue
        if not (candidate / "metadata.json").is_file():
            skipped += 1
            continue
        target = provenance_path(provenance_root, candidate.name)
        previous = None
        if target.is_file():
            try:
                previous = _read_json(target)
            except (OSError, ValueError):
                previous = None
        write_hmm_provenance(
            candidate,
            provenance_root=provenance_root,
            capture_environment=capture_environment,
        )
        current = _read_json(target)
        if isinstance(previous, dict) and (
            previous.get("content_sha256") == current.get("content_sha256")
        ):
            unchanged += 1
        else:
            written += 1
    write_provenance_index(provenance_root, hmm_root)
    return {"written": written, "unchanged": unchanged, "skipped": skipped}
