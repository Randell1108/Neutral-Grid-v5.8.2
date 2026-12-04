"""HMM provenance sidecars: deterministic, dedup, and independent of training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from neutralgrid.models.hmm.provenance import (
    PROVENANCE_SCHEMA,
    build_hmm_provenance,
    materialize_hmm_provenance,
    provenance_path,
    write_hmm_provenance,
)

VERSION = "rolling_180d_20990101_000000"


def _bundle(root: Path) -> Path:
    artifact = root / "artifacts" / "hmm" / VERSION
    artifact.mkdir(parents=True)
    payloads = {
        "model.joblib": b"model-bytes",
        "scaler.joblib": b"scaler-bytes",
        "feature_schema.json": json.dumps({"features": ["r_t"]}).encode(),
        "state_means.npy": b"means-bytes",
        "eval.json": json.dumps({"auc": 0.6}).encode(),
        "temperature_scaler.json": json.dumps({"temperature": 1.0}).encode(),
    }
    for name, payload in payloads.items():
        (artifact / name).write_bytes(payload)
    metadata = {
        "artifact_version": VERSION,
        "pipeline_version": "5.8.2",
        "code_commit": "deadbeef",
        "trained_at_utc": "2099-01-01T00:00:00+00:00",
        "training_start_utc": "2098-07-01T00:00:00+00:00",
        "training_end_utc": "2099-01-01T00:00:00+00:00",
        "model_type": "GaussianHMM",
        "model_params": {"n_components": 4},
        "features": ["r_t", "vol_t"],
        "feature_schema": "v2",
        "timeframes_used": ["15m"],
        "hmm_contract_version": 1,
        "total_samples": 1000,
        "num_sequences": 2,
        "symbols_used": ["BBBUSDT", "AAAUSDT"],
        "training_manifest": {
            "fit_feature_sha256": "f" * 64,
            "training_sources": {"models/hmm/train.py": "a" * 64},
        },
    }
    (artifact / "metadata.json").write_bytes(
        json.dumps(metadata).encode("utf-8")
    )
    contract = {
        "files": {
            name: hashlib.sha256((artifact / name).read_bytes()).hexdigest()
            for name in [*payloads, "metadata.json"]
        },
        "runtime_sources": {"models/hmm/inference.py": "b" * 64},
        "runtime_libraries": {"numpy": "2.4.1"},
        "runtime_config": {"hmm": {"n_components": 4}},
    }
    (artifact / "bundle_contract.json").write_bytes(
        json.dumps(contract).encode("utf-8")
    )
    return artifact


def test_build_is_deterministic_and_dedups_unchanged_writes(tmp_path: Path) -> None:
    artifact = _bundle(tmp_path)
    first = build_hmm_provenance(artifact)
    second = build_hmm_provenance(artifact)
    assert first["schema"] == PROVENANCE_SCHEMA
    assert first["artifact_version"] == VERSION
    assert first["recorded"]["symbol_count"] == 2
    assert first["capture"]["components_verified"] is True
    assert first["content_sha256"] == second["content_sha256"]

    root = tmp_path / "provenance"
    target = write_hmm_provenance(artifact, provenance_root=root)
    assert target == provenance_path(root, VERSION)
    assert not target.is_relative_to(artifact)
    before = target.read_bytes()
    write_hmm_provenance(artifact, provenance_root=root)
    assert target.read_bytes() == before


def test_component_change_changes_content_hash(tmp_path: Path) -> None:
    artifact = _bundle(tmp_path)
    before = build_hmm_provenance(artifact)["content_sha256"]
    (artifact / "model.joblib").write_bytes(b"different-model")
    after = build_hmm_provenance(artifact)
    assert after["content_sha256"] != before
    assert after["capture"]["components_verified"] is False


def test_materializer_dedups_and_indexes(tmp_path: Path) -> None:
    artifact = _bundle(tmp_path)
    hmm_root = artifact.parent
    provenance_root = tmp_path / "provenance"
    first = materialize_hmm_provenance(hmm_root, provenance_root)
    assert first == {"written": 1, "unchanged": 0, "skipped": 0}
    second = materialize_hmm_provenance(hmm_root, provenance_root)
    assert second == {"written": 0, "unchanged": 1, "skipped": 0}
    index = json.loads((provenance_root / "index.json").read_text(encoding="utf-8"))
    assert index["record_count"] == 1
    row = index["records"][0]
    assert row["artifact_version"] == VERSION
    assert set(row["source_match"]) == {
        "training_sources", "runtime_sources", "runtime_libraries"
    }


def test_training_hook_captures_environment(tmp_path: Path) -> None:
    artifact = _bundle(tmp_path)
    record = build_hmm_provenance(artifact, capture_environment=True)
    assert record["capture"]["method"] == "train_time_hook"
    assert record["capture"]["environment"]["python"]
