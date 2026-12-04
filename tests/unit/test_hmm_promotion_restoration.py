"""Promotion regression tests with synthetic bundles and temporary pointers."""
from __future__ import annotations

import json
import hashlib
import pytest

from neutralgrid.models import artifacts
from neutralgrid.models.hmm import retrain_orchestration as ro
from test_hmm_retrain_entrypoint_contract import _sealed_artifact


@pytest.fixture(autouse=True)
def isolated_manifest_pointer(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "_manifest_path", lambda: tmp_path / "artifact_manifest.json")


def test_valid_modern_candidate_promotes_through_actual_gate(tmp_path, monkeypatch):
    path = _sealed_artifact(tmp_path)
    pointer = tmp_path / "artifact_manifest.json"
    monkeypatch.setattr(artifacts, "_manifest_path", lambda: pointer)
    metrics, promoted, reasons = ro.evaluate_and_maybe_promote(
        version=path.name, artifact_path=path, requested_symbols=50,
        fetched_datasets={}, window_days=180, actual_window_days=180.0,
        canonical_mode=True, accepted_count=50, trained_count=50, probe_count=60)
    assert promoted, reasons
    assert reasons == []
    assert metrics["predictive_quality_status"] == "not_established"
    assert json.loads(pointer.read_text())["hmm"]["active_version"] == path.name


def test_direct_valid_promotion_retains_other_manifest_sections_and_bundle(tmp_path):
    path = _sealed_artifact(tmp_path)
    pointer = tmp_path / "artifact_manifest.json"
    pointer.write_text(json.dumps({"schema_version": "1.0.0", "utility": {"version": "keep"},
                                  "hmm": {"active_version": "old"}}))
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir()}
    artifacts.promote_hmm_version(path.name, path)
    assert json.loads(pointer.read_text())["utility"] == {"version": "keep"}
    assert json.loads(pointer.read_text())["hmm"]["active_version"] == path.name
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir()} == before


@pytest.mark.parametrize("damage", ["low_rate", "nan_rate", "empty_folds", "chronology",
                                    "convergence", "short_span", "wrong_window", "wrong_count",
                                    "tampered_component"])
def test_direct_writer_cannot_bypass_retained_guards(tmp_path, damage):
    def mutate(metadata, features):
        metrics = metadata.eval_metrics
        if damage == "low_rate":
            metrics["mean_pass_rate"] = metrics["splits"][0]["pass_rate"] = 0.49
        elif damage == "nan_rate":
            # Save is independently fail-closed for non-finite modern metadata.
            metrics["mean_pass_rate"] = "nan"
        elif damage == "empty_folds":
            metrics.update(num_splits=0, splits=[])
        elif damage == "chronology":
            metrics["splits"][0]["test_start_utc"] = metrics["splits"][0]["train_end_utc"]
        elif damage == "convergence":
            metadata.training_manifest["convergence_monitor"]["termination_reason"] = "iteration_limit"
        elif damage == "short_span":
            metadata.training_manifest["symbols"]["S0"]["used_start_utc"] = "2025-06-01T00:00:00+00:00"
        elif damage == "wrong_window":
            metadata.canonical_metadata["window_days"] = 179
        elif damage == "wrong_count":
            metadata.canonical_metadata["accepted_count"] = 49
    path = _sealed_artifact(tmp_path, mutate)
    pointer = tmp_path / "artifact_manifest.json"
    pointer.write_text('{"hmm":{"active_version":"prior"}}')
    before = pointer.read_bytes()
    if damage == "tampered_component":
        model = path / "model.joblib"
        model.write_bytes(model.read_bytes() + b"tamper")
    with pytest.raises(ValueError):
        artifacts.promote_hmm_version(path.name, path)
    assert pointer.read_bytes() == before


def test_atomic_manifest_failure_retains_prior_pointer_and_cleans_temp(tmp_path, monkeypatch):
    path = _sealed_artifact(tmp_path)
    pointer = tmp_path / "artifact_manifest.json"
    pointer.write_text('{"hmm":{"active_version":"prior"}}')
    before = pointer.read_bytes()
    def denied_replace(source, destination):
        raise OSError("injected atomic publication failure")
    monkeypatch.setattr(artifacts.os, "replace", denied_replace)
    with pytest.raises(OSError, match="injected atomic"):
        artifacts.promote_hmm_version(path.name, path)
    assert pointer.read_bytes() == before
    assert not list(tmp_path.glob(".manifest_*.tmp"))


@pytest.mark.parametrize("rate,span", [(0.50, 162.0), (0.8, 180.0)])
def test_existing_inclusive_thresholds_pass(tmp_path, rate, span):
    import pandas as pd
    def mutate(metadata, features):
        metadata.eval_metrics["mean_pass_rate"] = rate
        metadata.eval_metrics["splits"][0]["pass_rate"] = rate
        for evidence in metadata.training_manifest["symbols"].values():
            evidence["completed_end_utc"] = (pd.Timestamp(evidence["used_start_utc"]) + pd.Timedelta(days=span)).isoformat()
    path = _sealed_artifact(tmp_path, mutate)
    artifacts.promote_hmm_version(path.name, path)
    assert json.loads((tmp_path / "artifact_manifest.json").read_text())["hmm"]["active_version"] == path.name


@pytest.mark.parametrize("requested", [None, 50, 101, 102])
def test_direct_noncanonical_promotion_requires_original_request_evidence(tmp_path, requested):
    def mutate(metadata, features):
        metadata.canonical_metadata = None
        if requested is not None:
            metadata.training_manifest["requested_symbol_count"] = requested
    path = _sealed_artifact(tmp_path, mutate)
    pointer = tmp_path / "artifact_manifest.json"
    if requested is None:
        with pytest.raises(ValueError, match="requested-symbol evidence unavailable"):
            artifacts.promote_hmm_version(path.name, path)
        assert not pointer.exists()
    elif requested == 50:
        artifacts.promote_hmm_version(path.name, path)
        assert json.loads(pointer.read_text())["hmm"]["active_version"] == path.name
    elif requested == 101:
        # Retain the pre-existing floor requested // 2 (101 // 2 == 50).
        artifacts.promote_hmm_version(path.name, path)
        assert json.loads(pointer.read_text())["hmm"]["active_version"] == path.name
    else:
        with pytest.raises(ValueError, match="trained_symbol_coverage"):
            artifacts.promote_hmm_version(path.name, path)
        assert not pointer.exists()
