"""Actual artifact-loader tests; synthetic parameters only, no estimator fits."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import RobustScaler

from neutralgrid.core import config as config_module
from neutralgrid.data import features as features_module
from neutralgrid.models import artifacts
from neutralgrid.models.hmm import contracts, inference, schema


@pytest.fixture
def config(monkeypatch, tmp_path):
    cfg = config_module.Config(base_dir=tmp_path)
    monkeypatch.setattr(config_module, "get_config", lambda: cfg)
    monkeypatch.setattr(schema, "get_config", lambda: cfg)
    monkeypatch.setattr(inference, "get_config", lambda: cfg)
    monkeypatch.setattr(features_module, "get_config", lambda: cfg)
    return cfg


def components():
    model = GaussianHMM(n_components=3, covariance_type="diag")
    model.n_features = 5
    model.startprob_ = np.array([0.3, 0.3, 0.4])
    model.transmat_ = np.array([[.8, .1, .1], [.1, .8, .1], [.1, .1, .8]])
    model.means_ = np.array([[0., .1, 0., 10., .01], [.001, .2, 1., 40., .1], [-.001, .3, -2., 60., .2]])
    model._covars_ = np.ones((3, 5))
    scaler = RobustScaler(quantile_range=(25, 75))
    scaler.n_features_in_ = 5
    scaler.center_, scaler.scale_ = np.zeros(5), np.ones(5)
    means = scaler.inverse_transform(model.means_)
    trend, range_state = schema.infer_state_mapping(means, model.transmat_)
    metadata = artifacts.ArtifactMetadata(
        artifact_version="rolling_180d_20261028_010101", trained_at_utc="2026-10-28T01:01:01+00:00",
        features=list(schema.FEATURE_NAMES), feature_schema="v2", model_type="GaussianHMM", timeframes_used=["15m"],
        model_params={"n_components": 3, "covariance_type": "diag"},
        transform_type="RobustScaler", transform_params={"quantile_range": [25, 75]},
        state_mapping={"trend": trend, "range": range_state}, hmm_contract_version=1,
        eval_metrics={"mean_pass_rate": 1.0, "pass_mode": "soft"},
        canonical_metadata={"accepted_count": 50, "trained_count": 50},
        symbols_used=["SYNTHETIC_A", "SYNTHETIC_B", "SYNTHETIC_C"], num_sequences=3, total_samples=6,
    )
    features = schema.get_feature_schema()
    metadata.training_manifest = {
        "version": 1, "timeframe": "15m", "purpose": "synthetic_test_parameters",
        "runtime_config": features["runtime_config"], "runtime_sources": contracts.runtime_source_hashes(),
        "training_sources": contracts.training_source_hashes(),
        "library_versions": contracts.runtime_library_versions(), "sequence_lengths": [2, 2, 2],
        "total_samples": 6, "trained_symbols": metadata.symbols_used,
    }
    features["training_stats"] = {"runtime_config": features["runtime_config"], "training_manifest": metadata.training_manifest,
                                  "sequence_lengths": [2, 2, 2], "total_samples": 6}
    return model, scaler, metadata, features, means


def save_bundle(tmp_path, values=None):
    model, scaler, md, features, means = values or components()
    path = tmp_path / md.artifact_version
    artifacts.save_artifact(path, model, scaler, md, features, md.eval_metrics, means)
    return path


def rehash(path, filename):
    contract_path = path / contracts.CONTRACT_FILE
    contract = json.loads(contract_path.read_text())
    contract["files"][filename] = hashlib.sha256((path / filename).read_bytes()).hexdigest()
    contract_path.write_text(json.dumps(contract))


def test_modern_loader_roundtrip_complete_metadata(config, tmp_path):
    path = save_bundle(tmp_path)
    loaded = artifacts.load_artifact(path, hmm_compatibility="strict")
    assert loaded["contract_status"] == "verified_modern_v1"
    assert loaded["metadata"].canonical_metadata["trained_count"] == 50
    assert loaded["metadata"].training_manifest["purpose"] == "synthetic_test_parameters"
    assert set(loaded["bundle_contract"]["files"]) == set(contracts.REQUIRED_FILES)


@pytest.mark.parametrize("filename", contracts.REQUIRED_FILES)
@pytest.mark.parametrize("damage", ["missing", "modified"])
def test_damage_rejected_before_unpickle(config, tmp_path, monkeypatch, filename, damage):
    path = save_bundle(tmp_path)
    target = path / filename
    if damage == "missing":
        target.unlink()
    elif filename == "metadata.json":
        md = json.loads(target.read_text())
        md["code_commit"] = "changed"
        target.write_text(json.dumps(md))
    else:
        target.write_bytes(target.read_bytes() + b"\nchanged")
    monkeypatch.setattr(joblib, "load", lambda *a, **k: pytest.fail("unpickle reached before integrity check"))
    with pytest.raises((ValueError, FileNotFoundError)):
        artifacts.load_artifact(path, hmm_compatibility="strict")


@pytest.mark.parametrize("marker", [None, False, 0, 2, "1"])
def test_malformed_marker_never_legacy(config, tmp_path, marker):
    path = save_bundle(tmp_path)
    md_path = path / "metadata.json"
    md = json.loads(md_path.read_text())
    md["hmm_contract_version"] = marker
    md_path.write_text(json.dumps(md))
    (path / contracts.CONTRACT_FILE).unlink()
    with pytest.raises(ValueError, match="contract"):
        artifacts.load_artifact(path, hmm_compatibility="legacy")


def test_removed_marker_and_manifest_still_detected_by_schema(config, tmp_path):
    path = save_bundle(tmp_path)
    md_path = path / "metadata.json"
    md = json.loads(md_path.read_text())
    md.pop("hmm_contract_version")
    md_path.write_text(json.dumps(md))
    (path / contracts.CONTRACT_FILE).unlink()
    with pytest.raises(ValueError, match="contract"):
        artifacts.load_artifact(path, hmm_compatibility="legacy")


@pytest.mark.parametrize("part", ["scaler", "means", "mapping", "transition", "covariance", "model_dimension"])
def test_component_inconsistency_rejected_even_after_rehash(config, tmp_path, part):
    path = save_bundle(tmp_path)
    filename = "model.joblib"
    if part == "scaler":
        filename = "scaler.joblib"
        scaler = joblib.load(path / filename)
        scaler.center_[0] = 99.
        joblib.dump(scaler, path / filename)
    elif part == "means":
        filename = "state_means.npy"
        means = np.load(path / filename)
        np.save(path / filename, means[::-1])
    elif part == "mapping":
        filename = "metadata.json"
        md = json.loads((path / filename).read_text())
        md["state_mapping"] = {"range": 0, "trend": 0}
        (path / filename).write_text(json.dumps(md))
    else:
        model = joblib.load(path / filename)
        if part == "transition":
            model.transmat_[0, 0] = float("nan")
        elif part == "covariance":
            model._covars_[0, 0] = -1.
        else:
            model.means_ = model.means_[:, :-1]
        joblib.dump(model, path / filename)
    rehash(path, filename)
    with pytest.raises(ValueError):
        artifacts.load_artifact(path, hmm_compatibility="strict")


def test_consistent_state_permutation_preserves_semantic_probabilities(config, tmp_path):
    values = components()
    first = artifacts.load_artifact(save_bundle(tmp_path / "first", values), hmm_compatibility="strict")
    model, scaler, md, features, means = copy.deepcopy(values)
    order = np.array([2, 0, 1])
    model.startprob_ = model.startprob_[order]
    model.transmat_ = model.transmat_[order][:, order]
    model.means_, model._covars_ = model.means_[order], model._covars_[order]
    means = means[order]
    trend, range_state = schema.infer_state_mapping(means, model.transmat_)
    md.state_mapping = {"trend": trend, "range": range_state}
    second = artifacts.load_artifact(save_bundle(tmp_path / "second", (model, scaler, md, features, means)), hmm_compatibility="strict")
    observations = np.array([[0., .12, 0., 11., .02], [.001, .2, 1., 40., .1]])
    p1 = first["model"].predict_proba(observations)[-1]
    p2 = second["model"].predict_proba(observations)[-1]
    for meaning in ("range", "trend"):
        assert p1[first["metadata"].state_mapping[meaning]] == pytest.approx(p2[second["metadata"].state_mapping[meaning]])


@pytest.mark.parametrize("section,key,value", [
    ("hmm", "vol_window", 30), ("hmm", "smooth_k", 8), ("hmm", "smooth_alpha", .8),
    ("hmm", "adaptive_transition_weight", .9), ("hmm", "direction_aware", False),
    ("hmm", "tail_correction_max_weight", 4.), ("indicators", "bb_std_dev", 3.),
    (None, "temperature_scaling_enabled", False),
])
def test_runtime_config_drift_rejected_on_load_and_cached_predict(config, tmp_path, section, key, value):
    path = save_bundle(tmp_path)
    predictor = inference.HMMRegimePredictor(path)
    setattr(getattr(config, section) if section else config, key, value)
    with pytest.raises(ValueError, match="configuration differs"):
        artifacts.load_artifact(path)
    with pytest.raises(ValueError, match="configuration differs"):
        predictor.predict(pd.DataFrame())


def test_modern_version_immutable(config, tmp_path):
    path = save_bundle(tmp_path)
    before = {p.name: p.read_bytes() for p in path.iterdir()}
    with pytest.raises(ValueError, match="immutable"):
        save_bundle(tmp_path)
    assert before == {p.name: p.read_bytes() for p in path.iterdir()}


def test_modern_directory_identity_required(config, tmp_path):
    model, scaler, md, features, means = components()
    with pytest.raises(ValueError, match="directory/version"):
        artifacts.save_artifact(tmp_path / "other", model, scaler, md, features, md.eval_metrics, means)


def test_explicit_legacy_structural_boundary(config, tmp_path, caplog):
    path = save_bundle(tmp_path)
    md_path, schema_path = path / "metadata.json", path / "feature_schema.json"
    md, features = json.loads(md_path.read_text()), json.loads(schema_path.read_text())
    md.pop("hmm_contract_version")
    features.pop("hmm_contract_version")
    features.pop("runtime_config")
    md_path.write_text(json.dumps(md)); schema_path.write_text(json.dumps(features))
    (path / contracts.CONTRACT_FILE).unlink()
    with pytest.raises(ValueError, match="legacy is inference-only"):
        artifacts.load_artifact(path, hmm_compatibility="strict")
    loaded = artifacts.load_artifact(path, hmm_compatibility="legacy")
    assert loaded["contract_status"] == "legacy_structural_only"
    assert loaded["bundle_contract"] is None
    assert "historical configuration" in caplog.text
    (path / "scaler.joblib").unlink()
    with pytest.raises(ValueError, match="RobustScaler"):
        artifacts.load_artifact(path, hmm_compatibility="legacy")


def test_promotion_never_treats_structural_integrity_as_quality(config, tmp_path, monkeypatch):
    path = save_bundle(tmp_path)
    monkeypatch.setattr(artifacts, "save_manifest", lambda *a, **k: pytest.fail("pointer write"))
    with pytest.raises(ValueError, match="Cannot promote"):
        artifacts.promote_hmm_version(path.name, path)


@pytest.mark.parametrize("failure", ["metadata", "publish"])
def test_generic_overwrite_failure_preserves_previous_bundle(config, tmp_path, monkeypatch, failure):
    path = tmp_path / "generic"
    md = artifacts.ArtifactMetadata(artifact_version="generic", trained_at_utc="2026-10-28", features=list(schema.FEATURE_NAMES), model_type="TestModel")
    artifacts.save_artifact(path, {"value": "old"}, None, md)
    before = {p.name: p.read_bytes() for p in path.iterdir()}
    if failure == "metadata":
        original = json.dump
        def fail_dump(obj, stream, *a, **k):
            if Path(stream.name).name == "metadata.json":
                raise OSError("injected metadata write failure")
            return original(obj, stream, *a, **k)
        monkeypatch.setattr(json, "dump", fail_dump)
    else:
        original_rename = Path.rename
        def fail_publish(source, target):
            if source.name.startswith(".staging_") and not source.name.endswith("_backup"):
                raise OSError("injected publication failure")
            return original_rename(source, target)
        monkeypatch.setattr(Path, "rename", fail_publish)
    with pytest.raises(OSError, match="injected"):
        artifacts.save_artifact(path, {"value": "new"}, None, md)
    assert before == {p.name: p.read_bytes() for p in path.iterdir()}
    assert list(tmp_path.iterdir()) == [path]


def test_concurrent_writer_lock_never_deletes_other_staging(config, tmp_path):
    path = tmp_path / "generic"
    lock = tmp_path / ".save_lock_generic"
    lock.mkdir()
    sentinel = lock / "owner"
    sentinel.write_text("other writer")
    md = artifacts.ArtifactMetadata(artifact_version="generic", trained_at_utc="2026-10-28", features=list(schema.FEATURE_NAMES), model_type="TestModel")
    with pytest.raises(FileExistsError):
        artifacts.save_artifact(path, {}, None, md)
    assert sentinel.read_text() == "other writer"


def candles(count=320):
    times = pd.date_range("2025-01-01", periods=count, freq="15min", tz="UTC")
    close = 100 + np.sin(np.arange(count) / 7) + np.arange(count) * .001
    return pd.DataFrame({"open_time": times, "close_time": times + pd.Timedelta(minutes=15) - pd.Timedelta(milliseconds=1),
                         "open": close, "high": close + 1, "low": close - 1, "close": close, "volume": np.ones(count)})


@pytest.mark.parametrize("adaptive", [False, True])
def test_complete_modern_inference_matches_prefix_ema_single_projection(config, tmp_path, adaptive):
    config.hmm.adaptive_transitions = adaptive
    config.hmm.tail_correction_enabled = False
    frame = candles()
    path = save_bundle(tmp_path)
    predictor = inference.HMMRegimePredictor(path)
    result = predictor.predict(frame)
    x, valid = inference.compute_hmm_features(frame)
    posteriors = predictor.model.predict_proba(predictor.scaler.transform(x[valid]))
    alpha = 2 / (config.hmm.smooth_k + 1)
    expected = posteriors[-config.hmm.smooth_k].copy()
    for row in posteriors[-config.hmm.smooth_k + 1:]:
        expected = alpha * row + (1 - alpha) * expected
    expected /= expected.sum()
    if adaptive:
        states = np.argmax(posteriors[-config.hmm.adaptive_transition_window:], axis=1)
        counts = np.full((3, 3), 1e-6)
        for a, b in zip(states[:-1], states[1:]):
            counts[a, b] += 1
        local = counts / counts.sum(axis=1, keepdims=True)
        weight = config.hmm.adaptive_transition_weight
        expected = expected @ ((1 - weight) * predictor.model.transmat_ + weight * local)
        expected /= expected.sum()
    np.testing.assert_allclose(result.posteriors, expected, rtol=1e-12, atol=1e-12)
    contract = json.loads((path / contracts.CONTRACT_FILE).read_text())
    assert result.artifact_contract_digest == contracts.bundle_contract_digest(contract)
    assert result.to_dict()["artifact_contract_status"] == "verified_modern_v1"


def test_modern_inference_accepts_exchange_epoch_milliseconds(config, tmp_path):
    predictor = inference.HMMRegimePredictor(save_bundle(tmp_path))
    frame = candles()
    first = predictor.predict(frame)
    for name in ("open_time", "close_time"):
        frame[name] = frame[name].astype("int64") // 1_000_000
    second = predictor.predict(frame)
    np.testing.assert_array_equal(first.posteriors, second.posteriors)


@pytest.mark.parametrize("issue", ["short_recent_segment", "invalid_latest", "future", "mask_hole"])
def test_modern_inference_rejects_unusable_latest_sequence(config, tmp_path, monkeypatch, issue):
    predictor = inference.HMMRegimePredictor(save_bundle(tmp_path))
    frame = candles()
    if issue == "short_recent_segment":
        frame = frame.drop(index=290)
    elif issue == "invalid_latest":
        frame.loc[frame.index[-1], "close"] = float("nan")
    elif issue == "future":
        delta = pd.Timestamp.now(tz="UTC").ceil("15min") - frame.open_time.iloc[-1]
        frame["open_time"] += delta
        frame["close_time"] += delta
    else:
        original = inference.compute_hmm_features
        def features_with_hole(df):
            x, valid = original(df)
            valid[-10] = False
            return x, valid
        monkeypatch.setattr(inference, "compute_hmm_features", features_with_hole)
    with pytest.raises(ValueError, match="history|latest candle|incomplete/future"):
        predictor.predict(frame)


def test_modern_inference_resets_features_at_gap(config, tmp_path):
    predictor = inference.HMMRegimePredictor(save_bundle(tmp_path))
    frame = candles(700).drop(index=300)
    full = predictor.predict(frame)
    latest = predictor.predict(frame.loc[frame.index > 300].reset_index(drop=True))
    np.testing.assert_array_equal(full.posteriors, latest.posteriors)


def test_modern_inference_rejects_temperature_replacement_after_cache(config, tmp_path):
    path = save_bundle(tmp_path)
    predictor = inference.HMMRegimePredictor(path)
    temp_path = path / "temperature_scaler.json"
    temperature = json.loads(temp_path.read_text())
    temperature["runtime_validated"] = True
    temp_path.write_text(json.dumps(temperature))
    with pytest.raises(ValueError, match="hash mismatch"):
        predictor.predict(candles())
    rehash(path, temp_path.name)
    with pytest.raises(ValueError, match="temperature policy"):
        artifacts.load_artifact(path, hmm_compatibility="strict")


def test_modern_inference_limit_override_rejected(config, tmp_path):
    predictor = inference.HMMRegimePredictor(save_bundle(tmp_path))
    with pytest.raises(ValueError, match="inference limit differs"):
        predictor.predict(candles(), infer_limit=79)


def test_failed_modern_metadata_write_never_publishes_bundle(config, tmp_path, monkeypatch):
    model, scaler, md, features, means = components()
    original = json.dump
    def fail_canonical_metadata(obj, stream, *a, **k):
        if isinstance(obj, dict) and obj.get("canonical_metadata"):
            raise OSError("injected complete metadata failure")
        return original(obj, stream, *a, **k)
    monkeypatch.setattr(json, "dump", fail_canonical_metadata)
    with pytest.raises(OSError, match="complete metadata"):
        save_bundle(tmp_path, (model, scaler, md, features, means))
    assert not list(tmp_path.iterdir())


def test_config_mutation_during_feature_computation_cannot_emit_result(config, tmp_path, monkeypatch):
    predictor = inference.HMMRegimePredictor(save_bundle(tmp_path))
    original = inference.compute_hmm_features
    def mutate_config(df):
        result = original(df)
        config.hmm.smooth_k += 1
        return result
    monkeypatch.setattr(inference, "compute_hmm_features", mutate_config)
    with pytest.raises(ValueError, match="configuration differs"):
        predictor.predict(candles())


def test_legacy_recorded_mapping_preserved_without_claiming_recomputed_provenance(config, tmp_path):
    path = save_bundle(tmp_path)
    md_path, schema_path = path / "metadata.json", path / "feature_schema.json"
    md, features = json.loads(md_path.read_text()), json.loads(schema_path.read_text())
    md.pop("hmm_contract_version")
    md["state_mapping"] = {"range": 1, "trend": 2}
    features.pop("hmm_contract_version")
    features.pop("runtime_config")
    md_path.write_text(json.dumps(md)); schema_path.write_text(json.dumps(features))
    (path / contracts.CONTRACT_FILE).unlink()
    predictor = inference.HMMRegimePredictor(path)
    assert predictor.range_state == 1
    result = predictor.predict(candles())
    assert result.artifact_contract_status == "legacy_structural_only"
    assert result.artifact_contract_digest is None


def test_modern_self_asserted_forecast_quality_does_not_unlock_promotion(config, tmp_path, monkeypatch):
    values = components()
    values[2].eval_metrics["predictive_quality_approved"] = True
    values[2].eval_metrics["accuracy"] = 1.0
    path = save_bundle(tmp_path, values)
    monkeypatch.setattr(artifacts, "save_manifest", lambda *a, **k: pytest.fail("pointer write"))
    with pytest.raises(ValueError, match="Cannot promote"):
        artifacts.promote_hmm_version(path.name, path)


@pytest.mark.parametrize("damage", [None, "missing_contract", "null_marker", "renamed"])
def test_legacy_or_generic_save_cannot_overwrite_modern_bundle(config, tmp_path, damage):
    path = save_bundle(tmp_path)
    if damage == "missing_contract":
        (path / contracts.CONTRACT_FILE).unlink()
    elif damage == "null_marker":
        md_path = path / "metadata.json"
        payload = json.loads(md_path.read_text())
        payload["hmm_contract_version"] = None
        md_path.write_text(json.dumps(payload))
    elif damage == "renamed":
        path = path.rename(path.with_name("renamed_bundle"))
    before = {p.name: p.read_bytes() for p in path.iterdir()}
    incoming = artifacts.ArtifactMetadata(artifact_version=path.name, trained_at_utc="2026-10-28", features=list(schema.FEATURE_NAMES), model_type="TestModel")
    with pytest.raises(ValueError, match="immutable"):
        artifacts.save_artifact(path, {"value": "replacement"}, None, incoming)
    assert before == {p.name: p.read_bytes() for p in path.iterdir()}


@pytest.mark.parametrize("field", ["runtime_config", "runtime_sources", "training_sources", "library_versions", "sequence_lengths", "trained_symbols"])
def test_training_receipt_contradiction_rejected_even_with_valid_hashes(config, tmp_path, field):
    path = save_bundle(tmp_path)
    md_path = path / "metadata.json"
    md = json.loads(md_path.read_text())
    md["training_manifest"][field] = [] if field in ("sequence_lengths", "trained_symbols") else {"incorrect": True}
    md_path.write_text(json.dumps(md))
    rehash(path, "metadata.json")
    with pytest.raises(ValueError, match="receipt"):
        artifacts.load_artifact(path, hmm_compatibility="strict")


def test_source_drift_between_training_receipt_and_save_is_rejected(config, tmp_path, monkeypatch):
    values = components()
    original = contracts.runtime_source_hashes()
    monkeypatch.setattr(contracts, "runtime_source_hashes", lambda: {**original, "data/features.py": "changed"})
    with pytest.raises(ValueError, match="receipt runtime source"):
        save_bundle(tmp_path, values)
    assert not list(tmp_path.iterdir())


def test_actual_regime_adapter_preserves_bundle_identity(config, tmp_path):
    from neutralgrid.validation.hmm_regime import infer_regime
    path = save_bundle(tmp_path)
    predictor = inference.HMMRegimePredictor(path)
    result = infer_regime(predictor, candles(), infer_limit=config.hmm.infer_limit)
    contract = json.loads((path / contracts.CONTRACT_FILE).read_text())
    assert result["artifact_contract_status"] == "verified_modern_v1"
    assert result["artifact_contract_digest"] == contracts.bundle_contract_digest(contract)


def test_modern_destination_appearing_during_serialization_is_preserved(config, tmp_path, monkeypatch):
    source = save_bundle(tmp_path / "existing")
    target = tmp_path / "new" / source.name
    expected = {p.name: p.read_bytes() for p in source.iterdir()}
    original = joblib.dump
    def publish_competing_bundle(*args, **kwargs):
        result = original(*args, **kwargs)
        if not target.exists():
            shutil.copytree(source, target)
        return result
    monkeypatch.setattr(joblib, "dump", publish_competing_bundle)
    with pytest.raises(ValueError, match="immutable"):
        save_bundle(target.parent)
    assert expected == {p.name: p.read_bytes() for p in target.iterdir()}
    assert list(target.parent.iterdir()) == [target]


def test_source_change_during_serialization_cannot_publish_bundle(config, tmp_path, monkeypatch):
    values = components()
    original_dump = joblib.dump
    sources = contracts.runtime_source_hashes()
    def change_source_receipt(*args, **kwargs):
        result = original_dump(*args, **kwargs)
        monkeypatch.setattr(contracts, "runtime_source_hashes", lambda: {**sources, "data/features.py": "changed"})
        return result
    monkeypatch.setattr(joblib, "dump", change_source_receipt)
    with pytest.raises(ValueError, match="receipt runtime source"):
        save_bundle(tmp_path, values)
    assert not list(tmp_path.iterdir())
