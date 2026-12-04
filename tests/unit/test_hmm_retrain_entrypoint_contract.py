"""Exercise actual retrain helpers with synthetic data and mocked training."""
from __future__ import annotations

import json
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest

from neutralgrid.cli import retrain as cli
from neutralgrid.models.hmm import retrain_orchestration as ro
from neutralgrid.models import artifacts
from neutralgrid.models.hmm import contracts


def _convergence():
    return dict(converged=True, termination_reason="objective_tolerance", n_iter=2,
                objective_history=[-100.0, -99.999], final_improvement=0.001, tolerance=0.01)


def _metrics():
    fold = dict(pass_rate=0.8, mean_range_prob=0.7, mean_trend_prob=0.2,
                n_train=100, n_test=50, train_end_utc="2026-01-01T00:00:00+00:00",
                test_start_utc="2026-01-01T00:15:00+00:00", convergence_monitor=_convergence())
    return dict(mean_pass_rate=0.8, mean_range_prob=0.7, mean_trend_prob=0.2,
                std_pass_rate=0.0, num_splits=1, splits=[fold])


def _artifact(tmp_path, metrics=None, trained=50):
    artifact = tmp_path / "rolling_180d_20260101_000000"
    artifact.mkdir(exist_ok=True)
    metadata = dict(eval_metrics=_metrics() if metrics is None else metrics,
                    symbols_used=[f"S{i}" for i in range(trained)],
                    num_sequences=trained,
                    training_manifest={"convergence_monitor": _convergence(),
                        "symbols": {f"S{i}": {"used_start_utc": "2025-01-01T00:00:00+00:00",
                            "completed_end_utc": "2025-06-30T00:00:00+00:00"} for i in range(trained)}})
    (artifact / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return artifact


def _evaluate(tmp_path, monkeypatch, metrics=None, **overrides):
    promote = Mock()
    monkeypatch.setattr(artifacts, "promote_hmm_version", promote)
    artifact = _artifact(tmp_path, metrics)
    args = dict(version=artifact.name, artifact_path=artifact, requested_symbols=50,
                fetched_datasets={f"S{i}": object() for i in range(50)},
                window_days=180, actual_window_days=180.0, canonical_mode=True,
                accepted_count=50, trained_count=50, probe_count=60)
    args.update(overrides)
    result = ro.evaluate_and_maybe_promote(**args)
    if result[1]:
        promote.assert_called_once_with(artifact.name, artifact)
    else:
        promote.assert_not_called()
    return result


def test_valid_admission_restores_promotion_without_accuracy_claim(tmp_path, monkeypatch):
    metrics, promoted, reasons = _evaluate(tmp_path, monkeypatch)
    assert promoted is True
    assert reasons == []
    assert metrics["admission_eligible"] is True
    assert metrics["predictive_quality_status"] == "not_established"


@pytest.mark.parametrize("rate", [float("nan"), float("inf"), float("-inf"), -0.1, 1.1, None, "0.8", True])
def test_invalid_admission_rate_fails_data_eligibility(tmp_path, monkeypatch, rate):
    metrics = _metrics()
    metrics["mean_pass_rate"] = rate
    result, promoted, reasons = _evaluate(tmp_path, monkeypatch, metrics)
    assert promoted is False
    assert result["admission_eligible"] is False
    assert any("mean_pass_rate" in reason for reason in reasons)


@pytest.mark.parametrize("change", [
    {"num_splits": 0, "splits": []}, {"num_splits": 2}, {"splits": [{}]},
    {"splits": [dict(_metrics()["splits"][0], n_test=0)]},
    {"splits": [dict(_metrics()["splits"][0], pass_rate=float("nan"))]},
    {"splits": [dict(_metrics()["splits"][0], test_start_utc="2025-12-31T00:00:00+00:00")]},
    {"mean_pass_rate": 0.9}, {"std_pass_rate": 0.2},
    {"splits": [dict(_metrics()["splits"][0], convergence_monitor={"converged": True})]},
])
def test_nonempty_chronological_fold_evidence_required(tmp_path, monkeypatch, change):
    metrics = _metrics()
    metrics.update(change)
    result, promoted, reasons = _evaluate(tmp_path, monkeypatch, metrics)
    assert promoted is False
    assert result["admission_eligible"] is False
    assert any("evaluation" in reason for reason in reasons)


@pytest.mark.parametrize("window", [None, float("nan"), float("inf"), -1.0])
def test_actual_window_must_be_known_and_finite(tmp_path, monkeypatch, window):
    result, _, reasons = _evaluate(tmp_path, monkeypatch, actual_window_days=window)
    assert result["admission_eligible"] is False
    assert any("actual_window_days" in reason for reason in reasons)


@pytest.mark.asyncio
@pytest.mark.parametrize("trained", [49, 50])
@pytest.mark.parametrize("failure", [None, "trainer", "metadata"])
async def test_cli_helper_forwards_canonical_contract_and_real_trained_count(tmp_path, monkeypatch, trained, failure):
    artifact = _artifact(tmp_path, trained=trained)
    config = SimpleNamespace(hmm=SimpleNamespace(n_components=4, n_iter=25, covariance_type="diag", tol=0.003, random_state=19),
        artifacts=SimpleNamespace(artifacts_dir=str(tmp_path), training_sets_dir=str(tmp_path)),
        resolve_path=lambda path: Path(path))
    monkeypatch.setattr(cli, "get_config", lambda: config)
    client = SimpleNamespace(close=AsyncMock())
    monkeypatch.setattr(cli, "BinanceClient", lambda: client)
    datasets = {f"S{i}": pd.DataFrame({"open_time": pd.date_range("2025-01-01", periods=2, freq="180D", tz="UTC")}) for i in range(50)}
    metadata = dict(accepted_count=50, accepted_symbols=list(datasets), probe_count=60)
    trainer = AsyncMock(return_value=(artifact, datasets))
    if failure == "trainer":
        trainer.side_effect = ValueError("synthetic fit rejected")
    elif failure == "metadata":
        monkeypatch.setattr(cli, "load_hmm_metadata", Mock(side_effect=ValueError("synthetic metadata rejected")))
    monkeypatch.setattr(cli, "train_from_market_data", trainer)
    monkeypatch.setattr(cli, "disable_temperature_scaling_artifact", Mock())
    monkeypatch.setattr(cli, "log_hmm_training_trial", Mock())
    gate = Mock(return_value=({}, False, ["predictive_quality_policy_not_approved"]))
    monkeypatch.setattr(cli, "evaluate_and_maybe_promote", gate)
    if failure:
        with pytest.raises(ValueError, match="synthetic"):
            await cli.retrain_with_rolling_window(list(datasets), artifact_dir=artifact,
                save_dataset=False, _override_datasets=datasets, _canonical_metadata=metadata)
        client.close.assert_awaited_once()
        gate.assert_not_called()
        return
    await cli.retrain_with_rolling_window(list(datasets), artifact_dir=artifact,
        save_dataset=False, _override_datasets=datasets, _canonical_metadata=metadata)
    assert trainer.await_args.kwargs["canonical_mode"] is True
    assert trainer.await_args.kwargs["canonical_metadata"] == metadata
    assert trainer.await_args.kwargs["n_iter"] == 25
    assert trainer.await_args.kwargs["tol"] == 0.003
    assert trainer.await_args.kwargs["random_state"] == 19
    assert trainer.await_args.kwargs["covariance_type"] == "diag"
    assert gate.call_args.kwargs["canonical_mode"] is True
    assert gate.call_args.kwargs["accepted_count"] == 50
    assert gate.call_args.kwargs["trained_count"] == trained
    assert gate.call_args.kwargs["probe_count"] == 60
    assert gate.call_args.kwargs["actual_window_days"] == 180.0
    client.close.assert_awaited_once()


def _sealed_artifact(tmp_path, mutate=None):
    # Hand-built estimator parameters: no fit, market input, or promotion.
    # Use the real staged saver so this fixture satisfies the entire modern
    # component/receipt contract rather than manually hashing placeholder files.
    import numpy as np
    from hmmlearn.hmm import GaussianHMM
    from sklearn.preprocessing import RobustScaler
    from neutralgrid.models.hmm import schema

    artifact = tmp_path / "rolling_180d_20260101_000000"
    model = GaussianHMM(n_components=3, covariance_type="diag")
    model.n_features = len(schema.FEATURE_NAMES)
    model.startprob_ = np.array([0.3, 0.3, 0.4])
    model.transmat_ = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    model.means_ = np.array([[0., .1, 0., 10., .01], [.001, .2, 1., 40., .1], [-.001, .3, -2., 60., .2]])
    model._covars_ = np.ones((3, len(schema.FEATURE_NAMES)))
    scaler = RobustScaler(quantile_range=(25, 75))
    scaler.n_features_in_ = len(schema.FEATURE_NAMES)
    scaler.center_, scaler.scale_ = np.zeros(scaler.n_features_in_), np.ones(scaler.n_features_in_)
    means = scaler.inverse_transform(model.means_)
    trend, range_state = schema.infer_state_mapping(means, model.transmat_)
    features = schema.get_feature_schema()
    symbols = [f"S{i}" for i in range(50)]
    receipt = dict(version=1, timeframe="15m", purpose="synthetic_test_parameters",
        runtime_config=features["runtime_config"], runtime_sources=contracts.runtime_source_hashes(),
        training_sources=contracts.training_source_hashes(), library_versions=contracts.runtime_library_versions(),
        trained_symbols=symbols, sequence_lengths=[2] * 50, total_samples=100,
        convergence_monitor=_convergence(), symbols={symbol: {
            "used_start_utc": "2025-01-01T00:00:00+00:00", "completed_end_utc": "2025-06-30T00:00:00+00:00",
            "used_rows": 2, "segment_lengths": [2]} for symbol in symbols})
    features["training_stats"] = dict(runtime_config=features["runtime_config"],
        training_manifest=receipt, sequence_lengths=[2] * 50, total_samples=100)
    metadata = artifacts.ArtifactMetadata(artifact_version=artifact.name,
        trained_at_utc="2026-01-01T00:00:00+00:00", features=list(schema.FEATURE_NAMES),
        feature_schema=features["feature_schema"], model_type="GaussianHMM", timeframes_used=["15m"],
        model_params={"n_components": 3, "covariance_type": "diag"},
        transform_type="RobustScaler", transform_params={"quantile_range": [25, 75]},
        state_mapping={"trend": trend, "range": range_state}, hmm_contract_version=1,
        eval_metrics=_metrics(), symbols_used=symbols, num_sequences=50, total_samples=100,
        training_manifest=receipt, canonical_metadata={"accepted_symbols": symbols, "accepted_count": 50,
            "trained_symbols": symbols, "trained_count": 50, "probe_count": 60})
    if mutate is not None:
        mutate(metadata, features)
    artifacts.save_artifact(artifact, model, scaler, metadata, features, metadata.eval_metrics, means)
    assert artifacts.load_artifact(artifact, hmm_compatibility="strict")["contract_status"] == "verified_modern_v1"
    return artifact


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, "trainer", "metadata"])
async def test_actual_script_main_preserves_sealed_bundle_and_real_counts(tmp_path, monkeypatch, failure):
    script = Path(__file__).resolve().parents[2] / "retrain_hmm.py"
    spec = importlib.util.spec_from_file_location("audit_retrain_hmm_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    artifact = _sealed_artifact(tmp_path)
    hashes_before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in artifact.iterdir()}
    import copy
    from neutralgrid.core.config import get_config
    config = copy.deepcopy(get_config())
    config.base_dir = tmp_path
    config.hmm.n_components = 4
    config.hmm.covariance_type = "diag"
    config.hmm.tol = 0.003
    config.hmm.random_state = 19
    config.artifacts.artifacts_dir = str(tmp_path)
    config.artifacts.cache_dir = str(tmp_path)
    monkeypatch.setattr(artifacts, "_manifest_path", lambda: tmp_path / "artifact_manifest.json")
    monkeypatch.setattr("neutralgrid.core.config.get_config", lambda: config)
    args = SimpleNamespace(symbols=50, bars=1000, n_components=4, n_iter=20,
        force_refresh=False, canonical=True, artifact_dir=str(artifact), cache_dir=None,
        no_promote=False, run_cpcv=False, sweep_thresholds=False, utility_sweep=False,
        stability_check=False)
    monkeypatch.setattr(module, "parse_args", lambda: args)
    client = SimpleNamespace(check_connection=AsyncMock(return_value={"connected": True}), close=AsyncMock())
    monkeypatch.setattr(module, "BinanceClient", lambda: client)
    symbols = [f"S{i}" for i in range(50)]
    datasets = {symbol: pd.DataFrame({"close": [1.0]}) for symbol in symbols}
    canonical_metadata = dict(accepted_symbols=symbols, accepted_count=50, probe_count=60)
    probe = SimpleNamespace(ranked_symbols=symbols + [f"P{i}" for i in range(10)], selection_time_utc="2026-01-01")
    monkeypatch.setattr(module, "build_frozen_probe_universe", AsyncMock(return_value=probe))
    monkeypatch.setattr(module, "ensure_canonical_store_coverage", AsyncMock(return_value={}))
    monkeypatch.setattr(module, "freeze_run_boundary", Mock(return_value=object()))
    monkeypatch.setattr(module, "screen_probe_universe", Mock(return_value=SimpleNamespace(accepted=symbols)))
    monkeypatch.setattr(module, "freeze_training_slice", Mock(return_value=SimpleNamespace(datasets=datasets, metadata=canonical_metadata)))
    trainer = AsyncMock(return_value=(artifact, datasets))
    if failure == "trainer":
        trainer.side_effect = ValueError("synthetic fit rejected")
    elif failure == "metadata":
        monkeypatch.setattr(ro, "load_hmm_metadata", Mock(side_effect=ValueError("synthetic metadata rejected")))
    monkeypatch.setattr(module, "train_from_market_data", trainer)
    monkeypatch.setattr(ro, "log_hmm_training_trial", Mock())
    actual_gate = ro.evaluate_and_maybe_promote
    gate = Mock(wraps=actual_gate)
    monkeypatch.setattr(ro, "evaluate_and_maybe_promote", gate)
    if failure:
        with pytest.raises(SystemExit) as error:
            await module.main()
        assert error.value.code == 1
        client.close.assert_awaited_once()
        gate.assert_not_called()
        assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in artifact.iterdir()} == hashes_before
        return
    await module.main()
    assert trainer.await_args.kwargs["canonical_mode"] is True
    assert trainer.await_args.kwargs["canonical_metadata"] == canonical_metadata
    assert trainer.await_args.kwargs["n_iter"] == 20
    assert trainer.await_args.kwargs["tol"] == 0.003
    assert trainer.await_args.kwargs["random_state"] == 19
    assert gate.call_args.kwargs["trained_count"] == 50
    assert gate.call_args.kwargs["accepted_count"] == 50
    assert gate.call_args.kwargs["probe_count"] == 60
    assert gate.call_args.kwargs["actual_window_days"] == 180.0
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in artifact.iterdir()} == hashes_before
    client.close.assert_awaited_once()


@pytest.mark.parametrize("damage", ["missing", "malformed", "list"])
def test_missing_or_malformed_metadata_returns_blocked_status(tmp_path, damage):
    artifact = tmp_path / "candidate"
    artifact.mkdir()
    if damage != "missing":
        (artifact / "metadata.json").write_text("[1]" if damage == "list" else "{", encoding="utf-8")
    metrics, promoted, reasons = ro.evaluate_and_maybe_promote(version=artifact.name,
        artifact_path=artifact, requested_symbols=50, fetched_datasets={}, window_days=180)
    assert not promoted
    assert metrics["admission_eligible"] is False


def test_post_save_helpers_reject_downgrade_without_mutation(tmp_path):
    artifact = _sealed_artifact(tmp_path)
    path = artifact / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata.pop("hmm_contract_version")
    path.write_text(json.dumps(metadata), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in artifact.iterdir()}
    with pytest.raises(ValueError):
        ro.disable_temperature_scaling_artifact(artifact)
    with pytest.raises(ValueError):
        ro.sync_eval_json_from_metadata(artifact)
    assert {p.name: p.read_bytes() for p in artifact.iterdir()} == before


@pytest.mark.asyncio
async def test_cli_main_forwards_frozen_provenance_and_default_basket(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["neutralgrid-retrain"])
    config = SimpleNamespace(artifacts=SimpleNamespace(artifacts_dir=str(tmp_path)),
                             resolve_path=lambda path: Path(path))
    monkeypatch.setattr(cli, "get_config", lambda: config)
    client = SimpleNamespace(close=AsyncMock())
    monkeypatch.setattr(cli, "BinanceClient", lambda: client)
    symbols = [f"S{i}" for i in range(50)]
    probe = SimpleNamespace(ranked_symbols=symbols, selection_time_utc="2026-01-01")
    build = AsyncMock(return_value=probe)
    monkeypatch.setattr(cli, "build_frozen_probe_universe", build)
    monkeypatch.setattr(cli, "ensure_canonical_store_coverage", AsyncMock(return_value={}))
    monkeypatch.setattr(cli, "freeze_run_boundary", Mock(return_value=object()))
    monkeypatch.setattr(cli, "screen_probe_universe", Mock(return_value=SimpleNamespace(accepted=symbols)))
    metadata = dict(accepted_count=50, probe_count=60, dataset_files={"S0": {"sha256": "synthetic"}})
    datasets = {symbol: pd.DataFrame({"close": [1.0]}) for symbol in symbols}
    monkeypatch.setattr(cli, "freeze_training_slice", Mock(return_value=SimpleNamespace(
        datasets=datasets, metadata=metadata)))
    helper = AsyncMock(return_value=tmp_path / "candidate")
    monkeypatch.setattr(cli, "retrain_with_rolling_window", helper)
    await cli.main()
    assert build.await_args.kwargs["target_accepted"] == 50
    assert helper.await_args.kwargs["_canonical_metadata"] == metadata
    assert helper.await_args.kwargs["_override_datasets"] is datasets
    assert helper.await_args.kwargs["_research_only"] is False
    client.close.assert_awaited_once()


@pytest.mark.parametrize("monitor", [
    {"converged": True},
    dict(_convergence(), objective_history=[-100.0, -101.0]),
    dict(_convergence(), final_improvement=0.009),
    dict(_convergence(), termination_reason="iteration_limit"),
])
def test_false_or_unsupported_convergence_record_blocks_admission(tmp_path, monkeypatch, monitor):
    artifact = _artifact(tmp_path)
    path = artifact / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["training_manifest"]["convergence_monitor"] = monitor
    metadata["predictive_quality_approved"] = True
    path.write_text(json.dumps(metadata), encoding="utf-8")
    result, promoted, reasons = ro.evaluate_and_maybe_promote(version=artifact.name,
        artifact_path=artifact, requested_symbols=50, fetched_datasets={},
        window_days=180, actual_window_days=180.0)
    assert not promoted
    assert result["admission_eligible"] is False
    assert "training_convergence_evidence_missing_or_invalid" in reasons


def test_actual_window_uses_shortest_trained_symbol_not_global_union(tmp_path):
    artifact = _artifact(tmp_path, trained=2)
    metadata = json.loads((artifact / "metadata.json").read_text())
    metadata["training_manifest"]["symbols"]["S1"]["used_start_utc"] = "2025-06-01T00:00:00+00:00"
    assert ro.observed_training_window_days(metadata) == 29.0
    (artifact / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    _, promoted, reasons = ro.evaluate_and_maybe_promote(version=artifact.name,
        artifact_path=artifact, requested_symbols=2, fetched_datasets={},
        window_days=180, actual_window_days=180.0)
    assert not promoted
    assert "actual_window_days_evidence_mismatch" in reasons


def test_trial_log_records_saved_effective_parameters_and_diagnostic_semantics(tmp_path, monkeypatch):
    artifact = _artifact(tmp_path)
    path = artifact / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["model_params"] = dict(n_components=6, n_iter=25, tol=0.003,
                                    random_state=19, covariance_type="diag")
    path.write_text(json.dumps(metadata), encoding="utf-8")
    tracker = Mock()
    monkeypatch.setattr("neutralgrid.training.trial_tracker.TrialTracker", lambda: tracker)
    ro.log_hmm_training_trial(artifact_path=artifact, version=artifact.name,
        requested_symbols=50, fetched_datasets={}, bars_per_symbol=1000,
        n_components=4, n_iter=200, window_days=180, promoted=False,
        promotion_reasons=["predictive_quality_policy_not_approved"])
    record = tracker.log_trial.call_args.args[0]
    assert record.hyperparameters["n_components"] == 6
    assert record.hyperparameters["n_components_requested"] == 4
    assert record.hyperparameters["n_iter"] == 25
    assert record.hyperparameters["n_iter_requested"] == 200
    assert record.hyperparameters["random_state"] == 19
    assert record.hyperparameters["tol"] == 0.003
    assert record.cv_score == 0.8
    assert "not_predictive_accuracy" in record.notes
