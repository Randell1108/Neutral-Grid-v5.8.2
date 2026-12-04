from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import norm

from neutralgrid.validation.chronological_hmm import (
    FrozenGaussianHMM, append_observations, fixed_features, run_manifest,
    training_reference, validate_frame, verify_file,
)


def frozen() -> FrozenGaussianHMM:
    return FrozenGaussianHMM(np.array([.6, .4]), np.array([[.9, .1], [.2, .8]]),
        np.array([[-.5, .2], [.8, -.1]]), np.array([[.4, .7], [.3, .9]]), .01, .02)


def test_forward_terminal_matches_each_hmmlearn_prefix() -> None:
    obj = frozen()
    estimator = GaussianHMM(n_components=2, covariance_type="diag")
    estimator.startprob_, estimator.transmat_ = obj.startprob, obj.transmat
    estimator.means_, estimator.covars_ = obj.means, obj.variances
    x = np.random.default_rng(13).normal(size=(20, 2))
    filtered = obj.filter(x)
    for stop in range(1, len(x) + 1):
        np.testing.assert_allclose(filtered[stop - 1], estimator.predict_proba(x[:stop])[-1], atol=1e-12)


def test_future_mutation_does_not_change_earlier_forecast() -> None:
    obj = frozen()
    x = np.random.default_rng(12).normal(size=(30, 2))
    original = obj.filter(x)
    changed = x.copy()
    changed[12:] = 100
    np.testing.assert_allclose(obj.filter(changed)[:12], original[:12], atol=0, rtol=0)
    before = obj.score(original[:12], np.linspace(-.02, .02, 12), (.0, .03))
    after = obj.score(obj.filter(changed)[:12], np.linspace(-.02, .02, 12), (.0, .03))
    np.testing.assert_array_equal(before["hmm_log_density"], after["hmm_log_density"])


def test_raw_density_and_next_state_weights_include_jacobian() -> None:
    obj = frozen()
    posterior = np.array([[.3, .7]])
    y = np.array([.015])
    scores = obj.score(posterior, y, (.0, .03))
    weights = posterior[0] @ obj.transmat
    standardized = (y[0] - obj.return_center) / obj.return_scale
    expected = logsumexp(np.log(weights) + norm.logpdf(standardized, obj.means[:, 0], np.sqrt(obj.variances[:, 0]))) - np.log(obj.return_scale)
    assert scores["hmm_log_density"][0] == pytest.approx(expected)
    expected_p = np.sum(weights * norm.cdf((obj.return_center + obj.return_scale * obj.means[:, 0]) / (obj.return_scale * np.sqrt(obj.variances[:, 0]))))
    assert scores["hmm_probability_positive"][0] == pytest.approx(expected_p)
    assert scores["hmm_brier"][0] == pytest.approx((expected_p - 1) ** 2)


def test_training_reference_is_actual_training_only() -> None:
    train = np.array([-.01, .00, .02, .04])
    assert training_reference(train) == pytest.approx((float(train.mean()), float(train.std())))
    obj = frozen()
    ref = training_reference(train)
    score = obj.score(np.array([[1., 0.]]), np.array([100.]), ref)
    assert score["reference_log_density"][0] == pytest.approx(norm.logpdf(100., *ref))
    assert ref == training_reference(train)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_outcomes_are_rejected_not_imputed(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        frozen().score(np.array([[1., 0.]]), np.array([bad]), (.0, .03))
    with pytest.raises(ValueError, match="finite"):
        training_reference(np.array([.01, bad]))


@pytest.mark.parametrize("field", ["startprob", "transmat", "means", "variances"])
def test_malformed_frozen_parameters_fail_closed(field: str) -> None:
    obj = frozen()
    values = dict(startprob=obj.startprob.copy(), transmat=obj.transmat.copy(), means=obj.means.copy(), variances=obj.variances.copy(), return_center=.01, return_scale=.02)
    values[field].flat[0] = np.nan
    with pytest.raises(ValueError):
        FrozenGaussianHMM(**values)


@pytest.mark.parametrize("scale", [0., -1., np.inf, np.nan])
def test_invalid_return_scale_rejected(scale: float) -> None:
    obj = frozen()
    with pytest.raises(ValueError):
        FrozenGaussianHMM(obj.startprob, obj.transmat, obj.means, obj.variances, .0, scale)


def frame() -> pd.DataFrame:
    starts = pd.date_range("2026-10-01", periods=4, freq="15min", tz="UTC")
    return pd.DataFrame({"open_time": starts, "close_time": starts + pd.Timedelta(minutes=15) - pd.Timedelta(milliseconds=1),
        "open": [100.,101.,102.,103.], "high": [102.,103.,104.,105.], "low": [99.,100.,101.,102.],
        "close": [101.,102.,103.,104.], "volume": [10.] * 4})


def test_valid_completed_15minute_frame_is_preserved() -> None:
    original = frame()
    validated = validate_frame(original)
    pd.testing.assert_frame_equal(validated, original)


def test_timestamp_resolution_does_not_change_cadence_admission() -> None:
    original = frame()
    microsecond = original.copy()
    for column in ("open_time", "close_time"):
        microsecond[column] = pd.DatetimeIndex(microsecond[column]).as_unit("us")
    pd.testing.assert_frame_equal(validate_frame(microsecond), original)


@pytest.mark.parametrize("kind", ["duplicate", "reordered", "gap", "early_close", "nan", "negative_close", "bad_high", "negative_volume"])
def test_bad_observation_sequence_is_rejected(kind: str) -> None:
    data = frame()
    if kind == "duplicate": data.loc[1, "open_time"] = data.loc[0, "open_time"]
    elif kind == "reordered": data = data.iloc[::-1]
    elif kind == "gap": data = data.drop(index=1)
    elif kind == "early_close": data.loc[1, "close_time"] = data.loc[1, "open_time"]
    elif kind == "nan": data.loc[1, "close"] = np.nan
    elif kind == "negative_close": data.loc[1, "close"] = -1
    elif kind == "bad_high": data.loc[1, "high"] = 50
    elif kind == "negative_volume": data.loc[1, "volume"] = -1
    with pytest.raises(ValueError): validate_frame(data)


def test_exact_hash_checked_before_use(tmp_path: Path) -> None:
    source = tmp_path / "input.json"
    source.write_bytes(b"original")
    ref = {"path": str(source), "sha256": hashlib.sha256(b"original").hexdigest()}
    assert verify_file(ref) == source
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"): verify_file(ref)


@pytest.mark.parametrize("digest", ["", "abc", "G" * 64])
def test_missing_or_malformed_hash_rejected(tmp_path: Path, digest: str) -> None:
    source = tmp_path / "input"
    source.write_bytes(b"x")
    with pytest.raises(ValueError, match="SHA256"): verify_file({"path": str(source), "sha256": digest})


PARAMETERS = dict(vol_window=20, ema_period=20, adx_period=14, bb_period=20,
                  bb_std_dev=2., feature_schema="v2", slope_lookback=5, vol_ratio_window=100)


def long_frame(count: int = 330) -> pd.DataFrame:
    starts = pd.date_range("2026-01-01", periods=count, freq="15min", tz="UTC")
    close = 100 * np.exp(np.cumsum(np.random.default_rng(34).normal(0, .004, count)))
    return pd.DataFrame({"open_time":starts, "close_time": starts + pd.Timedelta(minutes=15) - pd.Timedelta(milliseconds=1),
        "open":close, "high":close*1.01, "low":close*.99, "close":close, "volume":np.full(count,100.)})


def file_ref(path: Path) -> dict:
    return {"path":str(path), "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def synthetic_manifest(tmp_path: Path) -> tuple[Path, dict]:
    import joblib
    from sklearn.preprocessing import RobustScaler
    repo = Path(__file__).resolve().parents[2]
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    full = long_frame()
    training = full.iloc[:240].copy()
    training.to_parquet(inputs / "train.parquet", index=False)
    full.iloc[40:].to_parquet(inputs / "later.parquet", index=False)
    x, _ = fixed_features(training, PARAMETERS)
    scaler = RobustScaler(quantile_range=(25, 75)).fit(x)
    model = GaussianHMM(n_components=2, covariance_type="diag")
    model.startprob_ = np.array([.6,.4])
    model.transmat_ = np.array([[.9,.1],[.2,.8]])
    model.means_ = np.array([[-.2]*5,[.3]*5])
    model.covars_ = np.ones((2,5))
    joblib.dump(model, inputs / "model.joblib")
    joblib.dump(scaler, inputs / "scaler.joblib")
    fit_at = training["close_time"].iloc[-1] + pd.Timedelta(minutes=30)
    meta = {"artifact_version":"synthetic", "trained_at_utc":str(fit_at), "training_end_utc":str(training["open_time"].iloc[-1]),
        "training_start_utc":str(training["open_time"].iloc[0]), "features":["r_t","vol_t","trend_t","adx_t","bbwidth_t"],
        "feature_schema":"v2", "model_type":"GaussianHMM", "symbols_used":["TEST"], "total_samples":len(x),
        "model_params":{"n_components":2,"covariance_type":"diag"}, "transform_params":{"quantile_range":[25,75]}}
    schema = {"features":meta["features"], "feature_schema":"v2", "timeframe":"15m", "training_stats":{"sequence_lengths":[len(x)],"total_samples":len(x)}}
    for name, value in (("metadata.json",meta),("schema.json",schema),("receipt.json",{"status":"synthetic exact"})):
        (inputs/name).write_text(json.dumps(value))
    plan = {"schema_version":1,"purpose":"conditional_static_hmm_market_replay","models":["synthetic"],"feature_config":PARAMETERS}
    (tmp_path/"plan.json").write_text(json.dumps(plan))
    sources = [repo/p for p in ["src/neutralgrid/validation/chronological_hmm.py","src/neutralgrid/data/features.py","src/neutralgrid/indicators/technical.py","src/neutralgrid/models/hmm/schema.py","src/neutralgrid/core/config.py","scripts/evaluate_frozen_hmm_chronology.py"]]
    manifest = {"schema_version":1,"purpose":plan["purpose"], "plan":file_ref(tmp_path/"plan.json"),
        "model":file_ref(inputs/"model.joblib"), "scaler":file_ref(inputs/"scaler.joblib"),
        "metadata":file_ref(inputs/"metadata.json"), "schema":file_ref(inputs/"schema.json"),
        "source_files":[file_ref(path) for path in sources], "feature_config":PARAMETERS,
        "training":[dict(file_ref(inputs/"train.parquet"),symbol="TEST")], "evaluation":[dict(file_ref(inputs/"later.parquet"),symbol="TEST")],
        "training_close_cutoff_utc":str(training["close_time"].iloc[-1]), "trained_at_utc":str(fit_at),
        "reconstruction":{"expected_samples":len(x),"atol":0,"rtol":0,"config_basis":"synthetic training-only test","receipt":file_ref(inputs/"receipt.json")}}
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps(manifest))
    return path, manifest


def test_complete_manifest_executes_actual_next_bar_pairs(tmp_path: Path) -> None:
    path, manifest = synthetic_manifest(tmp_path)
    result = run_manifest(path, tmp_path/"result")
    forecast = pd.read_csv(tmp_path/"result/forecasts.csv")
    decisions = pd.to_datetime(forecast["decision_completed_utc"],utc=True)
    outcomes = pd.to_datetime(forecast["outcome_completed_utc"],utc=True)
    assert (decisions >= pd.Timestamp(manifest["trained_at_utc"])).all()
    assert ((outcomes-decisions) == pd.Timedelta(minutes=15)).all()
    actual = long_frame().set_index("close_time")
    for _, row in forecast.iterrows():
        now = actual.loc[pd.Timestamp(row["decision_close_utc"]),"close"]
        nxt = actual.loc[pd.Timestamp(row["outcome_close_utc"]),"close"]
        assert row["observed_next_log_return"] == pytest.approx(np.log(nxt/now))
    assert result["historical_availability"] == "not_established"
    assert result["untouched_independent_confirmation"] == "not_established"
    assert result["coverage"][0]["overlapping_bars_verified"] == 200
    assert result["training_gaussian_reference"]["std_ddof0"] > 0
    assert (tmp_path/"result/summary.json").is_file()
    assert not (tmp_path/"result/admission-failure.json").exists()


@pytest.mark.parametrize("mutation", ["fit_before_train", "wrong_schema", "wrong_dimension", "wrong_count", "missing_source", "plan_change", "wrong_config"])
def test_manifest_admission_failures_publish_no_scores(tmp_path: Path, mutation: str) -> None:
    path, manifest = synthetic_manifest(tmp_path)
    meta_path = Path(manifest["metadata"]["path"])
    meta = json.loads(meta_path.read_text())
    if mutation == "fit_before_train":
        manifest["trained_at_utc"] = meta["trained_at_utc"] = meta["training_start_utc"]
    elif mutation == "wrong_schema": meta["feature_schema"] = "v1"
    elif mutation == "wrong_dimension": meta["model_params"]["n_components"] = 3
    elif mutation == "wrong_count": manifest["reconstruction"]["expected_samples"] += 1
    elif mutation == "missing_source": manifest["source_files"].pop()
    elif mutation == "plan_change":
        plan_path = Path(manifest["plan"]["path"])
        plan = json.loads(plan_path.read_text()); plan["models"] = ["different"]
        plan_path.write_text(json.dumps(plan)); manifest["plan"] = file_ref(plan_path)
    elif mutation == "wrong_config": manifest["feature_config"] = dict(PARAMETERS, vol_window=21)
    meta_path.write_text(json.dumps(meta)); manifest["metadata"] = file_ref(meta_path)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError): run_manifest(path,tmp_path/"result")
    assert (tmp_path/"result/admission-failure.json").is_file()
    assert not (tmp_path/"result/forecasts.csv").exists()


def test_output_cannot_escape_manifest_or_touch_inputs(tmp_path: Path) -> None:
    path, _ = synthetic_manifest(tmp_path)
    for target in (tmp_path.parent/"outside-output",tmp_path/"inputs/nested-output"):
        with pytest.raises(ValueError,match="output"):
            run_manifest(path,target)
        assert not target.exists()


def test_dependency_change_rejected_before_deserialization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import joblib
    path, manifest = synthetic_manifest(tmp_path)
    Path(manifest["evaluation"][0]["path"]).write_bytes(b"changed")
    monkeypatch.setattr(joblib,"load",lambda *_:pytest.fail("should not deserialize before verifying hashes"))
    with pytest.raises(ValueError,match="hash mismatch"): run_manifest(path,tmp_path/"result")


def test_late_publication_failure_removes_score_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, _ = synthetic_manifest(tmp_path)
    original = pd.DataFrame.to_csv
    def fail_second(frame, target, *args, **kwargs):
        if Path(target).name == "daily_scores.csv": raise OSError("synthetic late publication failure")
        return original(frame,target,*args,**kwargs)
    monkeypatch.setattr(pd.DataFrame,"to_csv",fail_second)
    with pytest.raises(OSError): run_manifest(path,tmp_path/"result")
    assert not (tmp_path/"result/forecasts.csv").exists()
    assert (tmp_path/"result/admission-failure.json").is_file()


def test_features_never_read_account_environment_or_construct_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from neutralgrid.core import config
    original = os.getenv
    def guarded(name, *args):
        assert name not in {"BINANCE_API_KEY","BINANCE_API_SECRET"}
        return original(name,*args)
    monkeypatch.setattr(os,"getenv",guarded)
    monkeypatch.setattr(config,"Config",lambda:pytest.fail("research does not construct account Config"))
    x, indices = fixed_features(long_frame(),PARAMETERS)
    assert len(x) == len(indices) > 0


def test_authoritative_features_are_prefix_causal() -> None:
    data = long_frame()
    original, indices = fixed_features(data,PARAMETERS)
    future = data.copy()
    future.loc[280:,["open","high","low","close"]] *= 2
    altered, _ = fixed_features(future,PARAMETERS)
    np.testing.assert_array_equal(original[indices < 280],altered[indices < 280])


def test_conflicting_overlap_and_missing_transition_are_rejected() -> None:
    data = long_frame()
    train = data.iloc[:240]
    conflicting = data.iloc[40:].copy()
    conflicting.loc[100,"close"] *= 1.001
    with pytest.raises(ValueError,match="conflicting"): append_observations(train,conflicting)
    with pytest.raises(ValueError,match="non-contiguous"): append_observations(train,data.iloc[241:])


def test_fit_cannot_precede_final_training_bar_completion_by_fractional_ms(tmp_path: Path) -> None:
    path, manifest = synthetic_manifest(tmp_path)
    meta_path = Path(manifest["metadata"]["path"])
    metadata = json.loads(meta_path.read_text())
    premature = pd.Timestamp(manifest["training_close_cutoff_utc"]) + pd.Timedelta(microseconds=500)
    manifest["trained_at_utc"] = metadata["trained_at_utc"] = str(premature)
    meta_path.write_text(json.dumps(metadata)); manifest["metadata"] = file_ref(meta_path)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="chronology"): run_manifest(path,tmp_path/"result")


def test_decision_uses_completion_not_inclusive_last_millisecond(tmp_path: Path) -> None:
    path, manifest = synthetic_manifest(tmp_path)
    meta_path = Path(manifest["metadata"]["path"])
    metadata = json.loads(meta_path.read_text())
    boundary = long_frame()["close_time"].iloc[242] + pd.Timedelta(microseconds=500)
    manifest["trained_at_utc"] = metadata["trained_at_utc"] = str(boundary)
    meta_path.write_text(json.dumps(metadata)); manifest["metadata"] = file_ref(meta_path)
    path.write_text(json.dumps(manifest))
    run_manifest(path,tmp_path/"result")
    forecast = pd.read_csv(tmp_path/"result/forecasts.csv")
    assert pd.Timestamp(forecast.iloc[0]["decision_close_utc"]) < boundary
    assert pd.Timestamp(forecast.iloc[0]["decision_completed_utc"]) > boundary


def test_midrun_dependency_change_aborts_before_publishing_any_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, manifest = synthetic_manifest(tmp_path)
    original = FrozenGaussianHMM.filter
    def changed_after_filter(model, x):
        result = original(model,x)
        with Path(manifest["plan"]["path"]).open("a") as stream: stream.write("\n")
        return result
    monkeypatch.setattr(FrozenGaussianHMM,"filter",changed_after_filter)
    with pytest.raises(ValueError,match="hash mismatch"): run_manifest(path,tmp_path/"result")
    assert not (tmp_path/"result/forecasts.csv").exists()
    assert (tmp_path/"result/admission-failure.json").is_file()


def test_invalid_evaluation_coverage_retained_without_negative_imputation(tmp_path: Path) -> None:
    path, manifest = synthetic_manifest(tmp_path)
    later_path = Path(manifest["evaluation"][0]["path"])
    raw = pd.read_parquet(later_path).drop(index=20)
    raw.to_parquet(later_path,index=False)
    manifest["evaluation"] = [dict(file_ref(later_path),symbol="TEST")]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="no eligible evaluation"): run_manifest(path,tmp_path/"result")
    coverage = json.loads((tmp_path/"result/coverage.json").read_text())
    assert coverage[0]["status"] == "excluded"
    assert coverage[0]["excluded_source_bars"] == len(raw)
    assert "non-contiguous" in coverage[0]["reason"]
    assert not (tmp_path/"result/forecasts.csv").exists()
