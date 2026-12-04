"""Synthetic regressions for time, sequence and convergence admission."""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from neutralgrid.data.binance_vision import store, validate
from neutralgrid.models.hmm import canonical_retrain, train


def bars(n=250, symbol="S", start="2026-01-01"):
    times = pd.date_range(start, periods=n, freq="15min", tz="UTC")
    return pd.DataFrame(dict(open_time=times, close_time=times+pd.Timedelta(minutes=15)-pd.Timedelta(milliseconds=1),
                             open=100., high=101., low=99., close=100., volume=10., symbol=symbol))


def test_store_rejects_conflicting_duplicate(tmp_path):
    frame = bars(3)
    other = frame.iloc[[1]].copy()
    other["close"] = 100.5
    pd.concat([frame, other]).to_parquet(tmp_path / "part.parquet", index=False)
    with pytest.raises(ValueError, match="conflicting"):
        store.load_parquet_range(tmp_path)


def test_store_collapses_exact_duplicate(tmp_path):
    frame = bars(3)
    pd.concat([frame, frame.iloc[[1]]]).to_parquet(tmp_path / "part.parquet", index=False)
    assert len(store.load_parquet_range(tmp_path)) == 3


def test_numeric_timestamp_is_milliseconds(tmp_path):
    frame = bars(3)
    for col in ("open_time", "close_time"):
        frame[col] = frame[col].astype("int64") // 1_000_000
    frame.to_parquet(tmp_path / "part.parquet", index=False)
    result = store.load_parquet_range(tmp_path)
    assert result.open_time.iloc[0] == pd.Timestamp("2026-01-01", tz="UTC")


@pytest.mark.parametrize("column,value", [("open_time", pd.NaT), ("close", np.inf), ("volume", np.nan)])
def test_invalid_raw_values_fail_store_validation(column, value):
    frame = bars()
    frame.loc[10, column] = value
    assert not validate.validate_kline_store(frame, interval="15m", min_rows=1).passed


def test_boundary_excludes_uncompleted_and_future_candles(monkeypatch):
    frame = bars(5)
    monkeypatch.setattr(canonical_retrain, "load_parquet_range", lambda *a, **kw: frame)
    at = pd.Timestamp("2026-01-01T00:29:59.999Z").to_pydatetime()
    boundary = canonical_retrain.freeze_run_boundary({"S": object()}, at)
    assert boundary.common_end_utc == pd.Timestamp("2026-01-01T00:00:00Z")


def synthetic_training(monkeypatch, history=(100., 100.0001), invalid=125):
    cfg = SimpleNamespace(hmm=SimpleNamespace(direction_aware=False, exogenous_signal_columns=(), feature_schema="v1",
        adaptive_transitions=False, adaptive_transition_window=10, adaptive_transition_weight=.1,
        tail_correction_enabled=False, range_prob_min=.5, trend_prob_max=.5, pass_mode="hard",
        range_dominance_min=.5, dominance_eps=1e-9, soft_gating=False))
    monkeypatch.setattr(train, "get_config", lambda: cfg)
    monkeypatch.setattr(train, "snapshot_hmm_runtime_config", lambda cfg: {"synthetic": True})
    monkeypatch.setattr(train, "validate_runtime_config", lambda expected, cfg: None)
    def features(frame):
        x = np.tile(np.arange(5, dtype=float), (len(frame), 1)) + np.arange(len(frame))[:, None]/1000
        mask = np.ones(len(frame), bool)
        if invalid is not None and len(frame) > invalid:
            mask[invalid] = False
        return x, mask
    monkeypatch.setattr(train, "compute_hmm_features", features)
    monkeypatch.setattr(train, "infer_state_mapping", lambda *a, **kw: (0, 1))
    monkeypatch.setattr(train, "compute_state_groups", lambda *a: {"range_states": [1], "trend_states": [0]})
    monkeypatch.setattr(train, "compute_regime_uncertainty_profile", lambda **kw: {})
    records = []
    class Estimator:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            self.monitor_ = SimpleNamespace(converged=True, iter=self.n_iter, history=deque(history))
            self.transmat_ = np.full((2, 2), .5)
            self.startprob_ = np.full(2, .5)
            self.means_ = np.zeros((2, 5))
        def fit(self, x, lengths):
            records.append((x.copy(), list(lengths)))
            return self
        def predict_proba(self, x, lengths=None):
            return np.full((len(x), 2), .5)
        def _check(self):
            if (not np.isfinite(self.transmat_).all() or not np.isfinite(self.startprob_).all()
                    or (self.transmat_ < 0).any() or (self.startprob_ < 0).any()
                    or not np.allclose(self.transmat_.sum(axis=1), 1.) or not np.isclose(self.startprob_.sum(), 1.)):
                raise ValueError("invalid synthetic estimator probabilities")
        def _compute_log_likelihood(self, x):
            return np.zeros((len(x), 2))
    monkeypatch.setattr("hmmlearn.hmm.GaussianHMM", Estimator)
    return records


def test_invalid_feature_rows_do_not_create_hmm_transitions(monkeypatch):
    records = synthetic_training(monkeypatch)
    train.train_hmm_global([bars(symbol=s) for s in ("A", "B", "C")], n_components=2)
    assert records[0][1] == [125, 124]*3


@pytest.mark.parametrize("history", [(100., 101.), (100., 99.), (100., np.nan), (100.,)])
def test_iteration_exhaustion_or_bad_objective_cannot_save_training(monkeypatch, history):
    synthetic_training(monkeypatch, history=history)
    with pytest.raises(ValueError, match="converg"):
        train.train_hmm_global([bars(symbol=s) for s in ("A", "B", "C")], n_components=2)


def test_iteration_budget_last_step_can_really_converge(monkeypatch):
    synthetic_training(monkeypatch)
    result = train.train_hmm_global([bars(symbol=s) for s in ("A", "B", "C")], n_components=2)
    convergence = result["training_stats"]["convergence_monitor"]
    assert convergence["converged"] and convergence["termination_reason"] == "objective_tolerance"
    assert convergence["n_iter"] == 200
    manifest = result["training_stats"]["training_manifest"]
    assert manifest["symbols"]["A"]["segment_lengths"] == [125, 124]
    assert manifest["symbols"]["A"]["used_rows"] == 249
    assert len(manifest["symbols"]["A"]["frame_sha256"]) == 64


@pytest.mark.parametrize("column", ["open_time", "close_time"])
def test_invalid_single_row_timestamps_fail(column):
    frame = bars(1)
    frame[column] = pd.NaT
    assert not validate.check_time_cadence(frame, interval="15m")[0]


def test_submillisecond_off_grid_is_not_rounded_into_validity():
    frame = bars(2)
    frame["open_time"] += pd.Timedelta(microseconds=1)
    frame["close_time"] += pd.Timedelta(microseconds=1)
    assert not validate.check_time_cadence(frame, interval="15m")[0]


def test_gap_ratio_counts_both_endpoints():
    frame = bars(3).drop(index=1)
    ok, metrics, _ = validate.check_time_cadence(frame, interval="15m", max_gap_ratio=.2)
    assert not ok
    assert metrics["gap_ratio"] == pytest.approx(1/3, abs=1e-6)


def test_helper_resets_feature_warmup_at_gap_and_invalid_raw_row():
    from neutralgrid.models.hmm.sequences import prepare_feature_sequences
    frame = bars(20).drop(index=10)
    frame.loc[5, "volume"] = np.nan
    calls = []
    def extract(run):
        calls.append(run.copy())
        valid = np.ones(len(run), bool)
        valid[:2] = False
        return np.ones((len(run), 5)), valid
    result, coverage = prepare_feature_sequences(frame, feature_fn=extract)
    assert [len(run) for run in calls] == [5, 4, 9]
    assert [len(s.values) for s in result] == [3, 2, 7]
    assert coverage["invalid_raw_rows"] == 1
    assert coverage["invalid_or_warmup_feature_rows"] == 6


def test_authoritative_features_restart_at_real_raw_gap(monkeypatch):
    from neutralgrid.data import features
    from neutralgrid.models.hmm.sequences import prepare_feature_sequences
    cfg = SimpleNamespace(hmm=SimpleNamespace(vol_window=20, ema_period=20, feature_schema="v1"),
                          indicators=SimpleNamespace(adx_period=14, bb_period=20, bb_std_dev=2.))
    monkeypatch.setattr(features, "get_config", lambda: cfg)
    frame = bars(500)
    frame["close"] += np.sin(np.arange(500)/3)*.5
    frame = frame.drop(index=250)
    segments, _ = prepare_feature_sequences(frame)
    suffix = frame.loc[frame.open_time > bars(500).open_time.iloc[250]].reset_index(drop=True)
    x, valid = features.compute_hmm_features(suffix)
    np.testing.assert_array_equal(segments[-1].values, x[valid])


@pytest.mark.parametrize("method", [train.train_hmm_global, train.walk_forward_evaluate])
def test_mixed_or_repeated_symbol_frames_fail(monkeypatch, method):
    synthetic_training(monkeypatch)
    with pytest.raises(ValueError, match="[Rr]epeated|[Mm]ixed"):
        method([bars(symbol="A"), bars(symbol="A"), bars(symbol="B")], n_components=2)
    mixed = bars(symbol="A")
    mixed.loc[1, "symbol"] = "B"
    with pytest.raises(ValueError, match="[Mm]ixed"):
        method([mixed, bars(symbol="B"), bars(symbol="C")], n_components=2)


def test_one_fragmented_symbol_is_not_three_independent_symbols(monkeypatch):
    synthetic_training(monkeypatch)
    with pytest.raises(ValueError, match="distinct symbols"):
        train.train_hmm_global([bars(800)], n_components=2)


def test_walkforward_common_completed_time_cutoff_and_segment_lengths(monkeypatch):
    records = synthetic_training(monkeypatch)
    frames = [bars(400, s, start) for s, start in (("A", "2026-01-01"), ("B", "2026-01-01T02:00"), ("C", "2026-01-01T04:00"))]
    result = train.walk_forward_evaluate(frames, n_components=2)
    assert result["num_splits"] == 3
    for fold in result["splits"]:
        assert pd.Timestamp(fold["train_end_utc"]) < pd.Timestamp(fold["test_start_utc"])
        assert fold["n_train"] > 0 and fold["n_test"] > 0
        assert fold["convergence_monitor"]["converged"]
    assert any(len(lengths) > 3 for _, lengths in records)
    assert result["metric_definition"] == "causal_regime_admission_rate_not_predictive_accuracy"


def test_walkforward_scaler_never_fits_later_test_values(monkeypatch):
    from sklearn.preprocessing import RobustScaler
    synthetic_training(monkeypatch, invalid=None)
    captured = []
    class RecordingScaler(RobustScaler):
        def fit(self, x, y=None):
            captured.append(np.asarray(x).copy())
            return super().fit(x, y)
    monkeypatch.setattr("sklearn.preprocessing.RobustScaler", RecordingScaler)
    def feature_fn(frame):
        x = np.tile(frame.close.to_numpy()[:, None], (1, 5))
        return x, np.ones(len(frame), bool)
    monkeypatch.setattr(train, "compute_hmm_features", feature_fn)
    frames = [bars(400, s) for s in ("A", "B", "C")]
    train.walk_forward_evaluate(frames, n_components=2, n_splits=1)
    first_fit = captured[0].copy()
    captured.clear()
    for frame in frames:
        frame.loc[250:, "close"] = 100.75
    train.walk_forward_evaluate(frames, n_components=2, n_splits=1)
    np.testing.assert_array_equal(first_fit, captured[0])
    assert (captured[0] == 100.).all()


def test_save_metadata_is_complete_before_atomic_save(monkeypatch, tmp_path):
    synthetic_training(monkeypatch)
    result = train.train_hmm_global([bars(symbol=s) for s in ("A", "B", "C")], n_components=2)
    monkeypatch.setattr(train, "get_feature_schema", lambda: {"features": list(train.FEATURE_NAMES)})
    captured = {}
    def save(**kwargs):
        captured.update(kwargs)
        return tmp_path / "never_created"
    monkeypatch.setattr(train, "save_artifact", save)
    train.save_trained_model(tmp_path, result["model"], result["scaler"], result["state_means_unscaled"],
                             result["trend_state"], result["range_state"], result["training_stats"], result["symbols_used"],
                             canonical_metadata={"accepted_symbols": ["A", "B", "C", "D"], "trained_count": 999})
    metadata = captured["metadata"]
    assert metadata.hmm_contract_version == 1
    assert metadata.symbols_used == ["A", "B", "C"]
    assert metadata.canonical_metadata["trained_count"] == 3
    assert metadata.training_manifest["symbols"]["A"]["used_rows"] == 249
    assert not (tmp_path / "never_created").exists()


def frozen_inputs():
    at = pd.Timestamp("2026-01-02", tz="UTC").to_pydatetime()
    start = pd.Timestamp("2026-01-01", tz="UTC").to_pydatetime()
    end = pd.Timestamp("2026-01-01T23:45", tz="UTC").to_pydatetime()
    boundary = canonical_retrain.CanonicalRunBoundary(at, end, start, end, 1, "open_time")
    return boundary, canonical_retrain.ScreeningResult(["A"], [], boundary)


@pytest.mark.parametrize("mixed", [False, True])
def test_freeze_slice_rejects_foreign_symbol_without_relabelling(monkeypatch, tmp_path, mixed):
    frame = bars(96, "B")
    if mixed:
        frame.loc[0, "symbol"] = "A"
    before = frame.copy()
    monkeypatch.setattr(canonical_retrain, "load_parquet_range", lambda *a, **kw: frame)
    boundary, screening = frozen_inputs()
    with pytest.raises(ValueError, match="symbol identity"):
        canonical_retrain.freeze_training_slice(screening, {"A": tmp_path}, boundary, tmp_path / "out")
    pd.testing.assert_frame_equal(frame, before)
    assert not (tmp_path / "out").exists()


def test_frozen_slice_hashes_actual_files_and_cannot_overwrite(monkeypatch, tmp_path):
    import hashlib
    frame = bars(96, "A").drop(columns="symbol")
    monkeypatch.setattr(canonical_retrain, "load_parquet_range", lambda *a, **kw: frame)
    boundary, screening = frozen_inputs()
    result = canonical_retrain.freeze_training_slice(screening, {"A": tmp_path}, boundary, tmp_path / "out")
    receipt = result.metadata["dataset_files"]["A"]
    assert receipt["sha256"] == hashlib.sha256((result.output_dir / "A.parquet").read_bytes()).hexdigest()
    assert receipt["rows"] == 96
    assert pd.Timestamp(receipt["completed_end_utc"]) == pd.Timestamp(boundary.selection_time_utc)
    with pytest.raises(ValueError, match="fresh"):
        canonical_retrain.freeze_training_slice(screening, {"A": tmp_path}, boundary, tmp_path / "out")


@pytest.mark.parametrize("method", [train.train_hmm_global, train.walk_forward_evaluate])
def test_training_cannot_stamp_hourly_data_as_fifteen_minutes(monkeypatch, method):
    records = synthetic_training(monkeypatch)
    with pytest.raises(ValueError, match="15m"):
        method([bars(symbol=s) for s in ("A", "B", "C")], timeframe="1h")
    assert not records


def test_availability_cutoff_excludes_incomplete_bar_and_records_it(monkeypatch):
    records = synthetic_training(monkeypatch, invalid=None)
    frames = [bars(300, s) for s in ("A", "B", "C")]
    cutoff = frames[0].close_time.iloc[249].to_pydatetime()
    result = train.train_hmm_global(frames, n_components=2, availability_cutoff=cutoff)
    assert records[0][1] == [249]*3
    assert result["training_stats"]["training_manifest"]["symbols"]["A"]["uncompleted_rows_excluded"] == 51


def test_raw_fingerprint_distinguishes_adjacent_float_values(monkeypatch):
    synthetic_training(monkeypatch)
    frames = [bars(symbol=s) for s in ("A", "B", "C")]
    before = train.train_hmm_global(frames, n_components=2)["training_stats"]["training_manifest"]
    frames[0].loc[30, "close"] = np.nextafter(100., np.inf)
    after = train.train_hmm_global(frames, n_components=2)["training_stats"]["training_manifest"]
    assert before["symbols"]["A"]["frame_sha256"] != after["symbols"]["A"]["frame_sha256"]


def test_source_drift_after_fit_blocks_artifact_publication(monkeypatch, tmp_path):
    synthetic_training(monkeypatch)
    result = train.train_hmm_global([bars(symbol=s) for s in ("A", "B", "C")], n_components=2)
    monkeypatch.setattr(train, "training_source_hashes", lambda: {"changed": "0"*64})
    monkeypatch.setattr(train, "save_artifact", lambda **kw: pytest.fail("must not publish"))
    with pytest.raises(ValueError, match="source receipt"):
        train.save_trained_model(tmp_path, result["model"], result["scaler"], result["state_means_unscaled"],
                                 result["trend_state"], result["range_state"], result["training_stats"], result["symbols_used"])


def test_market_entry_rejects_wrong_timeframe_before_fetch(monkeypatch, tmp_path):
    import asyncio
    async def no_fetch(**kw):
        pytest.fail("wrong timeframe must not fetch")
    monkeypatch.setattr("neutralgrid.data.market_data.fetch_training_dataset", no_fetch)
    with pytest.raises(ValueError, match="15m"):
        asyncio.run(train.train_from_market_data(None, ["A"], tmp_path, timeframe="1h"))


@pytest.mark.parametrize("separate_archives", [False, True])
@pytest.mark.parametrize("conflict", [False, True])
def test_actual_zip_ingestion_preserves_duplicate_conflict_evidence(tmp_path, separate_archives, conflict):
    import zipfile
    from neutralgrid.data.binance_vision.ingest import ingest_zips, KLINE_COLUMNS
    frame = bars(2).drop(columns="symbol")
    for column in ("open_time", "close_time"):
        frame[column] = frame[column].astype("int64") // 1_000_000
    for column in ("quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"):
        frame[column] = 0
    extra = frame.iloc[[0]].copy()
    if conflict:
        extra["volume"] = 11.
    frames = [frame, extra] if separate_archives else [pd.concat([frame, extra])]
    paths = []
    for i, data in enumerate(frames):
        path = tmp_path / f"archive{i}.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("klines.csv", data[KLINE_COLUMNS].to_csv(index=False, header=False))
        paths.append(path)
    before = [path.read_bytes() for path in paths]
    if conflict:
        with pytest.raises(ValueError, match="conflicting"):
            ingest_zips(paths)
    else:
        result, report = ingest_zips(paths)
        assert len(result) == 2 and report["duplicates_removed"] == 1
    assert before == [path.read_bytes() for path in paths]


@pytest.mark.parametrize("mode", ["backfill", "update"])
@pytest.mark.parametrize("conflict", [False, True])
def test_actual_pipeline_merge_rejects_conflicts_before_store_write(monkeypatch, tmp_path, mode, conflict):
    import asyncio
    from datetime import date
    from neutralgrid.data.binance_vision import pipeline
    initial = bars(3).drop(columns="symbol")
    new = initial.iloc[[1]].copy()
    if conflict:
        new["volume"] = 12.
    def ingest(paths):
        data = initial if mode == "backfill" and paths[0].stem == "monthly" else new
        return data, {"final_rows": len(data), "total_raw_rows": len(data), "duplicates_removed": 0}
    async def download(**kwargs):
        return [tmp_path / f"{kwargs['granularity']}.zip"]
    monkeypatch.setattr(pipeline, "download_kline_batch", download)
    monkeypatch.setattr(pipeline, "ingest_zips", ingest)
    monkeypatch.setattr(pipeline, "monthly_dates", lambda *a: [date(2026, 1, 1)])
    monkeypatch.setattr(pipeline, "daily_dates", lambda *a: [date(2026, 1, 2)])
    monkeypatch.setattr(pipeline, "load_manifest", lambda *a: {"end_ms": 1767225600000})
    monkeypatch.setattr(pipeline, "get_last_open_time_ms", lambda *a: 1767225600000)
    monkeypatch.setattr(pipeline, "load_parquet_range", lambda *a: initial)
    root = tmp_path / "parquet"
    root.mkdir()
    monkeypatch.setattr(pipeline, "parquet_root", lambda *a: root)
    writes = []
    monkeypatch.setattr(pipeline, "write_partitioned", lambda data, path: writes.append(data.copy()))
    monkeypatch.setattr(pipeline, "save_manifest", lambda *a: None)
    if conflict:
        with pytest.raises(ValueError, match="conflicting"):
            asyncio.run(pipeline.ensure_kline_store("A", interval="15m", mode=mode, cache_root=str(tmp_path), min_years=.00001))
        assert not writes
    else:
        asyncio.run(pipeline.ensure_kline_store("A", interval="15m", mode=mode, cache_root=str(tmp_path), min_years=.00001))
        assert len(writes) == 1 and len(writes[0]) == 3


def test_diagnostic_gap_fragments_do_not_reweight_symbol_votes():
    # Symbol0: 90 failing and10 passing bars; symbol1: 20 passing bars.
    assert train._equal_symbol_mean([0., 1., 1.], [0, 0, 1], [90, 10, 20]) == pytest.approx(.55)
    assert train._equal_symbol_mean([.1, 1.], [0, 1], [100, 20]) == pytest.approx(.55)


def test_forward_filter_matches_terminal_prefix_and_ignores_future_values():
    from hmmlearn.hmm import GaussianHMM
    from neutralgrid.models.hmm.sequences import causal_posteriors
    model = GaussianHMM(2, covariance_type="diag")
    model.startprob_ = np.array([.6, .4])
    model.transmat_ = np.array([[.9, .1], [.2, .8]])
    model.means_ = np.array([np.zeros(5), np.ones(5)])
    model.covars_ = np.ones((2, 5))
    x = np.random.default_rng(6).normal(size=(20, 5))
    result = causal_posteriors(model, x)
    for length in (1, 7, 20):
        np.testing.assert_allclose(result[length-1], model.predict_proba(x[:length])[-1], rtol=1e-12, atol=1e-12)
    x[10:] += 100
    np.testing.assert_array_equal(result[:10], causal_posteriors(model, x)[:10])


def test_real_hmmlearn_monitor_exhaustion_is_not_tolerance_convergence():
    from hmmlearn.base import ConvergenceMonitor
    from neutralgrid.models.hmm.sequences import require_tolerance_convergence
    monitor = ConvergenceMonitor(tol=.001, n_iter=2, verbose=False)
    monitor.report(100.)
    monitor.report(101.)
    assert monitor.converged  # library also means iteration budget exhausted
    with pytest.raises(ValueError, match="convergence"):
        require_tolerance_convergence(SimpleNamespace(monitor_=monitor, tol=.001))


def test_forward_filter_rejects_degenerate_transition_before_renormalizing():
    from hmmlearn.hmm import GaussianHMM
    from neutralgrid.models.hmm.sequences import causal_posteriors
    model = GaussianHMM(2, covariance_type="diag")
    model.startprob_ = np.array([.5, .5])
    model.transmat_ = np.array([[1., 0.], [0., 0.]])
    model.means_ = np.array([np.zeros(5), np.ones(5)])
    model.covars_ = np.ones((2, 5))
    with pytest.raises(ValueError, match="transmat_"):
        causal_posteriors(model, np.zeros((3, 5)))
