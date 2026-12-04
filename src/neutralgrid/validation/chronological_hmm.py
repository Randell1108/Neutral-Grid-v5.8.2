"""Explicit, frozen-input research replay of the static base Gaussian HMM.

This module does not resolve active artifacts, train an HMM, promote a model,
or reproduce adaptive/tail-adjusted production decisions. Bar close time is an
offline completion proxy, not proof of historical receipt or issued forecasts.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Mapping, cast
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import logsumexp, ndtr


FEATURE_NAMES = ["r_t", "vol_t", "trend_t", "adx_t", "bbwidth_t"]
INTERVAL = pd.Timedelta(minutes=15)
logger = logging.getLogger(__name__)


def verify_file(reference: Mapping[str, Any]) -> Path:
    """Verify an explicit local dependency before reading/deserializing it."""
    digest = reference.get("sha256")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
        raise ValueError("every dependency requires a complete SHA256")
    path = Path(reference["path"]).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"dependency is not a file: {path}")
    actual = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            actual.update(block)
    if actual.hexdigest() != digest.lower():
        raise ValueError(f"hash mismatch: {path}")
    return path


def utc(value: Any) -> pd.Timestamp:
    result = pd.Timestamp(value)
    if bool(pd.isna(result)) or result.tzinfo is None:
        raise ValueError("explicit timezone-aware timestamp required")
    return cast(pd.Timestamp, result.tz_convert("UTC"))


def validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Reject rather than compress gaps, sort rows, or impute invalid outcomes."""
    required = ["open_time", "close_time", "open", "high", "low", "close", "volume"]
    if not set(required).issubset(frame.columns) or len(frame) < 2:
        raise ValueError("missing OHLCV/time columns or insufficient observations")
    result = frame.copy().reset_index(drop=True)
    for field in ("open_time", "close_time"):
        if any(pd.Timestamp(value).tzinfo is None for value in result[field]):
            raise ValueError("bar timestamps must explicitly include a timezone")
        result[field] = pd.to_datetime(result[field], utc=True, errors="raise")
    starts = pd.DatetimeIndex(result["open_time"]).as_unit("ns")
    closes = pd.DatetimeIndex(result["close_time"]).as_unit("ns")
    result["open_time"], result["close_time"] = starts, closes
    if starts.hasnans or closes.hasnans or starts.has_duplicates or not starts.is_monotonic_increasing:
        raise ValueError("timestamps must be unique, finite and increasing")
    if not np.all(np.diff(starts.asi8) == INTERVAL.value):
        raise ValueError("non-contiguous 15-minute sequence; file excluded")
    if not np.all(closes.asi8 - starts.asi8 == (INTERVAL - pd.Timedelta(milliseconds=1)).value):
        raise ValueError("close_time must be the actual 15-minute bar completion")
    values = result[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any():
        raise ValueError("nonfinite/nonpositive prices or invalid volume")
    if (values[:, 1] < np.max(values[:, [0, 2, 3]], axis=1)).any() or (values[:, 2] > np.min(values[:, [0, 1, 3]], axis=1)).any():
        raise ValueError("invalid OHLC bounds")
    return result


def append_observations(training: pd.DataFrame, later: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Keep the exact training prefix; append only later observed bars."""
    left = training.set_index("open_time")
    right = later.set_index("open_time")
    overlap = left.index.intersection(right.index)
    fields = ["close_time", "open", "high", "low", "close", "volume"]
    if len(overlap) and not left.loc[overlap, fields].equals(right.loc[overlap, fields]):
        raise ValueError("conflicting overlapping historical observations")
    tail = later.loc[later["open_time"] > training["open_time"].iloc[-1]]
    merged = validate_frame(pd.concat([training, tail], ignore_index=True))
    return merged, len(overlap), len(tail)


@dataclass(frozen=True)
class FrozenGaussianHMM:
    startprob: np.ndarray
    transmat: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    return_center: float
    return_scale: float

    def __post_init__(self) -> None:
        k = len(self.startprob)
        if k == 0 or self.startprob.shape != (k,) or self.transmat.shape != (k, k):
            raise ValueError("invalid Markov parameter shapes")
        if self.means.ndim != 2 or self.means.shape[0] != k or self.means.shape[1] == 0 or self.variances.shape != self.means.shape:
            raise ValueError("invalid diagonal emission shapes")
        if not all(np.isfinite(x).all() for x in (self.startprob, self.transmat, self.means, self.variances)):
            raise ValueError("frozen parameters must be finite")
        if (self.variances <= 0).any() or (self.startprob < 0).any() or (self.transmat < 0).any():
            raise ValueError("nonpositive variance or negative probability")
        if not np.isclose(self.startprob.sum(), 1., atol=1e-12, rtol=0) or not np.allclose(self.transmat.sum(axis=1), 1., atol=1e-12, rtol=0):
            raise ValueError("Markov probabilities must sum to one")
        if not np.isfinite(self.return_center) or not np.isfinite(self.return_scale) or self.return_scale <= 0:
            raise ValueError("return scaling must be finite and positive")

    def filter(self, observations: np.ndarray) -> np.ndarray:
        """P(state_t | observations through t); never backward-smooth."""
        x = np.asarray(observations, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.means.shape[1] or not np.isfinite(x).all():
            raise ValueError("observations must be a finite matching feature matrix")
        result = np.empty((len(x), len(self.startprob)))
        constant = np.log(2 * np.pi * self.variances).sum(axis=1)
        with np.errstate(divide="ignore"):
            log_start = np.log(self.startprob)
            log_transition = np.log(self.transmat)
        log_alpha = log_start
        for index, observation in enumerate(x):
            if index:
                log_alpha = logsumexp(log_alpha[:, None] + log_transition, axis=0)
            emission = -.5 * (constant + ((observation - self.means) ** 2 / self.variances).sum(axis=1))
            log_alpha = log_alpha + emission
            log_alpha = log_alpha - logsumexp(log_alpha)
            result[index] = np.exp(log_alpha)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite filtered probabilities")
        return result

    def score(self, posterior: np.ndarray, outcomes: np.ndarray, reference: tuple[float, float]) -> dict[str, np.ndarray]:
        """Each posterior is at t; each supplied outcome is the next return t+1."""
        posterior = np.asarray(posterior, dtype=float)
        outcomes = np.asarray(outcomes, dtype=float)
        if posterior.shape != (len(outcomes), len(self.startprob)) or outcomes.ndim != 1:
            raise ValueError("posterior/outcome shape mismatch")
        if not np.isfinite(outcomes).all() or not np.isfinite(posterior).all():
            raise ValueError("outcomes and probabilities must be finite")
        if (posterior < 0).any() or not np.allclose(posterior.sum(axis=1), 1., atol=1e-12, rtol=0):
            raise ValueError("invalid posterior probabilities")
        ref_mean, ref_std = reference
        if not np.isfinite([ref_mean, ref_std]).all() or ref_std <= 0:
            raise ValueError("invalid training-only reference")
        weights = posterior @ self.transmat  # Exactly one transition: t -> t+1.
        means = self.return_center + self.return_scale * self.means[:, 0]
        sigma = self.return_scale * np.sqrt(self.variances[:, 0])
        with np.errstate(divide="ignore"):
            component_logs = np.log(weights) - np.log(sigma) - .5 * np.log(2 * np.pi) - .5 * ((outcomes[:, None] - means) / sigma) ** 2
        density = logsumexp(component_logs, axis=1)
        ref_density = -np.log(ref_std) - .5 * np.log(2 * np.pi) - .5 * ((outcomes - ref_mean) / ref_std) ** 2
        positive = weights @ ndtr(means / sigma)
        ref_positive = float(ndtr(ref_mean / ref_std))
        prediction = weights @ means
        label = (outcomes > 0).astype(float)
        result = {"hmm_log_density": density, "reference_log_density": ref_density,
            "log_density_advantage": density - ref_density, "hmm_mean_return": prediction,
            "reference_mean_return": np.full(len(outcomes), ref_mean),
            "hmm_squared_error": (prediction - outcomes) ** 2,
            "reference_squared_error": (ref_mean - outcomes) ** 2,
            "hmm_probability_positive": positive, "reference_probability_positive": np.full(len(outcomes), ref_positive),
            "hmm_brier": (positive - label) ** 2, "reference_brier": (ref_positive - label) ** 2}
        if not all(np.isfinite(value).all() for value in result.values()):
            raise ValueError("nonfinite score; no outcome imputation permitted")
        return result


def training_reference(returns: np.ndarray) -> tuple[float, float]:
    values = np.asarray(returns, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("reference requires finite actual training returns")
    result = float(values.mean()), float(values.std(ddof=0))
    if result[1] <= 0:
        raise ValueError("training reference has no return variation")
    return result


def fixed_features(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Use the authoritative extractor with an explicit research-only config."""
    # The authoritative extractor imports core.config. Suppress its optional
    # dotenv loader during first import; no Config() is constructed because its
    # __post_init__ reads account environment variables unrelated to research.
    with patch("dotenv.load_dotenv", return_value=False):
        from neutralgrid.data.features import compute_hmm_features
    required = {"vol_window", "ema_period", "adx_period", "bb_period", "bb_std_dev", "feature_schema", "slope_lookback", "vol_ratio_window"}
    if set(parameters) != required or parameters["feature_schema"] != "v2" or parameters["slope_lookback"] != 5 or parameters["vol_ratio_window"] != 100:
        raise ValueError("complete supported frozen feature configuration required")
    for field in ("vol_window", "ema_period", "adx_period", "bb_period"):
        if type(parameters[field]) is not int or parameters[field] < 2:
            raise ValueError(f"invalid explicit feature parameter: {field}")
    if not np.isfinite(parameters["bb_std_dev"]) or parameters["bb_std_dev"] <= 0:
        raise ValueError("invalid explicit bb_std_dev")
    cfg = SimpleNamespace(hmm=SimpleNamespace(vol_window=parameters["vol_window"], ema_period=parameters["ema_period"], feature_schema=parameters["feature_schema"]),
        indicators=SimpleNamespace(adx_period=parameters["adx_period"], bb_period=parameters["bb_period"], bb_std_dev=parameters["bb_std_dev"]))
    with patch("neutralgrid.data.features.get_config", return_value=cfg):
        x, valid = compute_hmm_features(frame)
    indices = np.flatnonzero(valid)
    if len(indices) < 2 or not np.all(np.diff(indices) == 1):
        raise ValueError("insufficient valid features or interior invalid-feature gap")
    return x[valid], indices


def run_manifest(manifest_path: Path, output: Path) -> dict[str, Any]:
    """Execute a frozen research plan; leave a failure receipt rather than scores."""
    manifest_path = manifest_path.resolve(strict=True)
    output = output.resolve()
    if manifest_path.parent not in output.parents:
        raise ValueError("output must be a fresh descendant of the research manifest directory")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    input_refs = [manifest[key] for key in ("model", "scaler", "metadata", "schema") if key in manifest]
    input_refs += manifest.get("training", []) + manifest.get("evaluation", [])
    for reference in input_refs:
        dependency = Path(reference["path"]).resolve()
        if output == dependency.parent or dependency.parent in output.parents or output in dependency.parents:
            raise ValueError("research output overlaps input dependency directories")
    output.mkdir(parents=True, exist_ok=False)
    try:
        return _run_manifest(manifest_path.resolve(strict=True), output)
    except Exception as exc:
        # These files belong exclusively to this fresh output directory. A late
        # publication failure must not leave apparently usable forecast scores.
        for name in ("forecasts.csv", "daily_scores.csv", "summary.json", "manifest.json"):
            (output / name).unlink(missing_ok=True)
        (output / "admission-failure.json").write_text(json.dumps({"status": "not_evaluated", "exception": type(exc).__name__, "reason": str(exc)}, indent=2), encoding="utf-8")
        raise


def _run_manifest(manifest_path: Path, output: Path) -> dict[str, Any]:
    import joblib
    from hmmlearn.hmm import GaussianHMM
    from sklearn.preprocessing import RobustScaler

    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != 1 or manifest.get("purpose") != "conditional_static_hmm_market_replay":
        raise ValueError("unsupported manifest purpose/schema")
    references = [manifest[key] for key in ("model", "scaler", "metadata", "schema", "plan")]
    references += manifest["source_files"] + manifest["training"] + manifest["evaluation"] + [manifest["reconstruction"]["receipt"]]
    logger.info("Research dependency verification: %d files", len(references))
    verified = [verify_file(ref) for ref in references]  # All hashes before deserialization or scores.
    logger.info("Research dependency verification completed")
    package = Path(__file__).resolve().parents[1]
    mandatory = {Path(__file__).resolve(), package / "data/features.py", package / "indicators/technical.py", package / "models/hmm/schema.py", package / "core/config.py", package.parents[1] / "scripts/evaluate_frozen_hmm_chronology.py"}
    source_paths = {Path(ref["path"]).resolve() for ref in manifest["source_files"]}
    if not mandatory.issubset(source_paths):
        raise ValueError("missing authoritative runtime source hash")
    if any(output == path.parent or output in path.parents for path in verified):
        raise ValueError("research output overlaps input dependencies")
    metadata = json.loads(verify_file(manifest["metadata"]).read_text(encoding="utf-8"))
    schema = json.loads(verify_file(manifest["schema"]).read_text(encoding="utf-8"))
    plan = json.loads(verify_file(manifest["plan"]).read_text(encoding="utf-8"))
    if plan.get("schema_version") != 1 or plan.get("purpose") != manifest["purpose"] or metadata.get("artifact_version") not in plan.get("models", []) or plan.get("feature_config") != manifest["feature_config"]:
        raise ValueError("manifest departs from frozen plan model/configuration")
    fit_at = utc(manifest["trained_at_utc"])
    train_cutoff = utc(manifest["training_close_cutoff_utc"])
    if fit_at != utc(metadata["trained_at_utc"]) or train_cutoff + pd.Timedelta(milliseconds=1) > fit_at:
        raise ValueError("training/fit chronology mismatch")
    if train_cutoff != utc(metadata["training_end_utc"]) + INTERVAL - pd.Timedelta(milliseconds=1):
        raise ValueError("training cutoff does not match final training bar completion")
    if schema.get("features") != FEATURE_NAMES or schema.get("feature_schema") != "v2" or schema.get("timeframe") != "15m" or metadata.get("features") != FEATURE_NAMES or metadata.get("feature_schema") != "v2" or metadata.get("model_type") != "GaussianHMM":
        raise ValueError("unsupported frozen feature schema")
    training = manifest["training"]
    evaluation = manifest["evaluation"]
    train_symbols = [ref["symbol"] for ref in training]
    eval_symbols = [ref["symbol"] for ref in evaluation]
    if len(set(train_symbols)) != len(train_symbols) or set(train_symbols) != set(metadata["symbols_used"]) or len(set(eval_symbols)) != len(eval_symbols) or not set(eval_symbols).issubset(train_symbols):
        raise ValueError("duplicate/unbound symbol universe")
    model = joblib.load(verify_file(manifest["model"]))
    scaler = joblib.load(verify_file(manifest["scaler"]))
    if not isinstance(model, GaussianHMM) or model.covariance_type != "diag" or not isinstance(scaler, RobustScaler):
        raise ValueError("only frozen diagonal GaussianHMM and RobustScaler supported")
    if model.means_.shape != (metadata["model_params"]["n_components"], len(FEATURE_NAMES)) or metadata["model_params"]["covariance_type"] != "diag":
        raise ValueError("model dimension or covariance metadata mismatch")
    if not scaler.with_centering or not scaler.with_scaling or getattr(scaler, "n_features_in_", None) != len(FEATURE_NAMES) or tuple(scaler.quantile_range) != tuple(metadata["transform_params"]["quantile_range"]):
        raise ValueError("scaler dimension/configuration metadata mismatch")
    center, scale = np.asarray(scaler.center_, dtype=float), np.asarray(scaler.scale_, dtype=float)
    if center.shape != (5,) or scale.shape != (5,) or not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("invalid frozen scaler parameters")
    reconstruction = manifest["reconstruction"]
    # Exact equality is the policy for this research run; no adjustable loose tolerance.
    if reconstruction.get("atol") != 0 or reconstruction.get("rtol") != 0 or not reconstruction.get("config_basis"):
        raise ValueError("exact scaler reconstruction and explicit config_basis required")
    training_x, training_counts, training_frames = [], {}, {}
    lengths = schema["training_stats"]["sequence_lengths"]
    if len(lengths) != len(train_symbols) or schema["training_stats"]["total_samples"] != metadata["total_samples"]:
        raise ValueError("training sequence metadata mismatch")
    for index, ref in enumerate(training, start=1):
        frame = validate_frame(pd.read_parquet(verify_file(ref)))
        if "symbol" in frame and not bool(frame["symbol"].eq(ref["symbol"]).all()):
            raise ValueError("training symbol column differs from manifest")
        if utc(frame["close_time"].max()) != train_cutoff or utc(frame["open_time"].min()) < utc(metadata["training_start_utc"]):
            raise ValueError(f"training snapshot bounds mismatch: {ref['symbol']}")
        x, _ = fixed_features(frame, manifest["feature_config"])
        training_x.append(x)
        training_counts[ref["symbol"]] = len(x)
        training_frames[ref["symbol"]] = frame
        if index % 10 == 0 or index == len(training):
            logger.info("Frozen static-HMM %s: training statistics %d/%d symbols", metadata["artifact_version"], index, len(training))
    expected_by_symbol = dict(zip(metadata["symbols_used"], lengths))
    if training_counts != expected_by_symbol:
        raise ValueError("per-symbol training feature count mismatch")
    x_train = np.concatenate(training_x)
    if len(x_train) != reconstruction["expected_samples"] or len(x_train) != metadata["total_samples"]:
        raise ValueError("training feature count mismatch")
    reference_scaler = RobustScaler(quantile_range=tuple(metadata["transform_params"]["quantile_range"]))
    reference_scaler.fit(x_train)  # New research statistics, exclusively actual training rows.
    if not np.array_equal(np.asarray(reference_scaler.center_, dtype=float), center) or not np.array_equal(np.asarray(reference_scaler.scale_, dtype=float), scale):
        raise ValueError("training-only scaler reconstruction mismatch")
    logger.info("Frozen static-HMM %s: exact training-only scaler reconstruction verified", metadata["artifact_version"])
    reference = training_reference(x_train[:, 0])
    engine = FrozenGaussianHMM(np.asarray(model.startprob_), np.asarray(model.transmat_), np.asarray(model.means_), np.asarray(model._covars_), float(center[0]), float(scale[0]))
    records, coverage = [], []
    for index, ref in enumerate(evaluation, start=1):
        entry: dict[str, Any] = {"symbol": ref["symbol"], "status": "excluded"}
        verified_path = verify_file(ref)  # Dependency mutation aborts the entire run.
        try:
            raw_later = pd.read_parquet(verified_path)
            entry["raw_source_bars"] = len(raw_later)
            later = validate_frame(raw_later)
            if "symbol" in later and not bool(later["symbol"].eq(ref["symbol"]).all()):
                raise ValueError("evaluation symbol column differs from manifest")
            frame, overlapping_bars, later_tail_bars = append_observations(training_frames[ref["symbol"]], later)
            x, indices = fixed_features(frame, manifest["feature_config"])
            filtered = engine.filter(np.asarray(scaler.transform(x), dtype=float))
            times = pd.DatetimeIndex(frame.iloc[indices]["close_time"])
            completed = times + pd.Timedelta(milliseconds=1)
            eligible = np.asarray(completed[:-1] >= fit_at)
            if not eligible.any():
                raise ValueError("no completed post-fit next-bar pair")
            score = engine.score(filtered[:-1][eligible], x[1:, 0][eligible], reference)
            rows = pd.DataFrame(score)
            rows.insert(0, "symbol", ref["symbol"])
            rows["decision_close_utc"] = times[:-1][eligible]
            rows["outcome_close_utc"] = times[1:][eligible]
            rows["decision_completed_utc"] = completed[:-1][eligible]
            rows["outcome_completed_utc"] = completed[1:][eligible]
            rows["observed_next_log_return"] = x[1:, 0][eligible]
            records.append(rows)
            entry.update(status="evaluated", raw_bars=len(frame), training_prefix_bars=len(training_frames[ref["symbol"]]), later_tail_bars=later_tail_bars, overlapping_bars_verified=overlapping_bars, warmup_or_invalid_bars=len(frame)-len(x), valid_feature_bars=len(x), prefit_valid_pairs=int((~eligible).sum()), terminal_bars_without_next_outcome=1, postfit_pairs=len(rows), first_decision_completed=str(rows["decision_completed_utc"].min()), last_outcome_completed=str(rows["outcome_completed_utc"].max()))
        except (ValueError, KeyError, TypeError) as exc:
            entry["reason"] = str(exc)
            entry["excluded_source_bars"] = entry.get("raw_source_bars")
        coverage.append(entry)
        if index % 10 == 0 or index == len(evaluation):
            logger.info("Frozen static-HMM %s: evaluation checked %d/%d symbols", metadata["artifact_version"], index, len(evaluation))
    (output / "coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    if not records:
        raise ValueError("no eligible evaluation observations; scores not produced")
    for dependency_ref in references:
        verify_file(dependency_ref)  # No scores published if any dependency changed mid-run.
    if manifest_path.read_bytes() != manifest_bytes:
        raise ValueError("manifest changed during evaluation")
    forecasts = pd.concat(records, ignore_index=True)
    metric_columns = [c for c in forecasts.columns if c not in {"symbol", "decision_close_utc", "outcome_close_utc", "decision_completed_utc", "outcome_completed_utc", "observed_next_log_return"}]
    daily = forecasts.assign(utc_day=forecasts["outcome_completed_utc"].dt.strftime("%Y-%m-%d")).groupby("utc_day")[metric_columns].mean()
    summary = {"status": "evaluated_conditional_research", "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "artifact_version": metadata["artifact_version"], "model_scope": "static_base_gaussian_hmm_not_adaptive_production_pipeline",
        "historical_availability": "not_established", "untouched_independent_confirmation": "not_established",
        "observation_time_basis": "retrospective_bar_completion_not_verified_receipt", "trained_at_utc": str(fit_at),
        "filter_initialization": "frozen_startprob_at_exact_training_prefix_first_valid_feature_then_forward_only",
        "training_close_cutoff_utc": str(train_cutoff), "feature_config": manifest["feature_config"], "config_basis": reconstruction["config_basis"],
        "training_samples": len(x_train), "training_counts": training_counts, "scaler_reconstruction": "exact",
        "training_gaussian_reference": {"mean": reference[0], "std_ddof0": reference[1]},
        "training_symbols": len(train_symbols), "evaluated_symbols": int(forecasts["symbol"].nunique()), "unavailable_symbols": sorted(set(train_symbols)-set(eval_symbols)),
        "forecast_pairs": len(forecasts), "utc_days": len(daily), "pooled_descriptive_metrics": {c:float(forecasts[c].mean()) for c in metric_columns},
        "uncertainty_note": "Rows/symbols are dependent. Daily joint-symbol scores are provided for time-block uncertainty analysis; no quality pass or significance claim.", "coverage": coverage}
    serialized_summary = json.dumps(summary, indent=2, allow_nan=False)
    forecasts.to_csv(output / "forecasts.csv", index=False)
    daily.to_csv(output / "daily_scores.csv")
    (output / "summary.json").write_text(serialized_summary, encoding="utf-8")
    (output / "manifest.json").write_bytes(manifest_bytes)
    logger.info("Frozen static-HMM %s: conditional research output completed", metadata["artifact_version"])
    return summary
