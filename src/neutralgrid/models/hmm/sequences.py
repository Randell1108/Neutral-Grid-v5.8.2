"""Contiguous, finite HMM sequences shared by training and modern inference."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, cast

import numpy as np
import pandas as pd

from neutralgrid.data.binance_vision.store import normalize_kline_rows
from neutralgrid.data.binance_vision.validate import INTERVAL_MS


@dataclass
class FeatureSequence:
    values: np.ndarray
    frame: pd.DataFrame


def prepare_feature_sequences(
    frame: pd.DataFrame, *, interval: str = "15m",
    feature_fn: Callable[[pd.DataFrame], tuple[np.ndarray, np.ndarray]] | None = None,
    min_length: int = 1,
) -> tuple[list[FeatureSequence], dict[str, Any]]:
    """Reset raw indicators at gaps/invalid bars and HMM state at mask holes."""
    if interval not in INTERVAL_MS or min_length < 1:
        raise ValueError("Unsupported interval or invalid minimum sequence length")
    if feature_fn is None:
        from neutralgrid.data.features import compute_hmm_features
        feature_fn = compute_hmm_features
    data = normalize_kline_rows(frame)
    step = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    times = cast(pd.Series, data["open_time"])
    if bool((np.asarray(times.astype("int64")) % (INTERVAL_MS[interval] * 1_000_000) != 0).any()):
        raise ValueError("Off-grid open_time")
    if "close_time" in data and not bool((data["close_time"] == times + step - pd.Timedelta(milliseconds=1)).all()):
        raise ValueError("close_time does not match candle interval")
    values = data.loc[:, ["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    good = np.isfinite(values).all(axis=1) & (values[:, :4] > 0).all(axis=1) & (values[:, 4] >= 0)
    good &= (values[:, 1] >= np.maximum(values[:, 0], values[:, 3])) & (values[:, 2] <= np.minimum(values[:, 0], values[:, 3]))
    indices = np.flatnonzero(good)
    boundaries = [0]
    for position in range(1, len(indices)):
        previous, current = int(indices[position-1]), int(indices[position])
        if current != previous + 1 or times.iloc[current] - times.iloc[previous] != step:
            boundaries.append(position)
    boundaries.append(len(indices))
    sequences: list[FeatureSequence] = []
    invalid_features = short_rows = raw_segments = 0
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if start == end:
            continue
        raw_segments += 1
        run = data.iloc[indices[start:end]].reset_index(drop=True)
        x, valid = feature_fn(run)
        x = np.asarray(x, dtype=float)
        valid = np.asarray(valid, dtype=bool)
        if x.ndim != 2 or len(x) != len(run) or valid.shape != (len(run),):
            raise ValueError("Feature extraction shape mismatch")
        valid &= np.isfinite(x).all(axis=1)
        invalid_features += int((~valid).sum())
        rows = np.flatnonzero(valid)
        for group in np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1):
            if len(group) < min_length:
                short_rows += len(group)
                continue
            sequences.append(FeatureSequence(x[group], run.iloc[group].reset_index(drop=True)))
    return sequences, {
        "input_rows": len(frame), "deduplicated_rows": len(data),
        "exact_duplicates_removed": len(frame)-len(data), "invalid_raw_rows": int((~good).sum()),
        "raw_contiguous_segments": raw_segments, "invalid_or_warmup_feature_rows": invalid_features,
        "short_segment_rows": short_rows, "used_rows": sum(len(s.values) for s in sequences),
        "segment_lengths": [len(s.values) for s in sequences],
    }


def require_tolerance_convergence(model: Any) -> dict[str, Any]:
    """hmmlearn's monitor also calls exhausted budgets 'converged'; do not."""
    history = np.asarray(list(model.monitor_.history), dtype=float)
    tolerance = float(model.tol)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("HMM convergence tolerance must be finite and positive")
    delta = float(history[-1]-history[-2]) if len(history) >= 2 else float("nan")
    if len(history) < 2 or not np.isfinite(history).all() or not (0 <= delta < tolerance):
        raise ValueError("HMM convergence not established: finite nonnegative objective improvement below tolerance required")
    return {"converged": True, "termination_reason": "objective_tolerance", "n_iter": int(model.monitor_.iter),
            "objective_history": history.tolist(), "final_improvement": delta, "tolerance": tolerance}


def causal_posteriors(model: Any, x: np.ndarray) -> np.ndarray:
    """Forward filtering; each row uses this sequence's prefix only."""
    from scipy.special import logsumexp
    # Match public hmmlearn prediction admission before conditional normalization.
    model._check()
    emissions = np.asarray(model._compute_log_likelihood(x), dtype=float)
    with np.errstate(divide="ignore"):
        transition = np.log(np.asarray(model.transmat_, dtype=float))
        initial = np.log(np.asarray(model.startprob_, dtype=float))
    result = np.empty_like(emissions)
    alpha = initial
    for i, emission in enumerate(emissions):
        if i:
            alpha = logsumexp(alpha[:, None] + transition, axis=0)
        alpha = alpha + emission
        normalizer = logsumexp(alpha)
        if not np.isfinite(normalizer):
            raise ValueError("Invalid HMM forward probability")
        alpha -= normalizer
        result[i] = np.exp(alpha)
    return result
