"""Calibrated probability -> realized profitability artifact.

The meta-labeler predicts P(net PnL >= +3% within the declared 6h event).
A probability is only useful for deployment if its frequency matches outcomes
*and* the realized PnL behind those probabilities is known. This module builds
that second artifact from an out-of-fold, chronologically held-out population:

* reliability bins (predicted probability vs observed positive rate),
* realized PnL per bin (mean / median),
* an isotonic mapping from calibrated probability to expected net PnL percent.

The mapping is fitted on the older half of the holdout and scored on the newer
half, so the reported error is not in-sample. Deployability is gated on rank
correlation and reliability-bin monotonicity, not on R^2: a monotone ordering of
expected PnL is the property sizing can use, even when the absolute linear fit
is poor. When the holdout is too small the artifact is still written but marked
non-deployable with an explicit reason -- callers must fail closed rather than
invent a profitability number.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, cast

import numpy as np

SCHEMA = "neutralgrid_profitability_artifact_v1"
MIN_EVAL_ROWS = 30
MIN_MAPPING_EVAL_ROWS = 20
N_BINS = 10
MIN_RANK_CORRELATION = 0.10
MIN_MONOTONE_BIN_FRACTION = 0.60


def _reliability_table(y: np.ndarray, p: np.ndarray, pnl: np.ndarray) -> list[dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    bins: list[dict[str, Any]] = []
    for index in range(N_BINS):
        low, high = float(edges[index]), float(edges[index + 1])
        if index == N_BINS - 1:
            mask = (p >= low) & (p <= high)
        else:
            mask = (p >= low) & (p < high)
        count = int(mask.sum())
        if count == 0:
            continue
        bins.append(
            {
                "bin_low": low,
                "bin_high": high,
                "n": count,
                "mean_probability": float(np.mean(p[mask])),
                "observed_positive_rate": float(np.mean(y[mask])),
                "mean_pnl_pct": float(np.mean(pnl[mask])),
                "median_pnl_pct": float(np.median(pnl[mask])),
                "std_pnl_pct": float(np.std(pnl[mask], ddof=1)) if count > 1 else 0.0,
            }
        )
    return bins


def _isotonic_map(p: np.ndarray, pnl: np.ndarray):
    """Fit a monotone probability -> expected PnL mapping."""
    if len(p) < 2 or float(np.var(p)) <= 1e-12:
        return None
    from sklearn.isotonic import IsotonicRegression

    model = IsotonicRegression(increasing=True, out_of_bounds="clip")
    try:
        model.fit(p, pnl)
    except (ValueError, TypeError):
        return None
    return model


def _monotone_bin_fraction(bins: list[dict[str, Any]]) -> float:
    """Share of adjacent reliability bins whose mean PnL does not decrease."""
    values = [float(item["mean_pnl_pct"]) for item in bins]
    if len(values) < 2:
        return 0.0
    ordered = sum(1 for left, right in zip(values, values[1:]) if right >= left)
    return ordered / float(len(values) - 1)


def build_profitability_artifact(
    *,
    y: "Sequence[float] | np.ndarray",
    probabilities: "Sequence[float] | np.ndarray",
    pnl_pct: "Sequence[float] | np.ndarray",
    target_contract: str,
    horizon_hours: float,
    threshold_pct: float,
    calibration: Mapping[str, Any],
    model: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build the artifact from ordered, out-of-fold predictions.

    All three sequences must be aligned and in chronological order. The last
    n_eval rows are the calibrator holdout; the mapping is fitted on the older
    half of that holdout and scored on the newer half.
    """
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(probabilities, dtype=float)
    pnl_arr = np.asarray(pnl_pct, dtype=float)
    reasons: list[str] = []
    if not (len(y_arr) == len(p_arr) == len(pnl_arr)):
        raise ValueError("profitability artifact inputs must be aligned")
    finite = np.isfinite(y_arr) & np.isfinite(p_arr) & np.isfinite(pnl_arr)
    y_arr, p_arr, pnl_arr = y_arr[finite], p_arr[finite], pnl_arr[finite]
    if len(y_arr) < MIN_EVAL_ROWS:
        reasons.append("insufficient_finite_rows")

    payload: Dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_contract": target_contract,
        "event": {
            "threshold_pct": float(threshold_pct),
            "horizon_hours": float(horizon_hours),
            "definition": "realized net PnL >= threshold within the declared horizon",
        },
        "model": dict(model),
        "calibration": {
            key: value
            for key, value in dict(calibration).items()
            if isinstance(value, (int, float, str, bool)) or value is None
        },
        "population": {},
        "reliability": [],
        "mapping": {},
        "deployable": False,
        "reasons": reasons,
    }
    if reasons:
        return payload

    half = len(y_arr) // 2
    fit_slice = slice(0, half)
    eval_slice = slice(half, len(y_arr))
    reliability = _reliability_table(y_arr, p_arr, pnl_arr)
    monotone_fraction = _monotone_bin_fraction(reliability)
    mapping = _isotonic_map(p_arr[fit_slice], pnl_arr[fit_slice])
    mapping_report: Dict[str, Any] = {}
    rank_gate_passed = False
    if mapping is None:
        reasons.append("mapping_not_fittable")
    elif (eval_slice.stop - eval_slice.start) < MIN_MAPPING_EVAL_ROWS:
        reasons.append("insufficient_mapping_holdout_rows")
    else:
        fitted = np.asarray(mapping.predict(p_arr[eval_slice]), dtype=float)
        residual = pnl_arr[eval_slice] - fitted
        ss_res = float(np.sum(residual ** 2))
        ss_tot = float(np.sum((pnl_arr[eval_slice] - np.mean(pnl_arr[eval_slice])) ** 2))
        from scipy.stats import spearmanr

        rank = cast(Any, spearmanr(p_arr[eval_slice], pnl_arr[eval_slice]))
        rho_value = float(rank.statistic)
        pvalue_value = float(rank.pvalue)
        rho = rho_value if math.isfinite(rho_value) else None
        pvalue = pvalue_value if math.isfinite(pvalue_value) else None
        rank_gate_passed = bool(
            rho is not None
            and rho >= MIN_RANK_CORRELATION
            and monotone_fraction >= MIN_MONOTONE_BIN_FRACTION
        )
        mapping_report = {
            "method": "isotonic_on_probability",
            "fit_rows": int(fit_slice.stop - fit_slice.start),
            "eval_rows": int(eval_slice.stop - eval_slice.start),
            "evaluation": "chronological_holdout",
            "mae_pct": float(np.mean(np.abs(residual))),
            "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None,
            "spearman_rank_correlation": rho,
            "spearman_pvalue": pvalue,
            "rank_gate_min": MIN_RANK_CORRELATION,
            "monotone_bin_fraction": float(monotone_fraction),
            "monotone_gate_min": MIN_MONOTONE_BIN_FRACTION,
            "rank_gate_passed": rank_gate_passed,
            "isotonic": {
                "x": [float(value) for value in mapping.X_thresholds_],
                "y": [float(value) for value in mapping.y_thresholds_],
            },
        }
        if not rank_gate_passed:
            reasons.append("mapping_not_rank_monotone")

    positive_rate = float(np.mean(y_arr))
    payload["population"] = {
        "n_eval": int(len(y_arr)),
        "positives": int(np.sum(y_arr == 1)),
        "positive_rate": positive_rate,
        "mean_probability": float(np.mean(p_arr)),
        "mean_pnl_pct": float(np.mean(pnl_arr)),
        "median_pnl_pct": float(np.median(pnl_arr)),
        "std_pnl_pct": float(np.std(pnl_arr, ddof=1)) if len(pnl_arr) > 1 else 0.0,
        "calibration_gap": float(np.mean(p_arr) - positive_rate),
    }
    payload["reliability"] = reliability
    payload["mapping"] = mapping_report

    accepted = bool(calibration.get("accepted", False))
    if not accepted:
        reasons.append("calibration_not_accepted")
    if not mapping_report:
        reasons.append("mapping_unverified")
    payload["reasons"] = sorted(set(reasons))
    payload["deployable"] = bool(
        accepted
        and mapping_report
        and rank_gate_passed
        and len(y_arr) >= MIN_EVAL_ROWS
        and (eval_slice.stop - eval_slice.start) >= MIN_MAPPING_EVAL_ROWS
    )
    return payload


def write_profitability_artifact(path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomic JSON write; never leaves a partially written artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass
    return path
