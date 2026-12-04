"""Exploratory paired calendar-time uncertainty for frozen HMM research scores."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(frame: pd.DataFrame, *, block_lengths: tuple[int, ...] = (1, 2, 4),
              replicates: int = 2000, seed: int = 20261027) -> dict:
    """Resample joint-symbol days, never individual forecast rows or symbols."""
    metrics = {
        "log_density_advantage": ("hmm_log_density", "reference_log_density"),
        "squared_error_reduction": ("reference_squared_error", "hmm_squared_error"),
        "brier_reduction": ("reference_brier", "hmm_brier"),
    }
    if replicates < 2 or not block_lengths or any(type(x) is not int or x < 1 for x in block_lengths):
        raise ValueError("positive block lengths and at least two replicates required")
    data = frame.copy()
    required = {"symbol", "decision_completed_utc", "outcome_completed_utc"} | {c for pair in metrics.values() for c in pair}
    if not required.issubset(data.columns) or data.empty:
        raise ValueError("complete nonempty forecast records required")
    for column in ("decision_completed_utc", "outcome_completed_utc"):
        if any(pd.Timestamp(v).tzinfo is None for v in data[column]):
            raise ValueError("explicit UTC-aware forecast timestamps required")
        data[column] = pd.to_datetime(data[column], utc=True, errors="raise")
    if np.asarray(data[["symbol", "decision_completed_utc", "outcome_completed_utc"]].isna()).any():
        raise ValueError("missing forecast identity/timestamp")
    if data.duplicated(["symbol", "decision_completed_utc"]).any():
        raise ValueError("duplicate forecast identity")
    if not (data["outcome_completed_utc"] - data["decision_completed_utc"]).eq(pd.Timedelta(minutes=15)).all():
        raise ValueError("each target must be exactly one next bar")
    for name, (first, second) in metrics.items():
        values = data[[first, second]].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("missing/nonfinite scores are not imputed")
        data[name] = values[:, 0] - values[:, 1]
    data["utc_day"] = data["outcome_completed_utc"].dt.floor("D")
    daily = data.groupby("utc_day")[list(metrics)].mean()
    counts = data.groupby("utc_day").agg(rows=("symbol", "size"), symbols=("symbol", "nunique"),
                                         target_times=("outcome_completed_utc", "nunique"))
    days = pd.DatetimeIndex(daily.index).as_unit("ns")
    if len(daily) < 2 or not np.all(np.diff(days.asi8) == pd.Timedelta(days=1).value):
        raise ValueError("at least two consecutive calendar days required; gaps are not compressed")
    values = daily.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    intervals = {}
    for length in block_lengths:
        if length > len(daily):
            intervals[str(length)] = {"status": "not_computed", "reason": "fewer calendar days than block length"}
            continue
        starts = rng.integers(0, len(daily) - length + 1, size=(replicates, int(np.ceil(len(daily) / length))))
        indices = (starts[..., None] + np.arange(length)).reshape(replicates, -1)[:, :len(daily)]
        boot = values[indices].mean(axis=1)
        bounds = np.percentile(boot, [2.5, 97.5], axis=0)
        intervals[str(length)] = {name: {"lower_2_5_percentile": float(bounds[0, i]),
                                               "upper_97_5_percentile": float(bounds[1, i])}
                                  for i, name in enumerate(metrics)}
    return {"status": "exploratory_not_confirmation", "forecast_rows": len(data), "calendar_days": len(daily),
            "pooled_row_weighted_difference": {name: float(data[name].mean()) for name in metrics},
            "equal_day_weighted_difference": {name: float(daily[name].mean()) for name in metrics},
            "interval_estimand": "equal-day mean of paired joint-symbol daily mean differences, not pooled-row mean",
            "daily_coverage": [{"utc_day": str(day.date()), **{k: int(v) for k, v in row.items()}}
                               for day, (_, row) in zip(days, counts.iterrows())],
            "moving_block_days": intervals, "replicates": replicates, "seed": seed,
            "limitations": ["Conditional on the observed panel, fitted dependencies and available period.",
                            "Cross-symbol dependence is kept within jointly resampled days; longer serial dependence remains possible.",
                            "Partial days receive one day weight; coverage is disclosed, not interpreted as a complete independent day.",
                            "Short calendar span and overlapping blocks limit inference; no production PASS, practical margin or zero-degradation claim."]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecasts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.forecasts.read_bytes()
    result = summarize(pd.read_csv(io.BytesIO(raw)))
    result["forecast_sha256"] = hashlib.sha256(raw).hexdigest()
    result["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
