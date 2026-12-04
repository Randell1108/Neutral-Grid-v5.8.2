"""Sequential-bootstrap resampling is enabled and actually applied.

Proves: the flag no longer swaps the estimator, every fold and the final fit
draws a uniqueness-proportional bootstrap sample, and no silent fallback
happens on a well-formed pool.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from neutralgrid.models.meta_labeler import MetaLabeler, MetaLabelerConfig


def _frame(n: int = 600, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    p = 1.0 / (1.0 + np.exp(-2.0 * x1))
    y = np.where(rng.uniform(size=n) < 0.8, (p > 0.5).astype(int), rng.integers(0, 2, size=n))
    ts = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "f1": x1,
            "f2": rng.normal(size=n),
            "f3": rng.normal(size=n),
            "start_time_utc": ts,
            "t1": ts + pd.Timedelta(hours=4),
            "pnl_pct": np.where(y == 1, 4.5, -2.0),
            "symbol": [f"S{i // 20}" for i in range(n)],
        }
    )


def test_sequential_bootstrap_is_applied_without_downgrading_estimator() -> None:
    config = MetaLabelerConfig(
        features=["f1", "f2", "f3"],
        estimator_type="logistic",
        use_sequential_bootstrap=True,
    )
    labeler = MetaLabeler(config)
    metrics = labeler.train(_frame())

    report = labeler._sequential_bootstrap_report
    assert report["enabled"] is True
    assert report["applied_folds"] > 0
    assert report["applied_final"] is True
    assert report["fallback_reasons"] == []

    # AFML Ch.6 is a resampling layer: the configured estimator must survive.
    base = getattr(labeler._model, "base_model", labeler._model)
    assert type(base).__name__ == "LogisticRegression"

    row = _frame().iloc[0]
    probability = labeler.predict_proba({"f1": row["f1"], "f2": row["f2"], "f3": row["f3"]})
    assert 0.0 <= float(probability) <= 1.0
    assert np.isfinite(metrics.auc_cv)


def test_sequential_bootstrap_off_by_default() -> None:
    labeler = MetaLabeler(MetaLabelerConfig(features=["f1", "f2", "f3"], estimator_type="logistic"))
    labeler.train(_frame())
    report = labeler._sequential_bootstrap_report
    assert report["enabled"] is False
    assert report["applied_folds"] == 0
    assert report["applied_final"] is False
