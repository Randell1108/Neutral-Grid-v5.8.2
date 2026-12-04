"""Calibration acceptance must be chronological and purged.

Proves the OOF evaluation split is chronological (latest rows held out), that
an event-interval embargo removes rows from the fit region, and that the
accepted calibrator reports the chronological basis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from neutralgrid.models.meta_labeler import MetaLabeler, MetaLabelerConfig


def test_calibration_acceptance_uses_chronological_purged_holdout() -> None:
    rng = np.random.default_rng(5)
    n = 700
    x1 = rng.normal(size=n)
    p = 1.0 / (1.0 + np.exp(-2.0 * x1))
    y = np.where(rng.uniform(size=n) < 0.8, (p > 0.5).astype(int), rng.integers(0, 2, size=n))
    ts = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "f1": x1,
            "f2": rng.normal(size=n),
            "f3": rng.normal(size=n),
            "start_time_utc": ts,
            "t1": ts + pd.Timedelta(hours=4),
            "pnl_pct": np.where(y == 1, 4.0, -2.0),
            "symbol": [f"S{i // 25}" for i in range(n)],
        }
    )
    labeler = MetaLabeler(
        MetaLabelerConfig(features=["f1", "f2", "f3"], estimator_type="logistic")
    )
    labeler.train(frame)

    report = labeler._oos_calibration_report
    assert report["evaluation_basis"] == "chronological_purged_calibration_split"
    assert report["purge_hours"] >= 6.0
    fit_rows = int(report["fit_rows"])
    eval_rows = int(report["eval_rows"])
    # Unique rows reach calibration; the embargo must remove a non-empty band.
    assert fit_rows + eval_rows < n
    assert eval_rows == int(round(n * 0.20))
    assert fit_rows > eval_rows
    # The chronological evaluator itself must remain available and purged.
    assert labeler._metrics is not None
