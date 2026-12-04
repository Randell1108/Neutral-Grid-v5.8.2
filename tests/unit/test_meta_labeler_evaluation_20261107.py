from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from neutralgrid.models.meta_labeler import (
    ACTIVE_SNAPSHOT_META_FEATURES,
    MetaLabeler,
    MetaLabelerConfig,
)
from neutralgrid.training.unified_training_builder import ensure_historical_lineage


def test_historical_lineage_survives_hmm_rotation() -> None:
    frame = pd.DataFrame(
        {
            "hmm_artifact_version": ["rolling_old", "rolling_old", "rolling_new"],
            "historical_lineage": ["rolling_old", None, None],
        }
    )
    result = ensure_historical_lineage(frame)
    assert result["historical_lineage"].tolist() == [
        "rolling_old", "rolling_old", "rolling_new"
    ]


def test_date_cluster_bootstrap_reports_interval_and_handles_dependence() -> None:
    rng = np.random.default_rng(7)
    dates = np.repeat(pd.date_range("2026-01-01", periods=30, freq="D").to_numpy(), 20)
    y = np.repeat(rng.integers(0, 2, size=30), 20)
    p = np.clip(0.5 + 0.15 * (y - 0.5) + rng.normal(0, 0.05, size=len(y)), 0, 1)
    result = MetaLabeler._date_cluster_bootstrap(y, p, dates, n_boot=200, random_state=7)
    assert result["available"] is True
    assert result["n_clusters"] == 30
    assert result["auc_ci_low"] <= result["auc_ci_high"]
    assert result["accuracy_ci_low"] <= result["accuracy_ci_high"]


def _temporal_frame(n_dates: int = 30, per_date: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    rows = []
    for day in range(n_dates):
        start = pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(days=day)
        for _ in range(per_date):
            features = rng.normal(size=len(ACTIVE_SNAPSHOT_META_FEATURES))
            rows.append(
                {
                    **dict(zip(ACTIVE_SNAPSHOT_META_FEATURES, features)),
                    "start_time_utc": start,
                    "t1": start + pd.Timedelta(hours=6),
                    "symbol": f"SYM{day % 5}USDT",
                    "y": int(features[0] > 0.0),
                }
            )
    return pd.DataFrame(rows)


def test_temporal_walk_forward_scores_only_future_eras() -> None:
    frame = _temporal_frame()
    labeler = MetaLabeler(
        MetaLabelerConfig(
            estimator_type="logistic",
            temporal_n_eras=2,
            temporal_min_train_rows=50,
            temporal_min_test_rows=10,
        )
    )
    X = frame[list(ACTIVE_SNAPSHOT_META_FEATURES)].to_numpy(float)
    y = frame["y"].to_numpy(int)
    start = pd.to_datetime(frame["start_time_utc"], utc=True).to_numpy()
    t1 = pd.to_datetime(frame["t1"], utc=True).to_numpy()
    result = labeler._evaluate_temporal_walk_forward(
        X, y, start, t1,
        estimator_factory=lambda: LogisticRegression(
            C=1.0, class_weight="balanced", solver="liblinear", random_state=42
        ),
    )
    assert result["available"] is True
    assert result["n_eras_scored"] == 2
    starts = [era["test_start_utc"] for era in result["per_era"]]
    assert starts == sorted(starts)
    assert result["date_cluster_bootstrap"]["available"] is True
    assert np.isfinite(result["pooled_accuracy"])
    assert np.isfinite(result["pooled_auc"])
