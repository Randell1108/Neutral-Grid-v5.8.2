"""Historical HMM lineage must survive the UTILFIX-02 stale invalidation.

The pre-backfill hmm_artifact_version is the deployment-time lineage that
produced each row. Stale invalidation clears that column before re-inference;
the lineage must be copied into historical_lineage first, otherwise a later
finalized pool cannot satisfy its contract without a manual join.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "backfill_entry", _ROOT / "scripts" / "backfill_training_features.py"
)
assert _SPEC is not None and _SPEC.loader is not None
backfill = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(backfill)


def test_first_contact_copies_versions_into_historical_lineage() -> None:
    frame = pd.DataFrame(
        {
            "symbol": ["AAAUSDT", "BBBUSDT"],
            "hmm_artifact_version": ["rolling_180d_old", "rolling_180d_old2"],
        }
    )
    out = backfill._seed_historical_lineage(frame)
    assert out["historical_lineage"].tolist() == ["rolling_180d_old", "rolling_180d_old2"]
    # The source column is untouched; the caller clears it afterwards.
    assert out["hmm_artifact_version"].tolist() == ["rolling_180d_old", "rolling_180d_old2"]


def test_partial_historical_lineage_is_filled_without_overwriting() -> None:
    frame = pd.DataFrame(
        {
            "hmm_artifact_version": ["rolling_180d_a", "rolling_180d_b"],
            "historical_lineage": ["rolling_180d_kept", np.nan],
        }
    )
    out = backfill._seed_historical_lineage(frame)
    assert out["historical_lineage"].tolist() == ["rolling_180d_kept", "rolling_180d_b"]


def test_missing_version_column_leaves_frame_unchanged() -> None:
    frame = pd.DataFrame({"symbol": ["AAAUSDT"]})
    out = backfill._seed_historical_lineage(frame)
    assert "historical_lineage" not in out.columns
