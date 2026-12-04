from __future__ import annotations

import pandas as pd

from neutralgrid.training.historical_lineage import (
    DEPLOYMENT_AND_TRAINING,
    HISTORICAL_LINEAGE_COLUMN,
    HISTORICAL_LINEAGE_SOURCE_COLUMN,
    TRAINING_ONLY,
    UNKNOWN_LINEAGE,
    attach_historical_lineage,
    attach_symbol_cohort,
)


def test_lineage_materialization_preserves_original_versions_and_marks_unknown() -> None:
    frame = pd.DataFrame(
        {
            "candidate_id": ["CANON_1", "BACK_1", "EXISTING_1", "MISSING_1"],
            "source_class": [
                "canonical_configuration_simulation_v1",
                "authoritative",
                "authoritative",
                "authoritative",
            ],
            "historical_lineage": [None, None, "rolling_preserved", None],
            "hmm_artifact_version": ["rolling_active"] * 4,
            "symbol": ["AUSDT", "BUSDT", "CUSDT", "DUSDT"],
        }
    )
    result, report = attach_historical_lineage(
        frame,
        backtest_map={"BACK_1": "rolling_backtest"},
        canonical_map={"CANON_1": "rolling_canonical"},
    )

    assert result[HISTORICAL_LINEAGE_COLUMN].tolist() == [
        "rolling_canonical", "rolling_backtest", "rolling_preserved", UNKNOWN_LINEAGE
    ]
    assert result[HISTORICAL_LINEAGE_SOURCE_COLUMN].tolist() == [
        "canonical_original", "raw_backtest", "preserved", "unknown"
    ]
    assert report["unknown_rows"] == 1
    assert report["distinct_versions"] == 4
    assert report["active_hmm_restamped"] is False


def test_lineage_materialization_cross_source_fallback_is_explicit() -> None:
    frame = pd.DataFrame(
        {
            "candidate_id": ["CANON_1", "BACK_1"],
            "source_class": [
                "canonical_configuration_simulation_v1",
                "authoritative",
            ],
        }
    )
    result, report = attach_historical_lineage(
        frame,
        backtest_map={"CANON_1": "rolling_backtest"},
        canonical_map={"BACK_1": "rolling_canonical"},
    )
    assert result[HISTORICAL_LINEAGE_COLUMN].tolist() == [
        "rolling_backtest", "rolling_canonical"
    ]
    assert report["cross_source_fallback_rows"] == 2


def test_active_stamped_historical_value_is_reclassified_from_source_map() -> None:
    frame = pd.DataFrame(
        {
            "candidate_id": ["BACK_1", "BACK_2"],
            "source_class": ["authoritative", "authoritative"],
            "historical_lineage": ["rolling_active", "rolling_active"],
            "hmm_artifact_version": ["rolling_active", "rolling_active"],
        }
    )
    result, report = attach_historical_lineage(
        frame,
        backtest_map={"BACK_1": "rolling_backtest"},
        canonical_map={},
    )
    assert result[HISTORICAL_LINEAGE_COLUMN].tolist() == [
        "rolling_backtest", UNKNOWN_LINEAGE
    ]
    assert result[HISTORICAL_LINEAGE_SOURCE_COLUMN].tolist() == [
        "raw_backtest", "unknown"
    ]
    assert report["active_stamped_rows_reclassified"] == 2


def test_symbol_cohort_marks_training_only_without_silent_overlap() -> None:
    frame = pd.DataFrame({"symbol": ["AUSDT", "BUSDT", "CUSDT"]})
    result, report = attach_symbol_cohort(
        frame, deployment_symbols={"AUSDT", "CUSDT", "DUSDT"}
    )
    assert result["symbol_cohort"].tolist() == [
        DEPLOYMENT_AND_TRAINING, TRAINING_ONLY, DEPLOYMENT_AND_TRAINING
    ]
    assert report["intersection"] == 2
    assert report["training_only"] == 1
    assert report["deployment_only"] == 1
    assert report["training_only_symbols"] == ["BUSDT"]
    assert report["deployment_only_symbols"] == ["DUSDT"]
