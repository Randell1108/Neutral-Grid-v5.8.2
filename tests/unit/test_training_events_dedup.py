from __future__ import annotations

import pandas as pd
import pytest

from neutralgrid.training.training_events import (
    deduplicate_labeled_events,
    summarize_dedup_receipts,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "candidate_id": "A", "source": "backtest", "start_time_utc": "2026-01-01T00:00:00Z",
                "y": 1, "strategy_id": "",
            },
            {
                "candidate_id": "A", "source": "live", "start_time_utc": "2026-01-02T00:00:00Z",
                "y": 1, "strategy_id": "7",
            },
            {
                "candidate_id": "B", "source": "canonical_simulation",
                "start_time_utc": "2026-01-01T00:00:00Z", "y": 1, "strategy_id": "8",
            },
            {
                "candidate_id": "B", "source": "canonical_simulation",
                "start_time_utc": "2026-01-02T00:00:00Z", "y": 0, "strategy_id": "8",
            },
            {
                "candidate_id": "C", "source": "backtest",
                "start_time_utc": "2026-01-01T00:00:00Z", "y": 0, "strategy_id": "",
            },
        ]
    )


def test_dedup_keeps_highest_precedence_and_excludes_conflicts() -> None:
    kept, report = deduplicate_labeled_events(_frame(), label_column="y")

    assert kept["candidate_id"].tolist() == ["A", "C"]
    assert report["duplicate_groups"] == 2
    assert report["conflicting_groups"] == 1
    assert report["conflicting_candidate_ids"] == ["B"]
    assert report["conflicting_rows_excluded"] == 2
    assert report["source_precedence_applied_groups"] == 1
    assert kept.loc[kept["candidate_id"] == "A", "source"].iloc[0] == "live"
    assert kept.loc[kept["candidate_id"] == "A", "training_event_id"].iloc[0] == "live:7"


def test_dedup_is_noop_for_unique_candidates() -> None:
    frame = _frame().loc[[4]].copy()
    kept, report = deduplicate_labeled_events(frame, label_column="y")
    assert len(kept) == 1
    assert report["duplicate_groups"] == 0
    assert report["conflicting_groups"] == 0
    assert report["unique_candidate_ids_out"] == 1


def _live(candidate: str, strategy: str, y: int, pnl: float, ts: str) -> dict:
    return {
        "candidate_id": candidate,
        "source": "live",
        "strategy_id": strategy,
        "start_time_utc": ts,
        "y": y,
        "pnl_pct": pnl,
    }


def test_distinct_live_strategies_sharing_candidate_are_preserved() -> None:
    frame = pd.DataFrame([
        _live("A", "1", 1, 3.0, "2026-01-01T00:00:00Z"),
        _live("A", "2", 0, -1.0, "2026-01-02T00:00:00Z"),
    ])

    kept, report = deduplicate_labeled_events(frame, label_column="y")

    assert len(kept) == 2
    assert set(kept["training_event_id"]) == {"live:1", "live:2"}
    assert report["distinct_live_events_out"] == 2
    assert report["repeated_live_groups"] == 0
    assert report["conflicting_groups"] == 0


def test_live_evidence_supersedes_non_live_rows_for_same_candidate() -> None:
    frame = pd.DataFrame([
        {"candidate_id": "A", "source": "backtest", "strategy_id": "", "start_time_utc": "2026-01-01T00:00:00Z", "y": 1, "pnl_pct": 2.0},
        {"candidate_id": "A", "source": "canonical_simulation", "strategy_id": "9", "start_time_utc": "2026-01-02T00:00:00Z", "y": 1, "pnl_pct": 2.5},
        _live("A", "7", 1, 3.5, "2026-01-03T00:00:00Z"),
    ])

    kept, report = deduplicate_labeled_events(frame, label_column="y")

    assert len(kept) == 1
    assert kept.iloc[0]["source"] == "live"
    assert kept.iloc[0]["training_event_id"] == "live:7"
    assert report["source_precedence_applied_groups"] == 1


def test_repeated_identical_live_strategy_collapses_once() -> None:
    frame = pd.DataFrame([
        _live("A", "7", 1, 3.0, "2026-01-01T00:00:00Z"),
        _live("A", "7", 1, 3.0, "2026-01-01T00:00:00Z"),
    ])

    kept, report = deduplicate_labeled_events(frame, label_column="y")

    assert len(kept) == 1
    assert report["repeated_live_groups"] == 1
    assert report["distinct_live_events_out"] == 1


def test_conflicting_repeated_live_strategy_fails_closed() -> None:
    frame = pd.DataFrame([
        _live("A", "7", 1, 3.0, "2026-01-01T00:00:00Z"),
        _live("A", "7", 0, -2.0, "2026-01-02T00:00:00Z"),
    ])

    with pytest.raises(ValueError, match="Conflicting repeated live strategy"):
        deduplicate_labeled_events(frame, label_column="y")


def test_missing_candidate_identity_is_preserved_not_collapsed() -> None:
    frame = pd.DataFrame([
        {"candidate_id": None, "source": "backtest", "strategy_id": "", "start_time_utc": "2026-01-01T00:00:00Z", "y": 1, "pnl_pct": 2.0},
        {"candidate_id": None, "source": "backtest", "strategy_id": "", "start_time_utc": "2026-01-02T00:00:00Z", "y": 0, "pnl_pct": -2.0},
    ])

    kept, report = deduplicate_labeled_events(frame, label_column="y")

    assert len(kept) == 2
    assert report["missing_identity_rows"] == 2


def test_canonical_simulation_is_one_candidate_event() -> None:
    frame = pd.DataFrame([
        {"candidate_id": "B", "source": "canonical_simulation", "strategy_id": "8", "start_time_utc": "2026-01-01T00:00:00Z", "y": 1, "pnl_pct": 3.0},
        {"candidate_id": "B", "source": "canonical_simulation", "strategy_id": "9", "start_time_utc": "2026-01-02T00:00:00Z", "y": 1, "pnl_pct": 3.0},
    ])

    kept, report = deduplicate_labeled_events(frame, label_column="y")

    assert len(kept) == 1
    assert kept.iloc[0]["training_event_id"] == "B"

    assert report["duplicate_rows_collapsed"] == 1


def test_receipts_classify_live_precedence_and_label_conflict() -> None:
    kept, report, receipts = deduplicate_labeled_events(
        _frame(), label_column="y", return_receipts=True
    )

    assert len(kept) == 2
    assert report["receipt_rows"] == 5
    assert report["kept_rows"] == 2
    by_disposition = receipts.groupby("disposition")["kept"].agg(["count", "sum"]).to_dict("index")
    assert by_disposition["kept"] == {"count": 2, "sum": 2}
    assert by_disposition["dropped_non_live_for_live"] == {"count": 1, "sum": 0}
    assert by_disposition["excluded_conflicting_labels"] == {"count": 2, "sum": 0}


def test_receipts_repeated_backtest_marks_latest() -> None:
    frame = pd.DataFrame([
        {"candidate_id": "D", "source": "backtest", "strategy_id": "", "start_time_utc": "2026-01-01T00:00:00Z", "y": 1},
        {"candidate_id": "D", "source": "backtest", "strategy_id": "", "start_time_utc": "2026-01-02T00:00:00Z", "y": 1},
    ])
    kept, _, receipts = deduplicate_labeled_events(frame, label_column="y", return_receipts=True)

    assert len(kept) == 1
    assert receipts["kept"].sum() == 1
    assert (receipts["disposition"] == "dropped_latest_receipt").sum() == 1


def test_receipts_exact_live_duplicate_collapses() -> None:
    frame = pd.DataFrame([
        _live("E", "7", 1, 3.0, "2026-01-01T00:00:00Z"),
        _live("E", "7", 1, 3.0, "2026-01-01T00:00:00Z"),
    ])
    kept, _, receipts = deduplicate_labeled_events(frame, label_column="y", return_receipts=True)

    assert len(kept) == 1
    assert (receipts["disposition"] == "collapsed_exact_duplicate").sum() == 1
    assert receipts["kept"].sum() == 1


def test_summarize_receipts_is_json_safe_and_counts_dispositions() -> None:
    _, _, receipts = deduplicate_labeled_events(
        _frame(), label_column="y", return_receipts=True
    )
    summary = summarize_dedup_receipts(receipts)

    assert summary["rows"] == 5
    assert summary["kept"] == 2
    assert summary["dispositions"]["kept"] == 2
    assert summary["dispositions"]["excluded_conflicting_labels"] == 2
    assert isinstance(summary["sha256"], str) and len(summary["sha256"]) == 64
