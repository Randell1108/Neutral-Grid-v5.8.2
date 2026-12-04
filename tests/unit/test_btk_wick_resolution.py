from __future__ import annotations

from pathlib import Path

from backtest.btk_wick_resolution import resolve_candidate_evidence, resolve_wick_receipt


def test_equal_timestamp_is_unresolved() -> None:
    result = resolve_wick_receipt(
        {
            "candidate_id": "X",
            "minute_start_utc": "2026-11-11T00:00:00+00:00",
            "crossings": {
                "1.0": {
                    "first_at_or_above": {"T": 10, "a": 1, "p": 1.0},
                    "first_at_or_below": {"T": 10, "a": 1, "p": 1.0},
                }
            },
        }
    )
    assert result["overall"] == "unresolved_equal_event"
    assert result["levels"]["1.0"]["status"] == "equal_event"


def test_real_retrieval_counts() -> None:
    root = Path(
        "data/production_readiness_20261112/fresh_pool_20261111_full_day_run1/finer_resolution_all"
    )
    if not root.exists():
        return
    totals: dict[str, int] = {}
    minutes = 0
    for candidate in sorted(p for p in root.iterdir() if p.is_dir()):
        result = resolve_candidate_evidence(candidate)
        minutes += result["minutes"]
        for key, value in result["level_status_counts"].items():
            totals[key] = totals.get(key, 0) + value
    assert minutes == 150
    assert totals == {
        "above_first": 78,
        "below_first": 69,
        "equal_event": 4,
    }

