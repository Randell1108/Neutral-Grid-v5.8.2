from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from neutralgrid.training.event_schema import (
    EVENT_SCHEMA_VERSION,
    enrich_event_schema,
    validate_event_schema,
)


def _backtest_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "candidate_id": "A",
                "symbol": "AUSDT",
                "source": "backtest",
                "pnl_pct": 3.5,
                "max_holding_bars": 360,
                "duration_hours": 6.0,
                "t1": "2026-01-01T07:00:00+00:00",
                "t1_is_synthetic": True,
                "t1_truncated": False,
                "y": 1,
            },
            {
                "candidate_id": "B",
                "symbol": "BUSDT",
                "source": "backtest",
                "pnl_pct": -2.0,
                "max_holding_bars": 360,
                "duration_hours": 6.0,
                "t1": "2026-01-01T07:00:00+00:00",
                "t1_is_synthetic": True,
                "t1_truncated": False,
                "y": 0,
            },
            {
                "candidate_id": "C",
                "symbol": "CUSDT",
                "source": "backtest",
                "pnl_pct": 4.0,
                "max_holding_bars": 420,
                "duration_hours": 7.0,
                "t1": "2026-01-01T08:00:00+00:00",
                "t1_is_synthetic": True,
                "t1_truncated": True,
                "y": 1,
            },
        ]
    )


def test_backtest_rows_derive_identity_and_target() -> None:
    enriched = enrich_event_schema(_backtest_frame())
    validate_event_schema(enriched)

    assert enriched["event_schema_version"].eq(EVENT_SCHEMA_VERSION).all()
    assert enriched["training_event_id"].tolist() == ["A", "B", "C"]
    assert enriched["t1_source"].tolist() == [
        "engine_horizon",
        "engine_horizon",
        "engine_truncated_end",
    ]
    assert enriched["strategy_id"].eq("").all()
    assert enriched["strategy_id_source"].eq("not_applicable_backtest").all()
    assert enriched["pnl_basis"].eq("net").all()
    assert enriched["pnl_source_column"].eq("pnl_pct").all()
    # AFML measurement precedence: the observed window (duration_hours), not
    # the policy cap, is the holding evidence.
    assert enriched["holding_source"].eq("observed_window_hours").all()
    assert enriched["target_observable"].tolist() == [True, True, False]
    assert enriched.loc[0, "target_value"] == 1
    assert enriched.loc[1, "target_value"] == 0
    assert pd.isna(enriched.loc[2, "target_value"])


def test_live_row_without_terminal_evidence_is_unobserved() -> None:
    frame = pd.DataFrame(
        [
            {
                "candidate_id": "L",
                "symbol": "LUSDT",
                "source": "live",
                "strategy_id": "S1",
                "pnl_pct": 3.0,
                "max_holding_bars": 360,
                "duration_hours": 1.0,
                "t1": "2026-01-01T01:00:00+00:00",
                "t1_source": "recorded_bot_end",
                "t1_is_synthetic": False,
            }
        ]
    )
    enriched = enrich_event_schema(frame)
    validate_event_schema(enriched)

    assert enriched.loc[0, "training_event_id"] == "live:S1"
    assert enriched.loc[0, "strategy_id_source"] == "live_bot"
    assert enriched.loc[0, "t1_source"] == "recorded_bot_end"  # preserved, not fabricated
    assert enriched.loc[0, "target_observable"] == False
    assert pd.isna(enriched.loc[0, "target_value"])


def test_canonical_event_id_is_normalized_to_candidate() -> None:
    frame = pd.DataFrame(
        [
            {
                "candidate_id": "C",
                "symbol": "CUSDT",
                "source": "canonical_simulation",
                "strategy_id": "S9",
                "training_event_id": "canonical_simulation:S9",
                "t1_source": "canonical_configuration_simulation_v1",
                "t1": "2026-01-01T04:00:00+00:00",
                "t1_is_synthetic": True,
                "pnl_pct": 3.0,
                "max_holding_bars": 360,
                "duration_hours": 4.0,
            }
        ]
    )
    enriched = enrich_event_schema(frame)
    validate_event_schema(enriched)

    assert enriched.loc[0, "training_event_id"] == "C"
    assert enriched.loc[0, "t1_source"] == "canonical_configuration_simulation_v1"
    assert enriched.loc[0, "strategy_id_source"] == "canonical_simulation"


def test_validation_rejects_target_observability_mismatch() -> None:
    enriched = enrich_event_schema(_backtest_frame())
    enriched.loc[2, "target_observable"] = True

    with pytest.raises(ValueError, match="null iff"):
        validate_event_schema(enriched)


def test_existing_cohort_separates_observed_6h_outcomes_from_7h_windows() -> None:
    """The 2026-11-13 cohort ran a 7h observation window.

    Seven rows report duration_hours == 7.0, so their outcome at the declared
    6h barrier was never observed. Treating max_holding_bars (360) as holding
    stamped them as 6h rows and labeled them by their 7h terminal PnL -- the
    exact defect the 6h simulation window removes. Only the four sub-6h rows
    are observable here, and none of the five 7h positives may be admitted.
    """
    path = Path(
        "data/production_readiness_20261112/fresh_pool_20261111_full_day_run1/training_data_20261113.csv"
    )
    if not path.exists():
        pytest.skip("fresh cohort fixture is not present")
    enriched = enrich_event_schema(pd.read_csv(path, encoding="utf-8-sig"))
    validate_event_schema(enriched)

    assert len(enriched) == 11
    assert int(enriched["target_observable"].sum()) == 4
    assert enriched["holding_source"].eq("observed_window_hours").all()
    positives = set(enriched.loc[enriched["target_value"].eq(1), "symbol"])
    assert positives == set()

