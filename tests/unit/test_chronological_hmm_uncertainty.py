from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.summarize_frozen_hmm_scores import summarize


def scores() -> pd.DataFrame:
    rows = []
    for day in range(5):
        for symbol in ("A", "B"):
            at = pd.Timestamp("2026-01-01T12:00:00Z") + pd.Timedelta(days=day)
            rows.append(dict(symbol=symbol, decision_completed_utc=at, outcome_completed_utc=at+pd.Timedelta(minutes=15),
                             hmm_log_density=3., reference_log_density=2., hmm_squared_error=.2,
                             reference_squared_error=.3, hmm_brier=.1, reference_brier=.2))
    return pd.DataFrame(rows)


def test_constant_paired_differences_preserved_without_symbol_resampling():
    result = summarize(scores(), replicates=20)
    assert result["calendar_days"] == 5
    assert result["forecast_rows"] == 10
    assert result["equal_day_weighted_difference"]["log_density_advantage"] == 1.
    for bounds in result["moving_block_days"].values():
        assert bounds["log_density_advantage"] == {"lower_2_5_percentile": 1., "upper_97_5_percentile": 1.}


def test_pooled_and_daily_estimands_are_distinct_and_reproducible():
    data = scores()
    extra = data.iloc[[0]].copy()
    extra["symbol"] = "C"
    extra["hmm_log_density"] = 10.
    data = pd.concat([data, extra], ignore_index=True)
    first = summarize(data, replicates=30)
    assert first == summarize(data, replicates=30)
    assert first["pooled_row_weighted_difference"] != first["equal_day_weighted_difference"]


@pytest.mark.parametrize("invalid", ["duplicate", "nan", "gap", "target", "naive"])
def test_invalid_scores_are_not_silently_used(invalid):
    data = scores()
    if invalid == "duplicate": data = pd.concat([data, data.iloc[[0]]])
    elif invalid == "nan": data.loc[0, "hmm_log_density"] = np.nan
    elif invalid == "gap": data = data.drop(index=[4, 5])
    elif invalid == "target": data.loc[0, "outcome_completed_utc"] += pd.Timedelta(minutes=15)
    elif invalid == "naive": data["decision_completed_utc"] = data["decision_completed_utc"].dt.tz_localize(None)
    with pytest.raises(ValueError): summarize(data, replicates=20)
