from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from neutralgrid.training.live_outcome_ingestor import LiveOutcomeIngestor


@pytest.mark.parametrize("candidate", ["", "TESTUSDT_20260101_000000_12345678"])
def test_historical_analytical_ev_cannot_fall_back_to_deployment_vector(tmp_path, candidate):
    workbook = tmp_path / "bots.xlsx"
    general = pd.DataFrame([{
        "strategy_id": "123", "symbol": "TESTUSDT", "candidate_id": candidate,
        "start_time_utc": "2026-01-01T01:00:00", "end_time_utc": "2026-01-01T02:00:00",
        "duration_hours": 1.0, "pnl_pct": 4.0,
    }])
    meta = general[["strategy_id", "symbol", "candidate_id"]].copy()
    meta["ev_score"] = 1.25
    meta["ev_contract_fingerprint"] = "historical_analytical_ev_v1:" + "a" * 64
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        general.to_excel(writer, sheet_name="General", index=False)
        meta.to_excel(writer, sheet_name="Meta Features", index=False)
    reader = LiveOutcomeIngestor(workbook, tmp_path / "linkage", tmp_path / "results", min_bot_date="")
    with patch.object(reader, "_match_via_linkage", side_effect=AssertionError("must not fall back")), \
         patch.object(reader, "_match_via_forensic", side_effect=AssertionError("must not fall back")):
        result = reader.ingest()
    assert len(result) == 1  # The terminal outcome is retained.
    assert result.loc[0, "canonical_rejection_reason"] == "historical_analytical_ev_contract_not_active"
    assert result.loc[0, "match_method"] == "canonical_conflict"
    assert "ev_score" not in result or pd.isna(result.loc[0, "ev_score"])
