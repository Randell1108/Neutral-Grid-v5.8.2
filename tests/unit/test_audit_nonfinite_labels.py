"""Invalid observed outcomes must never acquire authoritative training labels."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from neutralgrid.backtest.candidate_pipeline import convert_to_training_row
from neutralgrid.core.config import HierarchicalLabelConfig
from neutralgrid.core.constants import ENGINE_VERSION, FORMULA_VERSION, LABEL_CONTRACT_VERSION
from neutralgrid.training.hierarchical_labels import HierarchicalLabeler
from neutralgrid.training.unified_training_builder import UnifiedTrainingBuilder


def _label_inputs() -> dict[str, Any]:
    return dict(liquidated=False, max_drawdown_pct=-1.0, range_breakout=False,
                total_fills=10, duration_hours=7.0, net_pnl_pct=5.0,
                fees_paid=0.2, funding_fees=-0.1, realized_net_pnl_pct=4.0,
                unrealized_fraction=0.1)


def _result() -> dict[str, Any]:
    inputs = _label_inputs()
    inputs["total_trades"] = inputs.pop("total_fills")
    inputs.pop("range_breakout")
    return dict(inputs, time_in_range_pct=100.0, label_positive_by_horizon=True,
                is_authoritative=True, engine_version=ENGINE_VERSION,
                formula_version=FORMULA_VERSION, label_contract_version=LABEL_CONTRACT_VERSION,
                mode="geometric", fill_mode="wick", global_cooldown_bars=0,
                cb_enabled=False, realism_profile="legacy")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("field", ["max_drawdown_pct", "total_fills", "duration_hours",
                                    "net_pnl_pct", "fees_paid", "funding_fees",
                                    "realized_net_pnl_pct", "unrealized_fraction"])
def test_nonfinite_label_inputs_raise_instead_of_creating_negative_label(field: str, value: float) -> None:
    inputs = _label_inputs()
    inputs[field] = value
    with pytest.raises(ValueError, match=field):
        HierarchicalLabeler(HierarchicalLabelConfig()).label(**inputs)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("field", ["max_drawdown_pct", "duration_hours", "net_pnl_pct",
                                    "fees_paid", "funding_fees", "realized_net_pnl_pct",
                                    "unrealized_fraction", "time_in_range_pct", "total_trades"])
def test_invalid_converted_outcome_stays_excluded_despite_engine_authority(field: str, value: float) -> None:
    result = _result()
    result[field] = value
    row = convert_to_training_row(result, {"symbol": "TESTUSDT"}, hurdle_pct=3.0)
    assert row["is_authoritative"] is False
    assert pd.isna(row["hlabel"])
    gated = UnifiedTrainingBuilder()._apply_ingestion_gate(pd.DataFrame([row]))
    assert bool(gated.loc[0, "version_gated"])
    assert gated.loc[0, "source_class"] == "non_authoritative"
    assert "is_authoritative" in gated.loc[0, "version_gate_reason"]


@pytest.mark.parametrize("authority", [False, np.bool_(False), "false", "0", "unparseable"])
def test_valid_local_labels_do_not_upgrade_engine_authority(authority: Any) -> None:
    result = _result()
    result["is_authoritative"] = authority
    row = convert_to_training_row(result, {"symbol": "TESTUSDT"}, hurdle_pct=3.0)
    assert row["is_authoritative"] == authority
    gated = UnifiedTrainingBuilder()._apply_ingestion_gate(pd.DataFrame([row]))
    assert bool(gated.loc[0, "version_gated"])


@pytest.mark.parametrize("pnl, expected", [(5.0, 1), (0.0, 0)])
def test_finite_outcomes_keep_existing_label_semantics(pnl: float, expected: int) -> None:
    result = _result()
    result["realized_net_pnl_pct"] = pnl
    row = convert_to_training_row(result, {"symbol": "TESTUSDT"}, hurdle_pct=3.0)
    assert row["y"] == expected
    assert row["is_authoritative"] is True
    gated = UnifiedTrainingBuilder()._apply_ingestion_gate(pd.DataFrame([row]))
    assert not bool(gated.loc[0, "version_gated"])


def test_optional_realized_fields_remain_optional() -> None:
    inputs = _label_inputs()
    inputs["realized_net_pnl_pct"] = None
    inputs["unrealized_fraction"] = None
    assert HierarchicalLabeler(HierarchicalLabelConfig()).label(**inputs).y == 1


def test_non_authoritative_invalid_row_cannot_enter_bootstrap_training(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _result()
    result["net_pnl_pct"] = float("nan")
    row = convert_to_training_row(result, {"symbol": "TESTUSDT"}, hurdle_pct=3.0)
    builder = UnifiedTrainingBuilder()
    gated = builder._apply_ingestion_gate(pd.DataFrame([row]))
    monkeypatch.setattr(builder, "_load_snapshots", lambda: pd.DataFrame([{"candidate_id": "test"}]))
    monkeypatch.setattr(builder, "_load_backtest_rows", lambda: gated)
    monkeypatch.setattr(builder, "_join_snapshots_to_outcomes", lambda snapshots, outcomes: outcomes)
    assert builder.build().empty
