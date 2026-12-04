"""Explicit shadow geometry must match the regular engine and published values."""
from __future__ import annotations

from copy import deepcopy

import pytest

from test_arc01_lifecycle import START, EXCHANGE, candidate
from test_arc01_shadow import frame
from neutralgrid.backtest.arc01_shadow import build_shadow_request, simulate_request
from neutralgrid.grid.calculator import GridCalculator
from neutralgrid.live.deployment_payload_v20260304 import build_binance_grid_payload
from neutralgrid.scanner.enrich_grid_params import _grid_params_dict
from neutralgrid.validation.regime_validator import ValidationResult


def freeze(row: dict, filters: dict = EXCHANGE) -> dict:
    return build_shadow_request(row, available_at=START, source_sha256="a" * 64,
        exchange_info_snapshot=filters, exchange_info_observed_at=START)


def test_explicit_conflicting_count_semantics_rejected() -> None:
    with pytest.raises(ValueError, match="count semantics"):
        freeze(dict(candidate("geometry"), grid_count_semantics="legacy_line_count"))


def test_real_producer_payload_and_shadow_preserve_legacy_features() -> None:
    validation = ValidationResult(symbol="TESTUSDT", is_valid=True, range_low=99, range_high=101,
                                  current_price=100, atr_1m=0.6)
    produced = GridCalculator().generate_params(validation, min_profit_pct=0.01)
    assert produced.is_valid
    row = {**candidate("producer"), **_grid_params_dict(produced), "capital_fraction": 0.5,
           "capital_base_usdt": 800}
    payload = build_binance_grid_payload(row)
    row["deploy_margin_usdt"] = payload["investment_margin_usdt"]
    before = deepcopy(row)
    request = freeze(row)
    geometry = request["execution_geometry"]
    assert row == before
    assert geometry["interval_count"] == payload["num_grids"]
    assert len(geometry["levels"]) == payload["num_grids"] + 1
    assert geometry["source_geometry"]["grid_spacing_pct"] == row["grid_spacing_pct"]
    assert geometry["source_geometry"]["count_semantics"] == "unspecified"
    assert geometry["live_geometry_verified"] is False
    assert request["margin_usdt"] == payload["investment_margin_usdt"] == 400


def test_small_price_tick_ladder_is_frozen_and_engine_identical() -> None:
    from neutralgrid.backtest.arc01_shadow import prepare_market_frame
    row = dict(candidate("small"), grid_lower=0.0000904, grid_upper=0.0001104)
    filters = deepcopy(EXCHANGE); filters["symbols"][0]["filters"][0]["tickSize"] = "0.00000001"
    request = freeze(row, filters)
    bars = [[int(START.timestamp()*1000)+i*60000, .0001, .0001, .0001, .0001, 1,
             int(START.timestamp()*1000)+i*60000+59999] for i in range(360)]
    result = simulate_request(request, prepare_market_frame(bars, bars, START), ())
    assert result["grid_levels"] == request["execution_geometry"]["levels"]
    assert result["grid_levels"][0] == 0.0000904
    assert result["grid_levels"][-1] == 0.0001104


def test_geometry_tamper_is_rejected_before_engine() -> None:
    request = freeze(candidate("tamper"))
    request["execution_geometry"]["levels"][3] *= 2
    with pytest.raises(ValueError, match="geometry"):
        simulate_request(request, frame([100.] * 360), ())


def test_collapsed_tick_grid_rejected_at_freeze() -> None:
    filters = deepcopy(EXCHANGE); filters["symbols"][0]["filters"][0]["tickSize"] = "10"
    with pytest.raises(ValueError, match="collapsed"):
        freeze(candidate("collapsed"), filters)
