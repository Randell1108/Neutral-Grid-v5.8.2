"""Tests for deployment payload sizing and execution provenance."""
from __future__ import annotations

import pytest

from neutralgrid.core.config import get_config
from neutralgrid.grid.execution_contract import (
    EXECUTION_PROVENANCE_FIELDS,
    build_execution_provenance,
    resolve_geometric_execution_contract,
)
from neutralgrid.live.deployment_payload_v20260304 import (
    build_binance_grid_payload,
    resolve_deployment_sizing,
)


def _valid_candidate() -> dict:
    config = get_config()
    lower, upper = 2000.0, 2020.0
    contract = resolve_geometric_execution_contract(
        lower,
        upper,
        leverage_min=config.grid.leverage_min,
        leverage_max=config.grid.leverage_max,
    )
    assert contract.is_valid and contract.leverage == 10
    return {
        "candidate_id": "ETHUSDT_20260304_120000_beefcafe",
        "symbol": "ETHUSDT",
        "grid_lower": lower,
        "grid_upper": upper,
        "num_grids": 20,
        "leverage": contract.leverage,
        "capital_fraction": 0.50,
        **build_execution_provenance(contract),
    }


def test_resolve_deployment_sizing_enforces_fraction():
    base = float(get_config().grid.capital)
    sizing = resolve_deployment_sizing({"capital_fraction": 0.30})
    assert sizing.capital_base_usdt == base
    assert sizing.capital_fraction == 0.30
    assert sizing.effective_margin_usdt == base * 0.30


@pytest.mark.parametrize("fraction", [None, float("nan"), float("inf"), "bad", -0.01, 1.01])
def test_resolve_deployment_sizing_rejects_invalid_fraction(fraction):
    with pytest.raises(ValueError, match="capital_fraction"):
        resolve_deployment_sizing({"capital_fraction": fraction})


def test_resolve_deployment_sizing_rejects_invalid_explicit_base():
    with pytest.raises(ValueError, match="capital_base_usdt"):
        resolve_deployment_sizing(
            {"capital_fraction": 0.10}, capital_base_usdt=float("nan")
        )


def test_build_binance_grid_payload_uses_effective_margin_and_persists_contract():
    candidate = _valid_candidate()
    payload = build_binance_grid_payload(candidate, capital_base_usdt=800.0)

    assert payload["investment_margin_usdt"] == 400.0
    assert payload["capital_fraction"] == 0.50
    assert payload["capital_base_usdt"] == 800.0
    for field in EXECUTION_PROVENANCE_FIELDS:
        assert payload[field] == candidate[field]


def test_build_binance_grid_payload_rejects_missing_contract():
    candidate = _valid_candidate()
    del candidate["execution_midpoint_g"]

    with pytest.raises(ValueError, match="missing execution contract fields"):
        build_binance_grid_payload(candidate)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("execution_midpoint_g", 1.0, "execution contract mismatch"),
        ("execution_stop_long_price", 1.0, "execution contract mismatch"),
        ("engine_version", "realistic-v9", "stale execution provenance"),
    ],
)
def test_build_binance_grid_payload_rejects_mismatched_or_stale_contract(
    field: str, value: object, message: str
) -> None:
    candidate = _valid_candidate()
    candidate[field] = value

    with pytest.raises(ValueError, match=message):
        build_binance_grid_payload(candidate)

