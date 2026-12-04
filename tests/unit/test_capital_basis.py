from __future__ import annotations

import json
from pathlib import Path
import shutil
import uuid

import pytest

from neutralgrid.live.capital_basis import (
    CapitalBasis,
    CapitalBasisError,
    assert_stage_match,
    load_capital_basis_map,
)
import capture_equity_snapshots as capture


def _account():
    return {"totalWalletBalance": "1000", "totalUnrealizedProfit": "0", "totalMarginBalance": "1000"}


def _positions():
    return [{"symbol": "BTCUSDT", "positionAmt": "0", "entryPrice": "0", "markPrice": "0", "unRealizedProfit": "0"}]


def test_capital_basis_math_and_mismatch() -> None:
    basis = CapitalBasis.from_values(
        capital_base_usdt="400", capital_fraction="0.1807", deploy_margin_usdt="72.28"
    )
    assert basis.expected_margin() == basis.deploy_margin_usdt
    with pytest.raises(CapitalBasisError):
        CapitalBasis.from_values(
            capital_base_usdt="400", capital_fraction="0.1807", deploy_margin_usdt="100"
        )


def test_capital_basis_map_and_stage_match() -> None:
    root = Path("data") / f"_tmp_capital_basis_{uuid.uuid4().hex}"
    root.mkdir(parents=True)
    path = root / "basis.json"
    path.write_text(
        json.dumps(
            {
                "BTCUSDT": {
                    "capital_basis_version": "capital_basis_v1",
                    "capital_base_usdt": "400",
                    "capital_fraction": "0.25",
                    "deploy_margin_usdt": "100",
                }
            }
        ),
        encoding="utf-8",
    )
    try:
        loaded = load_capital_basis_map(path)
        assert loaded["BTCUSDT"].deploy_margin_usdt == 100
        assert_stage_match(loaded["BTCUSDT"], loaded["BTCUSDT"], stage="test")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_deployment_sizing_carries_capital_basis_version() -> None:
    from neutralgrid.live.deployment_payload_v20260304 import resolve_deployment_sizing

    sizing = resolve_deployment_sizing({"capital_fraction": 0.25}, capital_base_usdt=400)
    assert sizing.capital_base_usdt == 400
    assert sizing.effective_margin_usdt == 100
    assert sizing.capital_basis_version == "capital_basis_v1"


def test_backtest_basis_lookup_uses_candidate_or_symbol() -> None:
    from backtest_candidates import _resolve_candidate_capital_basis

    basis = CapitalBasis.from_values(capital_base_usdt="400", capital_fraction="0.25")
    by_symbol = {"BTCUSDT": basis}
    resolved, capital = _resolve_candidate_capital_basis(
        by_symbol, candidate_id="ABC", symbol="BTCUSDT", default_capital=400
    )
    assert resolved is basis and capital == 400
    by_candidate = {"ABC": basis}
    resolved, capital = _resolve_candidate_capital_basis(
        by_candidate, candidate_id="ABC", symbol="BTCUSDT", default_capital=400
    )
    assert resolved is basis and capital == 400
    with pytest.raises(ValueError):
        _resolve_candidate_capital_basis(
            {"OTHER": basis}, candidate_id="ABC", symbol="BTCUSDT", default_capital=400
        )


def test_snapshot_records_and_requires_capital_basis() -> None:
    basis = {"BTCUSDT": CapitalBasis.from_values(capital_base_usdt="400", capital_fraction="0.25")}
    snapshot = capture.build_snapshot(
        account=_account(),
        positions=_positions(),
        mark_prices={"BTCUSDT": "50000"},
        symbols=["BTCUSDT"],
        phase="pre",
        deployment_id="dep-1",
        capital_basis=basis,
        require_capital_basis=True,
    )
    assert snapshot["capital_basis"]["BTCUSDT"]["deploy_margin_usdt"] == "100.00"
    with pytest.raises(capture.EquityCaptureError):
        capture.build_snapshot(
            account=_account(),
            positions=_positions(),
            mark_prices={"BTCUSDT": "50000"},
            symbols=["BTCUSDT"],
            phase="pre",
            deployment_id="dep-1",
            require_capital_basis=True,
        )

