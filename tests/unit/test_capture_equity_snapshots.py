from __future__ import annotations

import json
from pathlib import Path
import shutil
import uuid

import pytest

import capture_equity_snapshots as capture


def _account() -> dict:
    return {
        "totalWalletBalance": "1000",
        "totalUnrealizedProfit": "-10",
        "totalMarginBalance": "990",
        "availableBalance": "800",
    }


def _positions() -> list[dict]:
    return [
        {
            "symbol": "BTCUSDT",
            "positionAmt": "0.01",
            "entryPrice": "50000",
            "markPrice": "49000",
            "unRealizedProfit": "-10",
            "leverage": "10",
            "marginType": "isolated",
            "isolatedWallet": "100",
        },
        {
            "symbol": "ETHUSDT",
            "positionAmt": "0",
            "entryPrice": "0",
            "markPrice": "0",
            "unRealizedProfit": "0",
        },
    ]


def test_build_snapshot_calculates_equity_and_symbol_views() -> None:
    snapshot = capture.build_snapshot(
        account=_account(),
        positions=_positions(),
        mark_prices={"BTCUSDT": "49000", "ETHUSDT": "3000"},
        symbols=["btcusdt", "ETHUSDT"],
        phase="pre",
        deployment_id="dep-1",
    )

    assert snapshot["schema_version"] == capture.SNAPSHOT_SCHEMA
    assert snapshot["account"]["calculated_equity_usdt"] == "990"
    assert snapshot["account"]["equity_residual_usdt"] == "0"
    assert snapshot["status"] == "complete"
    btc = next(item for item in snapshot["positions"] if item["symbol"] == "BTCUSDT")
    eth = next(item for item in snapshot["positions"] if item["symbol"] == "ETHUSDT")
    assert btc["side"] == "long"
    assert btc["notional_usdt"] == "490.00"
    assert btc["unrealized_pnl_usdt"] == "-10"
    assert eth["side"] == "flat"
    assert eth["mark_price"] == "3000"
    assert eth["mark_price_source"] == "premium_index"
    assert eth["notional_usdt"] == "0"


def test_mixed_account_and_missing_mark_are_reported() -> None:
    positions = _positions() + [
        {"symbol": "SOLUSDT", "positionAmt": "1", "entryPrice": "100", "unRealizedProfit": "0"}
    ]
    snapshot = capture.build_snapshot(
        account=_account(),
        positions=positions,
        mark_prices={"BTCUSDT": "49000", "ETHUSDT": "3000"},
        symbols=["BTCUSDT", "ETHUSDT"],
        phase="during",
        deployment_id=None,
    )
    assert "other_open_positions:SOLUSDT" in snapshot["status_reasons"]
    assert snapshot["status"] == "mixed_account"

    positions[1].pop("markPrice", None)
    missing = capture.build_snapshot(
        account=_account(),
        positions=positions,
        mark_prices={"BTCUSDT": "49000"},
        symbols=["BTCUSDT", "ETHUSDT"],
        phase="during",
        deployment_id=None,
    )
    assert missing["status"] == "missing_mark_price"


def test_account_metrics_reject_missing_equity() -> None:
    with pytest.raises(capture.EquityCaptureError):
        capture.build_snapshot(
            account={"totalWalletBalance": "1000"},
            positions=[],
            mark_prices={"BTCUSDT": "1"},
            symbols=["BTCUSDT"],
            phase="pre",
            deployment_id=None,
        )


def test_store_snapshot_is_hashed_indexed_and_exclusive() -> None:
    root = Path("data") / f"_tmp_equity_test_{uuid.uuid4().hex}"
    root.mkdir(parents=True, exist_ok=False)
    try:
        snapshot = capture.build_snapshot(
            account=_account(),
            positions=_positions(),
            mark_prices={"BTCUSDT": "49000", "ETHUSDT": "3000"},
            symbols=["BTCUSDT"],
            phase="post",
            deployment_id="dep-1",
        )
        source_hashes = {
            "account.json": capture._sha256(capture._canonical_json(_account())),
            "positions.json": capture._sha256(capture._canonical_json(_positions())),
            "mark_prices.json": capture._sha256(
                capture._canonical_json({"BTCUSDT": "49000"})
            ),
        }
        snapshot["source_hashes"] = source_hashes
        result = capture.store_snapshot(
            root=root,
            snapshot=snapshot,
            raw_account=_account(),
            raw_positions=_positions(),
            raw_marks={"BTCUSDT": "49000"},
        )
        stored = json.loads(Path(result["snapshot_path"]).read_text(encoding="utf-8"))
        assert stored["snapshot_id"] == snapshot["snapshot_id"]
        index_lines = Path(result["index_path"]).read_text(encoding="utf-8").splitlines()
        assert len(index_lines) == 1
        entry = json.loads(index_lines[0])
        assert entry["snapshot_sha256"] == result["entry"]["snapshot_sha256"]
        assert entry["raw_sha256"]["account.json"] == source_hashes["account.json"]
        with pytest.raises(FileExistsError):
            capture.store_snapshot(
                root=root,
                snapshot=snapshot,
                raw_account=_account(),
                raw_positions=_positions(),
                raw_marks={"BTCUSDT": "49000"},
            )
    finally:
        shutil.rmtree(root, ignore_errors=True)


@pytest.mark.asyncio
async def test_capture_once_with_fake_client() -> None:
    class FakeClient:
        async def get_account_info(self):
            return _account()

        async def get_positions(self):
            return _positions()

        async def get_premium_index(self, symbol):
            return {"markPrice": "49000" if symbol == "BTCUSDT" else "3000"}

    root = Path("data") / f"_tmp_equity_capture_{uuid.uuid4().hex}"
    root.mkdir(parents=True, exist_ok=False)
    try:
        result = await capture.capture_once(
            FakeClient(),
            symbols=["BTCUSDT", "ETHUSDT"],
            root=root,
            phase="terminal",
            deployment_id="dep-1",
        )
        assert result["snapshot"]["phase"] == "terminal"
        assert Path(result["snapshot_path"]).exists()
        assert result["snapshot"]["source_hashes"]
    finally:
        shutil.rmtree(root, ignore_errors=True)

