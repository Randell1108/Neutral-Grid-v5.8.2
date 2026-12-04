"""ARC-01 evidence must remain isolated, causal and deployment-linked."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import argparse
import csv
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from neutralgrid.backtest.arc01_contract import Arc01Policy, FundingEvent
from neutralgrid.backtest.arc01_shadow import (
    ShadowStore, build_shadow_request, prepare_market_frame, simulate_request,
    execution_contract, run_pipeline_shadow,
)


START = datetime(2026, 10, 31, 12, tzinfo=timezone.utc)


def candidate() -> dict:
    return {
        "candidate_id": "TESTUSDT_20261031_115900_12345678", "symbol": "TESTUSDT",
        "grid_lower": 90.0, "grid_upper": 110.0, "num_grids": 20,
        "leverage": 10, "deploy_margin_usdt": 400.0,
        "hmm_volatility_tier_ka": "medium", "mode": "geometric",
        "active_hmm_artifact_version": "hmm_test",
    }


def request() -> dict:
    return build_shadow_request(candidate(), available_at=START, source_sha256="a" * 64)


def candles(prices: list[float], *, start: datetime = START) -> list[list]:
    rows = []
    for i, price in enumerate(prices):
        t = int((start + timedelta(minutes=i)).timestamp() * 1000)
        rows.append([t, price, price, price, price, 1.0, t + 59999])
    return rows


def frame(prices: list[float], marks: list[float] | None = None) -> pd.DataFrame:
    return prepare_market_frame(candles(prices), candles(marks or prices), START)


def test_clock_uses_publication_and_existing_complete_bar_boundary() -> None:
    row = build_shadow_request(candidate(), available_at=START + timedelta(seconds=12), source_sha256="a" * 64)
    assert row["start_utc"] == (START + timedelta(minutes=1)).isoformat()
    assert row["expiry_utc"] == (START + timedelta(hours=6, minutes=1)).isoformat()
    assert row["available_at_utc"] != row["start_utc"]


@pytest.mark.parametrize("tier", [None, "low", "unknown"])
def test_missing_or_out_of_scope_tier_does_not_invent_geometry(tier: str | None) -> None:
    row = candidate(); row["hmm_volatility_tier_ka"] = tier
    with pytest.raises(ValueError, match="tier"):
        build_shadow_request(row, available_at=START, source_sha256="a" * 64)


def test_request_freezes_geometry_and_already_resolved_margin() -> None:
    row = candidate(); before = row.copy()
    r = build_shadow_request(row, available_at=START, source_sha256="a" * 64)
    assert row == before
    assert r["margin_usdt"] == 400.0
    assert r["num_grids"] == 20
    assert r["target_contract"] == "arc01_final_net_positive_6h_v1"
    assert r["is_authoritative"] is False


def test_future_exchange_filters_cannot_rewrite_candidate_geometry() -> None:
    with pytest.raises(ValueError, match="not observed"):
        build_shadow_request(candidate(), available_at=START, source_sha256="a" * 64,
                             exchange_info_snapshot={"symbols": []},
                             exchange_info_observed_at=START + timedelta(minutes=1))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -1.0])
def test_incomplete_marks_fail_closed(bad: float) -> None:
    marks = candles([100.0] * 360); marks[8][4] = bad
    with pytest.raises(ValueError):
        prepare_market_frame(candles([100.0] * 360), marks, START)


def test_missing_duplicate_and_truncated_candles_are_rejected() -> None:
    complete = candles([100.0] * 360)
    for damaged in [complete[:-1], complete[:5] + complete[6:], complete + complete[:1]]:
        with pytest.raises(ValueError):
            prepare_market_frame(complete, damaged, START)


def test_ohlc_close_is_timestamped_after_bar_and_start_uses_open() -> None:
    bars = candles([100.0] * 360); bars[0][4] = 101.0; bars[0][2] = 101.0
    data = prepare_market_frame(bars, candles([100.0] * 360), START)
    assert data.iloc[0]["timestamp"] == START
    assert data.iloc[0]["close"] == 100.0
    assert data.iloc[1]["timestamp"] == START + timedelta(minutes=1)
    assert data.iloc[1]["close"] == 101.0


def test_request_dedup_is_idempotent_and_conflicts_fail(tmp_path: Path) -> None:
    with ShadowStore(tmp_path / "evidence.sqlite3") as store:
        assert store.register(request()) is True
        assert store.register(request()) is False
        conflict = request(); conflict["margin_usdt"] = 800.0
        with pytest.raises(ValueError, match="conflict"):
            store.register(conflict)
        assert len(store.requests()) == 1


def test_simulation_is_not_live_evidence_and_cannot_be_ingested_predeployment(tmp_path: Path) -> None:
    r = request()
    result = {"status": "complete", "origin": "counterfactual_simulation", "net_return": 0.02}
    with ShadowStore(tmp_path / "evidence.sqlite3") as store:
        store.register(r)
        store.record_simulation(r["request_id"], result)
        assert store.admitted_evidence() == []
        store.record_deployment(r["candidate_id"], "bot_1", START + timedelta(minutes=1), observed_at=START + timedelta(hours=7))
        admitted = store.admitted_evidence()
        assert len(admitted) == 1
        assert admitted[0]["origin"] == "counterfactual_simulation"
        assert admitted[0]["training_eligible"] is False
        assert admitted[0]["live_policy_match"] == "unverified"


def test_other_candidate_deployment_never_unlocks_evidence(tmp_path: Path) -> None:
    with ShadowStore(tmp_path / "evidence.sqlite3") as store:
        r = request(); store.register(r)
        store.record_simulation(r["request_id"], {"status": "complete"})
        store.record_deployment("OTHER", "bot_2", START, observed_at=START)
        assert store.admitted_evidence() == []


def test_live_identity_dedup_and_conflict_quarantine(tmp_path: Path) -> None:
    with ShadowStore(tmp_path / "evidence.sqlite3") as store:
        r = request(); store.register(r)
        store.record_deployment(r["candidate_id"], "bot_1", START, observed_at=START)
        terminal = {"strategy_id": "bot_1", "candidate_id": r["candidate_id"],
                    "closed_at_utc": (START + timedelta(hours=6)).isoformat(),
                    "final_equity": 410.0, "margin_usdt": 400.0, "source_sha256": "b" * 64}
        assert store.record_live_outcome(terminal) is True
        assert store.record_live_outcome(terminal) is False
        conflict = dict(terminal, final_equity=405.0)
        with pytest.raises(ValueError, match="conflict"):
            store.record_live_outcome(conflict)
        evidence = store.admitted_evidence()
        assert evidence == []  # conflicting terminal observation is quarantined


def test_live_outcome_requires_own_deployment(tmp_path: Path) -> None:
    with ShadowStore(tmp_path / "evidence.sqlite3") as store:
        with pytest.raises(ValueError, match="deployment"):
            store.record_live_outcome({"strategy_id": "missing"})


def test_policy_rejects_nonfinite_margin_and_naive_time() -> None:
    with pytest.raises(ValueError):
        Arc01Policy(START, float("nan"))
    with pytest.raises(ValueError):
        Arc01Policy(START.replace(tzinfo=None), 400.0)


def test_engine_expires_flat_and_never_credits_floor() -> None:
    result = simulate_request(request(), frame([100.0] * 360), ())
    assert result["exit_reason"] == "expiry"
    assert result["positions_remaining"] == 0
    assert result["final_equity"] == 400.0
    assert result["is_authoritative"] is False
    assert result["training_eligible"] is False
    assert result["exit_time_utc"] == (START + timedelta(hours=6)).isoformat()


def test_engine_closes_loss_economically_without_capital_credit() -> None:
    result = simulate_request(request(), frame([100.0, 110.0] + [200.0] * 358), ())
    assert result["exit_reason"] in {"stop_loss", "liquidation"}
    assert result["positions_remaining"] == 0
    assert result["capital_preservation_floor_adjustment_usdt"] == 0.0
    assert result["final_equity"] < 360.0


def test_funding_event_validates_economic_inputs() -> None:
    with pytest.raises(ValueError):
        FundingEvent(START, 0.01, float("nan"))


def test_engine_tp_closes_inventory_and_preserves_net_label() -> None:
    # The last-price move opens shorts. Lower mark equity valuation produces a
    # TP trigger; actual last-price close can still settle at a loss.
    prices = [100.0, 110.0] + [110.0] * 358
    marks = [100.0, 90.0] + [90.0] * 358
    result = simulate_request(request(), frame(prices, marks), ())
    assert result["exit_reason"] == "take_profit"
    assert result["tp_attained"] is True
    assert result["net_return"] < 0
    assert result["simulated_profit_label"] == 0
    assert result["positions_remaining"] == 0


def test_intrabar_barriers_withhold_certain_label() -> None:
    prices = candles([100.0, 101.0] + [101.0] * 358)
    marks = candles([100.0] * 360)
    marks[1][2], marks[1][3] = 200.0, 1.0
    result = simulate_request(request(), prepare_market_frame(prices, marks, START), ())
    assert result["status"] == "ambiguous"
    assert result["simulated_profit_label"] is None
    assert result["ambiguity"]


def test_expiry_settles_open_inventory_and_deducts_closing_costs() -> None:
    result = simulate_request(request(), frame([100.0, 101.0] + [101.0] * 358), ())
    assert result["exit_reason"] == "expiry"
    assert result["positions_remaining"] == 0
    assert result["costs"]["fees_paid"] > 0
    assert result["net_return"] < 0


def test_funding_is_timestamped_and_signed() -> None:
    data = frame([100.0, 101.0] + [101.0] * 358)
    none = simulate_request(request(), data, ())
    event = FundingEvent(START + timedelta(minutes=10), 0.001, 101.0)
    funded = simulate_request(request(), data, (event,))
    assert funded["costs"]["funding_fees"] < 0  # short receives positive-rate funding
    assert funded["final_equity"] > none["final_equity"]


def test_future_events_do_not_change_an_earlier_exit() -> None:
    data = frame([100.0, 110.0] + [200.0] * 358)
    base = simulate_request(request(), data, ())
    later = simulate_request(request(), data, (FundingEvent(START + timedelta(hours=5), 0.1, 100.0),))
    assert base["final_equity"] == later["final_equity"]


def test_live_and_simulated_rows_never_collapse_into_one_sample(tmp_path: Path) -> None:
    with ShadowStore(tmp_path / "evidence.sqlite3") as store:
        r = request(); store.register(r)
        store.record_deployment(r["candidate_id"], "bot_1", START, observed_at=START)
        store.record_simulation(r["request_id"], {"status": "complete", "net_return": 0.02})
        observation = {"strategy_id": "bot_1", "candidate_id": r["candidate_id"],
                       "closed_at_utc": (START + timedelta(hours=6)).isoformat(),
                       "final_equity": 410.0, "margin_usdt": 400.0, "source_sha256": "b" * 64,
                       "inventory_closed": True, "orders_cancelled": True, "fees_funding_complete": True,
                       "execution_contract": execution_contract(r)}
        store.record_live_outcome(observation)
        assert store.record_live_outcome(dict(observation, source_sha256="c" * 64)) is False
        rows = store.admitted_evidence()
        assert {r["origin"] for r in rows} == {"observed_live", "counterfactual_simulation"}
        live = next(r for r in rows if r["origin"] == "observed_live")
        assert live["declared_policy_match"] == "same_policy"
        assert live["reported_profit_label"] == 1
        assert live["final_profit_label"] is None
        assert live["terminal_status"] == "reported_closed"
        assert all(r["training_eligible"] is False for r in rows)


def test_deployment_identity_conflict_revokes_admission(tmp_path: Path) -> None:
    with ShadowStore(tmp_path / "evidence.sqlite3") as store:
        r = request(); store.register(r)
        store.record_simulation(r["request_id"], {"status": "complete"})
        store.record_deployment(r["candidate_id"], "bot_1", START, observed_at=START)
        with pytest.raises(ValueError, match="conflict"):
            store.record_deployment("different", "bot_1", START, observed_at=START)
        assert store.admitted_evidence() == []


class MarketClient:
    def __init__(self) -> None:
        self.calls = 0
        self.closed = False

    async def get_klines(self, *args, **kwargs):
        self.calls += 1
        return candles([100.0] * 360)

    async def get_mark_price_klines_all(self, *args, **kwargs):
        return candles([100.0] * 360)

    async def get_funding_rate(self, *args, **kwargs):
        return []

    async def get_exchange_info(self):
        return {"symbols": [{"symbol": "TESTUSDT", "filters": [
            {"filterType": "PRICE_FILTER", "tickSize": "0.001"},
            {"filterType": "LOT_SIZE", "stepSize": "0.001"},
            {"filterType": "MIN_NOTIONAL", "notional": "5"},
        ]}]}

    async def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_pipeline_registers_then_simulates_matured_requests_without_deployment_mutation(tmp_path: Path) -> None:
    source = tmp_path / "deployment.csv"
    candidates = pd.DataFrame([candidate()]); candidates.to_csv(source, index=False)
    original = source.read_bytes(); before = candidates.copy(deep=True)
    output = tmp_path / "diagnostics" / "arc01"
    client = MarketClient()
    args: dict[str, Any] = dict(available_at=START, source_path=source, output_dir=output,
                client=client, linkage_path=tmp_path / "links.csv",
                exchange_info_snapshot=await client.get_exchange_info(), exchange_info_observed_at=START)
    pending = await run_pipeline_shadow(candidates, now=START, **args)
    assert pending["pending"] == 1 and client.calls == 0
    mature = await run_pipeline_shadow(candidates, now=START + timedelta(hours=7), **args)
    assert mature["simulated"] == 1
    assert mature["admitted_shadow_evidence"] == 0
    repeated = await run_pipeline_shadow(candidates, now=START + timedelta(hours=8), **args)
    assert repeated["simulated"] == 0 and client.calls == 1
    with (tmp_path / "links.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["candidate_id", "strategy_id", "deploy_time_utc"])
        writer.writeheader(); writer.writerow({"candidate_id": candidate()["candidate_id"], "strategy_id": "bot_1",
                                               "deploy_time_utc": START.isoformat()})
    admitted = await run_pipeline_shadow(candidates, now=START + timedelta(hours=9), **args)
    assert admitted["admitted_shadow_evidence"] == 1
    pd.testing.assert_frame_equal(candidates, before)
    assert source.read_bytes() == original
    assert len(list((output / "market").glob("*.json"))) == 1


@pytest.mark.asyncio
async def test_pipeline_hook_is_default_and_failure_cannot_change_saved_output(tmp_path: Path, monkeypatch) -> None:
    import run_full_pipeline as pipeline
    import neutralgrid.backtest.arc01_shadow as shadow

    source = tmp_path / "deployment.csv"; source.write_text("unchanged", encoding="utf-8")
    client = MarketClient()
    monkeypatch.setattr(pipeline, "BinanceClient", lambda: client)
    async def broken(*args, **kwargs):
        raise ValueError("bad marks")
    monkeypatch.setattr(shadow, "run_pipeline_shadow", broken)
    await pipeline._run_arc01_shadow(args=argparse.Namespace(), candidates=pd.DataFrame([candidate()]),
                                    pipeline_output=source, available_at=START)
    assert source.read_text(encoding="utf-8") == "unchanged"
    assert client.closed


@pytest.mark.asyncio
async def test_missing_decision_filters_do_not_use_future_exchange_metadata(tmp_path: Path) -> None:
    source = tmp_path / "input.csv"; source.write_text("frozen", encoding="utf-8")
    client = MarketClient()
    report = await run_pipeline_shadow(pd.DataFrame([candidate()]), available_at=START,
        now=START + timedelta(hours=7), source_path=source,
        output_dir=tmp_path / "diagnostics/arc01", client=client, linkage_path=tmp_path / "missing")
    assert report["simulated"] == 0
    assert report["unavailable"]
    assert client.calls == 0


@pytest.mark.asyncio
async def test_invalid_mark_run_remains_unavailable_not_a_negative_label(tmp_path: Path) -> None:
    class MissingMarkClient(MarketClient):
        async def get_mark_price_klines_all(self, *args, **kwargs):
            return candles([100.0] * 359)

    source = tmp_path / "input.csv"; source.write_text("frozen", encoding="utf-8")
    client = MissingMarkClient(); output = tmp_path / "diagnostics/arc01"
    report = await run_pipeline_shadow(pd.DataFrame([candidate()]), available_at=START,
        now=START + timedelta(hours=7), source_path=source, output_dir=output,
        client=client, linkage_path=tmp_path / "missing",
        exchange_info_snapshot=await client.get_exchange_info(), exchange_info_observed_at=START)
    assert report["simulated"] == 0
    with ShadowStore(output / "evidence.sqlite3") as store:
        assert not store.has_simulation(request()["request_id"])
        assert store.admitted_evidence() == []


@pytest.mark.asyncio
async def test_shadow_cannot_write_to_canonical_training_tree(tmp_path: Path) -> None:
    from neutralgrid.core.config import get_config
    source = tmp_path / "input.csv"; source.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="governed"):
        await run_pipeline_shadow(pd.DataFrame(), available_at=START, now=START,
                                  source_path=source, output_dir=get_config().base_dir / "data/fastwin_dataset/diagnostics",
                                  client=MarketClient(), linkage_path=tmp_path / "missing")
