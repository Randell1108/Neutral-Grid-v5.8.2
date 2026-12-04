"""Exercise the real main/publication/shadow/store/artifact chain without exchange I/O."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from test_arc01_lifecycle import START, EXCHANGE, candidate
from neutralgrid.backtest.arc01_artifact import load_shadow_artifact
from neutralgrid.backtest.arc01_shadow import ShadowStore, execution_contract


@pytest.mark.asyncio
async def test_full_pipeline_publishes_then_collects_linked_shadow_evidence(tmp_path: Path, monkeypatch) -> None:
    import run_full_pipeline as pipeline
    import neutralgrid.backtest.arc01_shadow as shadow
    from neutralgrid.training.holdout_validator import HoldoutValidator

    monkeypatch.chdir(tmp_path)
    clock = [START + timedelta(seconds=12)]
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock[0]
    monkeypatch.setattr(pipeline, "datetime", Clock)
    monkeypatch.setattr(shadow, "datetime", Clock)
    root = tmp_path / "diagnostics/arc01"
    source = tmp_path / "published.csv"
    profile = tmp_path / "profile.json"; profile.write_text("{}", encoding="utf-8")
    args = argparse.Namespace(profile_path=profile, model_path=tmp_path / "absent.pkl",
        output=source, discovery_mode=False, strict_holdout=True, top_n=1,
        compute_stochastic=False, max_concurrency=1, min_score=45, max_enrichment=1,
        show_all=False, arc01_shadow_dir=root, arc01_max_simulations=20,
        arc01_live_outcomes=None, no_arc01_shadow=False)
    monkeypatch.setattr(pipeline, "parse_args", lambda: args)
    monkeypatch.setattr(pipeline.PatternProfile, "load_json", lambda _: SimpleNamespace(features=[]))
    monkeypatch.setattr(pipeline, "AFML_POST_SCORING_AVAILABLE", False)
    monkeypatch.setattr(pipeline, "FINAL_SNAPSHOT_LOGGING_AVAILABLE", False)
    monkeypatch.setattr(pipeline, "_check_artifact_version_consistency", lambda: None)
    monkeypatch.setattr(pipeline, "_resolve_hmm_artifact_version", lambda _: "fixture")
    monkeypatch.setattr(HoldoutValidator, "validate_integrity", lambda _: {"contaminated": False, "valid": True})
    async def hmm(**kwargs):
        return tmp_path / "fixture_hmm"
    monkeypatch.setattr(pipeline, "ensure_hmm_model", hmm)
    async def scan(**kwargs):
        return pd.DataFrame([dict(candidate("pipeline"), score=60)])
    async def enrich(**kwargs):
        return kwargs["df_candidates"].assign(grid_is_valid=True, grid_reason="ok", capital_fraction=0.5)
    monkeypatch.setattr(pipeline, "scan_top_symbols", scan)
    monkeypatch.setattr(pipeline, "enrich_with_grid_params", enrich)
    monkeypatch.setattr(pipeline, "_apply_afml_post_scoring", lambda rows: rows)
    monkeypatch.setattr(pipeline, "display_deployment_summary", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline, "_log_run_health_summary", lambda *a: None)
    clients = []
    class Client:
        def __init__(self):
            self.closed = False; self.fetches = 0; clients.append(self)
        async def check_connection(self):
            return {"connected": True, "authenticated": False}
        async def get_exchange_info(self):
            return EXCHANGE
        async def close(self):
            self.closed = True
        async def get_klines(self, *a, **kw):
            self.fetches += 1
            start = kw["start_time"]
            return [[start+i*60000, 100, 100, 100, 100, 1, start+i*60000+59999] for i in range(360)]
        async def get_mark_price_klines_all(self, *a, **kw):
            start = kw["start_time"]
            return [[start+i*60000, 100, 100, 100, 100, 1, start+i*60000+59999] for i in range(360)]
        async def get_funding_rate(self, *a, **kw):
            return []
    monkeypatch.setattr(pipeline, "BinanceClient", Client)

    await pipeline.main()
    saved = pd.read_csv(source)
    with ShadowStore(root / "evidence.sqlite3") as store:
        requests = store.requests()
        assert len(requests) == 1
        first = requests[0]
        assert first["available_at_utc"] == clock[0].isoformat()
        assert first["start_utc"] == (START + timedelta(minutes=1)).isoformat()
        assert first["margin_usdt"] == saved.iloc[0]["deploy_margin_usdt"]
        assert store.admitted_evidence() == []
    assert sum(c.fetches for c in clients) == 0
    assert all(c.closed for c in clients)
    assert load_shadow_artifact(root)["evidence"] == []

    # A receipt unlocks this candidate only. It is a fixture, not a real order.
    links = tmp_path / "data/linkage/deploy_linkage_log.csv"
    links.parent.mkdir(parents=True)
    pd.DataFrame([{"candidate_id": first["candidate_id"], "strategy_id": "fixture_bot",
                   "deploy_time_utc": first["start_utc"]}]).to_csv(links, index=False)
    live = tmp_path / "live.json"
    live.write_text(json.dumps([{"candidate_id": first["candidate_id"], "strategy_id": "fixture_bot",
        "closed_at_utc": first["expiry_utc"], "margin_usdt": first["margin_usdt"],
        "final_equity": first["margin_usdt"] * 1.02,
        "inventory_closed": True, "orders_cancelled": True, "fees_funding_complete": True,
        "execution_contract": execution_contract(first), "exit_reason": "expiry", "tp_attained": False}]))
    args.arc01_live_outcomes = live
    clock[0] = START + timedelta(hours=7)
    await pipeline.main()
    artifact = load_shadow_artifact(root)
    assert len(artifact["evidence"]) == 2
    assert {r["origin"] for r in artifact["evidence"]} == {"counterfactual_simulation", "observed_live"}
    reported = next(r for r in artifact["evidence"] if r["origin"] == "observed_live")
    assert reported["reported_profit_label"] == 1 and reported["final_profit_label"] is None
    assert all(r["training_eligible"] is False for r in artifact["evidence"])
    assert sum(c.fetches for c in clients) == 1
    assert all(c.closed for c in clients)
    await pipeline.main()
    assert len(load_shadow_artifact(root)["evidence"]) == 2
    assert sum(c.fetches for c in clients) == 1
