"""The published collector artifact must be current, intact and non-training."""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
from pathlib import Path

import pandas as pd
import pytest

from test_arc01_lifecycle import START, MATURE, EXCHANGE, Client, candidate
from neutralgrid.backtest.arc01_shadow import ShadowStore, build_shadow_request, run_pipeline_shadow


async def collect(root: Path, *, live: Path | None = None, links: Path | None = None) -> dict:
    source = root / "source.csv"
    rows = pd.DataFrame([candidate("artifact")]); rows.to_csv(source, index=False)
    return await run_pipeline_shadow(rows, available_at=START, now=MATURE, source_path=source,
        output_dir=root / "diagnostics", client=Client(), linkage_path=links or root / "absent.csv",
        live_outcomes_path=live, exchange_info_snapshot=EXCHANGE, exchange_info_observed_at=START)


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["{", "{}", "[null, 1, []]", '[{"closed_at_utc": null}]', None])
async def test_bad_optional_live_input_does_not_abort_simulation(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "live.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    report = await collect(tmp_path, live=path)
    assert report["simulated"] == 1
    assert report.get("live_admission_error") or report["unavailable"]


@pytest.mark.asyncio
async def test_pipeline_client_constructor_failure_is_isolated(tmp_path: Path, monkeypatch) -> None:
    import run_full_pipeline as pipeline
    def fail():
        raise RuntimeError("synthetic constructor failure")
    monkeypatch.setattr(pipeline, "BinanceClient", fail)
    source = tmp_path / "published.csv"; source.write_bytes(b"saved")
    await pipeline._run_arc01_shadow(args=argparse.Namespace(), candidates=pd.DataFrame(),
                                    pipeline_output=source, available_at=START)
    assert source.read_bytes() == b"saved"


@pytest.mark.asyncio
async def test_artifact_digest_revision_and_label_boundary(tmp_path: Path) -> None:
    from neutralgrid.backtest.arc01_artifact import load_shadow_artifact
    links = tmp_path / "links.csv"
    links.write_text("candidate_id,strategy_id,deploy_time_utc\nTESTUSDT_artifact,bot," + START.isoformat(), encoding="utf-8")
    await collect(tmp_path, links=links)
    root = tmp_path / "diagnostics"
    artifact = load_shadow_artifact(root)
    assert artifact["artifact_kind"] == "shadow_evidence_collector"
    assert artifact["deployment_gating"] is False and artifact["training_eligible"] is False
    assert len(artifact["evidence"]) == 1
    row = artifact["evidence"][0]
    assert row["label_status"] == "diagnostic_simulated"
    assert row["request"]["margin_usdt"] == 400
    assert row["request_sha256"]
    with ShadowStore(root / "evidence.sqlite3") as store:
        with pytest.raises(ValueError, match="conflict"):
            store.record_deployment("other", "bot", START, observed_at=MATURE)
    with pytest.raises(ValueError, match="stale"):
        load_shadow_artifact(root)


@pytest.mark.asyncio
async def test_artifact_corruption_fails_closed(tmp_path: Path) -> None:
    from neutralgrid.backtest.arc01_artifact import load_shadow_artifact
    await collect(tmp_path)
    root = tmp_path / "diagnostics"
    pointer = json.loads((root / "shadow_artifact.json").read_text())
    bundle = root / "artifacts" / (pointer["sha256"] + ".json")
    bundle.write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest"):
        load_shadow_artifact(root)


def test_live_receipt_without_registered_candidate_is_not_admitted(tmp_path: Path) -> None:
    with ShadowStore(tmp_path / "evidence.sqlite3") as store:
        store.record_deployment("TESTUSDT_other", "bot", START, observed_at=START)
        store.record_live_outcome({"candidate_id": "TESTUSDT_other", "strategy_id": "bot",
            "closed_at_utc": (START + timedelta(hours=6)).isoformat(), "margin_usdt": 400,
            "final_equity": 410, "source_sha256": "a" * 64}, observed_at=MATURE)
        assert store.admitted_evidence() == []


def test_atomic_write_failure_removes_temporary_file(tmp_path: Path, monkeypatch) -> None:
    import neutralgrid.backtest.arc01_artifact as artifact
    def fail(_):
        raise OSError("synthetic flush failure")
    monkeypatch.setattr(artifact.os, "fsync", fail)
    path = tmp_path / "snapshot.json"
    path.write_bytes(b"previous")
    with pytest.raises(OSError, match="flush"):
        artifact.atomic_write(path, b"replacement")
    assert path.read_bytes() == b"previous"
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.asyncio
async def test_missing_mark_archive_is_not_an_integrity_checked_artifact(tmp_path: Path) -> None:
    from neutralgrid.backtest.arc01_artifact import load_shadow_artifact
    links = tmp_path / "links.csv"
    links.write_text("candidate_id,strategy_id,deploy_time_utc\nTESTUSDT_artifact,bot," + START.isoformat(), encoding="utf-8")
    await collect(tmp_path, links=links)
    root = tmp_path / "diagnostics"
    artifact = load_shadow_artifact(root)
    digest = artifact["evidence"][0]["market_data_sha256"]
    (root / "market" / (digest + ".json")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="source digest"):
        load_shadow_artifact(root)


@pytest.mark.parametrize("origin", ["simulation", "live"])
def test_receipt_imported_before_request_still_obeys_publication_clock(tmp_path: Path, origin: str) -> None:
    with ShadowStore(tmp_path / "evidence.sqlite3") as store:
        row = candidate("late_registration")
        store.record_deployment(row["candidate_id"], "bot", START - timedelta(minutes=1), observed_at=START)
        request = build_shadow_request(row, available_at=START, source_sha256="a" * 64)
        store.register(request)
        if origin == "simulation":
            store.record_simulation(request["request_id"], {"status": "complete"})
        else:
            store.record_live_outcome({"candidate_id": row["candidate_id"], "strategy_id": "bot",
                "closed_at_utc": (START + timedelta(hours=6)).isoformat(), "margin_usdt": 400,
                "final_equity": 410, "source_sha256": "b" * 64}, observed_at=MATURE)
        assert store.admitted_evidence() == []
