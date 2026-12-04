"""Offline orchestration integration with real ingestion, decisions and proofs."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import subprocess
from argparse import Namespace
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import pytest

import live_data_scanner_verdict as workflow
import live_decision_scanner as scanner
from neutralgrid.live.decision.recommender import BotEvaluation, RecommenderConfig
from neutralgrid.live.decision.renderer import JsonlWriter
from neutralgrid.live.decision.state_store import BotHistory, save_history
from scripts import live_verdict_sources as sources
from scripts import ingest_brave_plugin_telemetry_cycle as ingestion
from scripts import run_drawer_verdict_cycle as consumer
from scripts import run_live_telemetry_controller as controller


def fixture_module(name: str) -> ModuleType:
    path = Path(__file__).with_name(name + ".py")
    spec = importlib.util.spec_from_file_location("isolated_" + name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


source_fixture = fixture_module("test_live_verdict_sources")
evidence_fixture = fixture_module("test_live_verdict_evidence")
NOW = source_fixture.NOW
TARGETS = source_fixture.TARGETS
RUN_ID = "recurring_20261104222911000_1234abcd"


@pytest.fixture
def pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    fixture = source_fixture.setup_sources.__wrapped__(tmp_path, monkeypatch)
    clock = {"now": NOW - timedelta(minutes=1)}
    monkeypatch.setattr(workflow, "ROOT", tmp_path)
    monkeypatch.setattr(workflow, "utc_now", lambda: clock["now"])
    monkeypatch.setattr(consumer, "_utc_now", lambda: clock["now"])
    monkeypatch.setattr(controller, "_utc_now", lambda: clock["now"])
    helper = tmp_path / "scripts/capture_recurring_drawers.mjs"
    helper.parent.mkdir(parents=True, exist_ok=True)
    helper.write_text("// Isolated capture transport fixture", encoding="utf-8")
    workflow.write_json(tmp_path / "outputs/runtime/collection_operator_stop.json", {
        "operator_stop_current": False, "fetch_authorized": True,
        "snapshot_l2_advisory_authorized": True, "all_previous_commands_terminal": True,
    })
    prepared = workflow.prepare(Namespace(
        service_audit_root=fixture["audit"], browser_id="3", tab_id="101",
        previous_report_sha256=None, delivery_reference=None,
    ))
    request_path = Path(prepared["request_path"])
    assert workflow.check_capture(request_path)["status"] == "eligible"
    request = workflow.read_json(request_path)
    clock["now"] = NOW
    captures, roster = [], []
    for index, (symbol, strategy_id) in enumerate(TARGETS):
        created = f"2026-11-04 10:00:0{index}"
        raw = tmp_path / "Live/2026-11-04" / symbol / "drawer_captures" / RUN_ID / f"{strategy_id}.txt"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text("\n".join([
            f"{symbol} Perp", "Neutral", "10x", "Working", "Time Created", created,
            "Total Profit (USDT)", "1.23 (1.23%)", "Invested Margin (USDT)", "100.00",
            "Matched Profit (USDT)", "1.00 (1.00%)", "Unmatched PNL (USDT)", "0.23 (0.23%)",
            "Funding Fee (USDT)", "0.00 (0.00%)", "Positions", "no position", "Pending Order",
            "Grid Details", "Mode", "Geometric", "Price Range", "1.0 - 2.0 USDT",
            "Number of Grids", "10", "Initial Leverage", "10x", "Order History", "Strategy Number", strategy_id,
        ]), encoding="utf-8")
        captures.append({"symbol": symbol, "strategy_id": strategy_id, "working_status": "Working",
                         "deployment_time_lima": created, "captured_at_utc": "2026-11-04T22:29:30Z",
                         "raw_text_path": str(raw), "raw_text_sha256": workflow.sha256(raw), "capture_status": "complete"})
        roster.append({"symbol": symbol, "created": created, "status": "Working"})
    bundle_path = tmp_path / "outputs/runtime/brave_plugin_capture" / RUN_ID / "capture_bundle.json"
    workflow.write_json(bundle_path, {
        "schema_version": "neutralgrid_brave_plugin_capture_bundle_v1", "status": "complete", "source": "brave_plugin",
        "run_id": RUN_ID, "page_identity": "Binance USD-M Futures Grid",
        "source_url": "https://www.binance.com/en/trading-bots/futures/grid/ONUSDT",
        "authenticated": True, "cycle_started_at_utc": "2026-11-04T22:29:11Z",
        "cycle_completed_at_utc": "2026-11-04T22:29:50Z", "working_row_count": 2,
        "roster_before_symbols": ["ONUSDT", "ONUSDT"], "roster_after_symbols": ["ONUSDT", "ONUSDT"],
        "roster_before_rows": roster, "roster_after_rows": roster, "captures": captures,
    })
    workflow.write_json(Path(request["receipt_path"]), {
        "schema_version": "neutralgrid_live_verdict_capture_receipt_v1", "attempt_id": request["attempt_id"],
        "request_sha256": workflow.sha256(request_path), "helper_sha256": workflow.sha256(helper),
        "status": "complete", "terminal": True, "started_at_utc": "2026-11-04T22:29:10Z",
        "completed_at_utc": "2026-11-04T22:29:51Z", "bundle_sha256": workflow.sha256(bundle_path),
        "returned": {"status": "complete", "runId": RUN_ID, "bundlePath": str(bundle_path), "symbols": ["ONUSDT", "ONUSDT"]},
    })
    for public in fixture["paths"]["public"]:
        (public / "l2_risk_snapshots.jsonl").write_text("{}\n", encoding="utf-8")
    state_dir = workflow.consumer_root() / "state"
    save_history(TARGETS[0][1], BotHistory(consecutive_micro_failures=2), state_dir)
    calls: list[str] = []

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return clock["now"]

    monkeypatch.setattr(scanner, "datetime", FixedDatetime)

    async def evaluate(spec: Any, **kwargs: Any) -> BotEvaluation:
        calls.append(spec.strategy_id)
        l2 = replace(evidence_fixture._l2(), captured_at_utc=clock["now"], run_id="public_run")
        return BotEvaluation(
            spec.symbol, clock["now"], spec.grid_lower, spec.grid_upper, deploy_ts=spec.deploy_ts,
            price=1.5, range_prob=0.8, trend_prob=0.1, micro_gate_pass=False,
            execution_telemetry=spec.execution_telemetry, l2_risk=l2,
        )

    monkeypatch.setattr(scanner, "evaluate_bot", evaluate)

    def run_scanner(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        args = Namespace(bots=Path(command[command.index("--bots") + 1]), state_dir=state_dir)
        results = asyncio.run(scanner._run_tick(
            args, [args.bots], context=MagicMock(), client=MagicMock(), cfg=RecommenderConfig(), now=clock["now"],
        ))
        with JsonlWriter(Path(command[command.index("--logs-dir") + 1])) as writer:
            for row in results:
                writer.append(row, now=clock["now"])
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(controller, "_run_process", run_scanner)
    return {**fixture, "request_path": request_path, "request": request, "calls": calls, "clock": clock}


def test_full_command_same_symbol_exact_ids_and_delivery_gate(pipeline: dict[str, Any]) -> None:
    path = pipeline["request_path"]
    result = workflow.run(path)
    assert result["status"] == "validated", result
    assert pipeline["calls"] == [strategy for _symbol, strategy in TARGETS]
    assert [row["strategy_id"] for row in result["verdicts"]] == [strategy for _symbol, strategy in TARGETS]
    assert result["verdicts"][0]["verdict"] == "END"
    full_result = workflow.read_json(Path(result["result_path"]))
    assert full_result["independent_validation"]["required_original_l2_validated"] is True
    assert full_result["source_validation"]["strict_identity_count"] == 7
    assert full_result["source_validation"]["private_connection"]["service_counters"]["wire_events"] == 0
    assert result["training_eligible"] is False
    assert result["private_events"] == "PRIVATE EVENTS NOT ATTACHED TO SCANNER"
    with pytest.raises(workflow.WorkflowError, match="already_attempted"):
        workflow.run(path)
    assert len(pipeline["calls"]) == 2
    with pytest.raises(workflow.WorkflowError, match="prior_operation_or_report_unclosed"):
        workflow.prepare(Namespace(service_audit_root=pipeline["audit"], browser_id="3", tab_id="101", previous_report_sha256=None, delivery_reference=None))
    launch = path.parent / "consumer_launch_receipt.json"
    workflow.write_json(launch, {"attempt_id": pipeline["request"]["attempt_id"], "status": "started", "terminal": False})
    with pytest.raises(workflow.WorkflowError, match="foreground_outcome_unknown"):
        workflow.acknowledge(path, result["report_sha256"], "test-delivered")
    completed = NOW + timedelta(seconds=5)
    workflow.write_json(launch, {"attempt_id": pipeline["request"]["attempt_id"], "status": "complete", "terminal": True,
                                 "completed_at_utc": completed.isoformat(), "exit_code": 0})
    assert workflow.acknowledge(path, result["report_sha256"], "test-delivered")["status"] == "closed"
    state = workflow.read_json(workflow.audit_root() / "manifest.json")
    assert workflow.parse_time(state["terminal_at_utc"]) == completed
    with pytest.raises(workflow.WorkflowError, match="cadence_not_eligible"):
        workflow.eligibility(now=completed + timedelta(seconds=599))
    assert workflow.eligibility(now=completed + timedelta(seconds=600))["status"] == "eligible"


def test_report_age_and_asof_use_the_same_final_clock(
    pipeline: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    def advancing_clock() -> datetime:
        pipeline["clock"]["now"] += timedelta(milliseconds=100)
        return pipeline["clock"]["now"]

    monkeypatch.setattr(workflow, "utc_now", advancing_clock)
    result = workflow.run(pipeline["request_path"])
    assert result["status"] == "validated", result
    captured = workflow.parse_time("2026-11-04T22:29:30Z")
    assert result["oldest_source_age_seconds"] == (
        workflow.parse_time(result["as_of_utc"]) - captured
    ).total_seconds()


def test_final_source_failure_invalidates_legacy_publication_and_never_replays(pipeline: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    original = sources.validate_sources
    count = 0

    def validate_then_rotate(**kwargs: Any) -> dict[str, Any]:
        nonlocal count
        count += 1
        if count == 2:
            source_fixture.change(pipeline["audit"] / "market/manifest.json", updated_at_utc=(NOW - timedelta(seconds=31)).isoformat())
        return original(**kwargs)

    monkeypatch.setattr(sources, "validate_sources", validate_then_rotate)
    path = pipeline["request_path"]
    result = workflow.run(path)
    assert result["status"] == "blocked" and result["verdicts"] == []
    assert result["failed_stage"] == "sources_final"
    assert consumer.health(workflow.consumer_root(), now=NOW)["status"] == "blocked"
    assert len(pipeline["calls"]) == 2
    claims = list((workflow.consumer_root() / "receipts").glob("*.json"))
    assert len(claims) == 1 and workflow.read_json(claims[0])["status"] == "complete"
    assert (path.parent / "original_scanner_registry.yaml").exists()
    with pytest.raises(workflow.WorkflowError, match="already_attempted"):
        workflow.run(path)
    assert len(pipeline["calls"]) == 2


def test_changed_owner_lifetime_between_source_checks_blocks(pipeline: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from neutralgrid.core.process_identity import ProcessObservation

    original = sources.validate_sources
    count = 0

    def replace_owner(**kwargs: Any) -> dict[str, Any]:
        nonlocal count
        count += 1
        if count == 2:
            owner_path = pipeline["audit"] / "manifest.json"
            owner = workflow.read_json(owner_path)
            owner["process_identity"]["creation_token"] = "replacement-101"
            for name, launcher in owner["services"].items():
                launcher["process_identity"]["creation_token"] = f"replacement-{launcher['pid']}"
                child_path = pipeline["audit"] / name / "manifest.json"
                child = workflow.read_json(child_path)
                child["process_identity"]["creation_token"] = f"replacement-{child['collector_pid']}"
                workflow.write_json(child_path, child)
            workflow.write_json(owner_path, owner)
            monkeypatch.setattr(sources.verifier, "query_process", lambda pid: ProcessObservation(pid, "running", f"replacement-{pid}", "python.exe"))
        return original(**kwargs)

    monkeypatch.setattr(sources, "validate_sources", replace_owner)
    result = workflow.run(pipeline["request_path"])
    assert result["status"] == "blocked", result
    assert result["failed_stage"] == "sources_final"
    assert result["verdicts"] == []
    assert consumer.health(workflow.consumer_root(), now=NOW)["status"] == "blocked"
    assert len(pipeline["calls"]) == 2


@pytest.mark.parametrize("failure", ["eligibility", "capture_receipt_mutation"])
def test_post_ingestion_failure_retires_exact_observations_without_evaluation(
    pipeline: dict[str, Any], monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    path = pipeline["request_path"]
    if failure == "eligibility":
        original_eligibility = workflow.eligibility
        checks = 0

        def fail_second_eligibility(**kwargs: Any) -> dict[str, Any]:
            nonlocal checks
            checks += 1
            if checks == 2:
                raise workflow.WorkflowError("cadence_not_eligible")
            return original_eligibility(**kwargs)

        monkeypatch.setattr(workflow, "eligibility", fail_second_eligibility)
    else:
        original_ingest = ingestion.ingest_capture_bundle

        def ingest_then_mutate_receipt(*args: Any, **kwargs: Any) -> Path:
            cycle = original_ingest(*args, **kwargs)
            receipt_path = Path(pipeline["request"]["receipt_path"])
            receipt = workflow.read_json(receipt_path)
            receipt["completed_at_utc"] = "2026-11-04T22:29:52Z"
            workflow.write_json(receipt_path, receipt)
            return cycle

        monkeypatch.setattr(ingestion, "ingest_capture_bundle", ingest_then_mutate_receipt)

    result = workflow.run(path)
    assert result["status"] == "blocked" and result["verdicts"] == []
    expected_stage = "evaluate_once" if failure == "eligibility" else "ingest_once"
    expected_code = "cadence_not_eligible" if failure == "eligibility" else "capture_receipt_changed_during_ingestion"
    assert (result["failed_stage"], result["error_code"]) == (expected_stage, expected_code)
    assert pipeline["calls"] == []
    assert (path.parent / "ingestion_complete.json").is_file()
    assert not (path.parent / "evaluation_receipt.json").exists()
    assert not (path.parent / "original_scanner_registry.yaml").exists()
    state = workflow.read_json(workflow.audit_root() / "manifest.json")
    cycle_path = Path(state["cycle_manifest"])
    cycle = controller.load_complete_cycle(cycle_path, allowed_live_root=pipeline["workspace"] / "Live")
    key = consumer.capture_key(cycle)
    claim_path = workflow.consumer_root() / "receipts" / f"{key}.json"
    claim = workflow.read_json(claim_path)
    assert claim["capture_key"] == key
    assert claim["status"] == "blocked"
    assert claim["reason"] == "unconsumed_cycle_retired"
    assert claim["telemetry_manifest"] == str(cycle_path)
    assert claim["training_eligible"] is False and claim["verdicts"] == []
    observations = consumer._observations(cycle)
    assert {row[1] for row in observations} == {strategy for _, strategy in TARGETS}
    for observation in observations:
        digest = hashlib.sha256(json.dumps(observation).encode("utf-8")).hexdigest()
        marker = workflow.consumer_root() / "observations" / f"{digest}.json"
        assert workflow.read_json(marker) == {"capture_key": key, "receipt_path": str(claim_path)}
    assert len(list((workflow.consumer_root() / "observations").glob("*.json"))) == 2
    assert consumer.health(workflow.consumer_root(), now=NOW)["status"] == "blocked"

    # The legacy consumer also rejects the exact canonical evidence after the
    # orchestrator closes; this is not merely a workflow-state prohibition.
    args = consumer.parse_args(["--cycle-manifest", str(cycle_path), "--diff-depth-manifest",
                               str(pipeline["audit"] / "public/manifest.json"), "--audit-dir",
                               str(workflow.consumer_root()), "--live-root", str(pipeline["workspace"] / "Live")])
    claim_bytes = claim_path.read_bytes()
    duplicate = consumer.consume(args)
    assert duplicate["status"] == "blocked" and duplicate["previous_status"] == "blocked"
    assert duplicate["verdicts"] == [] and pipeline["calls"] == []
    workflow.retire_unconsumed_cycle(cycle_path)
    assert claim_path.read_bytes() == claim_bytes
    with pytest.raises(workflow.WorkflowError, match="already_attempted"):
        workflow.run(path)
    assert pipeline["calls"] == []


def test_retirement_retry_completes_markers_after_partial_write(
    pipeline: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    receipt = workflow.read_json(Path(pipeline["request"]["receipt_path"]))
    cycle_path = ingestion.ingest_capture_bundle(
        Path(receipt["returned"]["bundlePath"]), workspace_root=pipeline["workspace"],
        live_root=pipeline["workspace"] / "Live", audit_dir=pipeline["workspace"] / "outputs/audits/brave_plugin_telemetry",
    )
    original_write = workflow.write_json

    def fail_marker(path: Path, value: Any, **kwargs: Any) -> None:
        if path.parent.name == "observations":
            raise OSError("isolated marker write failure")
        original_write(path, value, **kwargs)

    monkeypatch.setattr(workflow, "write_json", fail_marker)
    with pytest.raises(OSError, match="isolated marker write failure"):
        workflow.retire_unconsumed_cycle(cycle_path)
    claims = list((workflow.consumer_root() / "receipts").glob("*.json"))
    assert len(claims) == 1
    claim_bytes = claims[0].read_bytes()
    monkeypatch.setattr(workflow, "write_json", original_write)
    workflow.retire_unconsumed_cycle(cycle_path)
    assert claims[0].read_bytes() == claim_bytes
    assert len(list((workflow.consumer_root() / "observations").glob("*.json"))) == 2
    assert pipeline["calls"] == []
