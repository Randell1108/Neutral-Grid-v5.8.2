from __future__ import annotations

import asyncio
import copy
import json
import subprocess
from argparse import Namespace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import live_decision_scanner as scanner
from scripts import ingest_brave_plugin_telemetry_cycle as ingest
from scripts import live_verdict_evidence as evidence
from scripts import run_drawer_verdict_cycle as wrapper
from scripts import run_live_telemetry_controller as controller
from neutralgrid.live.decision.l2_risk import PositionNormalizedL2Risk
from neutralgrid.live.decision.loader import LiveBotSpec
from neutralgrid.live.decision.recommender import BotEvaluation, RecommenderConfig, decide
from neutralgrid.live.decision.renderer import JsonlWriter, ScanResult, _to_jsonl_record
from neutralgrid.live.decision.state_store import BotHistory, TickSummary, save_history


NOW = datetime(2026, 8, 13, 15, 0, 35, tzinfo=timezone.utc)
DEPLOY = NOW - timedelta(seconds=35)


def _spec() -> LiveBotSpec:
    return LiveBotSpec("BTCUSDT", "413500001", DEPLOY, 1.0, 2.0, 10, 10.0, 100.0, None)


def _row(*, history=None, config=None, **evaluation_values):
    spec = _spec()
    history = history or BotHistory.empty()
    config = config or RecommenderConfig()
    evaluation = BotEvaluation(
        spec.symbol, NOW, spec.grid_lower, spec.grid_upper, deploy_ts=spec.deploy_ts,
        **evaluation_values,
    )
    decision = decide(evaluation, history, config, NOW)
    provenance = evidence.decision_provenance(
        spec, evaluation, history, config, decision.new_history,
        source_hashes=evidence.decision_source_hashes(),
    )
    result = ScanResult(spec, evaluation, decision.recommendation, decision.should_emit, decision_provenance=provenance)
    return json.loads(json.dumps(_to_jsonl_record(result, NOW), default=evidence._json_default)), spec


@pytest.mark.parametrize("values,history,verdict", [
    ({"range_prob": 0.8, "trend_prob": 0.1}, BotHistory.empty(), "CONTINUE"),
    ({"range_prob": 0.2, "trend_prob": 0.8}, BotHistory.empty(), "END"),
    ({"micro_gate_pass": False}, BotHistory(consecutive_micro_failures=2), "END"),
    ({"transient_fetch_error": True}, BotHistory(consecutive_fetch_errors=2), "END"),
    ({"range_prob": 0.35, "price": 1.5}, BotHistory.empty(), "ADJUST"),
    ({"utility_score": float("nan")}, BotHistory.empty(), "CONTINUE"),
])
def test_pure_decision_proof_preserves_existing_rules(values, history, verdict):
    row, spec = _row(history=history, **values)
    original_history = copy.deepcopy(history.to_dict())
    result = evidence.validate_decision_row(row, spec, source_hashes=evidence.decision_source_hashes())
    assert result["verdict"] == verdict
    assert result["pure_decision_verified"] is True
    assert history.to_dict() == original_history


@pytest.mark.parametrize("mutation", ["missing", "hash", "reason", "range", "identity", "state", "config", "source", "field"])
def test_tampered_decision_proof_is_rejected(mutation):
    row, spec = _row(range_prob=0.2, trend_prob=0.8)
    provenance = row["decision_provenance"]
    if mutation == "missing":
        row.pop("decision_provenance")
    elif mutation == "hash":
        provenance["sha256"] = "0" * 64
    elif mutation == "reason":
        row["reasons"] = ["invented"]
    elif mutation == "range":
        row["suggested_grid_lower"] = 1.25
    elif mutation == "identity":
        provenance["strategy_id"] = "different"
    elif mutation == "state":
        provenance["history_after"]["consecutive"] = 999
    elif mutation == "config":
        provenance["config"]["min_range_prob"] = False
    elif mutation == "source":
        provenance["source_hashes"]["live_decision_scanner.py"] = "0" * 64
    else:
        provenance["evaluation"]["unknown_field"] = True
    if mutation not in {"missing", "hash"}:
        provenance["sha256"] = evidence._digest({key: value for key, value in provenance.items() if key != "sha256"})
    with pytest.raises((evidence.EvidenceError, ValueError)):
        evidence.validate_decision_row(row, spec, source_hashes=evidence.decision_source_hashes())


def test_effective_configuration_must_match_recorded_invocation():
    row, spec = _row(config=RecommenderConfig(min_range_prob=0.5), range_prob=0.2, trend_prob=0.8)
    with pytest.raises(evidence.EvidenceError, match="decision_config_mismatch"):
        evidence.validate_decision_row(row, spec, source_hashes=evidence.decision_source_hashes(), expected_config=RecommenderConfig())


def test_model_coverage_uses_verified_input_without_invented_availability():
    row, spec = _row(utility_score=float("nan"), meta_proba=None, persistence_prob=0.7,
                     meta_authoritative=True, meta_full_fidelity=False,
                     meta_missing_features=("missing_feature",), active_hmm_version="active-v1",
                     linked_hmm_version="linked-v0")
    proof = evidence.validate_decision_row(row, spec, source_hashes=evidence.decision_source_hashes())
    coverage = proof["model_coverage"]
    assert coverage["numerical"]["utility_score"] == {"availability": "nonfinite"}
    assert coverage["numerical"]["meta_proba"] == {"availability": "missing"}
    assert coverage["numerical"]["persistence_prob"] == {"availability": "finite", "value": 0.7}
    assert coverage["meta_authoritative"] is True and coverage["meta_full_fidelity"] is False
    assert coverage["meta_missing_features"] == ["missing_feature"]
    assert coverage["active_hmm_version"] == "active-v1" and coverage["linked_hmm_version"] == "linked-v0"
    assert coverage["training_eligible"] is False


def _l2() -> PositionNormalizedL2Risk:
    return PositionNormalizedL2Risk(
        source="synthetic_isolated_test", captured_at_utc=NOW, age_seconds=0.0,
        run_id="run-public", segment_id="segment-test", final_update_id=1,
        wire_sequence=1, snapshot_count=1, history_coverage_seconds=0.0,
        history_max_gap_seconds=None, best_bid=1.49, best_ask=1.51, mid_price=1.5,
        spread_bps=1.0, spread_median_bps=1.0, spread_p90_bps=1.0,
        spread_current_to_median=1.0, book_imbalance=0.0, book_imbalance_median=0.0,
        bid_depth_notional_usdt=1000.0, ask_depth_notional_usdt=1000.0,
        position_side=None, position_size_base=None, position_notional_usdt=None,
        exit_book_side=None, exit_depth_notional_usdt=None, exit_depth_to_position_ratio=None,
        exit_fill_ratio=None, expected_exit_vwap=None, expected_exit_impact_bps=None,
        exit_depth_current_to_median=None, exit_side_removed_notional_usdt=None,
        exit_side_added_notional_usdt=None, exit_side_removal_to_addition_ratio=None,
        top_n_levels=5,
    )


def _bundle(workspace: Path, count: int) -> Path:
    captured = NOW - timedelta(seconds=20)
    captures, roster = [], []
    for number in range(count):
        strategy = str(413500001 + number)
        deployed = DEPLOY - timedelta(minutes=number)
        lima = deployed.astimezone(timezone(timedelta(hours=-5))).strftime("%Y-%m-%d %H:%M:%S")
        raw = workspace / "Live/2026-08-13/BTCUSDT/drawer_captures/run-test" / f"{strategy}.txt"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text("\n".join([
            "BTCUSDT Perp", "Neutral", "10x", "Working", "Time Created", lima,
            "Total Profit (USDT)", "1.23 (1.23%)", "Invested Margin (USDT)", "100.00",
            "Matched Profit (USDT)", "1.00 (1.00%)", "Unmatched PNL (USDT)", "0.23 (0.23%)",
            "Funding Fee (USDT)", "0.00 (0.00%)", "Positions", "no position", "Pending Order",
            "Grid Details", "Mode", "Geometric", "Price Range", "1.0 - 2.0 USDT",
            "Number of Grids", "10", "Initial Leverage", "10x", "Order History", "Strategy Number", strategy,
        ]), encoding="utf-8")
        captures.append({"symbol": "BTCUSDT", "strategy_id": strategy, "working_status": "Working",
                         "deployment_time_lima": lima, "captured_at_utc": captured.isoformat(),
                         "raw_text_path": str(raw), "raw_text_sha256": evidence._sha(raw), "capture_status": "complete"})
        roster.append({"symbol": "BTCUSDT", "created": lima, "status": "Working"})
    bundle = workspace / "outputs/runtime/brave_plugin_capture/run-test/capture_bundle.json"
    bundle.parent.mkdir(parents=True)
    bundle.write_text(json.dumps({
        "schema_version": ingest.PLUGIN_CAPTURE_BUNDLE_SCHEMA, "status": "complete", "source": "brave_plugin",
        "run_id": "run-test", "page_identity": "Binance USD-M Futures Grid", "source_url": "https://www.binance.com/en/futures/grid",
        "authenticated": True, "cycle_started_at_utc": (captured - timedelta(seconds=1)).isoformat(),
        "cycle_completed_at_utc": (captured + timedelta(seconds=1)).isoformat(), "working_row_count": count,
        "roster_before_symbols": ["BTCUSDT"] * count, "roster_after_symbols": ["BTCUSDT"] * count,
        "roster_before_rows": roster, "roster_after_rows": roster, "captures": captures,
    }), encoding="utf-8")
    return bundle


@pytest.fixture
def completed_cycle(tmp_path, monkeypatch, request):
    bundle = _bundle(tmp_path, 2)
    cycle = ingest.ingest_capture_bundle(bundle, workspace_root=tmp_path, live_root=tmp_path / "Live", audit_dir=tmp_path / "outputs/audits/ingest")
    consumer = tmp_path / "outputs/audits/consumer"
    output = tmp_path / "outputs/audits/proof"
    public_dir = tmp_path / "Live/2026-08-13/BTCUSDT/public"
    public_dir.mkdir()
    (public_dir / "l2_risk_snapshots.jsonl").write_text("{}\n", encoding="utf-8")
    (public_dir / "manifest.json").write_text(json.dumps({"symbol": "BTCUSDT", "run_id": "run-public", "collect_agg_trades": False}), encoding="utf-8")
    public = tmp_path / "outputs/public.json"
    public.write_text(json.dumps({"run_id": "run-public", "collect_agg_trades": False, "symbol_run_dirs": {"BTCUSDT": str(public_dir)}}), encoding="utf-8")
    monkeypatch.setattr(wrapper, "_utc_now", lambda: NOW)
    monkeypatch.setattr(controller, "_utc_now", lambda: NOW)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    monkeypatch.setattr(scanner, "datetime", FixedDatetime)
    async def evaluate(spec, **kwargs):
        return BotEvaluation(spec.symbol, NOW, spec.grid_lower, spec.grid_upper, deploy_ts=spec.deploy_ts,
                             price=1.5, range_prob=0.8, trend_prob=0.1, micro_gate_pass=False,
                             utility_score=float("nan") if getattr(request, "param", None) == "nan" else None,
                             execution_telemetry=spec.execution_telemetry, l2_risk=_l2())
    monkeypatch.setattr(scanner, "evaluate_bot", evaluate)
    history = BotHistory(consecutive_micro_failures=2)
    if getattr(request, "param", None) == "nan":
        history.ticks.append(TickSummary(NOW - timedelta(minutes=10), "CONTINUE", [], 1.5, float("nan"), None))
    save_history("413500001", history, consumer / "state")

    def run(command, **kwargs):
        args = Namespace(bots=Path(command[command.index("--bots") + 1]), state_dir=consumer / "state")
        results = asyncio.run(scanner._run_tick(args, [args.bots], context=MagicMock(), client=MagicMock(), cfg=RecommenderConfig(), now=NOW))
        with JsonlWriter(Path(command[command.index("--logs-dir") + 1])) as writer:
            for result in results:
                writer.append(result, now=NOW)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(controller, "_run_process", run)
    args = wrapper.parse_args(["--cycle-manifest", str(cycle), "--live-root", str(tmp_path / "Live"), "--audit-dir", str(consumer), "--diff-depth-manifest", str(public)])
    receipt = wrapper.consume(args)
    assert receipt["status"] == "complete", receipt
    return tmp_path, consumer, output, receipt


def test_full_integration_exact_same_symbol_ids_and_persistence_end(completed_cycle):
    workspace, consumer, output, receipt = completed_cycle
    prior_state = {path.name: path.read_bytes() for path in (consumer / "state").glob("*.json")}
    result = evidence.validate_evaluation(receipt, workspace=workspace, consumer_audit=consumer, output_dir=output)
    assert result["status"] == "PASS"
    assert [row["strategy_id"] for row in result["decisions"]] == ["413500001", "413500002"]
    assert result["decisions"][0]["verdict"] == "END"
    assert result["decisions"][1]["verdict"] == "ADJUST"
    assert result["scanner_replayed"] is False
    assert result["training_eligible"] is False
    assert prior_state == {path.name: path.read_bytes() for path in (consumer / "state").glob("*.json")}


@pytest.mark.parametrize("mutation", ["duplicate_row", "missing_proof", "pnl", "registry", "history", "l2", "receipt"])
def test_integration_rejects_tamper_and_preserves_original_archive(completed_cycle, mutation):
    workspace, consumer, output, receipt = completed_cycle
    report = receipt["controller_report"]
    path = next((consumer / "controller/scanner" / report["iteration_id"]).glob("live_decisions_*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if mutation == "duplicate_row":
        rows[1] = rows[0]
    elif mutation == "missing_proof":
        rows[0].pop("decision_provenance")
    elif mutation == "pnl":
        pnl_path = Path(report["pnl_history"][0]["path"])
        pnl = json.loads(pnl_path.read_text())
        pnl["strategy_id"] = "unknown"
        pnl_path.write_text(json.dumps(pnl))
    elif mutation == "registry":
        registry = Path(report["registry_path"])
        registry.write_text(registry.read_text().replace("413500001", "999999999"))
    elif mutation == "history":
        (consumer / "state/413500001.json").write_text("{}")
    elif mutation == "l2":
        rows[0]["evaluation"]["l2_risk"]["age_seconds"] = 900
    else:
        receipt["capture_key"] = "0" * 64
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(evidence.EvidenceError):
        evidence.validate_evaluation(receipt, workspace=workspace, consumer_audit=consumer, output_dir=output)
    assert (output / "original_scanner_registry.yaml").is_file()
    assert not (output / "evaluation_validation.json").exists()


def test_existing_archive_is_never_overwritten(completed_cycle):
    workspace, consumer, output, receipt = completed_cycle
    output.mkdir()
    archive = output / "original_scanner_registry.yaml"
    archive.write_bytes(b"retained proof")
    with pytest.raises(evidence.EvidenceError, match="FileExistsError"):
        evidence.validate_evaluation(receipt, workspace=workspace, consumer_audit=consumer, output_dir=output)
    assert archive.read_bytes() == b"retained proof"


@pytest.mark.parametrize("completed_cycle", ["nan"], indirect=True)
def test_missing_numerical_evidence_is_explicit_and_report_is_strict_json(completed_cycle):
    workspace, consumer, output, receipt = completed_cycle
    result = evidence.validate_evaluation(receipt, workspace=workspace, consumer_audit=consumer, output_dir=output)
    json.dumps(result, allow_nan=False)
    value = result["decisions"][0]["history_after"]["ticks"][0]["range_prob"]
    assert value == {"availability": "unavailable_nonfinite", "representation": "nan"}


def test_failed_wrapper_preserves_exact_registry_without_success_claim(completed_cycle):
    workspace, consumer, output, receipt = completed_cycle
    receipt["status"] = "blocked"
    receipt["controller_report"]["status"] = "blocked"
    registry = Path(receipt["controller_report"]["registry_path"])
    original = registry.read_bytes()
    result = evidence.archive_failed_evaluation(Path(receipt["telemetry_manifest"]), workspace=workspace,
                                                consumer_audit=consumer, output_dir=output)
    assert result["status"] == "archived"
    assert result["evaluation_outcome"] == "unknown"
    assert (output / "original_scanner_registry.yaml").read_bytes() == original
    assert not (output / "evaluation_validation.json").exists()
    # Rechecking retained evidence never overwrites the archive or its proof.
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    assert evidence.archive_failed_evaluation(Path(receipt["telemetry_manifest"]), workspace=workspace,
                                              consumer_audit=consumer, output_dir=output) == result
    assert before == {path.name: path.read_bytes() for path in output.iterdir()}


def test_failed_evaluation_missing_registry_is_unavailable(completed_cycle):
    workspace, consumer, output, receipt = completed_cycle
    Path(receipt["controller_report"]["registry_path"]).unlink()
    result = evidence.archive_failed_evaluation(Path(receipt["telemetry_manifest"]), workspace=workspace,
                                                consumer_audit=consumer, output_dir=output)
    assert result["status"] == "archive_unavailable"
    assert result["evaluation_outcome"] == "unknown"
    assert not output.exists()


@pytest.mark.parametrize("mutation", ["strategy", "capture", "existing_archive"])
def test_failed_evaluation_never_archives_wrong_cycle_or_overwrites(completed_cycle, mutation):
    workspace, consumer, output, receipt = completed_cycle
    registry = Path(receipt["controller_report"]["registry_path"])
    if mutation == "strategy":
        registry.write_text(registry.read_text().replace("413500001", "999999999"))
    elif mutation == "capture":
        registry.write_text(registry.read_text().replace("captured_at:", "wrong_capture_field:"))
    else:
        output.mkdir()
        (output / "original_scanner_registry.yaml").write_bytes(b"existing evidence")
    with pytest.raises(evidence.EvidenceError):
        evidence.archive_failed_evaluation(Path(receipt["telemetry_manifest"]), workspace=workspace,
                                           consumer_audit=consumer, output_dir=output)
    if mutation == "existing_archive":
        assert (output / "original_scanner_registry.yaml").read_bytes() == b"existing evidence"
    else:
        assert not (output / "original_scanner_registry.yaml").exists()
