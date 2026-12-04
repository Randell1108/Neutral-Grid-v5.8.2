"""Witness transport/admission tests; verifier arithmetic is tested separately."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import stat
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from neutralgrid.training.fastwin_labels import classify_live_fastwin_evidence
from neutralgrid.training.live_outcome_ingestor import LiveOutcomeIngestor


REFERENCE = "hlabel_detail_terminal_pnl_witness_reference"
ERROR = "hlabel_detail_terminal_pnl_witness_error"


def outcome(**changes):
    return {
        "strategy_id": "123", "candidate_id": "BTCUSDT_20261101_000000_deadbeef",
        "symbol": "BTCUSDT", "invested_margin_usdt": 100., "pnl_pct": -1.,
        "start_time_utc": "2026-11-01T01:00:00+00:00",
        "end_time_utc": "2026-11-01T10:00:00+00:00",
        "t1": "2026-11-01T10:00:00+00:00", "t1_source": "recorded_bot_end",
        "t1_is_synthetic": False, "time_to_target_hours": np.nan,
        **changes,
    }


@pytest.fixture
def witness(tmp_path, monkeypatch):
    # A deliberately minimal verifier double tests callers, not financial proof.
    from neutralgrid.data import terminal_pnl_witness as module
    calls = []
    def validate(certificate, *, project_root, expected_row=None):
        assert expected_row is not None
        calls.append(dict(expected_row or {}))
        if certificate.get("valid") is not True:
            raise ValueError("invalid synthetic certificate")
        for field in ("strategy_id", "candidate_id", "symbol"):
            if str(expected_row[field]) != str(certificate[field]):
                raise ValueError("identity mismatch")
        if Decimal(str(expected_row["invested_margin_usdt"])) != Decimal(str(certificate["invested_margin_usdt"])):
            raise ValueError("margin mismatch")
        for field in ("start_time_utc", "end_time_utc"):
            if pd.Timestamp(expected_row[field]) != pd.Timestamp(certificate[field]):
                raise ValueError("lifetime mismatch")
        source = project_root / "source.txt"
        if hashlib.sha256(source.read_bytes()).hexdigest() != certificate["source_sha256"]:
            raise ValueError("source changed")
        return {
            "schema_version": "validated_terminal_pnl_witness_v1", "label": 1,
            "upper_bound_hours": 2., "observed_at_utc": "2026-11-01T03:00:00Z",
        }
    monkeypatch.setattr(module, "validate_terminal_pnl_witness", validate)
    source = tmp_path / "source.txt"
    source.write_text("original", encoding="utf-8")
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({**outcome(), "valid": True,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}), encoding="utf-8")
    reference = {"schema": "terminal_pnl_witness_reference_v1", "receipt_path": receipt.name,
                 "receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
                 "project_root": str(tmp_path)}
    return reference, receipt, source, calls


def classify(row):
    return classify_live_fastwin_evidence(pd.DataFrame([row]), pnl_col="pnl_pct").iloc[0]


def test_verified_witness_admits_positive_without_crossing_time(witness):
    reference, _, _, calls = witness
    row = outcome(**{REFERENCE: reference})
    result = classify(row)
    assert result["label"] == 1
    assert result["basis"] == "verified_terminal_pnl_witness"
    assert result["upper_bound_hours"] == 2.
    assert pd.isna(row["time_to_target_hours"])
    assert len(calls) == 1


@pytest.mark.parametrize("change", [{"target_reached": False}, {"time_to_target_hours": 8.},
                                    {"time_to_target_hours": 3.}])
def test_witness_conflicts_fail_closed(witness, change):
    reference, *_ = witness
    result = classify(outcome(**{REFERENCE: reference}, **change))
    assert pd.isna(result["label"])
    assert result["reason"] == "conflicting_target_evidence"


def test_changed_receipt_rejects_even_otherwise_positive_terminal(witness):
    reference, receipt, _, _ = witness
    receipt.write_text("{}", encoding="utf-8")
    result = classify(outcome(**{REFERENCE: reference}, pnl_pct=4.,
        end_time_utc="2026-11-01T06:00:00Z", t1="2026-11-01T06:00:00Z"))
    assert pd.isna(result["label"])
    assert result["reason"] == "terminal_pnl_witness_receipt_hash_mismatch"


def test_each_classification_revalidates_underlying_sources(witness):
    reference, _, source, calls = witness
    assert classify(outcome(**{REFERENCE: reference}))["label"] == 1
    source.write_text("modified", encoding="utf-8")
    result = classify(outcome(**{REFERENCE: reference}))
    assert pd.isna(result["label"])
    assert result["reason"] == "terminal_pnl_witness_validation_failed"
    assert len(calls) == 2


@pytest.mark.parametrize("field,value", [("candidate_id", "other"), ("strategy_id", "456"),
    ("symbol", "ETHUSDT"), ("invested_margin_usdt", 99.),
    ("start_time_utc", "2026-11-01T00:59:00Z"), ("end_time_utc", "2026-11-01T11:00:00Z")])
def test_witness_is_bound_to_outcome_row(witness, field, value):
    reference, *_ = witness
    result = classify(outcome(**{REFERENCE: reference, field: value}))
    assert pd.isna(result["label"])
    assert result["reason"] == "terminal_pnl_witness_validation_failed"


@pytest.mark.parametrize("reference", [True, 3.6, {}, {"label": 1, "upper_bound_hours": 2.}])
def test_forged_reference_is_not_evidence(reference):
    result = classify(outcome(**{REFERENCE: reference}))
    assert pd.isna(result["label"])
    assert result["reason"] == "terminal_pnl_witness_reference_invalid"


def test_claimed_witness_scalars_are_ignored():
    result = classify(outcome(verified_terminal_pnl_witness=True, net_pnl_lower_usdt=10.,
                              target_reached=True, upper_bound_hours=2.))
    assert pd.isna(result["label"])
    assert result["reason"] == "target_evidence_missing"


@pytest.mark.parametrize("change,reason", [
    ({"schema": "unknown"}, "terminal_pnl_witness_reference_invalid"),
    ({"receipt_path": "../receipt.json"}, "terminal_pnl_witness_receipt_path_invalid"),
    ({"receipt_path": "missing.json"}, "terminal_pnl_witness_receipt_unavailable"),
])
def test_receipt_reference_guards(witness, change, reason):
    reference, *_ = witness
    result = classify(outcome(**{REFERENCE: {**reference, **change}}))
    assert pd.isna(result["label"])
    assert result["reason"] == reason


def workbook(tmp_path, rows, markers):
    path = tmp_path / "bots.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="General", index=False)
        pd.DataFrame(markers, columns=pd.Index(["metric", "value", "evidence_or_rule"])).to_excel(
            writer, sheet_name="Canonical Audit", index=False)
    return LiveOutcomeIngestor(path, linkage_dir=tmp_path / "linkage",
        scanner_results_dir=tmp_path / "results", project_root=tmp_path)


def marker(reference):
    return ("terminal_pnl_witness:123", json.dumps({k: v for k, v in reference.items()
        if k != "project_root"}), "synthetic test only")


def test_ingestor_transports_validated_reference(witness, tmp_path):
    reference, _, _, calls = witness
    frame = workbook(tmp_path, [outcome()], [marker(reference)])._load_bots()
    assert frame.iloc[0][REFERENCE] == reference
    assert len(calls) == 1


def test_duplicate_markers_reject_bot_without_touching_other_rows(witness, tmp_path):
    reference, *_ = witness
    frame = workbook(tmp_path, [outcome(), outcome(strategy_id="456")],
                     [marker(reference), marker(reference)])._load_bots()
    assert frame.iloc[0][ERROR] == "terminal_pnl_witness_duplicate_marker"
    assert pd.isna(frame.iloc[1][ERROR])


def test_unrelated_audit_rows_preserve_legacy(witness, tmp_path):
    frame = workbook(tmp_path, [outcome()], [("unrelated", "bad json", "old"),
                    ("terminal_pnl_witness:999", "bad json", "orphan")])._load_bots()
    assert REFERENCE not in frame.columns
    assert ERROR not in frame.columns


def test_invalid_matching_marker_blocks_positive_fallback(witness, tmp_path):
    frame = workbook(tmp_path, [outcome()], [("terminal_pnl_witness:123", "bad", "")])._load_bots()
    assert frame.iloc[0][ERROR] == "terminal_pnl_witness_reference_invalid"
    result = classify(outcome(**{ERROR: frame.iloc[0][ERROR]}, time_to_target_hours=2.))
    assert pd.isna(result["label"])


def test_witness_metadata_uses_existing_label_exclusion():
    from neutralgrid.models.meta_labeler import _is_label_column, ACTIVE_SNAPSHOT_META_FEATURES
    for field in (REFERENCE, ERROR):
        assert _is_label_column(field)
        assert field not in ACTIVE_SNAPSHOT_META_FEATURES


def test_reference_survives_full_ingestion_and_revalidates_final_candidate(witness, tmp_path, monkeypatch):
    reference, _, _, calls = witness
    ingestor = workbook(tmp_path, [outcome()], [marker(reference)])
    monkeypatch.setattr(ingestor, "_load_canonical_features", lambda _: (
        {"123": {"candidate_id": outcome()["candidate_id"]}}, {}, ""))
    frame = ingestor.ingest()
    assert frame.iloc[0][REFERENCE] == reference
    assert classify_live_fastwin_evidence(frame, pnl_col="pnl_pct").iloc[0]["label"] == 1
    frame.loc[0, "candidate_id"] = "other"
    result = classify_live_fastwin_evidence(frame, pnl_col="pnl_pct").iloc[0]
    assert pd.isna(result["label"])
    assert result["reason"] == "terminal_pnl_witness_validation_failed"
    assert len(calls) == 4


def test_duplicate_general_identity_cannot_share_witness(witness, tmp_path):
    reference, *_ = witness
    frame = workbook(tmp_path, [outcome(), outcome(strategy_id=123)], [marker(reference)])._load_bots()
    assert set(frame[ERROR]) == {"terminal_pnl_witness_duplicate_identity"}


def test_duplicate_marker_json_key_is_rejected(witness, tmp_path):
    reference, *_ = witness
    text = marker(reference)[1]
    duplicate = text[:-1] + ', "schema": "terminal_pnl_witness_reference_v1"}'
    frame = workbook(tmp_path, [outcome()], [("terminal_pnl_witness:123", duplicate, "")])._load_bots()
    assert frame.iloc[0][ERROR] == "terminal_pnl_witness_reference_invalid"


def test_duplicate_certificate_json_key_is_rejected(witness):
    reference, receipt, *_ = witness
    payload = receipt.read_text(encoding="utf-8")[:-1] + ', "valid": true}'
    receipt.write_text(payload, encoding="utf-8")
    reference["receipt_sha256"] = hashlib.sha256(receipt.read_bytes()).hexdigest()
    result = classify(outcome(**{REFERENCE: reference}))
    assert pd.isna(result["label"])
    assert result["reason"] == "terminal_pnl_witness_receipt_invalid"


def test_raw_general_reference_is_not_authoritative(witness, tmp_path):
    reference, *_ = witness
    frame = workbook(tmp_path, [outcome(**{REFERENCE: json.dumps(reference)})], [])._load_bots()
    assert REFERENCE not in frame.columns


def test_absolute_receipt_path_is_rejected(witness):
    reference, receipt, *_ = witness
    result = classify(outcome(**{REFERENCE: {**reference, "receipt_path": str(receipt)}}))
    assert pd.isna(result["label"])
    assert result["reason"] == "terminal_pnl_witness_receipt_path_invalid"


@pytest.mark.parametrize("linked_parent", [False, True])
@pytest.mark.parametrize("kind", ["symlink", "reparse"])
def test_receipt_link_or_reparse_ancestor_is_rejected(witness, monkeypatch, linked_parent, kind):
    reference, receipt, *_ = witness
    flagged = receipt.parent if linked_parent else receipt
    original = Path.lstat
    def lstat(path, *args, **kwargs):
        info = original(path, *args, **kwargs)
        if path == flagged:
            return SimpleNamespace(st_mode=stat.S_IFLNK if kind == "symlink" else info.st_mode,
                st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT if kind == "reparse" else 0)
        return info
    monkeypatch.setattr(Path, "lstat", lstat)
    result = classify(outcome(**{REFERENCE: reference}))
    assert pd.isna(result["label"])
    assert result["reason"] == "terminal_pnl_witness_receipt_path_invalid"


def test_raw_source_verifier_and_workbook_admission_end_to_end(tmp_path):
    """Portable native-format sources exercise the real verifier, without mocks."""
    spec = importlib.util.spec_from_file_location("pnl_witness_fixture", Path(__file__).with_name("test_terminal_pnl_witness.py"))
    assert spec is not None and spec.loader is not None
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    certificate = fixtures.synthetic_certificate(tmp_path)
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(certificate), encoding="utf-8")
    reference = {"schema": "terminal_pnl_witness_reference_v1", "receipt_path": receipt.name,
                 "receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest()}
    # The synthetic terminal scalar is below target; only the raw path proof
    # can establish attainment, and it must not invent an exact crossing time.
    row = {**certificate["bot"], "pnl_pct": 0.0, "time_to_target_hours": np.nan}
    marker_row = (f"terminal_pnl_witness:{row['strategy_id']}", json.dumps(reference), "synthetic source proof")
    ingestor = workbook(tmp_path, [row], [marker_row])
    loaded = ingestor._load_bots()
    assert isinstance(loaded.iloc[0][REFERENCE], dict)
    result_row = ingestor._build_outcome_row(loaded.iloc[0], row["candidate_id"], {}, "canonical_workbook")
    result = classify(result_row)
    assert result["label"] == 1
    assert result["basis"] == "verified_terminal_pnl_witness"
    assert 4 < result["upper_bound_hours"] < 5
    assert pd.isna(result_row.get("time_to_target_hours", np.nan))
    trades = tmp_path / certificate["sources"]["trade_exports"][0]["path"]
    trades.write_bytes(trades.read_bytes() + b" ")
    rejected = classify(result_row)
    assert pd.isna(rejected["label"])
    assert rejected["reason"] == "terminal_pnl_witness_validation_failed"


def test_deeply_nested_marker_json_rejects_without_crashing(tmp_path):
    depth = max(5000, sys.getrecursionlimit() + 100)
    nested = "[" * depth + "0" + "]" * depth
    with pytest.raises(RecursionError):
        json.loads(nested)
    frame = workbook(tmp_path, [outcome()], [("terminal_pnl_witness:123", nested, "")])._load_bots()
    assert frame.iloc[0][ERROR] == "terminal_pnl_witness_reference_invalid"


def test_deeply_nested_receipt_json_rejects_without_crashing(witness):
    reference, receipt, *_ = witness
    depth = max(5000, sys.getrecursionlimit() + 100)
    nested = "[" * depth + "0" + "]" * depth
    with pytest.raises(RecursionError):
        json.loads(nested)
    receipt.write_text(nested, encoding="utf-8")
    reference["receipt_sha256"] = hashlib.sha256(receipt.read_bytes()).hexdigest()
    result = classify(outcome(**{REFERENCE: reference}))
    assert pd.isna(result["label"])
    assert result["reason"] == "terminal_pnl_witness_receipt_invalid"
