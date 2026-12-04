from __future__ import annotations

from pathlib import Path

import pandas as pd

from backtest.btk_coverage_receipt import build_coverage_receipt, summarize_coverage


def test_coverage_statuses_are_explicit() -> None:
    frame = pd.DataFrame(
        [
            {"candidate_id": "A", "is_authoritative": True, "execution_ambiguity_reasons": []},
            {
                "candidate_id": "B",
                "is_authoritative": False,
                "execution_ambiguity_reasons": [{"reason": "execution_stop_intrabar_order"}],
            },
            {
                "candidate_id": "C",
                "is_authoritative": False,
                "execution_ambiguity_reasons": [{"reason": "wick_direction_unresolved"}],
            },
            {"candidate_id": "D", "is_authoritative": False, "execution_ambiguity_reasons": []},
        ]
    )
    receipt = build_coverage_receipt(frame, evidence_dirs={"B": Path(".")})
    status = dict(zip(receipt["candidate_id"], receipt["coverage_status"]))
    assert status == {
        "A": "authoritative",
        "B": "evidence_present_unreplayed",
        "C": "unresolved_missing_finer_evidence",
        "D": "unresolved_missing_ambiguity_receipt",
    }
    assert summarize_coverage(receipt)["status_counts"]["authoritative"] == 1


def test_real_cohort_replays_nxpc_without_restamping_authority() -> None:
    path = Path(
        "data/production_readiness_20261112/fresh_pool_20261111_full_day_run1/backtest_results_20261113.csv"
    )
    if not path.exists():
        return
    frame = pd.read_csv(path, encoding="utf-8-sig")
    evidence_root = path.parent / "finer_resolution_nxpc"
    nxpc_id = str(frame.loc[frame["symbol"].eq("NXPCUSDT"), "candidate_id"].iloc[0])
    receipt = build_coverage_receipt(
        frame,
        evidence_dirs={nxpc_id: evidence_root},
        replay_evidence=True,
    )
    summary = summarize_coverage(receipt)
    assert summary["attempted"] == 11
    assert summary["status_counts"]["authoritative"] == 3
    assert summary["status_counts"]["evidence_present_replayed"] == 1
    assert summary["status_counts"]["unresolved_missing_finer_evidence"] == 7
    nxpc = receipt.loc[receipt["candidate_id"].eq(nxpc_id)].iloc[0]
    assert nxpc["is_authoritative"] == False
    assert nxpc["resolver_status"] == "stop_first"
    assert nxpc["resolver_stop_trade_id"] == 71008494
    assert nxpc["resolver_grid_trade_id"] == 71008501
    assert nxpc["resolver_lead_ms"] == 2064

