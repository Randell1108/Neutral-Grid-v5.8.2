"""Read-only coverage inventory and retained-evidence replay for pool rows.

It records what evidence exists and replays it locally; it never changes
authority, labels, or pool rows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from backtest.btk_finer_resolution import AggTrade, MinuteBar, resolve_stop_vs_grid


def _ambiguity_reasons(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return [{"reason": value.strip()}]
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
        if isinstance(parsed, dict):
            return [parsed]
    return []


def replay_finer_resolution(evidence_dir: Path) -> dict[str, Any]:
    """Replay the retained stop/grid ordering; never restamp authority."""
    try:
        directory = Path(evidence_dir)
        receipt = json.loads(
            (directory / "resolution_receipt.json").read_text(encoding="utf-8")
        )
        crossings = receipt.get("first_trade_crossings", {})
        stop = crossings.get("stop", {})
        grid = crossings.get("grid_upper", {})
        stop_price = float(stop["threshold"])
        grid_price = float(grid["threshold"])
        raw_trades = json.loads(
            (directory / "agg_trades.json").read_text(encoding="utf-8")
        )
        trades = [
            AggTrade(int(item["a"]), int(item["T"]), float(item["p"]))
            for item in raw_trades
        ]
        klines = json.loads(
            (directory / "klines_1m.json").read_text(encoding="utf-8")
        )
        bar_row = next(
            (
                row
                for row in klines
                if int(row[0]) <= trades[0].timestamp_ms <= int(row[6])
            ),
            None,
        )
        if bar_row is None:
            return {"status": "unresolved", "reason": "unresolved_bar_not_found"}
        bar = MinuteBar(
            open_ms=int(bar_row[0]),
            close_ms=int(bar_row[6]) + 1,
            open=float(bar_row[1]),
            high=float(bar_row[2]),
            low=float(bar_row[3]),
            close=float(bar_row[4]),
        )
        result = resolve_stop_vs_grid(
            bar,
            trades,
            stop_price=stop_price,
            grid_price=grid_price,
            stop_side="above",
            grid_side="above",
        )
        return {
            "status": result.status,
            "reason": result.reason,
            "stop_trade_id": result.stop_trade_id,
            "grid_trade_id": result.grid_trade_id,
            "stop_timestamp_ms": result.stop_timestamp_ms,
            "grid_timestamp_ms": result.grid_timestamp_ms,
            "lead_ms": result.lead_ms,
            "trade_count": result.trade_count,
            "inventory_side": result.inventory_side,
        }
    except Exception as exc:
        return {"status": "unresolved", "reason": f"resolver_error:{type(exc).__name__}"}


def build_coverage_receipt(
    frame: pd.DataFrame,
    *,
    evidence_dirs: Mapping[str, Path] | None = None,
    replay_evidence: bool = False,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        candidate_id = str(row.get("candidate_id", "")).strip()
        authoritative = str(row.get("is_authoritative", "")).strip().lower() in {
            "true",
            "1",
        }
        reasons = _ambiguity_reasons(row.get("execution_ambiguity_reasons"))
        classes = sorted(
            {str(item.get("reason", "")).strip() for item in reasons if item.get("reason")}
        )
        evidence = evidence_dirs.get(candidate_id) if evidence_dirs else None
        evidence_present = bool(evidence is not None and Path(evidence).exists())
        resolution: dict[str, Any] = {}
        if authoritative:
            status = "authoritative"
        elif not reasons:
            status = "unresolved_missing_ambiguity_receipt"
        elif evidence_present and replay_evidence:
            resolution = replay_finer_resolution(Path(evidence))
            status = "evidence_present_replayed"
        elif evidence_present:
            status = "evidence_present_unreplayed"
        else:
            status = "unresolved_missing_finer_evidence"
        records.append(
            {
                "candidate_id": candidate_id,
                "is_authoritative": authoritative,
                "ambiguity_classes": ";".join(classes),
                "ambiguity_count": len(reasons),
                "evidence_present": evidence_present,
                "coverage_status": status,
                "resolver_status": resolution.get("status"),
                "resolver_reason": resolution.get("reason"),
                "resolver_stop_trade_id": resolution.get("stop_trade_id"),
                "resolver_grid_trade_id": resolution.get("grid_trade_id"),
                "resolver_lead_ms": resolution.get("lead_ms"),
            }
        )
    return pd.DataFrame(records)


def summarize_coverage(receipt: pd.DataFrame) -> dict[str, Any]:
    if receipt.empty:
        return {"attempted": 0, "status_counts": {}, "ambiguity_counts": {}}
    status_counts = (
        receipt["coverage_status"].astype("string").value_counts().to_dict()
    )
    ambiguity_counts: dict[str, int] = {}
    for value in receipt["ambiguity_classes"].astype("string").fillna(""):
        for item in str(value).split(";"):
            key = item.strip()
            if key:
                ambiguity_counts[key] = ambiguity_counts.get(key, 0) + 1
    return {
        "attempted": int(len(receipt)),
        "status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "ambiguity_counts": dict(sorted(ambiguity_counts.items())),
    }

