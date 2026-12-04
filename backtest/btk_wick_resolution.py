"""Classify wick-direction evidence from retrieved aggregate trades.

Evidence-only: this module does not restamp authority or replay the engine.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def resolve_wick_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    levels: dict[str, Any] = {}
    statuses: list[str] = []
    for level, crossing in (receipt.get("crossings") or {}).items():
        above = crossing.get("first_at_or_above")
        below = crossing.get("first_at_or_below")
        if above and below:
            if int(above["T"]) == int(below["T"]):
                status = "equal_event"
            elif int(above["T"]) < int(below["T"]):
                status = "above_first"
            else:
                status = "below_first"
        elif above:
            status = "above_only"
        elif below:
            status = "below_only"
        else:
            status = "no_crossing"
        statuses.append(status)
        levels[str(level)] = {
            "status": status,
            "above": above,
            "below": below,
        }
    overall = "unresolved_equal_event" if "equal_event" in statuses else "resolved"
    return {
        "candidate_id": receipt.get("candidate_id"),
        "minute_start_utc": receipt.get("minute_start_utc"),
        "overall": overall,
        "levels": levels,
    }


def resolve_candidate_evidence(candidate_dir: Path) -> dict[str, Any]:
    results = []
    for receipt_path in sorted(Path(candidate_dir).glob("*/receipt.json")):
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        results.append(resolve_wick_receipt(receipt))
    counts: dict[str, int] = {}
    for item in results:
        for level in item["levels"].values():
            counts[level["status"]] = counts.get(level["status"], 0) + 1
    return {
        "candidate_id": Path(candidate_dir).name,
        "minutes": len(results),
        "level_status_counts": dict(sorted(counts.items())),
        "results": results,
    }

