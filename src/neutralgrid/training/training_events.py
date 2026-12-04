"""Deduplication and provenance precedence for training events.

One candidate_id is one canonical/backtest event. A live execution is a
distinct event keyed by strategy_id: two live strategies sharing a candidate_id
must never collapse into one training event. Live evidence supersedes the
candidate's canonical-simulation and backtest rows. If the non-live rows for one
candidate disagree on the realized label, the group is excluded until provenance
is resolved. Repeated live-strategy rows with a non-identical payload fail
closed; identical duplicates collapse.
"""

from __future__ import annotations

import hashlib
from typing import Any, cast

import numpy as np
import pandas as pd

_SOURCE_PRECEDENCE = {
    "live": 3,
    "canonical_simulation": 2,
    "canonical_configuration_simulation_v1": 2,
    "backtest": 1,
}


def _source_rank(series: pd.Series) -> pd.Series:
    normalized = series.astype("string").fillna("").str.strip().str.lower()
    return normalized.map(_SOURCE_PRECEDENCE).fillna(1).astype(int)


def _training_event_id(frame: pd.DataFrame) -> pd.Series:
    if "training_event_id" in frame.columns:
        existing = frame["training_event_id"].astype("string").fillna("").str.strip()
    else:
        existing = pd.Series("", index=frame.index, dtype="string")
    candidate = frame["candidate_id"].astype("string").fillna("").str.strip()
    source = (
        frame["source"].astype("string").fillna("").str.strip().str.lower()
        if "source" in frame.columns
        else pd.Series("", index=frame.index, dtype="string")
    )
    strategy = (
        frame["strategy_id"].astype("string").fillna("").str.strip()
        if "strategy_id" in frame.columns
        else pd.Series("", index=frame.index, dtype="string")
    )
    # One candidate_id is one canonical/backtest event. A live execution is a
    # distinct event keyed by strategy_id: two live strategies sharing a
    # candidate_id must never collapse into one training event.
    derived = pd.Series(candidate, index=frame.index, dtype="object")
    derived = derived.where(~(source.eq("live") & strategy.ne("")), "live:" + strategy)
    return existing.where(existing.ne(""), derived)


TRAINING_EVENT_SCHEMA_VERSION = "training_event_v1"


def derive_training_event_id(
    candidate_id: Any,
    *,
    source: Any = "backtest",
    strategy_id: Any = "",
) -> str:
    """Return the canonical event identity for one training record.

    Live executions are keyed by strategy ID so distinct live strategies that
    share a candidate remain distinct events. Canonical/backtest records are
    keyed by the normalized candidate ID.
    """
    cand = "" if candidate_id is None else str(candidate_id).strip()
    if cand.lower() == "nan":
        cand = ""
    src = "" if source is None else str(source).strip().lower()
    strat = "" if strategy_id is None else str(strategy_id).strip()
    if src == "live" and strat:
        return f"live:{strat}"
    return cand


def assign_training_event_ids(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach the stable event identity used by deduplication/audit."""
    out = frame.copy()
    out["training_event_id"] = _training_event_id(out)
    return out


def deduplicate_labeled_events(
    frame: pd.DataFrame,
    *,
    label_column: str,
    candidate_column: str = "candidate_id",
    source_column: str = "source",
    timestamp_column: str = "start_time_utc",
    return_receipts: bool = False,
) -> Any:
    """Return one row per event, preserving distinct live executions.

    Live rows are keyed by strategy_id; canonical/backtest rows by candidate_id.
    Live evidence supersedes non-live rows for the same candidate. Missing
    identity is preserved as a row-level event. Contradictory non-live labels
    exclude the group; conflicting repeated live payloads raise.
    """
    if candidate_column not in frame.columns:
        raise ValueError(f"Deduplication requires {candidate_column!r}")
    if label_column not in frame.columns:
        raise ValueError(f"Deduplication requires {label_column!r}")
    out = frame.copy().reset_index(drop=True)
    out["training_event_id"] = _training_event_id(out)
    source_series = (
        cast(pd.Series, out[source_column]).astype("string").fillna("").str.strip().str.lower()
        if source_column in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    strategy_series = (
        cast(pd.Series, out["strategy_id"]).astype("string").fillna("").str.strip()
        if "strategy_id" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    candidate_series = cast(pd.Series, out[candidate_column]).astype("string").fillna("").str.strip()
    candidate_valid = candidate_series.ne("") & candidate_series.str.lower().ne("nan")
    live_key = source_series.eq("live") & strategy_series.ne("")
    fallback_key = pd.Series(
        [f"__row_{i}" for i in range(len(out))], index=out.index, dtype="object"
    )
    group_key = candidate_series.where(
        candidate_valid,
        pd.Series(
            np.where(live_key, "live:" + strategy_series, fallback_key),
            index=out.index,
            dtype="object",
        ),
    )
    labels = pd.to_numeric(out[label_column], errors="coerce")
    source_rank = _source_rank(
        cast(pd.Series, out[source_column])
        if source_column in out.columns
        else pd.Series("", index=out.index)
    )
    if timestamp_column in out.columns:
        timestamps = pd.to_datetime(
            out[timestamp_column], utc=True, errors="coerce", format="mixed"
        )
    else:
        timestamps = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
    out = out.assign(
        _dedup_label=labels,
        _dedup_source_rank=source_rank,
        _dedup_timestamp=timestamps,
        _dedup_source=source_series,
        _dedup_strategy=strategy_series,
        _dedup_group_key=group_key,
    )

    keep_positions: list[int] = []
    conflicting_groups: list[str] = []
    conflicting_rows = 0
    collapsed_rows = 0
    duplicate_groups = 0
    duplicate_rows = 0
    precedence_applied = 0
    missing_label_groups = 0
    distinct_live_events = 0
    repeated_live_groups = 0
    dispositions = pd.Series("kept", index=out.index, dtype="object")
    reasons = pd.Series("", index=out.index, dtype="object")
    for candidate, group in out.groupby("_dedup_group_key", sort=False, dropna=False):
        if len(group) == 1:
            keep_positions.append(int(group.index[0]))
            continue
        duplicate_groups += 1
        duplicate_rows += len(group)
        live_mask = group["_dedup_source"].eq("live") & group["_dedup_strategy"].ne("")
        if bool(live_mask.any()):
            live_rows = group.loc[live_mask]
            non_live_rows = group.loc[~live_mask]
            for strategy_id, strat_group in live_rows.groupby(
                "_dedup_strategy", sort=False, dropna=False
            ):
                ordered_live = strat_group.sort_values(
                    ["_dedup_timestamp", "training_event_id"],
                    ascending=[False, False],
                    kind="stable",
                    na_position="last",
                )
                chosen_live = int(ordered_live.index[0])
                if len(strat_group) > 1:
                    repeated_live_groups += 1
                    payload = strat_group.drop(
                        columns=[
                            column
                            for column in strat_group.columns
                            if column.startswith("_dedup_") or column == "training_event_id"
                        ],
                        errors="ignore",
                    )
                    if len(payload.astype("string").drop_duplicates()) > 1:
                        raise ValueError(
                            "Conflicting repeated live strategy event: "
                            f"{strategy_id!r}"
                        )
                    collapsed_rows += len(strat_group) - 1
                    duplicates = [
                        int(index)
                        for index in strat_group.index
                        if int(index) != chosen_live
                    ]
                    dispositions.loc[duplicates] = "collapsed_exact_duplicate"
                    reasons.loc[duplicates] = "identical_live_receipt"
                keep_positions.append(chosen_live)
                distinct_live_events += 1
            if len(non_live_rows):
                precedence_applied += 1
                collapsed_rows += len(non_live_rows)
                dispositions.loc[non_live_rows.index] = "dropped_non_live_for_live"
                reasons.loc[non_live_rows.index] = "live_precedence"
            continue
        unique_labels = group["_dedup_label"].dropna().unique()
        if group["_dedup_label"].isna().any() or len(unique_labels) != 1:
            if len(unique_labels) > 1:
                conflicting_groups.append(str(candidate))
                dispositions.loc[group.index] = "excluded_conflicting_labels"
                reasons.loc[group.index] = "contradictory_labels"
            else:
                missing_label_groups += 1
                dispositions.loc[group.index] = "excluded_missing_label"
                reasons.loc[group.index] = "missing_label"
            conflicting_rows += len(group)
            continue
        ordered = group.sort_values(
            ["_dedup_source_rank", "_dedup_timestamp", "training_event_id"],
            ascending=[False, False, False],
            kind="stable",
            na_position="last",
        )
        chosen = int(ordered.index[0])
        keep_positions.append(chosen)
        collapsed_rows += len(group) - 1
        dropped = [int(index) for index in group.index if int(index) != chosen]
        if int(ordered["_dedup_source_rank"].nunique()) > 1:
            precedence_applied += 1
            dispositions.loc[dropped] = "dropped_lower_precedence"
            reasons.loc[dropped] = "source_precedence"
        elif dropped:
            dispositions.loc[dropped] = "dropped_latest_receipt"
            reasons.loc[dropped] = "repeated_receipt_latest"

    kept = out.loc[keep_positions].sort_index().copy()
    kept = kept.drop(
        columns=[
            "_dedup_label",
            "_dedup_source_rank",
            "_dedup_timestamp",
            "_dedup_source",
            "_dedup_strategy",
            "_dedup_group_key",
        ],
        errors="ignore",
    )
    report = {
        "input_rows": int(len(out)),
        "output_rows": int(len(kept)),
        "duplicate_groups": int(duplicate_groups),
        "duplicate_rows": int(duplicate_rows),
        "conflicting_groups": int(len(conflicting_groups)),
        "conflicting_candidate_ids": sorted(conflicting_groups),
        "conflicting_rows_excluded": int(conflicting_rows),
        "missing_label_groups": int(missing_label_groups),
        "duplicate_rows_collapsed": int(collapsed_rows),
        "source_precedence_applied_groups": int(precedence_applied),
        "distinct_live_events_out": int(distinct_live_events),
        "repeated_live_groups": int(repeated_live_groups),
        "missing_identity_rows": int((~candidate_valid & ~live_key).sum()),
        "conflicting_live_groups": 0,
        "unique_candidate_ids_out": int(kept[candidate_column].nunique()),
    }
    kept_set = {int(index) for index in keep_positions}
    receipts = pd.DataFrame(
        {
            "training_event_id": out["training_event_id"].astype("string"),
            "candidate_id": out[candidate_column],
            "source": (
                out[source_column]
                if source_column in out.columns
                else pd.Series("", index=out.index, dtype="string")
            ),
            "strategy_id": (
                out["strategy_id"]
                if "strategy_id" in out.columns
                else pd.Series("", index=out.index, dtype="string")
            ),
            "label": out[label_column],
            "disposition": dispositions,
            "reason": reasons,
            "kept": [int(index) in kept_set for index in out.index],
        }
    )
    report["receipt_rows"] = int(len(receipts))
    report["kept_rows"] = int(receipts["kept"].sum())
    if return_receipts:
        return kept, report, receipts
    return kept, report


def summarize_dedup_receipts(receipts: pd.DataFrame | None) -> dict[str, Any]:
    """Return a JSON-safe receipt summary for promotion metadata."""
    if receipts is None or receipts.empty:
        return {"rows": 0, "kept": 0, "dispositions": {}, "sha256": None}
    payload = receipts.to_csv(index=False).encode("utf-8")
    dispositions = (
        receipts["disposition"].astype("string").fillna("").value_counts().to_dict()
    )
    return {
        "rows": int(len(receipts)),
        "kept": int(receipts["kept"].sum()),
        "dispositions": {str(key): int(value) for key, value in dispositions.items()},
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
