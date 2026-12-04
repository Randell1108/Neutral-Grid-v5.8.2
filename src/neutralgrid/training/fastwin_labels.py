"""Observed evidence for live FASTWIN labels; no invented first-passage times."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from neutralgrid.models.meta_labeler import (
    ACTIVE_META_TARGET_CONTRACT,
    ACTIVE_META_TARGET_DURATION_MAX_HOURS,
    ACTIVE_META_TARGET_PNL_THRESHOLD_PCT,
    LEGACY_FASTWIN_TARGET_CONTRACT,
    LEGACY_FASTWIN_TARGET_DURATION_MAX_HOURS,
)


TERMINAL_PNL_WITNESS_REFERENCE = "hlabel_detail_terminal_pnl_witness_reference"
TERMINAL_PNL_WITNESS_ERROR = "hlabel_detail_terminal_pnl_witness_error"
TERMINAL_PNL_WITNESS_REFERENCE_SCHEMA = "terminal_pnl_witness_reference_v1"


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def validate_terminal_pnl_witness_reference(
    reference: Any, *, expected_row: Mapping[str, Any],
) -> dict[str, Any]:
    """Reopen a contained, hash-bound receipt and recompute its source proof.

    The protected metadata carries a reference, never a trusted numeric label.
    This runs both at ingestion and classification so a changed source or an
    arbitrary DataFrame flag cannot reuse a previously accepted scalar result.
    """
    if not isinstance(reference, Mapping) or set(reference) != {
        "schema", "receipt_path", "receipt_sha256", "project_root",
    } or reference.get("schema") != TERMINAL_PNL_WITNESS_REFERENCE_SCHEMA:
        raise ValueError("terminal_pnl_witness_reference_invalid")
    root_value, relative = reference.get("project_root"), reference.get("receipt_path")
    digest = reference.get("receipt_sha256")
    if not isinstance(root_value, str) or not isinstance(relative, str) or not relative \
            or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("terminal_pnl_witness_reference_invalid")
    root = Path(root_value)
    relative_path = Path(relative)
    if not root.is_absolute() or relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("terminal_pnl_witness_receipt_path_invalid")
    from neutralgrid.data.terminal_pnl_witness import (
        validate_local_evidence_path,
        validate_terminal_pnl_witness,
    )

    try:
        root = validate_local_evidence_path(root)
        path = validate_local_evidence_path(root / relative_path)
    except ValueError:
        raise ValueError("terminal_pnl_witness_receipt_path_invalid") from None
    except (OSError, RuntimeError):
        raise ValueError("terminal_pnl_witness_receipt_unavailable") from None
    if not path.is_relative_to(root) or path == root:
        raise ValueError("terminal_pnl_witness_receipt_path_invalid")
    try:
        if not path.is_file() or path.stat().st_size > 32_000_000:
            raise ValueError("terminal_pnl_witness_receipt_invalid")
        payload = path.read_bytes()
    except OSError:
        raise ValueError("terminal_pnl_witness_receipt_unavailable") from None
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("terminal_pnl_witness_receipt_hash_mismatch")
    try:
        certificate = json.loads(payload, object_pairs_hook=_unique_json_object)
    except (ValueError, UnicodeError, RecursionError):
        raise ValueError("terminal_pnl_witness_receipt_invalid") from None
    if not isinstance(certificate, dict):
        raise ValueError("terminal_pnl_witness_receipt_invalid")
    try:
        validated = validate_terminal_pnl_witness(certificate, project_root=root, expected_row=expected_row)
    except (ValueError, TypeError, KeyError, OSError, OverflowError):
        raise ValueError("terminal_pnl_witness_validation_failed") from None
    if not isinstance(validated, dict) or validated.get("schema_version") != "validated_terminal_pnl_witness_v1" \
            or validated.get("label") != 1:
        raise ValueError("terminal_pnl_witness_validation_failed")
    return validated


def _missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, str):
        return not value.strip()
    return isinstance(value, (float, np.floating)) and bool(np.isnan(value))


def _number(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, int, float, np.integer, np.floating)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if np.isfinite(number) else None


def _time(value: Any) -> pd.Timestamp | None:
    # Numeric timestamps have no declared unit here; never interpret as epochs.
    if _missing(value) or isinstance(value, (bool, int, float, np.number)):
        return None
    try:
        parsed = pd.to_datetime(value, utc=True, errors="coerce")
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if isinstance(parsed, pd.Timestamp) and not pd.isna(parsed) else None


def classify_live_fastwin_evidence(frame: pd.DataFrame, *, pnl_col: str) -> pd.DataFrame:
    """Classify outcomes after identity/feature admission, keeping unknowns null.

    A recorded terminal net PnL >=3% by seven hours proves a positive binary
    target. The end is an upper bound on first attainment, not an exact time.
    A lower final PnL or a later end cannot prove a negative. Supplied path
    evidence is retained, but invalid or contradictory evidence fails closed.
    """
    records: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        result: dict[str, Any] = dict(label=np.nan, basis="unresolved", reason="target_evidence_missing", upper_bound_hours=np.nan)
        witness = None
        witness_error = row.get(TERMINAL_PNL_WITNESS_ERROR)
        reference = row.get(TERMINAL_PNL_WITNESS_REFERENCE)
        if not _missing(witness_error):
            result["reason"] = str(witness_error)
            records.append(result)
            continue
        if not _missing(reference):
            try:
                witness = validate_terminal_pnl_witness_reference(reference, expected_row=row.to_dict())
            except ValueError as exc:
                result["reason"] = str(exc)
                records.append(result)
                continue
        witness_hours = _number(witness.get("upper_bound_hours")) if witness is not None else None
        if witness is not None and (witness_hours is None or not 0 < witness_hours <= LEGACY_FASTWIN_TARGET_DURATION_MAX_HOURS):
            result["reason"] = "terminal_pnl_witness_outside_target_horizon"
            records.append(result)
            continue
        pnl = _number(row.get(pnl_col))
        start, end = _time(row.get("start_time_utc")), _time(row.get("end_time_utc"))
        lifetime = end - start if start is not None and end is not None else None
        elapsed = lifetime.total_seconds() / 3600 if lifetime is not None else None
        recorded_end = str(row.get("t1_source", "")) == "recorded_bot_end"
        synthetic = row.get("t1_is_synthetic")
        nonsynthetic = isinstance(synthetic, (bool, np.bool_)) and not bool(synthetic)
        terminal_positive = (
            pnl is not None and pnl >= ACTIVE_META_TARGET_PNL_THRESHOLD_PCT
            and lifetime is not None and pd.Timedelta(0) < lifetime <= pd.Timedelta(hours=LEGACY_FASTWIN_TARGET_DURATION_MAX_HOURS)
            and recorded_end and nonsynthetic and _time(row.get("t1")) == end
        )
        raw_time = row.get("time_to_target_hours")
        target_flag = row.get("target_reached")
        flag_valid = isinstance(target_flag, (bool, np.bool_, int, float, np.integer, np.floating)) and target_flag in (0, 1)
        target_false = flag_valid and target_flag == 0
        if pnl is None:
            result["reason"] = "invalid_or_missing_net_pnl"
        elif not _missing(target_flag) and not flag_valid:
            result["reason"] = "invalid_target_flag"
        elif not _missing(raw_time):
            crossing = _number(raw_time)
            if crossing is None or crossing < 0 or (elapsed is not None and crossing > elapsed):
                result["reason"] = "invalid_time_to_target"
            elif target_false or ((terminal_positive or witness is not None) and crossing > LEGACY_FASTWIN_TARGET_DURATION_MAX_HOURS) \
                    or (witness_hours is not None and crossing > witness_hours):
                result["reason"] = "conflicting_target_evidence"
            else:
                result.update(label=int(crossing <= LEGACY_FASTWIN_TARGET_DURATION_MAX_HOURS),
                              basis="observed_time_to_target", reason="", upper_bound_hours=crossing)
        elif (terminal_positive or witness is not None) and target_false:
            result["reason"] = "conflicting_target_evidence"
        elif witness is not None:
            result.update(label=1, basis="verified_terminal_pnl_witness", reason="", upper_bound_hours=witness_hours)
        elif terminal_positive:
            result.update(label=1, basis="terminal_net_pnl_within_horizon", reason="", upper_bound_hours=elapsed)
        records.append(result)
    return pd.DataFrame(records, index=frame.index, columns=pd.Index(["label", "basis", "reason", "upper_bound_hours"]))


def classify_live_realized_fastwin_evidence(
    frame: pd.DataFrame, *, pnl_col: str,
) -> pd.DataFrame:
    """Classify realized +3% under the 6h holding limit from completed live bots.

    A completed bot whose recorded lifetime is at most six hours and whose
    realized net PnL is at least +3% is a positive. A completed bot within the
    holding limit whose realized net PnL is below +3% is a negative: unlike the
    legacy first-touch target, the realized result is known. A bot that ran
    past six hours, or whose end is synthetic/unverified, remains unresolved;
    the outcome at six hours cannot be reconstructed safely from the final PnL.
    """
    records: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        result: dict[str, Any] = dict(
            label=np.nan, basis="unresolved", reason="target_evidence_missing",
            upper_bound_hours=np.nan,
        )
        witness = None
        witness_error = row.get(TERMINAL_PNL_WITNESS_ERROR)
        reference = row.get(TERMINAL_PNL_WITNESS_REFERENCE)
        if not _missing(witness_error):
            result["reason"] = str(witness_error)
            records.append(result)
            continue
        if not _missing(reference):
            try:
                witness = validate_terminal_pnl_witness_reference(
                    reference, expected_row=row.to_dict()
                )
            except ValueError as exc:
                result["reason"] = str(exc)
                records.append(result)
                continue
        witness_hours = _number(witness.get("upper_bound_hours")) if witness is not None else None
        if witness is not None and (
            witness_hours is None
            or not 0 < witness_hours <= ACTIVE_META_TARGET_DURATION_MAX_HOURS
        ):
            result["reason"] = "terminal_pnl_witness_outside_holding_limit"
            records.append(result)
            continue
        pnl = _number(row.get(pnl_col))
        start, end = _time(row.get("start_time_utc")), _time(row.get("end_time_utc"))
        lifetime = end - start if start is not None and end is not None else None
        elapsed = lifetime.total_seconds() / 3600 if lifetime is not None else None
        recorded_end = str(row.get("t1_source", "")) == "recorded_bot_end"
        synthetic = row.get("t1_is_synthetic")
        nonsynthetic = isinstance(synthetic, (bool, np.bool_)) and not bool(synthetic)
        verified_end = (
            lifetime is not None
            and pd.Timedelta(0) < lifetime
            and recorded_end
            and nonsynthetic
            and _time(row.get("t1")) == end
        )
        if pnl is None:
            result["reason"] = "invalid_or_missing_net_pnl"
        elif witness is not None:
            result.update(
                label=1, basis="verified_terminal_pnl_witness",
                reason="", upper_bound_hours=witness_hours,
            )
        elif not verified_end:
            result["reason"] = "verified_terminal_end_missing"
        elif elapsed is None or elapsed > ACTIVE_META_TARGET_DURATION_MAX_HOURS:
            result["reason"] = "outside_holding_limit"
        elif pnl >= ACTIVE_META_TARGET_PNL_THRESHOLD_PCT:
            result.update(
                label=1, basis="realized_net_pnl_within_holding_limit",
                reason="", upper_bound_hours=elapsed,
            )
        else:
            result.update(
                label=0, basis="realized_net_pnl_below_threshold",
                reason="", upper_bound_hours=elapsed,
            )
        records.append(result)
    return pd.DataFrame(
        records, index=frame.index,
        columns=pd.Index(["label", "basis", "reason", "upper_bound_hours"]),
    )


def admit_live_fastwin_rows(
    frame: pd.DataFrame,
    *,
    pnl_col: str,
    target_contract: str = ACTIVE_META_TARGET_CONTRACT,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Exclude unresolved labels before they can replace a valid backtest row."""
    if target_contract == LEGACY_FASTWIN_TARGET_CONTRACT:
        evidence = classify_live_fastwin_evidence(frame, pnl_col=pnl_col)
    else:
        evidence = classify_live_realized_fastwin_evidence(frame, pnl_col=pnl_col)
    admitted = cast(pd.Series, evidence["label"]).notna()
    selected = cast(pd.DataFrame, frame.loc[admitted].copy())
    for source, destination in (
        ("label", "hlabel_detail_fastwin_target"),
        ("basis", "hlabel_detail_fastwin_evidence_basis"),
        ("upper_bound_hours", "hlabel_detail_fastwin_upper_bound_hours"),
    ):
        selected[destination] = evidence.loc[admitted, source]
    excluded: list[dict[str, str]] = []
    for position in np.flatnonzero(~np.asarray(admitted, dtype=bool)):
        row, detail = frame.iloc[int(position)], evidence.iloc[int(position)]
        excluded.append({"strategy_id": str(row.get("strategy_id", "")),
                         "candidate_id": str(row.get("candidate_id", "")),
                         "symbol": str(row.get("symbol", "")), "reason": str(detail["reason"])})
    return selected, dict(input_live_count=len(frame), admitted_live_count=len(selected),
                         terminal_evidence_positive_count=int(
                             evidence["basis"].isin([
                                 "terminal_net_pnl_within_horizon",
                                 "realized_net_pnl_within_holding_limit",
                             ]).sum()
                         ),
                         verified_terminal_pnl_witness_positive_count=int((evidence["basis"] == "verified_terminal_pnl_witness").sum()),
                         excluded_unresolved_live_count=len(excluded), excluded_live_rows=excluded)
