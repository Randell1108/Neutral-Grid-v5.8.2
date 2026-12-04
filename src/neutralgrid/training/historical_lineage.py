"""Immutable historical HMM lineage and deployment-symbol materialization.

The active ``hmm_artifact_version`` is rewritten by each HMM rotation/backfill.
``historical_lineage`` is the version that produced the row at first contact;
it is never restamped to the active version. This module builds that column
from the raw backtest rows and the original canonical-simulation rows, marks
unmatched rows ``unknown``, and labels each symbol as deployment-and-training
or training-only relative to the canonical workbook.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

HISTORICAL_LINEAGE_COLUMN = "historical_lineage"
HISTORICAL_LINEAGE_SOURCE_COLUMN = "historical_lineage_source"
UNKNOWN_LINEAGE = "unknown"
SYMBOL_COHORT_COLUMN = "symbol_cohort"
DEPLOYMENT_AND_TRAINING = "deployment_and_training"
TRAINING_ONLY = "training_only"


def _read_csv(path: Path, *, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise ValueError(f"Historical-lineage source not found: {path}")
    try:
        frame = pd.read_csv(path, low_memory=False)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"Cannot read historical-lineage source {path}: {exc}") from exc
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Historical-lineage source {path} is missing columns {missing}"
        )
    return frame


def _lineage_map(path: Path, key_column: str = "candidate_id") -> tuple[dict[str, str], int]:
    frame = _read_csv(path, columns=[key_column, "hmm_artifact_version"])
    keys = (
        cast(pd.Series, frame[key_column])
        .fillna("")
        .astype(str)
        .str.strip()
    )
    versions = (
        cast(pd.Series, frame["hmm_artifact_version"])
        .fillna("")
        .astype(str)
        .str.strip()
    )
    valid = keys.ne("") & versions.ne("") & ~versions.str.lower().isin({"nan", "none"})
    mapping: dict[str, str] = {}
    duplicates = 0
    for key, version in zip(keys[valid].tolist(), versions[valid].tolist()):
        if key in mapping and mapping[key] != version:
            duplicates += 1
            continue
        mapping.setdefault(key, version)
    return mapping, duplicates


def attach_historical_lineage(
    frame: pd.DataFrame,
    *,
    backtest_lineage_csv: Path | None = None,
    canonical_lineage_csv: Path | None = None,
    backtest_map: dict[str, str] | None = None,
    canonical_map: dict[str, str] | None = None,
    preserve_existing: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach immutable deployment-time HMM lineage.

    Source selection follows the row's provenance: canonical simulation rows
    use the original canonical map; all other rows use the raw backtest map.
    Unmatched rows become the literal ``unknown`` and are never stamped with the
    active HMM. Existing non-empty ``historical_lineage`` values are preserved.
    """
    out = frame.copy()
    if "candidate_id" not in out.columns:
        raise ValueError("Materialization requires the candidate_id column")
    backtest_conflicts = 0
    canonical_conflicts = 0
    if backtest_map is None:
        if backtest_lineage_csv is None:
            raise ValueError("backtest_lineage_csv or backtest_map is required")
        backtest_map, backtest_conflicts = _lineage_map(backtest_lineage_csv)
    if canonical_map is None:
        if canonical_lineage_csv is None:
            raise ValueError("canonical_lineage_csv or canonical_map is required")
        canonical_map, canonical_conflicts = _lineage_map(canonical_lineage_csv)

    keys = (
        cast(pd.Series, out["candidate_id"])
        .fillna("")
        .astype(str)
        .str.strip()
    )
    source_class = (
        cast(pd.Series, out["source_class"]).astype("string").fillna("").str.lower()
        if "source_class" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    canonical_rows = source_class.str.startswith("canonical_configuration_simulation")

    existing = (
        cast(pd.Series, out[HISTORICAL_LINEAGE_COLUMN])
        .astype("string")
        .fillna("")
        .str.strip()
        if HISTORICAL_LINEAGE_COLUMN in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    existing_valid = (
        existing.ne("")
        & ~existing.str.lower().isin({"nan", "none", UNKNOWN_LINEAGE})
        if preserve_existing
        else pd.Series(False, index=out.index, dtype=bool)
    )
    # A builder/backfill may have materialized historical_lineage FROM the
    # active version. That is not a historical value: if a provenance map has a
    # different version, the map must win. If no map exists, the active-stamped
    # value becomes unknown rather than being preserved as history.
    if "hmm_artifact_version" in out.columns:
        active = (
            cast(pd.Series, out["hmm_artifact_version"])
            .astype("string")
            .fillna("")
            .str.strip()
        )
        existing_active_stamped = existing_valid & existing.eq(active)
        existing_valid = existing_valid & ~existing_active_stamped
    else:
        existing_active_stamped = pd.Series(False, index=out.index, dtype=bool)

    canonical_values = keys.map(canonical_map)
    backtest_values = keys.map(backtest_map)
    chosen = pd.Series(index=out.index, dtype="object")
    chosen.loc[canonical_rows] = canonical_values.loc[canonical_rows]
    chosen.loc[~canonical_rows] = backtest_values.loc[~canonical_rows]
    chosen_source = pd.Series(
        np.where(canonical_rows, "canonical_original", "raw_backtest"),
        index=out.index,
        dtype="object",
    )
    # If the provenance-specific map is absent, use the other map rather than
    # inventing the active version; the source column records the fallback.
    fallback = chosen.isna()
    chosen.loc[fallback & canonical_rows] = backtest_values.loc[fallback & canonical_rows]
    chosen.loc[fallback & ~canonical_rows] = canonical_values.loc[fallback & ~canonical_rows]
    chosen_source = chosen_source.where(~fallback, "cross_source_fallback")

    preserved_mismatch = int(
        (
            canonical_rows
            & existing_valid
            & canonical_values.notna()
            & existing.ne(canonical_values.astype("string"))
        ).sum()
    )
    # For canonical simulation rows the canonical-original replay is the
    # authoritative "original HMM" source, not the live General deployment
    # record. If both exist and differ, the canonical-original map wins and the
    # mismatch is reported.
    map_authoritative = canonical_rows & canonical_values.notna()
    existing_valid = existing_valid & ~map_authoritative
    final = chosen.where(~existing_valid, existing)
    final_source = pd.Series(
        np.where(existing_valid, "preserved", chosen_source),
        index=out.index,
        dtype="object",
    )
    missing = final.isna() | final.astype(str).str.strip().eq("")
    final = final.astype("object").where(~missing, UNKNOWN_LINEAGE)
    final_source = final_source.where(~missing, "unknown")

    out[HISTORICAL_LINEAGE_COLUMN] = final.astype(str)
    out[HISTORICAL_LINEAGE_SOURCE_COLUMN] = final_source.astype(str)

    observed = out[HISTORICAL_LINEAGE_COLUMN].value_counts()
    report = {
        "input_rows": int(len(out)),
        "mapped_rows": int((out[HISTORICAL_LINEAGE_COLUMN] != UNKNOWN_LINEAGE).sum()),
        "unknown_rows": int((out[HISTORICAL_LINEAGE_COLUMN] == UNKNOWN_LINEAGE).sum()),
        "preserved_rows": int((out[HISTORICAL_LINEAGE_SOURCE_COLUMN] == "preserved").sum()),
        "active_stamped_rows_reclassified": int(existing_active_stamped.sum()),
        "raw_backtest_rows": int((out[HISTORICAL_LINEAGE_SOURCE_COLUMN] == "raw_backtest").sum()),
        "canonical_original_rows": int((out[HISTORICAL_LINEAGE_SOURCE_COLUMN] == "canonical_original").sum()),
        "cross_source_fallback_rows": int((out[HISTORICAL_LINEAGE_SOURCE_COLUMN] == "cross_source_fallback").sum()),
        "distinct_versions": int(observed.size),
        "versions": {str(k): int(v) for k, v in observed.items()},
        "backtest_source_conflicts": int(backtest_conflicts),
        "canonical_source_conflicts": int(canonical_conflicts),
        "preserved_canonical_mismatch_rows": int(preserved_mismatch),
        "active_hmm_restamped": bool(
            "hmm_artifact_version" in out.columns
            and (
                out[HISTORICAL_LINEAGE_COLUMN] == out["hmm_artifact_version"].astype(str)
            ).all()
            and out[HISTORICAL_LINEAGE_COLUMN].nunique() == 1
        ),
    }
    return out, report


def attach_symbol_cohort(
    frame: pd.DataFrame,
    *,
    workbook_path: Path | None = None,
    deployment_symbols: set[str] | None = None,
    sheet_name: str = "General",
    symbol_column: str = "symbol",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Classify each pool symbol against the deployment workbook universe."""
    if deployment_symbols is None:
        if workbook_path is None:
            raise ValueError("workbook_path or deployment_symbols is required")
        if not workbook_path.exists():
            raise ValueError(f"Canonical workbook not found: {workbook_path}")
        try:
            general = pd.read_excel(workbook_path, sheet_name=sheet_name)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read canonical workbook symbols: {exc}") from exc
        if symbol_column not in general.columns:
            raise ValueError(f"Canonical workbook sheet {sheet_name!r} lacks {symbol_column!r}")
        deployment = set(
            cast(pd.Series, general[symbol_column]).dropna().astype(str).str.strip()
        )
    else:
        deployment = {str(symbol).strip() for symbol in deployment_symbols}
    if symbol_column not in frame.columns:
        raise ValueError(f"Training pool lacks {symbol_column!r}")
    pool = set(
        cast(pd.Series, frame[symbol_column]).dropna().astype(str).str.strip()
    )
    out = frame.copy()
    out[SYMBOL_COHORT_COLUMN] = np.where(
        cast(pd.Series, out[symbol_column]).astype(str).str.strip().isin(deployment),
        DEPLOYMENT_AND_TRAINING,
        TRAINING_ONLY,
    )
    return out, {
        "deployment_symbols": int(len(deployment)),
        "training_symbols": int(len(pool)),
        "intersection": int(len(deployment & pool)),
        "training_only": int(len(pool - deployment)),
        "deployment_only": int(len(deployment - pool)),
        "training_only_symbols": sorted(pool - deployment),
        "deployment_only_symbols": sorted(deployment - pool),
        "cohort_counts": {
            str(k): int(v)
            for k, v in out[SYMBOL_COHORT_COLUMN].value_counts().items()
        },
    }
