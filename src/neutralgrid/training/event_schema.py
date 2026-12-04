"""Schema 1 event-record enrichment and validation.

Derives the identity, interval, outcome, and lineage fields required by the
production pool contract. It preserves source evidence, never restamps
historical rows, and never substitutes y for the active target.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_SCHEMA_VERSION = "schema1-v1"
T1_SOURCES = {
    "engine_horizon",
    "engine_truncated_end",
    "synthetic_horizon",
    "synthetic_truncated_duration",
    "recorded_bot_end",
    "canonical_configuration_simulation_v1",
    "unavailable",
}
HOLDING_SOURCES = {
    "reported_duration_hours",
    "observed_window_hours",
    "max_holding_bars_cap",
    # Retained so rows stamped before the AFML measurement precedence fix
    # remain loadable and auditable (never re-stamped).
    "max_holding_bars",
    "legacy_duration_hours",
    "unavailable",
}
PNL_BASES = {"net", "realized_net", "unavailable"}


def _string(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series("", index=frame.index, dtype="string")
    return cast_string(frame[column])


def cast_string(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").str.strip()


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _boolean(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(False, index=frame.index, dtype=bool)
    values = frame[column]
    if values.dtype == bool:
        return values.fillna(False).astype(bool)
    normalized = values.astype("string").fillna("").str.strip().str.lower()
    return normalized.isin({"true", "1", "yes", "y"})


def _select_pnl(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    pnl = pd.Series(np.nan, index=frame.index, dtype=float)
    basis = pd.Series("unavailable", index=frame.index, dtype="object")
    source = pd.Series("", index=frame.index, dtype="object")
    for column, selected_basis in (
        ("net_pnl_pct", "net"),
        ("pnl_pct", "net"),
        ("realized_net_pnl_pct", "realized_net"),
    ):
        if column not in frame.columns:
            continue
        values = _numeric(frame, column)
        use = pnl.isna() & values.notna()
        pnl = pnl.mask(use, values)
        basis = basis.mask(use, selected_basis)
        source = source.mask(use, column)
    return pnl, basis, source


def _resolve_holding(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    reported = _numeric(frame, "reported_duration_hours")
    reported = reported.where(reported > 0.0)
    window = _numeric(frame, "duration_hours")
    window = window.where(window > 0.0)
    bars = _numeric(frame, "max_holding_bars") / 60.0
    # AFML measurement precedence: the observed event interval before the
    # policy cap. max_holding_bars states when inventory is force-closed; it
    # is not evidence that the outcome was observed at that age.
    holding = reported.copy()
    source = pd.Series("unavailable", index=frame.index, dtype="object")
    source = source.mask(holding.notna(), "reported_duration_hours")
    use = holding.isna() & window.notna()
    holding = holding.mask(use, window)
    source = source.mask(use, "observed_window_hours")
    use = holding.isna() & bars.notna()
    holding = holding.mask(use, bars)
    source = source.mask(use, "max_holding_bars_cap")
    source = source.mask(holding.isna(), "unavailable")
    return holding, source, reported


def _target_fields(
    frame: pd.DataFrame,
    pnl: pd.Series,
    holding: pd.Series,
    pnl_source: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    from neutralgrid.models.meta_labeler import (
        ACTIVE_META_TARGET_DURATION_MAX_HOURS,
        ACTIVE_META_TARGET_PNL_THRESHOLD_PCT,
    )

    source = _string(frame, "source").str.lower()
    observable = pd.Series(False, index=frame.index, dtype=bool)
    target = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    non_live = ~source.eq("live")
    non_live_observable = (
        non_live
        & pnl.notna()
        & holding.notna()
        & (holding <= ACTIVE_META_TARGET_DURATION_MAX_HOURS + 1e-9)
    )
    observable = observable.mask(non_live_observable, True)
    non_live_target = (pnl >= ACTIVE_META_TARGET_PNL_THRESHOLD_PCT).astype("int64")
    target = target.mask(non_live_observable, non_live_target)
    live = source.eq("live")
    if bool(live.any()):
        from neutralgrid.training.fastwin_labels import (
            classify_live_realized_fastwin_evidence,
        )

        for pnl_column in sorted(set(pnl_source.loc[live])):
            if not pnl_column:
                continue
            subset = frame.loc[live & pnl_source.eq(pnl_column)]
            if subset.empty:
                continue
            try:
                evidence = classify_live_realized_fastwin_evidence(
                    subset, pnl_col=pnl_column
                )
                labels = pd.to_numeric(evidence["label"], errors="coerce")
            except Exception:
                labels = pd.Series(np.nan, index=subset.index, dtype=float)
            known = labels.notna()
            observable.loc[subset.index] = observable.loc[subset.index].mask(known, True)
            target.loc[subset.index] = target.loc[subset.index].mask(
                known, labels.loc[known].astype("int64")
            )
    return observable, target


def enrich_event_schema(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with Schema 1 fields derived from existing evidence."""
    out = frame.copy()
    source = _string(out, "source").str.lower()
    candidate = _string(out, "candidate_id")
    strategy = _string(out, "strategy_id")
    t1 = _string(out, "t1")
    existing_t1_source = _string(out, "t1_source")
    synthetic = _boolean(out, "t1_is_synthetic")
    truncated = _boolean(out, "t1_truncated")

    derived_t1_source = pd.Series("unavailable", index=out.index, dtype="object")
    derived_t1_source = derived_t1_source.mask(synthetic & ~truncated, "engine_horizon")
    derived_t1_source = derived_t1_source.mask(
        synthetic & truncated, "engine_truncated_end"
    )
    derived_t1_source = derived_t1_source.mask(
        source.str.startswith("canonical"), "canonical_configuration_simulation_v1"
    )
    t1_source = existing_t1_source.where(existing_t1_source.ne(""), derived_t1_source)

    strategy_source = pd.Series("missing", index=out.index, dtype="object")
    strategy_source = strategy_source.mask(
        source.eq("live") & strategy.ne(""), "live_bot"
    )
    strategy_source = strategy_source.mask(
        source.str.startswith("canonical") & strategy.ne(""), "canonical_simulation"
    )
    strategy_source = strategy_source.mask(
        ~source.eq("live") & ~source.str.startswith("canonical") & strategy.eq(""),
        "not_applicable_backtest",
    )

    live_event = source.eq("live") & strategy.ne("")
    training_event_id = pd.Series(pd.NA, index=out.index, dtype="string")
    training_event_id = training_event_id.mask(live_event, "live:" + strategy)
    training_event_id = training_event_id.mask(
        ~live_event & candidate.ne(""), candidate
    )

    pnl, pnl_basis, pnl_source = _select_pnl(out)
    holding, holding_source, reported = _resolve_holding(out)
    observable, target = _target_fields(out, pnl, holding, pnl_source)

    out["event_schema_version"] = EVENT_SCHEMA_VERSION
    out["strategy_id"] = strategy
    out["t1_source"] = t1_source
    out["strategy_id_source"] = strategy_source
    out["training_event_id"] = training_event_id
    out["pnl_basis"] = pnl_basis
    out["pnl_source_column"] = pnl_source
    out["pnl_value"] = pnl
    out["holding_hours"] = holding
    out["holding_source"] = holding_source
    out["reported_duration_hours"] = reported
    out["target_observable"] = observable.astype(bool)
    out["target_value"] = target
    return out


def validate_event_schema(frame: pd.DataFrame) -> None:
    """Fail closed on missing or inconsistent Schema 1 fields."""
    required = {
        "event_schema_version",
        "source",
        "candidate_id",
        "strategy_id",
        "t1",
        "t1_source",
        "strategy_id_source",
        "training_event_id",
        "pnl_basis",
        "pnl_source_column",
        "pnl_value",
        "holding_hours",
        "holding_source",
        "reported_duration_hours",
        "target_observable",
        "target_value",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Schema 1 missing columns: {missing}")
    if frame.empty:
        return
    if bool(frame["event_schema_version"].ne(EVENT_SCHEMA_VERSION).any()):
        raise ValueError("Schema 1 event_schema_version mismatch")
    invalid_t1 = ~frame["t1_source"].isin(T1_SOURCES)
    if bool(invalid_t1.any()):
        raise ValueError(
            f"Schema 1 invalid t1_source: {sorted(set(frame.loc[invalid_t1, 't1_source']))}"
        )
    if bool(frame["t1"].astype("string").fillna("").str.strip().eq("").any()):
        raise ValueError("Schema 1 t1 missing")
    if bool(frame["t1_source"].eq("unavailable").any()):
        raise ValueError("Schema 1 t1_source unavailable")
    if bool(frame["strategy_id_source"].eq("missing").any()):
        raise ValueError("Schema 1 strategy identity missing")
    event_ids = frame["training_event_id"].astype("string").fillna("")
    if bool(event_ids.eq("").any()):
        raise ValueError("Schema 1 training_event_id missing")
    if bool(event_ids.str.startswith("canonical_simulation:").any()):
        raise ValueError("Schema 1 canonical event id must be candidate_id")
    invalid_basis = ~frame["pnl_basis"].isin(PNL_BASES)
    if bool(invalid_basis.any()):
        raise ValueError("Schema 1 invalid pnl_basis")
    invalid_holding = ~frame["holding_source"].isin(HOLDING_SOURCES)
    if bool(invalid_holding.any()):
        raise ValueError("Schema 1 invalid holding_source")
    observable = frame["target_observable"].astype(bool)
    target = frame["target_value"]
    if bool(target.isna().ne(~observable).any()):
        raise ValueError(
            "Schema 1 target_value must be null iff target_observable is false"
        )
    if bool((observable & ~target.isin([0, 1])).any()):
        raise ValueError("Schema 1 observable target must be 0 or 1")
    live = frame["source"].astype("string").fillna("").str.lower().eq("live")
    if bool(
        (live & frame["training_event_id"].astype("string").fillna("").eq("")).any()
    ):
        raise ValueError("Schema 1 live event missing training_event_id")
    if bool((live & frame["strategy_id"].astype("string").fillna("").eq("")).any()):
        raise ValueError("Schema 1 live event missing strategy_id")

