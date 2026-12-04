"""Explicit new-policy geometry without relabeling legacy model features."""
from __future__ import annotations

from typing import Any

from neutralgrid.backtest.arc01_contract import content_hash, finite
from neutralgrid.grid.formulas import BINANCE_DISPLAYED_INTERVALS, GEOMETRIC, grid_price_levels


GEOMETRY_SCHEMA = "arc01_published_interval_geometry_v1"


def freeze_geometry(row: dict[str, Any], settings: dict[str, Any], cap: float) -> dict[str, Any]:
    semantics = row.get("grid_count_semantics")
    if semantics is not None and semantics != BINANCE_DISPLAYED_INTERVALS:
        raise ValueError("candidate count semantics conflict with ARC-01 interval policy")
    levels = grid_price_levels(settings["lower"], settings["upper"], settings["num_grids"],
                               GEOMETRIC, BINANCE_DISPLAYED_INTERVALS, settings["tick_size"])
    if levels[0] <= 0:
        raise ValueError("rounded grid prices must be positive")
    spacing = [b / a - 1 for a, b in zip(levels, levels[1:])]
    if max(spacing) > cap + 1e-12:
        raise ValueError("rounded ladder exceeds shadow tier cap")
    source: dict[str, Any] = {"count_semantics": semantics or "unspecified"}
    for key in ("grid_spacing_pct", "profit_per_grid_pct"):
        # Optional producer features are diagnostic provenance, not execution
        # settings. Unavailable numeric features remain unavailable.
        try:
            source[key] = finite(row.get(key), key)
        except ValueError:
            source[key] = None
    return {"schema": GEOMETRY_SCHEMA, "mode": GEOMETRIC,
            "grid_count_semantics": BINANCE_DISPLAYED_INTERVALS,
            "basis": "operator_interval_policy_applied_to_published_bounds",
            "interval_count": settings["num_grids"], "levels": levels,
            "spacing_decimal_by_interval": spacing,
            "minimum_spacing_decimal": min(spacing), "maximum_spacing_decimal": max(spacing),
            "tick_size": settings["tick_size"], "source_geometry": source,
            "live_geometry_verified": False}


def validate_geometry(request: dict[str, Any]) -> dict[str, Any]:
    geometry = request.get("execution_geometry")
    if not isinstance(geometry, dict) or content_hash(geometry) != request.get("execution_geometry_sha256"):
        raise ValueError("missing or conflicting execution geometry digest")
    source = geometry.get("source_geometry", {})
    row = {k: source.get(k) for k in ("grid_spacing_pct", "profit_per_grid_pct")}
    if source.get("count_semantics") != "unspecified":
        row["grid_count_semantics"] = source.get("count_semantics")
    actual = freeze_geometry(row, request["execution_settings"], request["spacing_cap_decimal"])
    if content_hash(actual) != request["execution_geometry_sha256"]:
        raise ValueError("execution geometry does not match frozen settings")
    return geometry
