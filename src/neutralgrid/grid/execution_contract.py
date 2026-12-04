"""Versioned geometric-grid execution and leverage feasibility contract.

This module is independent of label barrier configuration. Its quantities are
execution metadata, not model features or terminal-PnL diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any


EXECUTION_CONTRACT_VERSION = "geometric_grid_execution_w70_v2"
EXECUTION_MIDPOINT_DEFINITION = "geometric_grid_midpoint_v1"
LEVERAGE_POLICY_VERSION = "policy_w70_fixed10_stop_anchored_v2"
LEVERAGE_ADMISSION_TOLERANCE_VERSION = "32_ulp_0_70_v1"
POLICY_C_MAX_GRID_WIDTH = 0.70
POLICY_C_WIDTH_TOLERANCE = 32.0 * math.ulp(POLICY_C_MAX_GRID_WIDTH)
DEFAULT_EXECUTION_STOP_PRICE_FRACTION = 0.06
DEFAULT_MAINTENANCE_MARGIN_RATE = 0.004
DEFAULT_LEVERAGE_SAFETY_MULTIPLIER = 1.5

EXECUTION_METADATA_FIELDS = (
    "execution_contract_version",
    "execution_midpoint_definition",
    "execution_grid_lower",
    "execution_grid_upper",
    "execution_midpoint_g",
    "execution_arithmetic_midpoint_a",
    "execution_reference_error_e",
    "execution_grid_width_w",
    "execution_adverse_distance_d",
    "execution_stop_price_fraction",
    "execution_stop_long_price",
    "execution_stop_short_price",
    "execution_maintenance_margin_rate",
    "execution_leverage_safety_multiplier",
    "execution_max_safe_leverage",
    "execution_leverage",
    "execution_leverage_policy_version",
    "execution_leverage_policy_enforced",
    "execution_leverage_admission_tolerance_version",
    "execution_contract_valid",
    "execution_contract_reason",
)
EXECUTION_VERSION_FIELDS = (
    "engine_version",
    "label_contract_version",
    "formula_version",
)
EXECUTION_PROVENANCE_FIELDS = (*EXECUTION_METADATA_FIELDS, *EXECUTION_VERSION_FIELDS)


@dataclass(frozen=True)
class GridExecutionContract:
    """Complete, restart-stable execution geometry and leverage decision."""

    grid_lower: float
    grid_upper: float
    midpoint_g: float
    arithmetic_midpoint_a: float
    reference_error_e: float
    grid_width_w: float
    adverse_distance_d: float
    stop_fraction_s: float
    stop_long: float
    stop_short: float
    maintenance_margin_rate: float
    safety_multiplier: float
    max_safe_leverage: int
    leverage: int | None
    is_valid: bool
    reason: str
    execution_contract_version: str = EXECUTION_CONTRACT_VERSION
    execution_midpoint_definition: str = EXECUTION_MIDPOINT_DEFINITION
    leverage_policy_version: str = LEVERAGE_POLICY_VERSION
    leverage_admission_tolerance_version: str = LEVERAGE_ADMISSION_TOLERANCE_VERSION
    leverage_policy_enforced: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize full precision; rounding must not redefine execution."""
        return {
            "execution_contract_version": self.execution_contract_version,
            "execution_midpoint_definition": self.execution_midpoint_definition,
            "execution_grid_lower": self.grid_lower,
            "execution_grid_upper": self.grid_upper,
            "execution_midpoint_g": self.midpoint_g,
            "execution_arithmetic_midpoint_a": self.arithmetic_midpoint_a,
            "execution_reference_error_e": self.reference_error_e,
            "execution_grid_width_w": self.grid_width_w,
            "execution_adverse_distance_d": self.adverse_distance_d,
            "execution_stop_price_fraction": self.stop_fraction_s,
            "execution_stop_long_price": self.stop_long,
            "execution_stop_short_price": self.stop_short,
            "execution_maintenance_margin_rate": self.maintenance_margin_rate,
            "execution_leverage_safety_multiplier": self.safety_multiplier,
            "execution_max_safe_leverage": self.max_safe_leverage,
            "execution_leverage": self.leverage,
            "execution_leverage_policy_version": self.leverage_policy_version,
            "execution_leverage_policy_enforced": self.leverage_policy_enforced,
            "execution_leverage_admission_tolerance_version": (
                self.leverage_admission_tolerance_version
            ),
            "execution_contract_valid": self.is_valid,
            "execution_contract_reason": self.reason,
        }


def _invalid_contract(
    lower: float,
    upper: float,
    stop_fraction: float,
    maintenance_margin_rate: float,
    safety_multiplier: float,
    reason: str,
) -> GridExecutionContract:
    return GridExecutionContract(
        grid_lower=lower,
        grid_upper=upper,
        midpoint_g=0.0,
        arithmetic_midpoint_a=0.0,
        reference_error_e=0.0,
        grid_width_w=0.0,
        adverse_distance_d=0.0,
        stop_fraction_s=stop_fraction,
        stop_long=0.0,
        stop_short=0.0,
        maintenance_margin_rate=maintenance_margin_rate,
        safety_multiplier=safety_multiplier,
        max_safe_leverage=0,
        leverage=None,
        is_valid=False,
        reason=reason,
    )


def resolve_geometric_execution_contract(
    lower: float,
    upper: float,
    *,
    leverage_min: int,
    leverage_max: int,
    stop_fraction: float = DEFAULT_EXECUTION_STOP_PRICE_FRACTION,
    maintenance_margin_rate: float = DEFAULT_MAINTENANCE_MARGIN_RATE,
    safety_multiplier: float = DEFAULT_LEVERAGE_SAFETY_MULTIPLIER,
    enforce_policy: bool = True,
) -> GridExecutionContract:
    """Resolve execution geometry without raising on one invalid candidate.

    Policy C admission is enforced by default. Backtests of explicitly supplied
    legacy leverage may disable that admission check while retaining identical
    stop geometry; serialization records that policy distinction.

    The reference error ``e`` only increases leverage feasibility distance. It
    never moves the execution stops, whose anchor is solely geometric ``G``.
    """
    try:
        lower = float(lower)
        upper = float(upper)
        stop_fraction = float(stop_fraction)
        maintenance_margin_rate = float(maintenance_margin_rate)
        safety_multiplier = float(safety_multiplier)
    except (TypeError, ValueError, OverflowError):
        return _invalid_contract(
            0.0, 0.0, 0.0, 0.0, 0.0, "invalid_execution_contract_inputs"
        )

    inputs = (lower, upper, stop_fraction, maintenance_margin_rate, safety_multiplier)
    if not all(math.isfinite(value) for value in inputs):
        return _invalid_contract(
            lower, upper, stop_fraction, maintenance_margin_rate,
            safety_multiplier, "invalid_execution_contract_inputs",
        )
    if lower <= 0.0 or upper <= lower:
        return _invalid_contract(
            lower, upper, stop_fraction, maintenance_margin_rate,
            safety_multiplier, "invalid_grid_bounds",
        )
    if not 0.0 < stop_fraction < 1.0:
        return _invalid_contract(
            lower, upper, stop_fraction, maintenance_margin_rate,
            safety_multiplier, "invalid_execution_stop_fraction",
        )
    if not 0.0 < maintenance_margin_rate < 1.0 or safety_multiplier <= 0.0:
        return _invalid_contract(
            lower, upper, stop_fraction, maintenance_margin_rate,
            safety_multiplier, "invalid_leverage_policy_inputs",
        )
    if (
        isinstance(leverage_min, bool)
        or isinstance(leverage_max, bool)
        or not isinstance(leverage_min, int)
        or not isinstance(leverage_max, int)
        or leverage_min <= 0
        or leverage_max < leverage_min
    ):
        return _invalid_contract(
            lower, upper, stop_fraction, maintenance_margin_rate,
            safety_multiplier, "invalid_leverage_band",
        )

    midpoint_g = math.sqrt(lower) * math.sqrt(upper)
    arithmetic_midpoint_a = (lower + upper) / 2.0
    reference_error_e = max(
        0.0, (arithmetic_midpoint_a - midpoint_g) / midpoint_g
    )
    grid_width_w = (upper - lower) / midpoint_g
    # W70-10: fixed-10x/6% stop-anchored admission. Width is capped by
    # POLICY_C_MAX_GRID_WIDTH; it is deliberately not added to the
    # leverage-feasibility distance. This is a coverage policy, not the
    # former width-stressed D=max(stop,w/2)+e risk model.
    adverse_distance_d = stop_fraction
    stop_long = midpoint_g * (1.0 - stop_fraction)
    stop_short = midpoint_g * (1.0 + stop_fraction)
    denominator = (
        maintenance_margin_rate
        + safety_multiplier * adverse_distance_d * (1.0 - maintenance_margin_rate)
    )
    if (
        not all(math.isfinite(value) for value in (
            midpoint_g, reference_error_e, grid_width_w, adverse_distance_d,
            stop_long, stop_short, denominator,
        ))
        or not all(value > 0.0 for value in (
            midpoint_g, grid_width_w, adverse_distance_d,
            stop_long, stop_short, denominator,
        ))
    ):
        return _invalid_contract(
            lower, upper, stop_fraction, maintenance_margin_rate,
            safety_multiplier, "non_finite_execution_contract",
        )
    max_safe_leverage = int(math.floor(1.0 / denominator))
    contract = GridExecutionContract(
        grid_lower=lower,
        grid_upper=upper,
        midpoint_g=midpoint_g,
        arithmetic_midpoint_a=arithmetic_midpoint_a,
        reference_error_e=reference_error_e,
        grid_width_w=grid_width_w,
        adverse_distance_d=adverse_distance_d,
        stop_fraction_s=stop_fraction,
        stop_long=stop_long,
        stop_short=stop_short,
        maintenance_margin_rate=maintenance_margin_rate,
        safety_multiplier=safety_multiplier,
        max_safe_leverage=max_safe_leverage,
        leverage=None,
        is_valid=False,
        reason="unresolved",
    )
    if not enforce_policy:
        return replace(
            contract,
            leverage=leverage_max,
            is_valid=True,
            reason="ok",
            leverage_policy_enforced=False,
        )
    if grid_width_w > POLICY_C_MAX_GRID_WIDTH + POLICY_C_WIDTH_TOLERANCE:
        return replace(contract, reason="grid_width_exceeds_policy")
    if max_safe_leverage < leverage_min:
        return replace(contract, reason="leverage_band_infeasible")
    return replace(
        contract,
        leverage=min(max_safe_leverage, leverage_max),
        is_valid=True,
        reason="ok",
    )


def build_execution_provenance(
    contract: GridExecutionContract,
) -> dict[str, Any]:
    """Attach the active engine, label and formula versions to full geometry."""
    from neutralgrid.core.constants import (
        ENGINE_VERSION,
        FORMULA_VERSION,
        LABEL_CONTRACT_VERSION,
    )

    return {
        **contract.to_dict(),
        "engine_version": ENGINE_VERSION,
        "label_contract_version": LABEL_CONTRACT_VERSION,
        "formula_version": FORMULA_VERSION,
    }


def _metadata_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def validate_execution_provenance(
    metadata: dict[str, Any],
    *,
    grid_lower: float,
    grid_upper: float,
    leverage: int,
    leverage_min: int,
    leverage_max: int,
) -> None:
    """Require an exact, current execution contract at a readiness boundary."""
    missing = [field for field in EXECUTION_PROVENANCE_FIELDS if field not in metadata]
    if missing:
        raise ValueError(f"missing execution contract fields: {missing}")
    expected = resolve_geometric_execution_contract(
        grid_lower,
        grid_upper,
        leverage_min=leverage_min,
        leverage_max=leverage_max,
    )
    if not expected.is_valid or expected.leverage != leverage:
        raise ValueError(
            f"execution contract is not deployable: {expected.reason}; "
            f"selected leverage {expected.leverage} != {leverage}"
        )
    expected_metadata = build_execution_provenance(expected)
    for field in EXECUTION_METADATA_FIELDS:
        actual = metadata[field]
        wanted = expected_metadata[field]
        if field in {
            "execution_leverage_policy_enforced",
            "execution_contract_valid",
        }:
            matches = _metadata_bool(actual) is bool(wanted)
        elif isinstance(wanted, str):
            matches = str(actual) == wanted
        else:
            try:
                matches = math.isfinite(float(actual)) and float(actual) == float(wanted)
            except (TypeError, ValueError, OverflowError):
                matches = False
        if not matches:
            raise ValueError(
                f"execution contract mismatch for {field}: {actual!r} != {wanted!r}"
            )
    for field in EXECUTION_VERSION_FIELDS:
        if str(metadata[field]) != str(expected_metadata[field]):
            raise ValueError(
                f"stale execution provenance for {field}: "
                f"{metadata[field]!r} != {expected_metadata[field]!r}"
            )
