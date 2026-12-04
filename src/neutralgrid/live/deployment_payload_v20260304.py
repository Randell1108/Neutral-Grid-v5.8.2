"""Deployment payload helpers with enforced capital_fraction sizing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict

from neutralgrid.core.config import get_config
from neutralgrid.grid.execution_contract import (
    EXECUTION_PROVENANCE_FIELDS,
    validate_execution_provenance,
)
from neutralgrid.live.capital_basis import CAPITAL_BASIS_VERSION


@dataclass(frozen=True)
class DeploymentSizing:
    """Resolved deployment sizing values."""

    capital_base_usdt: float
    capital_fraction: float
    effective_margin_usdt: float
    capital_basis_version: str = CAPITAL_BASIS_VERSION


def _finite_float(value: Any, *, field: str) -> float:
    if value is None:
        raise ValueError(f"{field} is required")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{field} must be a finite number")
    return out


def resolve_deployment_sizing(
    candidate_row: Dict[str, Any],
    *,
    capital_base_usdt: float | None = None,
) -> DeploymentSizing:
    """
    Resolve deployment margin without defaulting malformed inputs.

    Priority for base capital:
      1) explicit capital_base_usdt argument
      2) candidate_row["capital_base_usdt"]
      3) candidate_row["capital"]
      4) config.grid.capital
    """
    cfg_base = _finite_float(get_config().grid.capital, field="config.grid.capital")
    base = cfg_base
    if capital_base_usdt is not None:
        base = _finite_float(capital_base_usdt, field="capital_base_usdt")
    elif "capital_base_usdt" in candidate_row:
        base = _finite_float(candidate_row.get("capital_base_usdt"), field="capital_base_usdt")
    elif "capital" in candidate_row:
        base = _finite_float(candidate_row.get("capital"), field="capital")
    if base <= 0:
        raise ValueError("capital base must be positive")

    frac = _finite_float(candidate_row.get("capital_fraction"), field="capital_fraction")
    if not 0.0 <= frac <= 1.0:
        raise ValueError("capital_fraction must be between 0 and 1")
    effective = float(base * frac)
    if not math.isfinite(effective):
        raise ValueError("effective deployment margin must be finite")

    return DeploymentSizing(
        capital_base_usdt=float(base),
        capital_fraction=float(frac),
        effective_margin_usdt=effective,
        capital_basis_version=CAPITAL_BASIS_VERSION,
    )


def build_binance_grid_payload(
    candidate_row: Dict[str, Any],
    *,
    capital_base_usdt: float | None = None,
) -> Dict[str, Any]:
    """
    Build a deployment payload with enforced margin sizing.

    This does not place orders; it standardizes the execution contract.
    """
    sizing = resolve_deployment_sizing(
        candidate_row,
        capital_base_usdt=capital_base_usdt,
    )
    lower = _finite_float(candidate_row.get("grid_lower"), field="grid_lower")
    upper = _finite_float(candidate_row.get("grid_upper"), field="grid_upper")
    leverage_value = _finite_float(candidate_row.get("leverage"), field="leverage")
    if not leverage_value.is_integer() or leverage_value <= 0:
        raise ValueError("leverage must be a positive integer")
    leverage = int(leverage_value)
    config = get_config()
    validate_execution_provenance(
        candidate_row,
        grid_lower=lower,
        grid_upper=upper,
        leverage=leverage,
        leverage_min=config.grid.leverage_min,
        leverage_max=config.grid.leverage_max,
    )
    return {
        "candidate_id": candidate_row.get("candidate_id"),
        "symbol": candidate_row.get("symbol"),
        "grid_lower": lower,
        "grid_upper": upper,
        "num_grids": candidate_row.get("num_grids"),
        "leverage": leverage,
        "investment_margin_usdt": sizing.effective_margin_usdt,
        "capital_fraction": sizing.capital_fraction,
        "capital_base_usdt": sizing.capital_base_usdt,
        "capital_basis_version": sizing.capital_basis_version,
        **{
            field: candidate_row[field]
            for field in EXECUTION_PROVENANCE_FIELDS
        },
    }

