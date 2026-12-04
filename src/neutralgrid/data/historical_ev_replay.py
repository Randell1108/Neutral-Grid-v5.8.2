"""Explicit analytical EV replay, without asserting original-deployment authority.

This pure calculation boundary never loads a profile, fetches data, writes a
workbook, or admits a training row. Source validators supply the causal inputs;
the result retains its distinct recipe and cannot become an observed score.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from numbers import Real
from typing import Mapping

import numpy as np

from neutralgrid.scanner.pnl_ranker import (
    EV_CONTRACT_SCHEMA,
    EV_FORMULA_CONTRACT,
    PnLRanker,
    RankingConfig,
)


HISTORICAL_EV_SCHEMA = "historical_analytical_ev_v2_20261107"
HISTORICAL_EV_FINGERPRINT_PREFIX = "historical_analytical_ev_v1:"


def is_historical_analytical_ev(value: object) -> bool:
    """Recognize the reserved family, including malformed/future-version tags.

    Consumers quarantine this family until a compatible recipe is explicitly
    supported. A malformed digest must not evade that boundary.
    """
    return isinstance(value, str) and value.strip().lower().startswith("historical_analytical_ev_")


@dataclass(frozen=True)
class HistoricalEVInputs:
    strategy_id: str
    symbol: str
    cutoff_utc: datetime
    profit_per_grid_pct: float
    num_grids: int
    survival_prob: float
    survival_theta_unclipped: float
    survival_recipe: str
    survival_horizon_hours: float
    trend_prob: float
    range_size_pct: float
    leverage: int
    funding_rate: float
    funding_observed_at_utc: datetime
    sources: Mapping[str, str]


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name}: numeric evidence required")
    if not math.isfinite(value):
        raise ValueError(f"{name}: finite evidence required")
    return float(value)


def recalculate_historical_ev(
    inputs: HistoricalEVInputs, *, config: RankingConfig,
) -> dict[str, object]:
    """Return a versioned diagnostic replay using an explicit analytical recipe.

    The caller must validate source ownership, hashes, close-time filtering and
    the historical funding series before constructing these inputs. Digest
    syntax checks here cannot establish source authenticity. Missing inputs are
    rejected; no missing funding is silently replaced with zero. This contract
    uses constant-rate/exposure funding amortization, not realized cashflows.
    """
    if not isinstance(config.use_empirical_alignment, (bool, np.bool_)):
        raise ValueError("use_empirical_alignment must be a boolean")
    if config.use_empirical_alignment:
        raise ValueError("historical analytical replay cannot load an unpinned empirical profile")
    if not isinstance(config.empirical_profile_dir, str):
        raise ValueError("empirical_profile_dir must be a string")
    if not isinstance(inputs.strategy_id, str) or not inputs.strategy_id.isascii() or not inputs.strategy_id.isdigit() or inputs.strategy_id.startswith("0"):
        raise ValueError("normalized native strategy identity required")
    if not isinstance(inputs.symbol, str) or not inputs.symbol or inputs.symbol != inputs.symbol.upper():
        raise ValueError("normalized symbol required")
    for name, stamp in (("cutoff", inputs.cutoff_utc), ("funding", inputs.funding_observed_at_utc)):
        if not isinstance(stamp, datetime) or stamp.tzinfo is None or stamp.utcoffset() is None:
            raise ValueError(f"{name}: timezone-aware timestamp required")
    if inputs.funding_observed_at_utc > inputs.cutoff_utc:
        raise ValueError("funding evidence is after feature cutoff")
    required_sources = {"canonical_workbook", "closed_15m_candles", "funding_history"}
    if not isinstance(inputs.sources, Mapping):
        raise ValueError("complete source digest mapping required")
    if not required_sources.issubset(inputs.sources):
        raise ValueError("complete source digest bundle required")
    for digest in inputs.sources.values():
        if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("invalid source SHA-256")
    numeric_names = (
        "profit_per_grid_pct", "num_grids", "survival_prob", "survival_theta_unclipped",
        "trend_prob", "range_size_pct", "leverage", "funding_rate",
    )
    values = {name: _finite(name, getattr(inputs, name)) for name in numeric_names}
    for name in ("survival_prob", "trend_prob"):
        if not 0 <= values[name] <= 1:
            raise ValueError(f"{name}: probability outside [0, 1]")
    for name in ("num_grids", "leverage"):
        if values[name] <= 0 or not values[name].is_integer():
            raise ValueError(f"{name}: positive integer required")
        if int(values[name]) != getattr(inputs, name):
            raise ValueError(f"{name}: integer is not exactly representable")
    if values["range_size_pct"] <= 0:
        raise ValueError("invalid grid range")
    if values["survival_theta_unclipped"] <= 1e-12:
        raise ValueError("raw fitted dynamics do not support this mean-reverting survival model")
    if inputs.survival_recipe != "ou_euler_endpoint_v2":
        raise ValueError("verified corrected survival recipe required")
    if _finite("survival_horizon_hours", inputs.survival_horizon_hours) != config.horizon_hours:
        raise ValueError("survival and EV horizons must agree")
    for name in ("horizon_hours", "baseline_fills_per_hour"):
        value = _finite(name, getattr(config, name))
        if value <= 0:
            raise ValueError(f"{name}: positive recipe parameter required")
    if _finite("sl_pct", config.sl_pct) == 0:
        raise ValueError("sl_pct: nonzero signed loss threshold required")
    for name in ("funding_interval_hours", "funding_extreme_threshold", "optimal_range_min_pct"):
        if _finite(name, getattr(config, name)) <= 0:
            raise ValueError(f"{name}: positive recipe parameter required")
    if _finite("optimal_range_max_pct", config.optimal_range_max_pct) < config.optimal_range_min_pct:
        raise ValueError("optimal range bounds are reversed")
    for name in ("trend_penalty_weight", "funding_penalty_weight", "range_penalty_weight"):
        if not 0 <= _finite(name, getattr(config, name)) <= 1:
            raise ValueError(f"{name}: penalty weight outside [0, 1]")
    # Preserve accepted NumPy real values as ordinary JSON numbers in receipts.
    # Numeric validation must not accept a value that later crashes archival.
    numeric_config = {
        name: _finite(name, value) for name, value in asdict(config).items()
        if name not in {"use_empirical_alignment", "empirical_profile_dir", "empirical_alignment_min_samples"}
    }
    samples = _finite("empirical_alignment_min_samples", config.empirical_alignment_min_samples)
    if samples < 0 or not samples.is_integer():
        raise ValueError("empirical_alignment_min_samples: nonnegative integer required")
    if int(samples) != config.empirical_alignment_min_samples:
        raise ValueError("empirical_alignment_min_samples: integer is not exactly representable")
    config = replace(config, **numeric_config, empirical_alignment_min_samples=int(samples),
                     use_empirical_alignment=False)
    ranker = PnLRanker(config)
    result = ranker.compute_score(
        profit_per_grid_pct=values["profit_per_grid_pct"],
        num_grids=int(values["num_grids"]),
        survival_prob=values["survival_prob"],
        trend_prob=values["trend_prob"],
        funding_rate=values["funding_rate"],
        range_size_pct=values["range_size_pct"],
        symbol=inputs.symbol,
        leverage=int(values["leverage"]),
    )
    for name in ("rank_score", "ev", "funding_cost_pct", "boundary_loss_pct", "fill_revenue_pct"):
        _finite(name, getattr(result, name))
    # The measured funding period varies by row, like the rate itself. Keep
    # that value in components.inputs and the exact ranker fingerprint, while
    # identifying this cohort by the common period-derivation algorithm.
    ranking_recipe = asdict(config)
    ranking_recipe.pop("funding_interval_hours")
    # The measured settlement period is a per-row input of this one recipe;
    # it must not change the historical contract identity.
    ranker_schema = f"{EV_CONTRACT_SCHEMA}_explicit_funding_period"
    contract = {
        "schema": HISTORICAL_EV_SCHEMA,
        "ranker": {
            "schema": ranker_schema,
            "formula": dict(EV_FORMULA_CONTRACT),
            "ranking_config": ranking_recipe,
            "empirical_profile_fingerprint": None,
        },
        "survival_recipe": inputs.survival_recipe,
        "funding_basis": "last_settled_rate_constant_rate_and_exposure_amortization",
        "funding_period_derivation": "mean_of_observed_pre_cutoff_three_day_settlement_spacings",
        "profile_basis": "analytical_unaligned_no_profile_fit",
        "observation_basis": "historical_recalculation_not_original_deployment_score",
    }
    fingerprint = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {
        "strategy_id": inputs.strategy_id,
        "symbol": inputs.symbol,
        "feature_cutoff_utc": inputs.cutoff_utc.astimezone(timezone.utc).isoformat(),
        "ev_score": result.rank_score,
        "ev_contract_fingerprint": HISTORICAL_EV_FINGERPRINT_PREFIX + fingerprint,
        "ranker_contract_fingerprint": ranker.ev_contract_fingerprint,
        "contract": contract,
        "components": asdict(result),
        "sources": dict(inputs.sources),
        "training_eligible": False,
        "admission_reason": "requires compatible cohort and serving contract plus existing identity and feature gates",
    }
