"""
PnL-aware candidate ranking with empirical EV alignment.

The analytical EV model is kept explicit and transparent, then aligned to
simulated outcomes using an empirical profile built from backtest results.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from numbers import Real
from typing import Optional, Dict, Any

from neutralgrid.core.constants import BOT_HORIZON_HOURS, DEFAULT_STOP_LOSS_FRACTION
from neutralgrid.scanner.empirical_profile_v20260302 import (
    EmpiricalProfile,
    align_ev_with_profile_context,
    empirical_profile_fingerprint,
    load_empirical_profile_cached,
    resolve_fill_rate_scale,
)


EV_CONTRACT_SCHEMA = "pnl_ranker_ev_v3_margin_individual_grid_fills"

# Canonical dimensional contract. Keep this payload in the EV fingerprint so a
# formula change cannot silently reuse a previously fitted ev_score contract.
EV_FORMULA_CONTRACT: Dict[str, Any] = {
    "fill_revenue_basis": "margin",
    "fill_count_basis": "individual_grid_order_fills",
    "fills_per_matched_pair": 2.0,
    "grid_order_notional_fraction": "1/num_grids",
    "leverage_applied_to_fill_revenue": True,
    "funding_basis": "margin",
    "boundary_loss_basis": "margin",
}


@dataclass(frozen=True)
class RankingConfig:
    """Configuration for PnL-aware ranking."""

    # Horizon for EV calculation
    horizon_hours: float = BOT_HORIZON_HOURS

    # Stop loss threshold (decimal)
    sl_pct: float = DEFAULT_STOP_LOSS_FRACTION

    # PnL hurdle for "success" definition (decimal)
    pnl_hurdle_pct: float = 0.03

    # Funding rate thresholds
    funding_extreme_threshold: float = 0.003

    # Expected fills per hour baseline
    baseline_fills_per_hour: float = 2.0

    # Empirical alignment profile
    use_empirical_alignment: bool = True
    empirical_profile_dir: str = "data/backtest_candidates"
    empirical_alignment_min_samples: int = 20

    # Penalty weights
    trend_penalty_weight: float = 0.5
    funding_penalty_weight: float = 0.0  # Funding handled in EV directly
    range_penalty_weight: float = 0.2

    # Range size bounds (percent)
    optimal_range_min_pct: float = 1.5
    optimal_range_max_pct: float = 5.0

    # Settlement-rate period, not the time remaining until the next settlement.
    # Eight hours retains the v1 recipe; historical replays must supply their
    # verified period explicitly and receive a different contract fingerprint.
    funding_interval_hours: float = 8.0

    def __post_init__(self) -> None:
        interval = self.funding_interval_hours
        if isinstance(interval, bool) or not isinstance(interval, Real):
            raise ValueError("funding_interval_hours must be a positive finite number")
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("funding_interval_hours must be a positive finite number")
        # NumPy real scalars are valid numbers but are not all JSON serializable.
        # Normalize this field so equivalent periods share one fingerprint.
        object.__setattr__(self, "funding_interval_hours", float(interval))


@dataclass
class RankingComponents:
    """Decomposed ranking score components."""

    ev: float
    fill_revenue_pct: float
    funding_cost_pct: float
    boundary_loss_pct: float
    trend_penalty: float
    funding_penalty: float
    range_penalty: float
    total_penalty: float
    rank_score: float

    # EV consistency diagnostics
    ev_raw: float = 0.0
    ev_aligned: float = 0.0
    expected_fills: float = 0.0
    fill_rate_scale: float = 1.0
    fill_rate_scope: str = "none"
    fill_rate_scope_samples: float = 0.0
    ev_alignment_scope: str = "none"
    ev_alignment_scope_samples: float = 0.0
    ev_alignment_r2: float = 0.0

    inputs: Dict[str, Any] = field(default_factory=dict)

    @property
    def ev_horizon_pct(self) -> float:
        """Expected net return over the configured horizon, in percent."""
        return self.ev


def _positive_int(name: str, value: Any) -> int:
    """Return a positive integer or fail closed with a clear input error."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a positive integer")
    try:
        numeric = float(value)
        integer = int(numeric)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if not math.isfinite(numeric) or numeric != integer or integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def _unit_probability(name: str, value: Any) -> float:
    """Return a probability in [0, 1] or fail closed."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a finite probability in [0, 1]")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite probability in [0, 1]") from exc
    if math.isnan(numeric):
        # Preserve the established NaN-propagation contract: callers that have
        # not filtered a missing probability receive a NaN score, not a crash.
        return numeric
    if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
        raise ValueError(f"{name} must be a finite probability in [0, 1]")
    return numeric


class PnLRanker:
    """
    Risk-adjusted candidate ranker.

    Score = EV_aligned * (1 - total_penalty)
    """

    def __init__(self, config: Optional[RankingConfig] = None):
        self.config = config or RankingConfig()
        self._empirical_profile: EmpiricalProfile | None = None
        if self.config.use_empirical_alignment:
            self._empirical_profile = load_empirical_profile_cached(
                str(self.config.empirical_profile_dir)
            )

    @property
    def empirical_profile(self) -> EmpiricalProfile | None:
        return self._empirical_profile

    @property
    def ev_contract_payload(self) -> Dict[str, Any]:
        """Canonical, output-relevant EV configuration for lineage auditing."""
        config_payload = asdict(self.config)
        schema = EV_CONTRACT_SCHEMA
        if self.config.funding_interval_hours != 8.0:
            schema = f"{EV_CONTRACT_SCHEMA}_explicit_funding_period"
        else:
            # Preserve the historical payload shape for the default period.
            config_payload.pop("funding_interval_hours")
        return {
            "schema": schema,
            "formula": dict(EV_FORMULA_CONTRACT),
            "ranking_config": config_payload,
            "empirical_profile_fingerprint": (
                empirical_profile_fingerprint(self._empirical_profile)
                if self._empirical_profile is not None
                else None
            ),
        }

    @property
    def ev_contract_fingerprint(self) -> str:
        canonical = json.dumps(
            self.ev_contract_payload,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _expected_fills(
        self,
        *,
        num_grids: int,
        fills_per_hour: float,
        symbol: str | None = None,
        trend_prob: float | None = None,
    ) -> tuple[float, float, str, float]:
        # A matched round trip has two legs; the fill count is canonical in
        # individual grid-order fills, while pricing uses round trips.
        num_grids = _positive_int("num_grids", num_grids)
        fph = float(fills_per_hour)
        if not math.isfinite(fph) or fph < 0.0:
            raise ValueError("fills_per_hour must be a finite non-negative number")
        active_fraction = min(0.75, (num_grids / 50.0) ** 0.5 * 0.5)
        expected_round_trips = fph * self.config.horizon_hours * active_fraction
        expected_fills = 2.0 * expected_round_trips
        fill_rate_scale = 1.0
        fill_scope = "none"
        fill_scope_samples = 0.0
        if self._empirical_profile is not None:
            fill_ctx = resolve_fill_rate_scale(
                self._empirical_profile,
                symbol=symbol,
                trend_prob=trend_prob,
                min_samples=self.config.empirical_alignment_min_samples,
            )
            fill_rate_scale = float(fill_ctx["fill_rate_scale"])
            fill_scope = str(fill_ctx["scope"])
            fill_scope_samples = float(fill_ctx["samples"])
            expected_fills *= fill_rate_scale
        return expected_fills, fill_rate_scale, fill_scope, fill_scope_samples

    def compute_ev(
        self,
        profit_per_grid_pct: float,
        num_grids: int,
        survival_prob: float,
        funding_rate: Optional[float] = None,
        fills_per_hour: Optional[float] = None,
        symbol: Optional[str] = None,
        trend_prob: Optional[float] = None,
        leverage: int = 10,
    ) -> float:
        """
        Expected net return over horizon (percent), empirically aligned.
        """
        grid_count = _positive_int("num_grids", num_grids)
        lev = _positive_int("leverage", leverage)
        survival = _unit_probability("survival_prob", survival_prob)
        profit_pct = float(profit_per_grid_pct)
        if not math.isfinite(profit_pct) or profit_pct < 0.0:
            raise ValueError("profit_per_grid_pct must be a finite non-negative number")
        fph = fills_per_hour if fills_per_hour is not None else self.config.baseline_fills_per_hour
        expected_fills, _, _, _ = self._expected_fills(
            num_grids=grid_count,
            fills_per_hour=fph,
            symbol=symbol,
            trend_prob=trend_prob,
        )

        # Canonical basis: individual grid-order fills on margin. Each matched
        # pair is two fills and each fill is 1/num_grids of deployed notional.
        matched_pairs = expected_fills / 2.0
        fill_revenue = (
            survival
            * matched_pairs
            * (profit_pct / 100.0)
            * float(lev)
            / float(grid_count)
        )
        funding_cost = 0.0
        if funding_rate is not None:
            funding = float(funding_rate)
            if not math.isfinite(funding):
                raise ValueError("funding_rate must be finite when supplied")
            # funding_rate is per-notional; leverage converts it to margin.
            funding_cost = (
                abs(funding)
                * float(lev)
                * (self.config.horizon_hours / self.config.funding_interval_hours)
            )
        boundary_loss = (1.0 - survival) * abs(self.config.sl_pct)
        ev_raw = (fill_revenue - funding_cost - boundary_loss) * 100.0

        if self._empirical_profile is None:
            return float(ev_raw)
        alignment = align_ev_with_profile_context(
            ev_raw_pct=ev_raw,
            profile=self._empirical_profile,
            symbol=symbol,
            trend_prob=trend_prob,
            min_samples=self.config.empirical_alignment_min_samples,
        )
        return float(alignment["ev_aligned"])

    # Canonical name; the old compute_ev_24h alias is intentionally retired.
    compute_ev_horizon_pct = compute_ev

    def compute_penalties(
        self,
        trend_prob: float,
        funding_rate: Optional[float],
        range_size_pct: float,
    ) -> tuple[float, float, float, float]:
        """Compute trend/funding/range penalties in [0, 1]."""
        trend_penalty = trend_prob * self.config.trend_penalty_weight

        if funding_rate is not None:
            abs_funding = abs(funding_rate)
            if abs_funding > self.config.funding_extreme_threshold:
                excess = (
                    abs_funding - self.config.funding_extreme_threshold
                ) / self.config.funding_extreme_threshold
                funding_penalty = min(1.0, excess) * self.config.funding_penalty_weight
            else:
                funding_penalty = 0.0
        else:
            funding_penalty = 0.0

        if range_size_pct < self.config.optimal_range_min_pct:
            gap = self.config.optimal_range_min_pct - range_size_pct
            range_penalty = (
                min(1.0, gap / self.config.optimal_range_min_pct)
                * self.config.range_penalty_weight
            )
        elif range_size_pct > self.config.optimal_range_max_pct:
            gap = range_size_pct - self.config.optimal_range_max_pct
            range_penalty = (
                min(1.0, gap / self.config.optimal_range_max_pct)
                * self.config.range_penalty_weight
            )
        else:
            range_penalty = 0.0

        total_penalty = min(1.0, trend_penalty + funding_penalty + range_penalty)
        return trend_penalty, funding_penalty, range_penalty, total_penalty

    def rank_score(
        self,
        profit_per_grid_pct: float,
        num_grids: int,
        survival_prob: float,
        trend_prob: float,
        funding_rate: Optional[float] = None,
        range_size_pct: float = 3.0,
        fills_per_hour: Optional[float] = None,
        symbol: Optional[str] = None,
        leverage: int = 10,
    ) -> float:
        """Compute final risk-adjusted rank score."""
        result = self.compute_score(
            profit_per_grid_pct=profit_per_grid_pct,
            num_grids=num_grids,
            survival_prob=survival_prob,
            trend_prob=trend_prob,
            funding_rate=funding_rate,
            range_size_pct=range_size_pct,
            fills_per_hour=fills_per_hour,
            symbol=symbol,
            leverage=leverage,
        )
        return float(result.rank_score)

    def compute_score(
        self,
        profit_per_grid_pct: float,
        num_grids: int,
        survival_prob: float,
        trend_prob: float,
        funding_rate: Optional[float] = None,
        range_size_pct: float = 3.0,
        fills_per_hour: Optional[float] = None,
        symbol: Optional[str] = None,
        leverage: int = 10,
    ) -> RankingComponents:
        """Compute full ranking decomposition."""
        grid_count = _positive_int("num_grids", num_grids)
        lev = _positive_int("leverage", leverage)
        survival = _unit_probability("survival_prob", survival_prob)
        trend = _unit_probability("trend_prob", trend_prob)
        profit_pct = float(profit_per_grid_pct)
        if not math.isfinite(profit_pct) or profit_pct < 0.0:
            raise ValueError("profit_per_grid_pct must be a finite non-negative number")
        range_pct = float(range_size_pct)
        if not math.isfinite(range_pct):
            raise ValueError("range_size_pct must be finite")
        fph = fills_per_hour if fills_per_hour is not None else self.config.baseline_fills_per_hour
        expected_fills, fill_rate_scale, fill_rate_scope, fill_rate_scope_samples = self._expected_fills(
            num_grids=grid_count,
            fills_per_hour=fph,
            symbol=symbol,
            trend_prob=trend,
        )
        # Canonical basis: individual grid-order fills on margin. Each matched
        # pair is two fills and each fill is 1/num_grids of deployed notional.
        matched_pairs = expected_fills / 2.0
        fill_revenue_pct = (
            survival
            * matched_pairs
            * (profit_pct / 100.0)
            * float(lev)
            / float(grid_count)
            * 100.0
        )
        funding_cost_pct = 0.0
        if funding_rate is not None:
            funding = float(funding_rate)
            if not math.isfinite(funding):
                raise ValueError("funding_rate must be finite when supplied")
            # funding_rate is per-notional; leverage converts it to margin.
            funding_cost_pct = (
                abs(funding)
                * float(lev)
                * (self.config.horizon_hours / self.config.funding_interval_hours)
                * 100.0
            )
        boundary_loss_pct = (1.0 - survival) * abs(self.config.sl_pct) * 100.0

        ev_raw = fill_revenue_pct - funding_cost_pct - boundary_loss_pct
        ev_aligned = ev_raw
        ev_align_scope = "none"
        ev_align_samples = 0.0
        ev_align_r2 = 0.0
        if self._empirical_profile is not None:
            alignment = align_ev_with_profile_context(
                ev_raw_pct=ev_raw,
                profile=self._empirical_profile,
                symbol=symbol,
                trend_prob=trend_prob,
                min_samples=self.config.empirical_alignment_min_samples,
            )
            ev_aligned = float(alignment["ev_aligned"])
            ev_align_scope = str(alignment["scope"])
            ev_align_samples = float(alignment["samples"])
            ev_align_r2 = float(alignment["r2"])

        trend_penalty, funding_penalty, range_penalty, total_penalty = self.compute_penalties(
            trend_prob=trend_prob,
            funding_rate=funding_rate,
            range_size_pct=range_size_pct,
        )
        rank_score = ev_aligned * (1.0 - total_penalty)

        return RankingComponents(
            ev=float(ev_aligned),
            fill_revenue_pct=float(fill_revenue_pct),
            funding_cost_pct=float(funding_cost_pct),
            boundary_loss_pct=float(boundary_loss_pct),
            trend_penalty=float(trend_penalty),
            funding_penalty=float(funding_penalty),
            range_penalty=float(range_penalty),
            total_penalty=float(total_penalty),
            rank_score=float(rank_score),
            ev_raw=float(ev_raw),
            ev_aligned=float(ev_aligned),
            expected_fills=float(expected_fills),
            fill_rate_scale=float(fill_rate_scale),
            fill_rate_scope=fill_rate_scope,
            fill_rate_scope_samples=float(fill_rate_scope_samples),
            ev_alignment_scope=ev_align_scope,
            ev_alignment_scope_samples=float(ev_align_samples),
            ev_alignment_r2=float(ev_align_r2),
            inputs={
                "profit_per_grid_pct": profit_per_grid_pct,
                "num_grids": num_grids,
                "survival_prob": survival_prob,
                "trend_prob": trend_prob,
                "funding_rate": funding_rate,
                "funding_interval_hours": self.config.funding_interval_hours,
                "range_size_pct": range_size_pct,
                "symbol": symbol,
                "leverage": leverage,
            },
        )


def create_pnl_ranker(
    horizon_hours: float = BOT_HORIZON_HOURS,
    sl_pct: float = DEFAULT_STOP_LOSS_FRACTION,
    pnl_hurdle_pct: float = 0.03,
    funding_extreme_threshold: float = 0.003,
) -> PnLRanker:
    """Factory function with standard settings."""
    config = RankingConfig(
        horizon_hours=horizon_hours,
        sl_pct=sl_pct,
        pnl_hurdle_pct=pnl_hurdle_pct,
        funding_extreme_threshold=funding_extreme_threshold,
    )
    return PnLRanker(config)
