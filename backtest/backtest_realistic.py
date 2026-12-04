#!/usr/bin/env python3
"""
Realistic Neutral Grid Bot Backtester — bidirectional (long + short).

Uses close-to-close crossing only, matching real Binance Neutral Grid
execution patterns:
- Price crosses UP through level: close long from below (TP), open short
- Price crosses DOWN through level: close short from above (TP), open long
"""
from __future__ import annotations

import asyncio
import argparse
import copy
import logging
import math
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any, List, Dict, TYPE_CHECKING, cast
import numpy as np
import pandas as pd

from backtest.btk_execution_evidence import (
    ExecutionEvidenceBundle,
    bar_open_ms,
    build_receipt,
)
from backtest.btk_scenario_authority import (
    AUTHORITY_PROJECTION_VERSION,
    SCENARIO_MODEL_VERSION,
    build_engine_state,
    compare_scenario_snapshots,
)
from neutralgrid.api.binance_client import BinanceClient
from neutralgrid.backtest.arc01_contract import Arc01Policy, STOP_LOSS, TAKE_PROFIT
from neutralgrid.grid.capital_preservation import (
    CapitalPreservationConfig,
    CapitalPreservationPolicy,
)
from neutralgrid.grid.equity_circuit_breaker import (
    CircuitBreakerConfig,
    EquityCircuitBreaker,
)
from neutralgrid.grid.formulas import (
    BINANCE_DISPLAYED_INTERVALS,
    GEOMETRIC,
    grid_spacing_pct as _canonical_grid_spacing_pct,
    grid_interval_count,
    grid_price_levels,
)
from neutralgrid.grid.execution_contract import (
    DEFAULT_EXECUTION_STOP_PRICE_FRACTION,
    resolve_geometric_execution_contract,
)

try:
    from neutralgrid.core.constants import BOT_HORIZON_HOURS as BOT_HORIZON_HOURS
except ImportError:  # pragma: no cover — editable install expected
    BOT_HORIZON_HOURS: float = 6.0

if TYPE_CHECKING:
    from backtest.btk_seed_state import SeedState

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("backtest_realistic")


@dataclass
class GridConfig:
    """Grid bot configuration.

    WARNING: Default values for ``funding_mode`` and ``close_fee_mode`` differ from
    TRAINING_ENGINE_DEFAULTS in btk_label_contract.py.  For training label
    generation, always use ``build_training_config()`` from
    btk_unified_runner.py, which applies consistent training-standard defaults.

    Step 20 (Plan v6.0): fields whose GridConfig defaults differ from
    TRAINING_ENGINE_DEFAULTS — these divergences are by design (backward
    compat for ad-hoc research runs vs strict training physics):

    ============ ================ ================
    Field        GridConfig       Training Default
    ============ ================ ================
    funding_mode snapshot         continuous
    close_fee_mode taker          maker
    cb_trailing_activate_pct 2.0  999.0
    cb_trailing_offset_pct 1.0   999.0
    cb_inventory_imbalance_ratio 0.80 0.85
    cb_inventory_imbalance_dd_pct 2.0 3.0
    ============ ================ ================
    """
    symbol: str
    lower: float
    upper: float
    num_grids: int
    mode: str = GEOMETRIC
    grid_count_semantics: str = BINANCE_DISPLAYED_INTERVALS
    capital: float = 400.0
    capital_fraction: float = 1.0
    leverage: int = 10
    volatility_target_pct: float | None = None
    volatility_proxy_pct: float | None = None
    volatility_scale_min: float = 0.05
    volatility_scale_max: float = 1.0
    maker_fee: float = 0.0002
    taker_fee: float = 0.0005
    # Order lifecycle delay: after a fill triggers a new order at a grid
    # level, it takes this many bars for the order to be placed in the book
    # and become fillable.  Binance grid bots use resting limit orders that
    # fill on touch, but the *replacement* order after a fill needs time to
    # be detected, placed via API, and queued.  Calibrated from live data
    # (ADAUSDT/LTCUSDT Feb 8 2026): minimum observed gap ≈ 2-3 minutes.
    order_delay_bars: int = 2
    funding_rate: float = 0.0001  # Default funding rate per 8h period
    funding_interval_bars: int = 480  # 8h * 60 min = 480 bars for 1m data
    slippage_bps: float = 0.0  # Slippage in basis points per fill
    # Inventory lifecycle: max holding time for any single position (in bars)
    # Positions exceeding this are force-closed at current price.
    # Default: 6h = 360 bars for 1m data
    max_holding_bars: int = int(BOT_HORIZON_HOURS * 60)
    # Funding accrual mode:
    #   "snapshot"   — charge only at exact funding_interval_bars ticks (legacy)
    #   "continuous"  — prorate per bar based on open notional (more realistic)
    funding_mode: str = "snapshot"
    # Fee charged on grid-crossing close (sell) fills.
    # "taker" = aggressive/market-like (default, conservative)
    # "maker" = resting limit (matches live grid bot TP orders)
    close_fee_mode: str = "taker"
    # P0-A: Liquidation — Binance bracket 1 maintenance margin rate (0-50k notional)
    maintenance_margin_rate: float = 0.004
    # Actual execution stop; independent of terminal-PnL and generic price barriers.
    execution_stop_price_fraction: float = DEFAULT_EXECUTION_STOP_PRICE_FRACTION
    # P0-B: Exchange filter rounding (0 = no rounding, backward compatible)
    tick_size: float = 0.0   # PRICE_FILTER: round grid levels to this increment
    step_size: float = 0.0   # LOT_SIZE: round position qty to this increment
    # P1-A: Price source — "last" (default) or "mark" (for PnL/liquidation realism)
    price_source: str = "last"
    valuation_price_source: str = "last"
    # P1-B: Historical funding rate series — list of per-8h rates indexed by window
    # None = use static funding_rate (backward compatible)
    funding_rate_series: list | None = None
    # P1-C: Margin mode — "isolated" (default) or "cross" (documentation/serialization)
    margin_mode: str = "isolated"
    # P2-B: Bid-ask spread model — half-spread in basis points per side (0 = backward compat)
    spread_bps: float = 0.0
    # P3-A: Fill mode — "close" (close-to-close only, default) or "wick" (use high/low)
    fill_mode: str = "close"
    # P0+P1: Global cooldown — after ANY fill, ALL levels blocked for N bars
    # Models real bot cancel → recompute → replace cycle (~1-2 min)
    global_cooldown_bars: int = 0   # 0 = disabled (backward compatible)
    # ── Equity Circuit Breaker — loss truncation + profit preservation ──
    # Solves asymmetry: winners +3-5% but losers -10%.
    # Without CB at 60% WR: EV = 0.60×4 + 0.40×(-10) = -1.6% (negative)
    # With CB at 5%  at 60% WR: EV = 0.60×4 + 0.40×(-5) = +0.4% (positive)
    cb_enabled: bool = False          # Off by default (backward compat)
    cb_max_dd_pct: float = 5.0        # Exit if loss from initial capital > X%
    cb_trailing_activate_pct: float = 2.0  # Activate trailing lock after +X% profit
    cb_trailing_offset_pct: float = 1.0    # Trail X% below peak profit
    cb_inventory_imbalance_ratio: float = 0.80  # Exit if >80% on one side
    cb_inventory_imbalance_dd_pct: float = 2.0   # Min DD for imbalance trigger
    # ── Capital-preservation specialization (off by default) ──
    capital_preservation_enabled: bool = False
    manual_cancel_loss_pct: float = 5.0
    accelerated_drop_pct_per_bar: float = 2.0
    automatic_stop_loss_pct: float = 10.0
    absolute_drawdown_ceiling_pct: float = 15.0
    recovery_horizon_bars: int = int(BOT_HORIZON_HOURS * 60)
    # Isolated ARC-01 shadow policy. None preserves every legacy execution path.
    arc01_policy: Arc01Policy | None = None


@dataclass
class Trade:
    """A single grid trade."""
    timestamp: datetime
    side: str  # 'buy' or 'sell'
    price: float
    quantity: float
    pnl: float = 0.0


@dataclass
class _WickBarContext:
    """Complete pre-wick inputs shared by deterministic and scenario paths."""
    bar_idx: int
    timestamp: datetime
    prev_close: float
    curr_close: float
    valuation_price: float
    execution_open: float
    execution_high: float
    execution_low: float
    orders_active_at_open: Dict[tuple[float, str], bool]
    positions_at_open: Dict[float, str]
    can_open: bool
    position_size: float
    close_fee_rate: float
    half_spread_factor: float
    delay: int
    filled_this_bar: set[float]
    wick_levels: list[tuple[float, str | None]] = field(default_factory=list)


@dataclass
class _WickDelta:
    """Run-local accounting produced by one shared wick execution path."""
    total_pnl: float = 0.0
    total_fees: float = 0.0
    equity_delta: float = 0.0
    round_trips: int = 0
    wins: int = 0
    ambiguity_records: list[dict] = field(default_factory=list)


@dataclass
class _ForcedCloseSettlement:
    """Actual residual-inventory settlement at adverse execution prices."""
    equity: float
    raw_settlement: float
    reference_equity: float
    shortfall: float
    gross_pnl: float
    fees: float
    slippage: float
    taker_cost: float
    closing_trades: list[Trade]
    execution_prices: dict[float, float]
    round_trips: int
    wins: int
    holding_durations: list[int]


class RealisticGridBacktester:
    """
    Realistic neutral grid bot simulator — bidirectional (long + short).

    Matches Binance Neutral Grid Bot behavior:
    1. Close-to-close crossing with optional wick fills
    2. One position per grid level (long below price, short above)
    3. Realistic execution timing with order delay
    4. Longs pay funding, shorts receive (net notional funding)
    """

    def __init__(
        self,
        config: GridConfig,
        *,
        execution_evidence: ExecutionEvidenceBundle | None = None,
    ):
        if config.num_grids < 2:
            raise ValueError(
                f"num_grids must be >= 2; got {config.num_grids}"
            )
        self.config = config
        # Observed intrabar directions for bars OHLC cannot order. None keeps
        # the historical comparison-only behavior exactly unchanged.
        self._execution_evidence = execution_evidence
        if config.arc01_policy is not None:
            if config.capital_preservation_enabled or config.cb_enabled:
                raise ValueError("ARC-01 cannot enable legacy credit/early-exit profiles")
            if (config.capital != config.arc01_policy.margin or config.capital_fraction != 1.0
                    or config.volatility_target_pct is not None or config.volatility_proxy_pct is not None):
                raise ValueError("ARC-01 requires the once-resolved initial margin")
            if config.valuation_price_source != "mark" or config.fill_mode != "close" or config.max_holding_bars != 0:
                raise ValueError("ARC-01 requires explicit mark/close-diagnostic execution and policy expiry")
        self.execution_contract = resolve_geometric_execution_contract(
            config.lower,
            config.upper,
            leverage_min=config.leverage,
            leverage_max=config.leverage,
            stop_fraction=config.execution_stop_price_fraction,
            maintenance_margin_rate=config.maintenance_margin_rate,
            enforce_policy=False,
        )
        if not self.execution_contract.is_valid:
            raise ValueError(
                f"Invalid execution contract: {self.execution_contract.reason}"
            )
        self.grid_count_semantics = str(
            getattr(config, "grid_count_semantics", BINANCE_DISPLAYED_INTERVALS)
        ).strip().lower()
        self.grid_intervals = grid_interval_count(config.num_grids, self.grid_count_semantics)
        self.grid_levels = self._compute_grid_levels()
        self._level_to_idx = {level: i for i, level in enumerate(self.grid_levels)}
        self.grid_spacing = self.grid_levels[1] - self.grid_levels[0]
        self.grid_spacing_pct = _canonical_grid_spacing_pct(
            config.lower,
            config.upper,
            config.num_grids,
            str(config.mode).lower(),
            self.grid_count_semantics,
        )
        self._effective_capital, self._volatility_scale_applied = self._resolve_effective_capital()

        # Position tracking: grid_level -> {'entry_price': float, 'qty': float, 'side': str, 'entry_time': datetime, 'entry_bar': int}
        self.positions: Dict[float, dict] = {}
        self.trades: List[Trade] = []
        self.equity_curve = []

        # Order lifecycle: tracks the earliest bar a newly placed order at
        # each grid level becomes fillable.  Models the Binance order
        # placement cycle (fill detection -> API call -> order in book).
        self._level_available_bar: Dict[float, int] = {}
        self._seed_active_sides_by_level: Dict[float, set[str]] = {}
        self._seed_restrict_active_ladder = False
        self._seeded_active_level_count = 0
        self._seed_position_size_override: float | None = None
        self._seed_qty_source = "none"
        self._seed_evidence_class = "missing"
        self._seed_source = ""

        # Inventory lifecycle metrics
        self._stale_closes = 0       # Positions force-closed for exceeding max hold
        self._hold_durations: List[int] = []  # Bars held per closed position

        # P0-A: Liquidation state
        self._liquidated = False
        self._liquidation_bar: int = -1
        self._liquidation_equity: float = 0.0
        self._liquidation_price: float | None = None
        self._liquidation_reason = ""
        self._liquidation_raw_settlement = 0.0
        self._liquidation_reference_equity = 0.0
        self._liquidation_shortfall = 0.0
        self._liquidation_gross_pnl = 0.0
        self._liquidation_fees = 0.0
        self._liquidation_slippage = 0.0
        self._liquidation_taker_cost = 0.0
        self._liquidation_execution_prices: dict[float, float] = {}

        # Actual geometric execution-stop state (never inferred from PnL).
        self._stop_exit = False
        self._exit_reason = ""
        self._stop_price: float | None = None
        self._stop_reference_price: float | None = None
        self._stop_side = ""
        self._stop_bar = -1
        self._stop_time_utc = ""
        self._stop_execution_prices: dict[float, float] = {}
        self._stop_raw_settlement = 0.0
        self._stop_gross_pnl = 0.0
        self._stop_fees = 0.0
        self._stop_slippage = 0.0
        self._stop_taker_cost = 0.0

        # Capital-preservation hard-floor audit state. The floor is only
        # active for the explicit specialization; canonical behavior is
        # unchanged when capital_preservation_enabled is false.
        self._capital_preservation_floor_applied = False
        self._capital_preservation_floor_adjustment_usdt = 0.0

        # P0+P1: Global cooldown state
        self._global_cooldown_until: int = 0  # bar index when cooldown expires

        # ── Equity Circuit Breaker state ───────────────────────────────────
        if config.capital_preservation_enabled:
            self._circuit_breaker: EquityCircuitBreaker | CapitalPreservationPolicy = (
                CapitalPreservationPolicy(
                    CapitalPreservationConfig(
                        enabled=True,
                        manual_cancel_loss_pct=config.manual_cancel_loss_pct,
                        accelerated_drop_pct_per_bar=config.accelerated_drop_pct_per_bar,
                        automatic_stop_loss_pct=config.automatic_stop_loss_pct,
                        absolute_drawdown_ceiling_pct=config.absolute_drawdown_ceiling_pct,
                        recovery_horizon_bars=config.recovery_horizon_bars,
                    ),
                    initial_capital=1.0,
                )
            )
        else:
            self._circuit_breaker = EquityCircuitBreaker(
                CircuitBreakerConfig(
                    enabled=config.cb_enabled,
                    max_dd_pct=config.cb_max_dd_pct,
                    trailing_activate_pct=config.cb_trailing_activate_pct,
                    trailing_offset_pct=config.cb_trailing_offset_pct,
                    inventory_imbalance_ratio=config.cb_inventory_imbalance_ratio,
                    inventory_imbalance_dd_pct=config.cb_inventory_imbalance_dd_pct,
                ),
                initial_capital=0.0,  # Set in run() after effective capital resolved
            )

    def _resolve_effective_capital(self) -> tuple[float, float]:
        """Resolve deployed capital after capital_fraction and vol targeting."""
        cfg = self.config
        base_capital = max(float(cfg.capital), 0.0)
        fraction = float(np.clip(float(getattr(cfg, "capital_fraction", 1.0)), 0.0, 1.0))
        deployed = base_capital * fraction

        vol_scale = 1.0
        target = getattr(cfg, "volatility_target_pct", None)
        proxy = getattr(cfg, "volatility_proxy_pct", None)
        if target is not None and proxy is not None:
            try:
                target_f = float(target)
                proxy_f = float(proxy)
                if target_f > 0 and proxy_f > 0:
                    vol_scale = float(
                        np.clip(
                            target_f / proxy_f,
                            float(getattr(cfg, "volatility_scale_min", 0.05)),
                            float(getattr(cfg, "volatility_scale_max", 1.0)),
                        )
                    )
                    deployed *= vol_scale
            except Exception:
                vol_scale = 1.0

        deployed = max(float(deployed), 0.0)
        return deployed, float(vol_scale)

    def _unrealized_pnl(self, mark_price: float) -> float:
        """Compute total unrealized PnL across all open positions at *mark_price*.

        Long positions profit when mark_price > entry_price.
        Short positions profit when mark_price < entry_price.
        """
        total = 0.0
        for pos in self.positions.values():
            if pos['side'] == 'long':
                total += (mark_price - pos['entry_price']) * pos['qty']
            else:  # short
                total += (pos['entry_price'] - mark_price) * pos['qty']
        return total

    def _maintenance_breach(
        self, cash: float, inventory: List[dict], mark_price: float
    ) -> tuple[bool, float, float]:
        """Evaluate fixed-inventory equity and maintenance at one mark."""
        notional = sum(mark_price * pos['qty'] for pos in inventory)
        unrealized = sum(
            (mark_price - pos['entry_price']) * pos['qty']
            * (1 if pos['side'] == 'long' else -1)
            for pos in inventory
        )
        equity = cash + unrealized
        maintenance = notional * self.config.maintenance_margin_rate
        breached = notional > 0 and equity <= maintenance
        return bool(breached), float(equity), float(maintenance)

    def _resting_limit_reference(
        self,
        side: str,
        level: float,
        bar_open: float,
        active_at_open: bool,
        bar_low: float,
        bar_high: float,
    ) -> float | None:
        """Return an executable gap-aware reference, or None if unsupported."""
        normalized_side = side.strip().upper()
        gap_beyond_limit = (
            normalized_side == "BUY" and bar_open < level
        ) or (
            normalized_side == "SELL" and bar_open > level
        )
        reference = bar_open if active_at_open and gap_beyond_limit else level
        if (
            not bool(np.isfinite(reference))
            or reference <= 0
            or reference < bar_low
            or reference > bar_high
        ):
            return None
        return float(reference)

    def _settle_forced_close(
        self,
        *,
        bar_idx: int,
        cash: float,
        reference_price: float,
        timestamp: datetime,
        apply_isolated_floor: bool,
    ) -> _ForcedCloseSettlement:
        """Close all residual inventory once at adverse, executable prices.

        ``reference_price`` determines the trigger and reference-price PnL;
        each closing trade instead records its actual slipped execution price.
        The optional isolated floor is a loss-allocation convention, never an
        execution-price recovery or a source of trading profit.
        """
        if str(self.config.margin_mode).strip().lower() != "isolated":
            raise ValueError("Forced-close settlement requires isolated margin")
        if not math.isfinite(cash):
            raise ValueError("Forced-close cash must be finite")
        if not math.isfinite(reference_price) or reference_price <= 0:
            raise ValueError("Forced-close reference price must be finite and positive")

        slippage_rate = float(self.config.slippage_bps) / 10000.0
        taker_fee_rate = float(self.config.taker_fee)
        entries: list[tuple[float, dict, float, float, float, float, float, int]] = []
        gross_reference = 0.0
        gross_execution = 0.0
        taker_cost = 0.0
        for level, pos in self.positions.items():
            side = str(pos["side"]).strip().lower()
            if side not in {"long", "short"}:
                raise ValueError(f"Unsupported forced-close position side: {side}")
            direction = 1.0 if side == "long" else -1.0
            quantity = float(pos["qty"])
            entry_price = float(pos["entry_price"])
            execution_price = reference_price * (1.0 - direction * slippage_rate)
            if (
                not math.isfinite(execution_price)
                or execution_price <= 0
                or not math.isfinite(quantity)
                or quantity <= 0
                or not math.isfinite(entry_price)
                or entry_price <= 0
            ):
                raise ValueError("Invalid forced-close position or execution price")
            reference_pnl = direction * (reference_price - entry_price) * quantity
            execution_pnl = direction * (execution_price - entry_price) * quantity
            position_taker_cost = execution_price * quantity * taker_fee_rate
            net_execution_pnl = execution_pnl - position_taker_cost
            hold_bars = bar_idx - int(pos.get("entry_bar", 0))
            entries.append((
                float(level), pos, execution_price, reference_pnl,
                execution_pnl, position_taker_cost, net_execution_pnl, hold_bars,
            ))
            gross_reference += reference_pnl
            gross_execution += execution_pnl
            taker_cost += position_taker_cost

        reference_equity = cash + gross_reference
        slippage_effect = gross_reference - gross_execution
        raw_settlement = reference_equity - slippage_effect - taker_cost
        shortfall = max(0.0, -raw_settlement) if apply_isolated_floor else 0.0
        settled_equity = max(raw_settlement, 0.0) if apply_isolated_floor else raw_settlement

        closing_trades: list[Trade] = []
        execution_prices: dict[float, float] = {}
        holding_durations: list[int] = []
        wins = 0
        for (
            level, pos, execution_price, _reference_pnl, _execution_pnl,
            _position_taker_cost, net_execution_pnl, hold_bars,
        ) in entries:
            close_side = "sell" if pos["side"] == "long" else "buy"
            closing_trades.append(Trade(
                timestamp, close_side, execution_price, float(pos["qty"]),
                net_execution_pnl,
            ))
            execution_prices[level] = execution_price
            holding_durations.append(hold_bars)
            wins += int(net_execution_pnl > 0)

        # Mutate only after every position and execution input has validated.
        self.trades.extend(closing_trades)
        self._hold_durations.extend(holding_durations)
        self.positions.clear()
        return _ForcedCloseSettlement(
            equity=float(settled_equity),
            raw_settlement=float(raw_settlement),
            reference_equity=float(reference_equity),
            shortfall=float(shortfall),
            gross_pnl=float(gross_reference),
            fees=float(slippage_effect + taker_cost),
            slippage=float(slippage_effect),
            taker_cost=float(taker_cost),
            closing_trades=closing_trades,
            execution_prices=execution_prices,
            round_trips=len(closing_trades),
            wins=wins,
            holding_durations=holding_durations,
        )

    def _record_liquidation(
        self,
        *,
        bar_idx: int,
        cash: float,
        price: float,
        reason: str,
        timestamp: datetime,
    ) -> _ForcedCloseSettlement:
        settlement = self._settle_forced_close(
            bar_idx=bar_idx,
            cash=cash,
            reference_price=price,
            timestamp=timestamp,
            apply_isolated_floor=True,
        )
        self._liquidated = True
        self._liquidation_bar = bar_idx
        self._liquidation_equity = settlement.equity
        self._liquidation_price = float(price)
        self._liquidation_reason = reason
        self._liquidation_raw_settlement = settlement.raw_settlement
        self._liquidation_reference_equity = settlement.reference_equity
        self._liquidation_shortfall = settlement.shortfall
        self._liquidation_gross_pnl = settlement.gross_pnl
        self._liquidation_fees = settlement.fees
        self._liquidation_slippage = settlement.slippage
        self._liquidation_taker_cost = settlement.taker_cost
        self._liquidation_execution_prices = dict(settlement.execution_prices)
        return settlement

    def _execution_stop_trigger(
        self,
        *,
        bar_open: float,
        bar_high: float,
        bar_low: float,
        allow_open_gap: bool,
    ) -> tuple[float, float, str, bool] | None:
        """Return reference, trigger, inventory side and gap status."""
        if not self.positions:
            return None
        signed_quantity = sum(
            float(pos["qty"]) * (1.0 if pos["side"] == "long" else -1.0)
            for pos in self.positions.values()
        )
        if signed_quantity > 0.0:
            trigger = self.execution_contract.stop_long
            gapped = allow_open_gap and bar_open <= trigger
            if gapped or bar_low <= trigger:
                return (
                    float(bar_open if gapped else trigger),
                    float(trigger), "net_long", bool(gapped),
                )
        elif signed_quantity < 0.0:
            trigger = self.execution_contract.stop_short
            gapped = allow_open_gap and bar_open >= trigger
            if gapped or bar_high >= trigger:
                return (
                    float(bar_open if gapped else trigger),
                    float(trigger), "net_short", bool(gapped),
                )
        return None

    def _stop_has_intrabar_competition(
        self,
        *,
        bar_idx: int,
        prev_close: float,
        curr_close: float,
        bar_high: float,
        bar_low: float,
        can_open: bool,
    ) -> bool:
        """Conservatively identify events whose stop ordering needs scenarios."""
        if self.config.max_holding_bars > 0 and any(
            bar_idx - int(pos.get("entry_bar", bar_idx)) >= self.config.max_holding_bars
            for pos in self.positions.values()
        ):
            return True

        def level_relevant(level: float) -> bool:
            level_idx = self._level_to_idx[level]
            adjacent_levels = [level]
            if level_idx > 0:
                adjacent_levels.append(self.grid_levels[level_idx - 1])
            if level_idx + 1 < len(self.grid_levels):
                adjacent_levels.append(self.grid_levels[level_idx + 1])
            if any(adjacent in self.positions for adjacent in adjacent_levels):
                return True
            return bool(can_open and any(
                self._is_level_available(level, bar_idx, side=side)
                for side in ("BUY", "SELL")
            ))

        for level in self.grid_levels:
            close_crossed = (
                prev_close < level <= curr_close
                or prev_close > level >= curr_close
            )
            wick_touched = (
                str(self.config.fill_mode).lower() == "wick"
                and bar_low <= level <= bar_high
            )
            if (close_crossed or wick_touched) and level_relevant(level):
                return True
        return False

    def _record_execution_stop(
        self,
        *,
        bar_idx: int,
        cash: float,
        reference_price: float,
        trigger_price: float,
        inventory_side: str,
        timestamp: datetime,
    ) -> _ForcedCloseSettlement:
        settlement = self._settle_forced_close(
            bar_idx=bar_idx,
            cash=cash,
            reference_price=reference_price,
            timestamp=timestamp,
            apply_isolated_floor=False,
        )
        self._stop_exit = True
        self._exit_reason = "execution_stop"
        self._stop_price = float(trigger_price)
        self._stop_reference_price = float(reference_price)
        self._stop_side = inventory_side
        self._stop_bar = bar_idx
        self._stop_time_utc = timestamp.isoformat()
        self._stop_execution_prices = dict(settlement.execution_prices)
        self._stop_raw_settlement = settlement.raw_settlement
        self._stop_gross_pnl = settlement.gross_pnl
        self._stop_fees = settlement.fees
        self._stop_slippage = settlement.slippage
        self._stop_taker_cost = settlement.taker_cost
        self._level_available_bar.clear()
        return settlement

    def seed_from_state(self, seed: "SeedState", bar0_idx: int = 0) -> None:
        """Optionally seed the backtester with a replay-derived ladder state.

        Sets ``_level_available_bar`` and side-specific active sets for each
        seeded BUY/SELL level so the simulator recognises them as active from
        bar 0 with the verified order side.  Does **not**
        fabricate positions — only marks which grid levels already had
        resting orders in the book at *t0*.

        Parameters
        ----------
        seed : SeedState
            Seed dataclass produced by :func:`backtest.btk_replay_seed_loader.load_seed_from_replay`.
        bar0_idx : int
            Bar index to treat as the start (default 0).
        """
        self.positions.clear()
        self._level_available_bar.clear()
        self._seed_active_sides_by_level.clear()
        self._seed_restrict_active_ladder = False
        self._seeded_active_level_count = 0
        self._seed_position_size_override = None
        self._seed_qty_source = getattr(seed, "qty_source", "none")
        self._seed_evidence_class = getattr(seed, "evidence_class", "missing")
        self._seed_source = getattr(seed, "source", "")

        # Snap each seeded buy level to the nearest grid level
        for sl in seed.open_buy_levels:
            best_level = min(self.grid_levels, key=lambda g: abs(g - sl.price))
            if sl.price > 0 and abs(best_level - sl.price) / sl.price < 0.02:  # 2% tolerance
                self._level_available_bar[best_level] = bar0_idx
                self._seed_active_sides_by_level.setdefault(best_level, set()).add("BUY")

        for sl in seed.open_sell_levels:
            best_level = min(self.grid_levels, key=lambda g: abs(g - sl.price))
            if sl.price > 0 and abs(best_level - sl.price) / sl.price < 0.02:
                self._level_available_bar[best_level] = bar0_idx
                self._seed_active_sides_by_level.setdefault(best_level, set()).add("SELL")

        self._seeded_active_level_count = len(self._level_available_bar)
        self._seed_restrict_active_ladder = self._seeded_active_level_count > 0

        qty_override = getattr(seed, "qty_per_order", None)
        if qty_override is not None:
            try:
                qty = float(qty_override)
                if qty > 0 and np.isfinite(qty):
                    self._seed_position_size_override = qty
            except (TypeError, ValueError):
                self._seed_position_size_override = None

    def _is_level_available(self, level: float, bar_idx: int, side: str | None = None) -> bool:
        """Return whether *level* has an active order at *bar_idx*."""
        if self._seed_restrict_active_ladder and level not in self._level_available_bar:
            return False
        if self._seed_restrict_active_ladder and side is not None:
            allowed_sides = self._seed_active_sides_by_level.get(level, set())
            if side.strip().upper() not in allowed_sides:
                return False
        return bar_idx >= self._level_available_bar.get(level, 0)

    def _compute_grid_levels(self) -> List[float]:
        """Compute grid price levels, optionally rounded to tick_size.

        ``grid_count_semantics`` makes the convention explicit:
        ``legacy_line_count`` creates ``num_grids`` levels, while
        ``binance_displayed_intervals`` creates ``num_grids + 1`` levels per
        Binance's displayed grid-count formula.
        """
        cfg = self.config
        mode = str(getattr(cfg, "mode", GEOMETRIC)).strip().lower()
        return grid_price_levels(cfg.lower, cfg.upper, cfg.num_grids, mode,
                                 self.grid_count_semantics, cfg.tick_size)

    def _get_position_size(self) -> float:
        """Calculate position size per grid, optionally rounded to step_size."""
        if self._seed_position_size_override is not None:
            return self._seed_position_size_override
        cfg = self.config
        capital_per_grid = (self._effective_capital * cfg.leverage) / cfg.num_grids
        avg_price = (cfg.lower + cfg.upper) / 2
        if avg_price <= 0:
            raise ValueError(f"Invalid grid range: lower={cfg.lower}, upper={cfg.upper}, avg_price must be > 0")
        qty = capital_per_grid / avg_price
        if cfg.step_size > 0:
            qty = round(round(qty / cfg.step_size) * cfg.step_size, 10)
        return qty

    def _force_close_stale_positions(
        self,
        bar_idx: int,
        curr_close: float,
        ts,
    ) -> tuple[float, float, int, int]:
        """
        Force-close any position held longer than max_holding_bars.

        Inventory lifecycle control: stale positions are closed at market
        (current close price) with taker fee + slippage to prevent
        indefinite exposure and capital lock-up.

        Returns:
            (total_pnl_delta, total_fee_delta, round_trips_delta, wins_delta)
        """
        cfg = self.config
        if cfg.max_holding_bars <= 0:
            return (0.0, 0.0, 0, 0)

        pnl_delta = 0.0
        fee_delta = 0.0
        rt_delta = 0
        win_delta = 0
        stale_levels = []

        for level, pos in list(self.positions.items()):
            hold_bars = bar_idx - pos.get('entry_bar', bar_idx)
            if hold_bars >= cfg.max_holding_bars:
                stale_levels.append(level)

        for level in stale_levels:
            pos = self.positions[level]
            hold_bars = bar_idx - pos.get('entry_bar', bar_idx)
            # Force close at current market price (taker execution)
            if pos['side'] == 'long':
                pnl = (curr_close - pos['entry_price']) * pos['qty']
            else:  # short
                pnl = (pos['entry_price'] - curr_close) * pos['qty']
            fee = curr_close * pos['qty'] * cfg.taker_fee
            slippage = curr_close * pos['qty'] * (cfg.slippage_bps / 10000)
            net = pnl - fee - slippage

            close_side = 'sell' if pos['side'] == 'long' else 'buy'
            self.trades.append(Trade(ts, close_side, curr_close, pos['qty'], net))
            pnl_delta += pnl
            fee_delta += fee + slippage
            rt_delta += 1
            if net > 0:
                win_delta += 1

            self._hold_durations.append(hold_bars)
            self._stale_closes += 1
            del self.positions[level]
            # Level becomes available again after delay
            self._level_available_bar[level] = bar_idx + cfg.order_delay_bars
            logger.debug(
                f"STALE CLOSE at {curr_close:.4f} (held {hold_bars} bars, "
                f"entry {pos['entry_price']:.4f}, PnL: {net:.2f})"
            )

        return (pnl_delta, fee_delta, rt_delta, win_delta)

    def _wick_event_relevant(
        self, context: _WickBarContext, level: float, direction_up: bool
    ) -> bool:
        """Return whether a touched level can change inventory in this path."""
        level_idx = self._level_to_idx[level]
        if direction_up and level_idx > 0:
            below = self.positions.get(self.grid_levels[level_idx - 1])
            if below is not None and below.get("side") == "long":
                return True
        if not direction_up and level_idx < len(self.grid_levels) - 1:
            above = self.positions.get(self.grid_levels[level_idx + 1])
            if above is not None and above.get("side") == "short":
                return True
        # An occupied touched level with an active order is path evidence even
        # when neither branch changes it; inactive replacement orders are not.
        if level in self.positions and any(
            self._is_level_available(level, context.bar_idx, side=side)
            for side in ("BUY", "SELL")
        ):
            return True

        eligible = (
            self.config.lower < level <= self.config.upper
            if direction_up else
            self.config.lower <= level < self.config.upper
        )
        side = "SELL" if direction_up else "BUY"
        return bool(
            eligible
            and level not in self.positions
            and context.can_open
            and self._is_level_available(level, context.bar_idx, side=side)
        )

    def _observed_wick_evidence(
        self, bar_idx: int, timestamp: datetime
    ) -> tuple[bool, dict[str, Any]] | None:
        """Return ``(observed_direction, receipt)`` for this bar, or ``None``.

        Fail closed: a missing/unusable record, an unknown symbol, or a receipt
        that cannot be constructed leaves the caller on the comparison path.
        Evidence is additive and must never abort a candidate.
        """
        if self._execution_evidence is None:
            return None
        try:
            record = self._execution_evidence.lookup(
                self.config.symbol, bar_open_ms(timestamp)
            )
            if record is None or not record.usable:
                return None
            receipt = build_receipt(
                record, bar_idx=bar_idx, timestamp=timestamp.isoformat()
            )
        except Exception:  # noqa: BLE001 - evidence must never break a run
            logger.debug(
                "Execution evidence skipped for %s at bar %d",
                self.config.symbol,
                bar_idx,
                exc_info=True,
            )
            return None
        if receipt is None:
            return None
        return bool(record.direction_up), receipt

    def _execute_wick_path(
        self, context: _WickBarContext, direction_up: bool
    ) -> _WickDelta:
        """Execute supported wick events in one declared directional order."""
        cfg = self.config
        delta = _WickDelta()
        ordered_levels = sorted(
            context.wick_levels, key=lambda item: item[0], reverse=not direction_up
        )
        for level, supported_direction in ordered_levels:
            if supported_direction is not None:
                if (supported_direction == "up") != direction_up:
                    continue
            level_idx = self._level_to_idx[level]
            if direction_up:
                if level_idx > 0:
                    below_level = self.grid_levels[level_idx - 1]
                    if (
                        below_level in self.positions
                        and self.positions[below_level].get("side") == "long"
                    ):
                        pos = self.positions[below_level]
                        sell_reference = self._resting_limit_reference(
                            "SELL", level, context.execution_open,
                            context.positions_at_open.get(below_level) == "LONG",
                            context.execution_low, context.execution_high,
                        )
                        if sell_reference is None:
                            delta.ambiguity_records.append({
                                "timestamp": context.timestamp.isoformat(),
                                "reason": "fill_reference_outside_bar",
                                "level": level,
                                "side": "SELL",
                            })
                            context.filled_this_bar.add(level)
                            continue
                        sell_price = sell_reference * (1 - context.half_spread_factor)
                        pnl = (sell_price - pos["entry_price"]) * pos["qty"]
                        fee = sell_price * pos["qty"] * context.close_fee_rate
                        slip = sell_price * pos["qty"] * (cfg.slippage_bps / 10000)
                        net = pnl - fee - slip
                        self.trades.append(Trade(
                            context.timestamp, "sell", sell_price, pos["qty"], net
                        ))
                        delta.total_pnl += pnl
                        delta.total_fees += fee + slip
                        delta.equity_delta += net
                        delta.round_trips += 1
                        delta.wins += int(net > 0)
                        self._hold_durations.append(
                            context.bar_idx - pos.get("entry_bar", 0)
                        )
                        del self.positions[below_level]
                        self._level_available_bar[below_level] = (
                            context.bar_idx + context.delay
                        )

                if cfg.lower < level <= cfg.upper and level not in self.positions:
                    if context.can_open and self._is_level_available(
                        level, context.bar_idx, side="SELL"
                    ):
                        short_reference = self._resting_limit_reference(
                            "SELL", level, context.execution_open,
                            context.orders_active_at_open[(level, "SELL")],
                            context.execution_low, context.execution_high,
                        )
                        if short_reference is None:
                            delta.ambiguity_records.append({
                                "timestamp": context.timestamp.isoformat(),
                                "reason": "fill_reference_outside_bar",
                                "level": level,
                                "side": "SELL",
                            })
                            context.filled_this_bar.add(level)
                            continue
                        short_entry = short_reference * (1 - context.half_spread_factor)
                        fee = short_entry * context.position_size * cfg.maker_fee
                        slip = short_entry * context.position_size * (cfg.slippage_bps / 10000)
                        self.positions[level] = {
                            "entry_price": short_entry,
                            "qty": context.position_size,
                            "side": "short",
                            "entry_time": context.timestamp,
                            "entry_bar": context.bar_idx,
                        }
                        self.trades.append(Trade(
                            context.timestamp, "sell", short_entry,
                            context.position_size, -(fee + slip),
                        ))
                        delta.total_fees += fee + slip
                        delta.equity_delta -= fee + slip
                        self._level_available_bar[level] = context.bar_idx + context.delay
                continue

            if level_idx < len(self.grid_levels) - 1:
                above_level = self.grid_levels[level_idx + 1]
                if (
                    above_level in self.positions
                    and self.positions[above_level].get("side") == "short"
                ):
                    pos = self.positions[above_level]
                    buy_reference = self._resting_limit_reference(
                        "BUY", level, context.execution_open,
                        context.positions_at_open.get(above_level) == "SHORT",
                        context.execution_low, context.execution_high,
                    )
                    if buy_reference is None:
                        delta.ambiguity_records.append({
                            "timestamp": context.timestamp.isoformat(),
                            "reason": "fill_reference_outside_bar",
                            "level": level,
                            "side": "BUY",
                        })
                        context.filled_this_bar.add(level)
                        continue
                    buy_price = buy_reference * (1 + context.half_spread_factor)
                    pnl = (pos["entry_price"] - buy_price) * pos["qty"]
                    fee = buy_price * pos["qty"] * context.close_fee_rate
                    slip = buy_price * pos["qty"] * (cfg.slippage_bps / 10000)
                    net = pnl - fee - slip
                    self.trades.append(Trade(
                        context.timestamp, "buy", buy_price, pos["qty"], net
                    ))
                    delta.total_pnl += pnl
                    delta.total_fees += fee + slip
                    delta.equity_delta += net
                    delta.round_trips += 1
                    delta.wins += int(net > 0)
                    self._hold_durations.append(
                        context.bar_idx - pos.get("entry_bar", 0)
                    )
                    del self.positions[above_level]
                    self._level_available_bar[above_level] = (
                        context.bar_idx + context.delay
                    )

            if cfg.lower <= level < cfg.upper and level not in self.positions:
                if context.can_open and self._is_level_available(
                    level, context.bar_idx, side="BUY"
                ):
                    buy_reference = self._resting_limit_reference(
                        "BUY", level, context.execution_open,
                        context.orders_active_at_open[(level, "BUY")],
                        context.execution_low, context.execution_high,
                    )
                    if buy_reference is None:
                        delta.ambiguity_records.append({
                            "timestamp": context.timestamp.isoformat(),
                            "reason": "fill_reference_outside_bar",
                            "level": level,
                            "side": "BUY",
                        })
                        context.filled_this_bar.add(level)
                        continue
                    buy_price = buy_reference * (1 + context.half_spread_factor)
                    fee = buy_price * context.position_size * cfg.maker_fee
                    slip = buy_price * context.position_size * (cfg.slippage_bps / 10000)
                    self.positions[level] = {
                        "entry_price": buy_price,
                        "qty": context.position_size,
                        "side": "long",
                        "entry_time": context.timestamp,
                        "entry_bar": context.bar_idx,
                    }
                    self.trades.append(Trade(
                        context.timestamp, "buy", buy_price,
                        context.position_size, -(fee + slip),
                    ))
                    delta.total_fees += fee + slip
                    delta.equity_delta -= fee + slip
                    self._level_available_bar[level] = context.bar_idx + context.delay
        return delta

    def _scenario_projection(
        self,
        context: _WickBarContext,
        values: dict[str, float | int],
        starting_capital: float,
    ) -> dict[str, object]:
        """Project every cumulative outcome consumed after this wick bar."""
        equity = float(values["equity"])
        unrealized = self._unrealized_pnl(context.valuation_price)
        total_equity = equity + unrealized
        peak = max(float(values["peak_equity"]), total_equity)
        trough = min(float(values["trough_equity"]), total_equity)
        max_mae = max(float(values["max_mae_usdt"]), peak - total_equity)
        max_mfe = max(float(values["max_mfe_usdt"]), total_equity - trough)
        drawdown = (peak - total_equity) / peak if peak > 0 else 0.0
        max_dd = max(float(values["max_dd"]), drawdown)
        realized_pct = (
            (equity - starting_capital) / starting_capital * 100
            if starting_capital > 0 else 0.0
        )
        duration_hours = (context.bar_idx + 1) / 60.0

        target_bar: int | None = None
        threshold = starting_capital * 1.03
        for index, value in enumerate([*self.equity_curve, total_equity]):
            if math.isfinite(float(value)) and float(value) >= threshold:
                target_bar = index
                break

        hold_durations = list(self._hold_durations)
        return {
            "bar_idx": context.bar_idx,
            "next_prev_close": context.curr_close,
            "last_simulated_bar": context.bar_idx,
            "equity": equity,
            "gross_pnl": float(values["total_pnl"]),
            "fees_paid": float(values["total_fees"]),
            "funding_fees": float(values["total_funding"]),
            "round_trips": int(values["round_trips"]),
            "wins": int(values["wins"]),
            "time_in_range": int(values["time_in_range"]),
            "peak_equity": peak,
            "trough_equity": trough,
            "mae": max_mae,
            "mfe": max_mfe,
            "max_drawdown": max_dd,
            "realized_net_pnl_pct": realized_pct,
            "current_mtm_pnl": total_equity - starting_capital,
            "unrealized_pnl": unrealized,
            "current_label": bool(
                not self._liquidated and total_equity > starting_capital
            ),
            "fast_winner_realized_3pct_le_6h": bool(
                realized_pct >= 3.0 and duration_hours <= 6.0
            ),
            "duration_hours": duration_hours,
            "holding_hours": max(hold_durations) / 60.0 if hold_durations else 0.0,
            "stale_closes": self._stale_closes,
            "liquidated": self._liquidated,
            "liquidation_bar": self._liquidation_bar,
            "liquidation_equity": self._liquidation_equity,
            "liquidation_price": self._liquidation_price,
            "liquidation_reason": self._liquidation_reason,
            "stop_exit": self._stop_exit,
            "exit_reason": self._exit_reason,
            "stop_bar": self._stop_bar,
            "stop_reference_price": self._stop_reference_price,
            "actual_exit_t1": self._stop_bar if self._stop_exit else None,
            "target_reached": target_bar is not None,
            "time_to_target_hours": target_bar / 60.0 if target_bar is not None else None,
            "t1": target_bar,
        }

    def run(self, df: pd.DataFrame) -> dict:
        """
        Run realistic backtest using close-to-close crossing only.

        Args:
            df: DataFrame with columns ['open', 'high', 'low', 'close', 'volume', 'timestamp']
        """
        cfg = self.config
        arc = cfg.arc01_policy
        arc_exit_reason = ""
        arc_exit_time = ""
        arc_ambiguity: list[dict] = []
        execution_ambiguity: list[dict] = []
        scenario_receipts: list[dict] = []
        scenario_count = 0
        scenario_merge_count = 0
        scenario_exclusion_count = 0
        execution_evidence_receipts: list[dict] = []
        execution_evidence_used = 0
        arc_funding_index = 0
        if arc is not None:
            expected = pd.date_range(arc.start, arc.expiry, freq="1min")
            actual = pd.DatetimeIndex(pd.to_datetime(df["timestamp"], utc=True))
            if not actual.equals(expected):
                raise ValueError("ARC-01 requires an exact start-through-expiry minute grid")
            for column in ("open", "high", "low", "close", "mark_open", "mark_high", "mark_low", "mark_close"):
                values = np.asarray(pd.to_numeric(df[column], errors="raise"), dtype=float)
                if not bool(np.all(np.isfinite(values) & (values > 0))):
                    raise ValueError(f"ARC-01 invalid required prices: {column}")
            for prefix in ("", "mark_"):
                o, h, l, c = (np.asarray(df[prefix + name], dtype=float) for name in ("open", "high", "low", "close"))
                if bool(np.any((l > np.minimum(o, c)) | (h < np.maximum(o, c)))):
                    raise ValueError("ARC-01 inconsistent OHLC")
        position_size = self._get_position_size()
        starting_capital = self._effective_capital
        # ERR-072: a zero-qty ladder (capital_fraction below the position-size
        # minimum, or qty rounded to 0 by step_size) must not open positions —
        # a non-deployment records 0 trades, not phantom zero-qty fills.
        can_open = position_size > 0

        total_pnl = 0.0
        total_fees = 0.0
        total_funding = 0.0
        round_trips = 0
        wins = 0

        if len(df) == 0:
            raise ValueError("Cannot backtest empty DataFrame")
        if arc is None:
            for column in ("open", "high", "low", "close"):
                values = np.asarray(pd.to_numeric(df[column], errors="raise"), dtype=float)
                if not bool(np.all(np.isfinite(values) & (values > 0))):
                    raise ValueError(f"Invalid required prices: {column}")
            o = np.asarray(df["open"], dtype=float)
            h = np.asarray(df["high"], dtype=float)
            l = np.asarray(df["low"], dtype=float)
            c = np.asarray(df["close"], dtype=float)
            if bool(np.any((l > np.minimum(o, c)) | (h < np.maximum(o, c)))):
                raise ValueError("inconsistent OHLC")

        prev_close = df.iloc[0]['close']
        equity = starting_capital     # realized-only running equity
        peak_equity = equity
        trough_equity = equity
        max_dd = 0.0
        max_mae_usdt = 0.0
        max_mfe_usdt = 0.0

        time_in_range = 0
        total_bars = len(df)

        # Reset circuit breaker with resolved effective capital
        self._circuit_breaker.reset(starting_capital)

        delay = cfg.order_delay_bars
        close_mode = str(cfg.close_fee_mode).lower()
        close_fee_rate = cfg.taker_fee if close_mode == "taker" else cfg.maker_fee

        # Continuous funding: prorate the per-8h rate to per-bar
        # (overridden per bar when funding_rate_series is provided)
        funding_per_bar = (
            cfg.funding_rate / cfg.funding_interval_bars
            if cfg.funding_mode == "continuous" and cfg.funding_interval_bars > 0 else 0.0
        )

        # P2-B: Half-spread cost factor per side
        half_spread_factor = cfg.spread_bps / 10000

        logger.info(f"Starting backtest with {len(df)} candles (order delay: {delay} bars, funding_mode: {cfg.funding_mode})")
        logger.info(f"Grid levels: {[f'{g:.4f}' for g in self.grid_levels]}")

        _opens = df['open'].to_numpy()
        _closes = df['close'].to_numpy()
        _timestamps = (df['timestamp'] if 'timestamp' in df.columns else df.index).to_numpy()
        _highs = np.asarray(df['high'], dtype=float)
        _lows = np.asarray(df['low'], dtype=float)

        last_sim_bar = len(df) - 1  # Track actual simulation endpoint

        for bar_idx in range(len(df)):
            execution_open = float(_opens[bar_idx])
            execution_high = float(_highs[bar_idx])
            execution_low = float(_lows[bar_idx])
            curr_close = float(_closes[bar_idx])
            ts: datetime = cast(datetime, pd.Timestamp(_timestamps[bar_idx]).to_pydatetime())
            arc_before_positions = [dict(p) for p in self.positions.values()] if arc is not None else []
            arc_before_equity = equity
            if arc is not None:
                can_open = position_size > 0 and ts < arc.expiry

            # Check if price is in range
            if cfg.lower <= curr_close <= cfg.upper:
                time_in_range += 1

            # ── Funding fee accrual ──────────────────────────────────────
            # P1-B: Determine current funding rate (series or static)
            if cfg.funding_rate_series is not None:
                window_idx = bar_idx // cfg.funding_interval_bars
                if window_idx < len(cfg.funding_rate_series):
                    current_funding_rate = cfg.funding_rate_series[window_idx]
                else:
                    current_funding_rate = cfg.funding_rate_series[-1]
                current_funding_per_bar = current_funding_rate / cfg.funding_interval_bars
            else:
                current_funding_rate = cfg.funding_rate
                current_funding_per_bar = funding_per_bar

            if arc is not None:
                # Timestamped funding applies to inventory held before this
                # close observation's modeled fills, not bar-index rate buckets.
                while arc_funding_index < len(arc.funding_events) and arc.funding_events[arc_funding_index].timestamp <= ts:
                    event = arc.funding_events[arc_funding_index]
                    signed_qty = sum(p['qty'] * (1 if p['side'] == 'long' else -1) for p in self.positions.values())
                    cost = signed_qty * event.mark_price * event.rate
                    total_funding += cost
                    equity -= cost
                    if event.timestamp != ts and self.positions:
                        arc_ambiguity.append({'timestamp': event.timestamp.isoformat(), 'reason': 'funding_inventory_intrabar'})
                    arc_funding_index += 1
            elif cfg.funding_mode == "continuous" and self.positions:
                # Binance futures: longs pay funding, shorts receive (rate > 0)
                # Net funding cost = (long_notional - short_notional) * rate
                long_notional = sum(
                    curr_close * pos['qty'] for pos in self.positions.values()
                    if pos['side'] == 'long'
                )
                short_notional = sum(
                    curr_close * pos['qty'] for pos in self.positions.values()
                    if pos['side'] == 'short'
                )
                net_notional = long_notional - short_notional
                bar_funding = net_notional * current_funding_per_bar
                total_funding += bar_funding
                equity -= bar_funding
            elif cfg.funding_mode == "snapshot":
                # Legacy: charge only at exact interval ticks
                if (
                    bar_idx > 0
                    and bar_idx % cfg.funding_interval_bars == 0
                    and self.positions
                ):
                    long_notional = sum(
                        curr_close * pos['qty'] for pos in self.positions.values()
                        if pos['side'] == 'long'
                    )
                    short_notional = sum(
                        curr_close * pos['qty'] for pos in self.positions.values()
                        if pos['side'] == 'short'
                    )
                    net_notional = long_notional - short_notional
                    funding_cost = net_notional * current_funding_rate
                    total_funding += funding_cost
                    equity -= funding_cost

            orders_active_at_open = {
                (level, side): self._is_level_available(level, bar_idx, side=side)
                for level in self.grid_levels
                for side in ("BUY", "SELL")
            }
            positions_at_open = {
                level: str(pos["side"]).upper()
                for level, pos in self.positions.items()
            }
            valuation_prefix = ""
            if (
                str(getattr(cfg, "valuation_price_source", "last")).lower() == "mark"
                and all(
                    column in df.columns
                    for column in ("mark_open", "mark_high", "mark_low", "mark_close")
                )
            ):
                valuation_prefix = "mark_"
            bar_open = float(df.iloc[bar_idx][valuation_prefix + "open"])
            bar_high = float(df.iloc[bar_idx][valuation_prefix + "high"])
            bar_low = float(df.iloc[bar_idx][valuation_prefix + "low"])
            valuation_price_for_wick = curr_close
            if valuation_prefix:
                try:
                    valuation_price_for_wick = float(
                        df.iloc[bar_idx][valuation_prefix + "close"]
                    )
                except (TypeError, ValueError):
                    valuation_price_for_wick = curr_close

            # Snapshot carried inventory after modeled funding but before any
            # close or fill can change the book. An open breach is ordered and
            # must not be rescued by a later close.
            bar_before_positions = (
                [dict(pos) for pos in self.positions.values()] if arc is None else []
            )
            bar_before_equity = equity
            if bar_before_positions:
                breached, _open_equity, _ = self._maintenance_breach(
                    bar_before_equity, bar_before_positions, bar_open
                )
                if breached:
                    liquidation_settlement = self._record_liquidation(
                        bar_idx=bar_idx,
                        cash=equity,
                        price=bar_open,
                        reason="bar_open",
                        timestamp=ts,
                    )
                    total_pnl += liquidation_settlement.gross_pnl
                    total_fees += liquidation_settlement.fees
                    round_trips += liquidation_settlement.round_trips
                    wins += liquidation_settlement.wins
                    equity = liquidation_settlement.equity
                    peak_equity = max(peak_equity, equity)
                    trough_equity = min(trough_equity, equity)
                    max_mae_usdt = max(max_mae_usdt, peak_equity - equity)
                    max_mfe_usdt = max(max_mfe_usdt, equity - trough_equity)
                    max_dd = max(
                        max_dd,
                        (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0,
                    )
                    self.equity_curve.append(equity)
                    last_sim_bar = bar_idx
                    break

            # Actual directional execution stop on carried inventory. Bar-open
            # maintenance has priority; an open gap is then strictly ordered.
            if arc is None and self.positions:
                stop_trigger = self._execution_stop_trigger(
                    bar_open=bar_open,
                    bar_high=bar_high,
                    bar_low=bar_low,
                    allow_open_gap=True,
                )
                if stop_trigger is not None:
                    stop_reference, stop_price, stop_side, stop_gapped = stop_trigger
                    if (
                        not stop_gapped
                        and self._stop_has_intrabar_competition(
                            bar_idx=bar_idx,
                            prev_close=float(prev_close),
                            curr_close=curr_close,
                            bar_high=bar_high,
                            bar_low=bar_low,
                            can_open=can_open,
                        )
                    ):
                        execution_ambiguity.append({
                            "timestamp": ts.isoformat(),
                            "reason": "execution_stop_intrabar_order",
                            "stop_reference": stop_reference,
                            "stop_price": stop_price,
                        })
                    stop_settlement = self._record_execution_stop(
                        bar_idx=bar_idx,
                        cash=equity,
                        reference_price=stop_reference,
                        trigger_price=stop_price,
                        inventory_side=stop_side,
                        timestamp=ts,
                    )
                    total_pnl += stop_settlement.gross_pnl
                    total_fees += stop_settlement.fees
                    round_trips += stop_settlement.round_trips
                    wins += stop_settlement.wins
                    equity = stop_settlement.equity
                    peak_equity = max(peak_equity, equity)
                    trough_equity = min(trough_equity, equity)
                    max_mae_usdt = max(max_mae_usdt, peak_equity - equity)
                    max_mfe_usdt = max(max_mfe_usdt, equity - trough_equity)
                    max_dd = max(
                        max_dd,
                        (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0,
                    )
                    self.equity_curve.append(equity)
                    last_sim_bar = bar_idx
                    break

            # ── Inventory lifecycle: force-close stale positions ─────────
            stale_pnl, stale_fees, stale_rt, stale_wins = (
                self._force_close_stale_positions(bar_idx, curr_close, ts)
            )
            if stale_rt > 0:
                total_pnl += stale_pnl
                total_fees += stale_fees
                round_trips += stale_rt
                wins += stale_wins
                equity += (stale_pnl - stale_fees)

            # ── P0+P1: Global cooldown gate ──────────────────────────────
            _fills_allowed = (cfg.global_cooldown_bars == 0 or bar_idx >= self._global_cooldown_until)
            if arc is not None and ts >= arc.expiry:
                _fills_allowed = False
            _trades_before_fills = len(self.trades)

            # Track levels filled this bar to prevent wick double-fills
            _filled_this_bar: set[float] = set()

            # ── REALISTIC: close-to-close grid level crossing ────────────
            for level in self.grid_levels:
                # P0+P1: Global cooldown — skip all fills during cooldown
                if not _fills_allowed:
                    break

                # Price crossed UP through this level
                if prev_close < level <= curr_close:
                    _filled_this_bar.add(level)
                    # CLOSE: sell existing long from below_level (take profit)
                    level_idx = self._level_to_idx[level]
                    if level_idx > 0:
                        below_level = self.grid_levels[level_idx - 1]
                        if below_level in self.positions and self.positions[below_level].get('side') == 'long':
                            pos = self.positions[below_level]
                            # P2-B: Sell fill at bid (level - half_spread)
                            sell_reference = self._resting_limit_reference(
                                "SELL", level, execution_open,
                                positions_at_open.get(below_level) == "LONG",
                                execution_low, execution_high,
                            )
                            if sell_reference is None:
                                execution_ambiguity.append({
                                    "timestamp": ts.isoformat(),
                                    "reason": "fill_reference_outside_bar",
                                    "level": level,
                                    "side": "SELL",
                                })
                                _filled_this_bar.add(level)
                                continue
                            sell_price = sell_reference * (1 - half_spread_factor)
                            pnl = (sell_price - pos['entry_price']) * pos['qty']
                            fee = sell_price * pos['qty'] * close_fee_rate
                            slippage = sell_price * pos['qty'] * (cfg.slippage_bps / 10000)
                            net = pnl - fee - slippage

                            self.trades.append(Trade(ts, 'sell', sell_price, pos['qty'], net))
                            total_pnl += pnl
                            total_fees += fee + slippage
                            round_trips += 1
                            if net > 0:
                                wins += 1

                            equity += net

                            self._hold_durations.append(bar_idx - pos.get('entry_bar', 0))
                            del self.positions[below_level]
                            self._level_available_bar[below_level] = bar_idx + delay
                            logger.debug(f"Closed long at {sell_price:.4f}, PnL: {net:.2f}")

                    # OPEN: place SELL (short) order at this level (gated by cooldown)
                    if cfg.lower < level <= cfg.upper and level not in self.positions:
                        if can_open and self._is_level_available(level, bar_idx, side="SELL"):
                            # P2-B: Short entry at bid (level - half_spread)
                            short_reference = self._resting_limit_reference(
                                "SELL", level, execution_open,
                                orders_active_at_open[(level, "SELL")],
                                execution_low, execution_high,
                            )
                            if short_reference is None:
                                execution_ambiguity.append({
                                    "timestamp": ts.isoformat(),
                                    "reason": "fill_reference_outside_bar",
                                    "level": level,
                                    "side": "SELL",
                                })
                                _filled_this_bar.add(level)
                                continue
                            short_entry_price = short_reference * (1 - half_spread_factor)
                            fee = short_entry_price * position_size * cfg.maker_fee
                            slippage = short_entry_price * position_size * (cfg.slippage_bps / 10000)
                            self.positions[level] = {
                                'entry_price': short_entry_price,
                                'qty': position_size,
                                'side': 'short',
                                'entry_time': ts,
                                'entry_bar': bar_idx,
                            }
                            self.trades.append(Trade(ts, 'sell', short_entry_price, position_size, -(fee + slippage)))
                            total_fees += fee + slippage
                            equity -= fee + slippage
                            self._level_available_bar[level] = bar_idx + delay
                            logger.debug(f"Opened short at {short_entry_price:.4f}")

                # Price crossed DOWN through this level
                elif prev_close > level >= curr_close:
                    _filled_this_bar.add(level)
                    # CLOSE: buy back existing short from above_level (take profit)
                    level_idx = self._level_to_idx[level]
                    if level_idx < len(self.grid_levels) - 1:
                        above_level = self.grid_levels[level_idx + 1]
                        if above_level in self.positions and self.positions[above_level].get('side') == 'short':
                            pos = self.positions[above_level]
                            # P2-B: Buy fill at ask (level + half_spread)
                            buy_reference = self._resting_limit_reference(
                                "BUY", level, execution_open,
                                positions_at_open.get(above_level) == "SHORT",
                                execution_low, execution_high,
                            )
                            if buy_reference is None:
                                execution_ambiguity.append({
                                    "timestamp": ts.isoformat(),
                                    "reason": "fill_reference_outside_bar",
                                    "level": level,
                                    "side": "BUY",
                                })
                                _filled_this_bar.add(level)
                                continue
                            buy_price = buy_reference * (1 + half_spread_factor)
                            pnl = (pos['entry_price'] - buy_price) * pos['qty']
                            fee = buy_price * pos['qty'] * close_fee_rate
                            slippage = buy_price * pos['qty'] * (cfg.slippage_bps / 10000)
                            net = pnl - fee - slippage

                            self.trades.append(Trade(ts, 'buy', buy_price, pos['qty'], net))
                            total_pnl += pnl
                            total_fees += fee + slippage
                            round_trips += 1
                            if net > 0:
                                wins += 1

                            equity += net

                            self._hold_durations.append(bar_idx - pos.get('entry_bar', 0))
                            del self.positions[above_level]
                            self._level_available_bar[above_level] = bar_idx + delay
                            logger.debug(f"Closed short at {buy_price:.4f}, PnL: {net:.2f}")

                    # OPEN: place BUY (long) order at this level (gated by cooldown)
                    if cfg.lower <= level < cfg.upper and level not in self.positions:
                        if can_open and self._is_level_available(level, bar_idx, side="BUY"):
                            # P2-B: Long entry at ask (level + half_spread)
                            buy_reference = self._resting_limit_reference(
                                "BUY", level, execution_open,
                                orders_active_at_open[(level, "BUY")],
                                execution_low, execution_high,
                            )
                            if buy_reference is None:
                                execution_ambiguity.append({
                                    "timestamp": ts.isoformat(),
                                    "reason": "fill_reference_outside_bar",
                                    "level": level,
                                    "side": "BUY",
                                })
                                _filled_this_bar.add(level)
                                continue
                            buy_price = buy_reference * (1 + half_spread_factor)
                            fee = buy_price * position_size * cfg.maker_fee
                            slippage = buy_price * position_size * (cfg.slippage_bps / 10000)
                            self.positions[level] = {
                                'entry_price': buy_price,
                                'qty': position_size,
                                'side': 'long',
                                'entry_time': ts,
                                'entry_bar': bar_idx,
                            }
                            self.trades.append(Trade(ts, 'buy', buy_price, position_size, -(fee + slippage)))
                            total_fees += fee + slippage
                            equity -= fee + slippage
                            self._level_available_bar[level] = bar_idx + delay
                            logger.debug(f"Opened long at {buy_price:.4f}")

            # ── P3-A: Intrabar wick fills ─────────────────────────────────
            if _fills_allowed and cfg.fill_mode == "wick":
                wick_context = _WickBarContext(
                    bar_idx=bar_idx,
                    timestamp=ts,
                    prev_close=float(prev_close),
                    curr_close=curr_close,
                    valuation_price=valuation_price_for_wick,
                    execution_open=execution_open,
                    execution_high=execution_high,
                    execution_low=execution_low,
                    orders_active_at_open=orders_active_at_open,
                    positions_at_open=positions_at_open,
                    can_open=can_open,
                    position_size=position_size,
                    close_fee_rate=close_fee_rate,
                    half_spread_factor=half_spread_factor,
                    delay=delay,
                    filled_this_bar=_filled_this_bar,
                )
                bar_direction_up = curr_close >= prev_close
                for level in self.grid_levels:
                    if execution_high == execution_low:
                        continue
                    if prev_close < level <= curr_close or prev_close > level >= curr_close:
                        continue
                    if (
                        level in _filled_this_bar
                        or not execution_low <= level <= execution_high
                    ):
                        continue
                    if prev_close < level:
                        supported_direction: str | None = "up"
                    elif prev_close > level:
                        supported_direction = "down"
                    elif execution_open < level:
                        supported_direction = "up"
                    elif execution_open > level:
                        supported_direction = "down"
                    else:
                        supported_direction = None
                    candidate_directions = (
                        (True, False) if supported_direction is None
                        else (supported_direction == "up",)
                    )
                    if any(
                        self._wick_event_relevant(wick_context, level, direction)
                        for direction in candidate_directions
                    ):
                        wick_context.wick_levels.append((level, supported_direction))

                wick_levels = wick_context.wick_levels
                unsupported_levels = [
                    level for level, direction in wick_levels
                    if direction is None or (direction == "up") != bar_direction_up
                ]
                if unsupported_levels:
                    execution_ambiguity.append({
                        "timestamp": ts.isoformat(),
                        "reason": "wick_direction_unresolved",
                        "levels": unsupported_levels,
                    })
                directions = {
                    direction for _, direction in wick_levels if direction is not None
                }
                crossing_order_unresolved = len(directions) > 1
                sequence_unresolved = bool(
                    len(wick_levels) > 1
                    and (self.positions or cfg.global_cooldown_bars > 0)
                )
                if crossing_order_unresolved:
                    execution_ambiguity.append({
                        "timestamp": ts.isoformat(),
                        "reason": "wick_crossing_order",
                        "levels": [level for level, _ in wick_levels],
                    })
                elif sequence_unresolved:
                    execution_ambiguity.append({
                        "timestamp": ts.isoformat(),
                        "reason": "wick_sequence_affects_inventory",
                        "levels": [level for level, _ in wick_levels],
                    })

                path_unresolved = bool(
                    unsupported_levels or crossing_order_unresolved or sequence_unresolved
                )
                if wick_levels and path_unresolved and arc is None:
                    base_values: dict[str, float | int] = {
                        "equity": equity,
                        "total_pnl": total_pnl,
                        "total_fees": total_fees,
                        "total_funding": total_funding,
                        "round_trips": round_trips,
                        "wins": wins,
                        "time_in_range": time_in_range,
                        "peak_equity": peak_equity,
                        "trough_equity": trough_equity,
                        "max_mae_usdt": max_mae_usdt,
                        "max_mfe_usdt": max_mfe_usdt,
                        "max_dd": max_dd,
                    }
                    evidence = self._observed_wick_evidence(bar_idx, ts)
                    primary_direction = (
                        evidence[0] if evidence is not None else bar_direction_up
                    )
                    secondary_engine: RealisticGridBacktester | None = None
                    secondary_context: _WickBarContext | None = None
                    scenario_error: str | None = None
                    # An evidence-resolved bar needs no opposite-direction
                    # branch, so the expensive engine copy is skipped as well.
                    if evidence is None:
                        try:
                            secondary_engine = copy.deepcopy(self)
                            secondary_context = copy.deepcopy(wick_context)
                        except Exception as exc:
                            scenario_error = (
                                f"scenario copy failed: {type(exc).__name__}: {exc}"
                            )

                    primary_delta = self._execute_wick_path(
                        wick_context, direction_up=primary_direction
                    )
                    total_pnl += primary_delta.total_pnl
                    total_fees += primary_delta.total_fees
                    equity += primary_delta.equity_delta
                    round_trips += primary_delta.round_trips
                    wins += primary_delta.wins
                    execution_ambiguity.extend(primary_delta.ambiguity_records)
                    if (
                        len(self.trades) > _trades_before_fills
                        and cfg.global_cooldown_bars > 0
                    ):
                        self._global_cooldown_until = bar_idx + cfg.global_cooldown_bars

                    comparison = None
                    if secondary_engine is not None and secondary_context is not None:
                        try:
                            secondary_delta = secondary_engine._execute_wick_path(
                                secondary_context, direction_up=not bar_direction_up
                            )
                            execution_ambiguity.extend(secondary_delta.ambiguity_records)
                            if (
                                len(secondary_engine.trades) > _trades_before_fills
                                and cfg.global_cooldown_bars > 0
                            ):
                                secondary_engine._global_cooldown_until = (
                                    bar_idx + cfg.global_cooldown_bars
                                )
                            primary_values = dict(base_values)
                            primary_values.update({
                                "equity": equity,
                                "total_pnl": total_pnl,
                                "total_fees": total_fees,
                                "round_trips": round_trips,
                                "wins": wins,
                            })
                            secondary_values = dict(base_values)
                            secondary_values.update({
                                "equity": equity - primary_delta.equity_delta
                                          + secondary_delta.equity_delta,
                                "total_pnl": total_pnl - primary_delta.total_pnl
                                             + secondary_delta.total_pnl,
                                "total_fees": total_fees - primary_delta.total_fees
                                              + secondary_delta.total_fees,
                                "round_trips": round_trips - primary_delta.round_trips
                                               + secondary_delta.round_trips,
                                "wins": wins - primary_delta.wins + secondary_delta.wins,
                            })
                            primary_state = build_engine_state(self)
                            primary_projection = self._scenario_projection(
                                wick_context, primary_values, starting_capital
                            )
                            secondary_state = build_engine_state(secondary_engine)
                            secondary_projection = secondary_engine._scenario_projection(
                                secondary_context, secondary_values, starting_capital
                            )
                            up_arguments = (
                                (primary_state, primary_projection)
                                if bar_direction_up
                                else (secondary_state, secondary_projection)
                            )
                            down_arguments = (
                                (secondary_state, secondary_projection)
                                if bar_direction_up
                                else (primary_state, primary_projection)
                            )
                            comparison = compare_scenario_snapshots(
                                *up_arguments, *down_arguments
                            )
                        except Exception as exc:
                            scenario_error = (
                                f"scenario evaluation failed: {type(exc).__name__}: {exc}"
                            )

                    if evidence is not None:
                        execution_evidence_receipts.append(evidence[1])
                        execution_evidence_used += 1
                    else:
                        merged = bool(comparison is not None and comparison.mergeable)
                        scenario_count += 2
                        if merged:
                            scenario_merge_count += 1
                        else:
                            scenario_exclusion_count += 1
                        scenario_receipts.append({
                            "bar_idx": bar_idx,
                            "timestamp": ts.isoformat(),
                            "model_version": SCENARIO_MODEL_VERSION,
                            "projection_version": AUTHORITY_PROJECTION_VERSION,
                            "scenario_count": 2,
                            "merged": merged,
                            "outcome_authoritative": merged,
                            "divergence_fields": (
                                list(comparison.divergence_fields) if comparison is not None else []
                            ),
                            "error": (
                                comparison.error if comparison is not None else scenario_error
                            ),
                            "up_state_hash": comparison.up_state_hash if comparison else "",
                            "down_state_hash": comparison.down_state_hash if comparison else "",
                            "up_projection_hash": (
                                comparison.up_projection_hash if comparison else ""
                            ),
                            "down_projection_hash": (
                                comparison.down_projection_hash if comparison else ""
                            ),
                            "projection_hash": comparison.projection_hash if comparison else "",
                        })
                elif wick_levels:
                    wick_delta = self._execute_wick_path(
                        wick_context, direction_up=bar_direction_up
                    )
                    total_pnl += wick_delta.total_pnl
                    total_fees += wick_delta.total_fees
                    equity += wick_delta.equity_delta
                    round_trips += wick_delta.round_trips
                    wins += wick_delta.wins
                    execution_ambiguity.extend(wick_delta.ambiguity_records)

            # P0+P1: Set global cooldown if any fills occurred this bar
            if len(self.trades) > _trades_before_fills and cfg.global_cooldown_bars > 0:
                self._global_cooldown_until = bar_idx + cfg.global_cooldown_bars

            inventory_changed = stale_rt > 0 or len(self.trades) > _trades_before_fills
            if arc is None and self.positions:
                stop_trigger = self._execution_stop_trigger(
                    bar_open=bar_open,
                    bar_high=bar_high,
                    bar_low=bar_low,
                    allow_open_gap=False,
                )
                if stop_trigger is not None:
                    stop_reference, stop_price, stop_side, _ = stop_trigger
                    if inventory_changed:
                        execution_ambiguity.append({
                            "timestamp": ts.isoformat(),
                            "reason": "execution_stop_intrabar_order",
                            "stop_reference": stop_reference,
                            "stop_price": stop_price,
                        })
                    stop_settlement = self._record_execution_stop(
                        bar_idx=bar_idx,
                        cash=equity,
                        reference_price=stop_reference,
                        trigger_price=stop_price,
                        inventory_side=stop_side,
                        timestamp=ts,
                    )
                    total_pnl += stop_settlement.gross_pnl
                    total_fees += stop_settlement.fees
                    round_trips += stop_settlement.round_trips
                    wins += stop_settlement.wins
                    equity = stop_settlement.equity
                    peak_equity = max(peak_equity, equity)
                    trough_equity = min(trough_equity, equity)
                    max_mae_usdt = max(max_mae_usdt, peak_equity - equity)
                    max_mfe_usdt = max(max_mfe_usdt, equity - trough_equity)
                    max_dd = max(
                        max_dd,
                        (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0,
                    )
                    self.equity_curve.append(equity)
                    last_sim_bar = bar_idx
                    break

            if arc is None and not self._liquidated:
                liquidation_candidate: tuple[float, float, str] | None = None
                adverse_inventories = [("carried", bar_before_positions, bar_before_equity)]
                if inventory_changed:
                    adverse_inventories.append(
                        ("post_fill", list(self.positions.values()), equity)
                    )
                for scope, inventory, cash in adverse_inventories:
                    if not inventory:
                        continue
                    for endpoint, mark_price in (("low", bar_low), ("high", bar_high)):
                        breached, adverse_equity, maintenance = self._maintenance_breach(
                            cash, inventory, mark_price
                        )
                        if not breached:
                            continue
                        if scope == "carried" and not inventory_changed:
                            if (
                                liquidation_candidate is None
                                or adverse_equity < liquidation_candidate[1]
                            ):
                                liquidation_candidate = (
                                    mark_price, adverse_equity, f"adverse_{endpoint}"
                                )
                        else:
                            execution_ambiguity.append({
                                "timestamp": ts.isoformat(),
                                "reason": f"{scope}_liquidation_order",
                                "endpoint": endpoint,
                                "equity": adverse_equity,
                                "maintenance_margin": maintenance,
                            })
                if liquidation_candidate is not None:
                    liquidation_price, _reference_equity, reason = liquidation_candidate
                    liquidation_settlement = self._record_liquidation(
                        bar_idx=bar_idx,
                        cash=equity,
                        price=liquidation_price,
                        reason=reason,
                        timestamp=ts,
                    )
                    total_pnl += liquidation_settlement.gross_pnl
                    total_fees += liquidation_settlement.fees
                    round_trips += liquidation_settlement.round_trips
                    wins += liquidation_settlement.wins
                    equity = liquidation_settlement.equity
                    peak_equity = max(peak_equity, equity)
                    trough_equity = min(trough_equity, equity)
                    max_mae_usdt = max(max_mae_usdt, peak_equity - equity)
                    max_mfe_usdt = max(max_mfe_usdt, equity - trough_equity)
                    max_dd = max(
                        max_dd,
                        (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0,
                    )
                    self.equity_curve.append(equity)
                    last_sim_bar = bar_idx
                    break

            prev_close = curr_close

            # ── Per-bar mark-to-market equity + drawdown ─────────────────
            valuation_price = curr_close
            if (
                str(getattr(cfg, "valuation_price_source", "last")).lower() == "mark"
                and "mark_close" in df.columns
            ):
                try:
                    valuation_price = float(df.iloc[bar_idx]["mark_close"])
                except (TypeError, ValueError):
                    valuation_price = curr_close
            unrealized = self._unrealized_pnl(valuation_price)
            total_equity = equity + unrealized
            self.equity_curve.append(total_equity)
            peak_equity = max(peak_equity, total_equity)
            trough_equity = min(trough_equity, total_equity)
            mae_usdt_now = peak_equity - total_equity
            mfe_usdt_now = total_equity - trough_equity
            max_mae_usdt = max(max_mae_usdt, mae_usdt_now)
            max_mfe_usdt = max(max_mfe_usdt, mfe_usdt_now)
            dd = (peak_equity - total_equity) / peak_equity if peak_equity > 0 else 0.0
            max_dd = max(max_dd, dd)

            if arc is not None:
                # OHLC cannot prove a joint order/mark trajectory. Record held-
                # inventory valuation envelopes and withhold certain labels if
                # either barrier is possible within the unresolved interval.
                for inventory, cash in ((arc_before_positions, arc_before_equity),
                                        (list(self.positions.values()), equity)):
                    if not inventory:
                        continue
                    bounds = []
                    for mark in (float(df.iloc[bar_idx]['mark_low']), float(df.iloc[bar_idx]['mark_high'])):
                        value = cash + sum((mark - p['entry_price']) * p['qty'] *
                                           (1 if p['side'] == 'long' else -1) for p in inventory)
                        bounds.append(value / starting_capital - 1)
                    if min(bounds) <= STOP_LOSS or max(bounds) >= TAKE_PROFIT:
                        # A point observation is ordered. A non-flat range is not.
                        if df.iloc[bar_idx]['mark_low'] != df.iloc[bar_idx]['mark_high']:
                            arc_ambiguity.append({'timestamp': ts.isoformat(), 'reason': 'intrabar_barrier_order',
                                                  'held_inventory_return_bounds': [min(bounds), max(bounds)],
                                                  'final_outcome_bounds': None})
                notional = sum(valuation_price * p['qty'] for p in self.positions.values())
                if notional > 0 and total_equity <= notional * cfg.maintenance_margin_rate:
                    arc_exit_reason = 'liquidation'
                    self._liquidated = True
                    self._liquidation_bar = bar_idx
                    self._liquidation_equity = total_equity
                elif total_equity / starting_capital - 1 >= TAKE_PROFIT:
                    arc_exit_reason = 'take_profit'
                elif total_equity / starting_capital - 1 <= STOP_LOSS:
                    arc_exit_reason = 'stop_loss'
                elif ts >= arc.expiry:
                    arc_exit_reason = 'expiry'
                if arc_exit_reason:
                    # Settle at execution price with actual modeled closing
                    # costs. Never credit an equity floor after a gap.
                    for level, pos in list(self.positions.items()):
                        pnl = (curr_close - pos['entry_price']) * pos['qty'] * (1 if pos['side'] == 'long' else -1)
                        costs = curr_close * pos['qty'] * (cfg.taker_fee + cfg.slippage_bps / 10000 + half_spread_factor)
                        net = pnl - costs
                        self.trades.append(Trade(ts, 'sell' if pos['side'] == 'long' else 'buy', curr_close, pos['qty'], net))
                        total_pnl += pnl
                        total_fees += costs
                        equity += net
                        round_trips += 1
                        wins += int(net > 0)
                        self._hold_durations.append(bar_idx - pos.get('entry_bar', 0))
                    self.positions.clear()
                    self._level_available_bar.clear()
                    self.equity_curve[-1] = equity
                    max_dd = max(max_dd, (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0)
                    arc_exit_time = ts.isoformat()
                    last_sim_bar = bar_idx
                    break

            # ── Equity Circuit Breaker check ────────────────────────────
            # Neutral grid: compute actual long/short inventory counts.
            # Imbalance detector fires when one side dominates AND DD
            # exceeds threshold. See btk_label_contract.py for Branch A/B.
            if (
                not self._liquidated
                and self.positions
                and (cfg.cb_enabled or cfg.capital_preservation_enabled)
            ):
                _long_count = sum(1 for p in self.positions.values() if p['side'] == 'long')
                _short_count = sum(1 for p in self.positions.values() if p['side'] == 'short')
                cb_exit, cb_reason = self._circuit_breaker.check(
                    current_equity=total_equity,
                    long_count=_long_count,
                    short_count=_short_count,
                    bar_idx=bar_idx,
                )
                if cb_exit:
                    # Force-close all positions at market (taker fee + slippage)
                    cb_pnl = 0.0
                    cb_fees = 0.0
                    for level, pos in list(self.positions.items()):
                        if pos['side'] == 'long':
                            pnl = (curr_close - pos['entry_price']) * pos['qty']
                        else:  # short
                            pnl = (pos['entry_price'] - curr_close) * pos['qty']
                        fee = curr_close * pos['qty'] * cfg.taker_fee
                        slip = curr_close * pos['qty'] * (cfg.slippage_bps / 10000)
                        net = pnl - fee - slip
                        close_side = 'sell' if pos['side'] == 'long' else 'buy'
                        self.trades.append(Trade(ts, close_side, curr_close, pos['qty'], net))
                        cb_pnl += pnl
                        cb_fees += fee + slip
                        round_trips += 1
                        if net > 0:
                            wins += 1
                        self._hold_durations.append(bar_idx - pos.get('entry_bar', 0))
                    total_pnl += cb_pnl
                    total_fees += cb_fees
                    equity += (cb_pnl - cb_fees)
                    if cfg.capital_preservation_enabled:
                        absolute_floor = starting_capital * (
                            1.0 - cfg.absolute_drawdown_ceiling_pct / 100.0
                        )
                        if equity < absolute_floor:
                            floor_adjustment = absolute_floor - equity
                            equity = absolute_floor
                            total_pnl += floor_adjustment
                            self._capital_preservation_floor_applied = True
                            self._capital_preservation_floor_adjustment_usdt += (
                                floor_adjustment
                            )
                    self.positions.clear()
                    self.equity_curve[-1] = equity
                    post_exit_dd = (
                        (peak_equity - equity) / peak_equity
                        if peak_equity > 0 else 0.0
                    )
                    max_dd = max(max_dd, post_exit_dd)
                    logger.info(
                        f"CIRCUIT BREAKER [{cb_reason}] at bar {bar_idx}, "
                        f"equity={equity:.2f}"
                    )
                    last_sim_bar = bar_idx
                    break  # Simulation ends — bot is dead

            # ── P0-A: Liquidation check (isolated margin) ────────────────
            if not self._liquidated and self.positions:
                position_notional = sum(
                    curr_close * pos['qty'] for pos in self.positions.values()
                )
                maintenance_margin = position_notional * cfg.maintenance_margin_rate
                # ERR-072: require positive notional so a zero-notional book
                # cannot register 0 <= 0 as a maintenance-margin liquidation.
                if position_notional > 0 and total_equity <= maintenance_margin:
                    liquidation_settlement = self._record_liquidation(
                        bar_idx=bar_idx,
                        cash=equity,
                        price=curr_close,
                        reason="close",
                        timestamp=ts,
                    )
                    total_pnl += liquidation_settlement.gross_pnl
                    total_fees += liquidation_settlement.fees
                    round_trips += liquidation_settlement.round_trips
                    wins += liquidation_settlement.wins
                    equity = liquidation_settlement.equity
                    peak_equity = max(peak_equity, equity)
                    trough_equity = min(trough_equity, equity)
                    max_mae_usdt = max(max_mae_usdt, peak_equity - equity)
                    max_mfe_usdt = max(max_mfe_usdt, equity - trough_equity)
                    max_dd = max(
                        max_dd,
                        (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0,
                    )
                    self.equity_curve[-1] = equity
                    last_sim_bar = bar_idx
                    break  # Simulation ends

        # ── Final metrics ────────────────────────────────────────────────
        actual_bars = last_sim_bar + 1

        price_start = df.iloc[0]['close']
        price_end = float(_closes[last_sim_bar])
        valuation_price_end = price_end
        if (
            str(getattr(cfg, "valuation_price_source", "last")).lower() == "mark"
            and "mark_close" in df.columns
        ):
            try:
                valuation_price_end = float(df.iloc[last_sim_bar]["mark_close"])
            except (TypeError, ValueError):
                valuation_price_end = price_end

        # Mark-to-market final equity includes unrealized PnL of open inventory
        final_unrealized = self._unrealized_pnl(valuation_price_end)
        final_equity = equity + final_unrealized

        # Net PnL is defined as final MTM equity minus starting capital
        net_pnl = final_equity - starting_capital
        net_pnl_pct = (net_pnl / starting_capital) * 100 if starting_capital > 0 else 0.0

        # ── Binance-style PnL decomposition ───────────────────────────────
        # ``total_funding`` is tracked as a cost: positive values reduce equity.
        # Binance reports funding as a signed contribution to total profit, so
        # invert the sign before applying the documented identity:
        # total = net_realized_ex_funding + open_pnl + funding_fee.
        funding_fee_usdt = -total_funding
        gross_realized_profit_usdt = total_pnl
        # The isolated floor allocates an uncovered debit to shortfall; it does
        # not turn that debit into execution profit. Including the shortfall in
        # this reconciliation preserves the floored equity accounting identity.
        net_realized_ex_funding = (
            gross_realized_profit_usdt - total_fees
            + self._liquidation_shortfall
        )
        open_pnl_usdt = final_unrealized
        total_profit_identity_residual_usdt = (
            net_pnl - (net_realized_ex_funding + open_pnl_usdt + funding_fee_usdt)
        )
        matched_profit_usdt = gross_realized_profit_usdt
        unmatched_pnl_usdt = net_pnl - matched_profit_usdt - funding_fee_usdt
        unmatched_identity_residual_usdt = (
            unmatched_pnl_usdt - (net_pnl - matched_profit_usdt - funding_fee_usdt)
        )

        # ── Realized PnL decomposition (alignment-v1) ─────────────────────
        # equity tracks realized-only (fills − fees − funding).
        # realized_net_pnl = equity − starting_capital ≡ net_pnl − open_pnl
        realized_net_pnl = equity - starting_capital
        realized_net_pnl_pct = (realized_net_pnl / starting_capital) * 100 if starting_capital > 0 else 0.0
        _abs_unreal = abs(final_unrealized)
        _abs_real = abs(realized_net_pnl)
        unrealized_fraction = (
            _abs_unreal / (_abs_unreal + _abs_real)
            if (_abs_unreal + _abs_real) > 0 else 0.0
        )
        win_rate = (wins / round_trips * 100) if round_trips > 0 else 0

        eq_arr = np.array(self.equity_curve) if len(self.equity_curve) > 1 else np.array([starting_capital])
        if len(eq_arr) > 1:
            nonzero_eq = np.where(eq_arr[:-1] == 0, 1e-12, eq_arr[:-1])
            returns = np.diff(eq_arr) / nonzero_eq
        else:
            returns = np.array([0.0])
        # Crypto trades 24/7: 365 days * 24 hours * 60 minutes = 525,600 1-min bars/year
        # Adjust annualization for actual sample size
        ret_std = np.std(returns, ddof=1) if len(returns) > 1 else 0.0
        n_bars = len(returns)
        annualization_factor = np.sqrt(525600 / max(1, n_bars))
        sharpe = (float(np.mean(returns)) / ret_std * annualization_factor) if ret_std > 0 else 0.0

        # Return distribution moments (higher-order risk diagnostics)
        from scipy import stats as _scipy_stats
        return_skewness = float(_scipy_stats.skew(returns)) if n_bars > 2 else 0.0
        return_kurtosis = float(_scipy_stats.kurtosis(returns, fisher=False)) if n_bars > 3 else 3.0

        price_change_pct = (price_end - price_start) / price_start * 100 if price_start > 0 else 0.0
        duration_hours = actual_bars / 60.0
        if arc is not None:
            duration_hours = (pd.Timestamp(arc_exit_time).to_pydatetime() - arc.start).total_seconds() / 3600

        # --- Inventory lifecycle metrics ---
        avg_hold_bars = float(np.mean(self._hold_durations)) if self._hold_durations else 0.0
        max_hold_bars = int(max(self._hold_durations)) if self._hold_durations else 0
        avg_hold_hours = avg_hold_bars / 60.0
        stale_close_pct = (self._stale_closes / round_trips * 100) if round_trips > 0 else 0.0
        open_positions = len(self.positions)
        long_positions = sum(1 for p in self.positions.values() if p['side'] == 'long')
        short_positions = sum(1 for p in self.positions.values() if p['side'] == 'short')

        # Horizon label: would the bot have ended with positive PnL?
        # P0-A: If liquidated, label is always False
        # CB: If circuit breaker triggered, label based on actual final equity
        label_positive_by_horizon = False if self._liquidated else (final_equity > starting_capital)
        merge_eligible_reasons = {
            "wick_direction_unresolved",
            "wick_crossing_order",
            "wick_sequence_affects_inventory",
        }
        outcome_authoritative = bool(
            scenario_exclusion_count == 0
            and not arc_ambiguity
            and not any(
                item.get("reason") not in merge_eligible_reasons
                for item in execution_ambiguity
            )
        )

        return {
            **self.execution_contract.to_dict(),
            'symbol': cfg.symbol,
            'duration_hours': duration_hours,
            'grid_lower': cfg.lower,
            'grid_upper': cfg.upper,
            'num_grids': cfg.num_grids,
            'mode': str(cfg.mode).lower(),
            'grid_count_semantics': self.grid_count_semantics,
            'grid_interval_count': self.grid_intervals,
            'grid_level_count': len(self.grid_levels),
            'grid_spacing_pct': self.grid_spacing_pct,
            'total_trades': len(self.trades),
            'round_trips': round_trips,
            'win_rate': win_rate,
            'gross_pnl': total_pnl,
            'gross_realized_profit_usdt': gross_realized_profit_usdt,
            'matched_grid_profit_usdt': gross_realized_profit_usdt,
            'matched_profit_usdt': matched_profit_usdt,
            'net_realized_profit_usdt': net_realized_ex_funding,
            'open_pnl_usdt': open_pnl_usdt,
            'unmatched_pnl_usdt': unmatched_pnl_usdt,
            'total_profit_usdt': net_pnl,
            'funding_fee_usdt': funding_fee_usdt,
            'total_profit_identity_residual_usdt': total_profit_identity_residual_usdt,
            'unmatched_identity_residual_usdt': unmatched_identity_residual_usdt,
            'fees_paid': total_fees,
            'net_pnl': net_pnl,
            'net_pnl_pct': net_pnl_pct,
            'mae': max_mae_usdt,
            'mfe': max_mfe_usdt,
            'mae_pct_initial': (max_mae_usdt / starting_capital) * 100 if starting_capital > 0 else 0.0,
            'mfe_pct_initial': (max_mfe_usdt / starting_capital) * 100 if starting_capital > 0 else 0.0,
            'max_drawdown_pct': max_dd * 100,
            'max_runup_pct': (max_mfe_usdt / starting_capital) * 100 if starting_capital > 0 else 0.0,
            'sharpe_ratio': sharpe,
            'return_skewness': return_skewness,
            'return_kurtosis': return_kurtosis,
            'price_start': price_start,
            'price_end': price_end,
            'valuation_price_end': valuation_price_end,
            'price_change_pct': price_change_pct,
            'time_in_range_pct': (time_in_range / total_bars) * 100,
            'funding_fees': total_funding,
            # Inventory lifecycle
            'avg_hold_bars': round(avg_hold_bars, 1),
            'avg_hold_hours': round(avg_hold_hours, 2),
            'max_hold_bars': max_hold_bars,
            'stale_closes': self._stale_closes,
            'stale_close_pct': round(stale_close_pct, 1),
            # H*-censoring flag: True iff ≥1 position hit max_holding_bars.
            # See btk_label_contract.REQUIRED_LABEL_FIELDS (DURATION_FIX §13 / D14.1).
            'horizon_censored': bool(self._stale_closes > 0),
            'open_positions_at_end': open_positions,
            'long_positions_at_end': long_positions,
            'short_positions_at_end': short_positions,
            'max_holding_bars': cfg.max_holding_bars,
            # Phase 1+4: MTM equity and horizon label
            'unrealized_pnl_at_end': final_unrealized,
            'final_equity': final_equity,
            'peak_equity': peak_equity,
            # ── Realized PnL decomposition (alignment-v1) ──
            'realized_net_pnl': realized_net_pnl,
            'realized_net_pnl_pct': realized_net_pnl_pct,
            'unrealized_fraction': unrealized_fraction,
            'label_positive_by_horizon': label_positive_by_horizon,
            'funding_mode': cfg.funding_mode,
            # P0-A: Liquidation
            'liquidated': self._liquidated,
            'liquidation_bar': self._liquidation_bar,
            'liquidation_equity': self._liquidation_equity,
            'liquidation_price': self._liquidation_price,
            'liquidation_reason': self._liquidation_reason,
            'liquidation_raw_settlement': self._liquidation_raw_settlement,
            'liquidation_reference_equity': self._liquidation_reference_equity,
            'liquidation_shortfall': self._liquidation_shortfall,
            'liquidation_gross_pnl': self._liquidation_gross_pnl,
            'liquidation_fees': self._liquidation_fees,
            'liquidation_slippage': self._liquidation_slippage,
            'liquidation_taker_cost': self._liquidation_taker_cost,
            'liquidation_execution_prices': dict(self._liquidation_execution_prices),
            'stop_exit': self._stop_exit,
            'exit_reason': self._exit_reason,
            'stop_price': self._stop_price,
            'stop_reference_price': self._stop_reference_price,
            'stop_side': self._stop_side,
            'stop_bar': self._stop_bar,
            'stop_time_utc': self._stop_time_utc,
            'stop_execution_prices': dict(self._stop_execution_prices),
            'stop_raw_settlement': self._stop_raw_settlement,
            'stop_gross_pnl': self._stop_gross_pnl,
            'stop_fees': self._stop_fees,
            'stop_slippage': self._stop_slippage,
            'stop_taker_cost': self._stop_taker_cost,
            'execution_ambiguous': bool(execution_ambiguity),
            'execution_ambiguity_reasons': execution_ambiguity,
            'outcome_authoritative': outcome_authoritative,
            'path_authoritative': not execution_ambiguity,
            'scenario_model_version': SCENARIO_MODEL_VERSION,
            'authority_projection_version': AUTHORITY_PROJECTION_VERSION,
            'scenario_count': scenario_count,
            'scenario_merge_count': scenario_merge_count,
            'scenario_exclusion_count': scenario_exclusion_count,
            'scenario_receipts': scenario_receipts,
            'execution_evidence_used': execution_evidence_used,
            'execution_evidence_receipts': execution_evidence_receipts,
            # P0-B: Exchange filter rounding
            'tick_size': cfg.tick_size,
            'step_size': cfg.step_size,
            # P1-A: Price source
            'price_source': cfg.price_source,
            'fill_price_source': cfg.price_source,
            'valuation_price_source': cfg.valuation_price_source,
            # P1-B: Funding rate series
            'funding_rate_series_len': len(cfg.funding_rate_series) if cfg.funding_rate_series else 0,
            # P1-C: Margin mode
            'margin_mode': cfg.margin_mode,
            # P2-B: Bid-ask spread
            'spread_bps': cfg.spread_bps,
            # P3-A: Fill mode
            'fill_mode': cfg.fill_mode,
            # P0+P1: Global cooldown
            'global_cooldown_bars': cfg.global_cooldown_bars,
            # P3: Termination penalty (unrealized PnL decomposition)
            'termination_pnl_pct': (final_unrealized / starting_capital) * 100 if starting_capital > 0 else 0.0,
            'exit_penalty_pct': abs(min(0.0, (final_unrealized / starting_capital) * 100)) if starting_capital > 0 else 0.0,
            # ── Equity Circuit Breaker ──
            'cb_enabled': cfg.cb_enabled,
            'cb_triggered': self._circuit_breaker.triggered,
            'cb_trigger_reason': self._circuit_breaker.trigger_reason,
            'cb_trigger_bar': self._circuit_breaker.trigger_bar,
            'cb_max_dd_pct': cfg.cb_max_dd_pct,
            'cb_trailing_activate_pct': cfg.cb_trailing_activate_pct,
            'cb_trailing_offset_pct': cfg.cb_trailing_offset_pct,
            # ── Capital-preservation specialization ──
            'capital_preservation_enabled': cfg.capital_preservation_enabled,
            'manual_cancel_loss_pct': cfg.manual_cancel_loss_pct,
            'accelerated_drop_pct_per_bar': cfg.accelerated_drop_pct_per_bar,
            'automatic_stop_loss_pct': cfg.automatic_stop_loss_pct,
            'absolute_drawdown_ceiling_pct': cfg.absolute_drawdown_ceiling_pct,
            'recovery_horizon_bars': cfg.recovery_horizon_bars,
            'capital_preservation_floor_applied': self._capital_preservation_floor_applied,
            'capital_preservation_floor_adjustment_usdt': self._capital_preservation_floor_adjustment_usdt,
            'arc01_exit_reason': arc_exit_reason,
            'arc01_exit_time_utc': arc_exit_time,
            'arc01_positions_remaining': len(self.positions),
            'arc01_ambiguous': bool(arc_ambiguity),
            'arc01_ambiguity': arc_ambiguity,
            'arc01_grid_levels': self.grid_levels if arc is not None else [],
            # Sizing diagnostics (capital_fraction + vol targeting)
            'capital_base': cfg.capital,
            'capital_fraction': getattr(cfg, "capital_fraction", 1.0),
            'capital_used': starting_capital,
            'volatility_target_pct': getattr(cfg, "volatility_target_pct", None),
            'volatility_proxy_pct': getattr(cfg, "volatility_proxy_pct", None),
            'volatility_scale_applied': self._volatility_scale_applied,
            'position_size': position_size,
            'position_size_source': (
                self._seed_qty_source
                if self._seed_position_size_override is not None
                else "model"
            ),
            'seed_restrict_active_ladder': self._seed_restrict_active_ladder,
            'seeded_active_level_count': self._seeded_active_level_count,
            'seed_evidence_class': self._seed_evidence_class,
            'seed_source': self._seed_source,
        }


async def fetch_klines(client: BinanceClient, symbol: str, interval: str, hours: int) -> pd.DataFrame:
    """Fetch historical klines."""
    limit = min(int(hours * 60), 1500)
    klines = await client.get_klines(symbol, interval, limit=limit)

    df = pd.DataFrame(klines, columns=pd.Index([
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_volume', 'trades', 'taker_buy_base',
        'taker_buy_quote', 'ignore'
    ]))

    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = df[col].astype(float)

    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    return df


def print_results(result: dict):
    """Print backtest results."""
    print()
    print("=" * 80)
    print(f"REALISTIC BACKTEST RESULTS: {result['symbol']}")
    print("=" * 80)
    print()
    print(f"Duration:                 {result['duration_hours']:.1f} hours")
    print()
    print("--- Grid Parameters ---")
    print(f"Grid Range:               ${result['grid_lower']:.4f} - ${result['grid_upper']:.4f}")
    print(f"Number of Grids:          {result['num_grids']}")
    print(f"Grid Spacing:             {result['grid_spacing_pct']:.2f}%")
    print()
    print("--- Performance ---")
    print(f"Total Trades:             {result['total_trades']}")
    print(f"Round Trips:              {result['round_trips']}")
    print(f"Win Rate:                 {result['win_rate']:.1f}%")
    print(f"Gross PnL:                ${result['gross_pnl']:.2f}")
    print(f"Fees Paid:                ${result['fees_paid']:.2f}")
    print(f"Net PnL:                  ${result['net_pnl']:.2f} ({result['net_pnl_pct']:+.2f}%)")
    print()
    print("--- Risk Metrics ---")
    print(f"MAE (USDT):               ${result.get('mae', 0):.2f}")
    print(f"MFE (USDT):               ${result.get('mfe', 0):.2f}")
    print(f"Max Drawdown (MTM):       {result['max_drawdown_pct']:.2f}%")
    print(f"Sharpe Ratio:             {result['sharpe_ratio']:.2f}")
    print(f"Final Equity (MTM):       ${result.get('final_equity', 0):.2f}")
    print(f"Unrealized PnL at End:    ${result.get('unrealized_pnl_at_end', 0):.2f}")
    print(f"Peak Equity:              ${result.get('peak_equity', 0):.2f}")
    print(f"Horizon Label (+PnL):     {result.get('label_positive_by_horizon', 'N/A')}")
    print(f"Funding Mode:             {result.get('funding_mode', 'snapshot')}")
    print()
    print("--- Inventory Lifecycle ---")
    print(f"Avg Hold Time:            {result.get('avg_hold_hours', 0):.2f}h ({result.get('avg_hold_bars', 0):.0f} bars)")
    print(f"Max Hold Time:            {result.get('max_hold_bars', 0)} bars")
    print(f"Stale Closes (>max hold): {result.get('stale_closes', 0)} ({result.get('stale_close_pct', 0):.1f}%)")
    print(f"Open Positions at End:    {result.get('open_positions_at_end', 0)}")
    print(f"Max Holding Limit:        {result.get('max_holding_bars', 0)} bars ({result.get('max_holding_bars', 0)/60:.0f}h)")
    print()
    print("--- Price Action ---")
    print(f"Price Start:              ${result['price_start']:.4f}")
    print(f"Price End:                ${result['price_end']:.4f}")
    print(f"Price Change:             {result['price_change_pct']:+.2f}%")
    print(f"Time in Range:            {result['time_in_range_pct']:.1f}%")
    print()
    print("=" * 80)
    print()


async def main():
    """Step 12 (Plan v6.0): CLI now routes through run_backtest() from
    btk_unified_runner.py instead of calling RealisticGridBacktester directly.
    This ensures label contract validation, engine settings serialization,
    and consistent provenance stamping even for ad-hoc CLI runs.
    """
    parser = argparse.ArgumentParser(description="Realistic Grid Bot Backtester")
    parser.add_argument("--symbol", required=True, help="Trading symbol")
    parser.add_argument("--lower", type=float, required=True, help="Grid lower bound")
    parser.add_argument("--upper", type=float, required=True, help="Grid upper bound")
    parser.add_argument("--grids", type=int, required=True, help="Number of grids")
    parser.add_argument("--hours", type=int, default=6, help="Backtest period in hours")
    parser.add_argument("--capital", type=float, default=400.0, help="Capital per position")
    parser.add_argument("--leverage", type=int, default=10, help="Leverage")
    parser.add_argument("--order-delay", type=int, default=2,
                        help="Order lifecycle delay in bars (default: 2, matches training default)")
    args = parser.parse_args()

    logger.info(f"Fetching {args.hours}h of 1m klines for {args.symbol}...")

    client = BinanceClient()
    df = await fetch_klines(client, args.symbol, '1m', args.hours)
    await client.close()

    logger.info(f"Fetched {len(df)} candles")
    logger.info(f"Running REALISTIC backtest (close-to-close only)...")
    logger.info(f"  Grid: ${args.lower:.4f} - ${args.upper:.4f}")
    logger.info(f"  Grids: {args.grids}")
    logger.info(f"  Capital: ${args.capital} @ {args.leverage}x")

    # Route through run_backtest() for contract compliance.
    # CLI uses GridConfig directly (not build_training_config) so this is an
    # ad-hoc research run — tagged is_authoritative=False by Step 10 logic
    # when physics fields diverge from TRAINING_ENGINE_DEFAULTS.
    from backtest.btk_unified_runner import run_backtest
    config = GridConfig(
        symbol=args.symbol,
        lower=args.lower,
        upper=args.upper,
        num_grids=args.grids,
        capital=args.capital,
        leverage=args.leverage,
        order_delay_bars=args.order_delay,
    )

    result = run_backtest(config, df)
    print_results(result)


if __name__ == "__main__":
    asyncio.run(main())
