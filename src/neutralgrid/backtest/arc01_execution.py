"""Decision-time economics and exact replay through the regular engine builder."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, TYPE_CHECKING

from neutralgrid.backtest.arc01_contract import (
    Arc01Policy, EXECUTION_MODEL, FundingEvent, REQUEST_SCHEMA_VERSION, content_hash, finite, utc,
)

if TYPE_CHECKING:
    from backtest.backtest_realistic import GridConfig


def freeze_execution_settings(*, symbol: str, lower: float, upper: float, count: int,
                              margin: float, leverage: int, filters: dict[str, Any] | None) -> dict[str, Any]:
    from backtest.btk_unified_runner import build_training_config

    filters = filters or {}
    config = build_training_config(
        symbol, lower, upper, count, capital=margin, capital_fraction=1.0, leverage=leverage,
        mode="geometric", grid_count_semantics="binance_displayed_intervals",
        cb_enabled=False, capital_preservation_enabled=False, max_holding_bars=0,
        valuation_price_source="mark", fill_mode="close",
        tick_size=filters.get("tick_size", 0.0), step_size=filters.get("step_size", 0.0),
    )
    config.volatility_target_pct = None
    config.volatility_proxy_pct = None
    config.funding_rate_series = None
    values = asdict(config)
    values.pop("arc01_policy")  # Future funding events belong to the observed path.
    content_hash(values)  # Reject a non-serializable or nonfinite default immediately.
    return values


def validate_execution_settings(request: dict[str, Any]) -> dict[str, Any]:
    settings = request.get("execution_settings")
    if request.get("request_schema_version") != REQUEST_SCHEMA_VERSION or not isinstance(settings, dict):
        raise ValueError("missing/version-incompatible execution settings; explicit replay required")
    if content_hash(settings) != request.get("execution_settings_sha256"):
        raise ValueError("execution settings digest mismatch")
    if request.get("execution_model") != EXECUTION_MODEL:
        raise ValueError("execution settings model mismatch")
    expected = {
        "symbol": request["symbol"], "lower": request["grid_lower"], "upper": request["grid_upper"],
        "num_grids": request["num_grids"], "capital": request["margin_usdt"],
        "leverage": request["leverage"], "capital_fraction": 1.0,
        "mode": "geometric", "grid_count_semantics": "binance_displayed_intervals",
        "cb_enabled": False, "capital_preservation_enabled": False, "max_holding_bars": 0,
        "valuation_price_source": "mark", "fill_mode": "close", "price_source": "last",
        "volatility_target_pct": None, "volatility_proxy_pct": None, "funding_rate_series": None,
    }
    filters = request.get("exchange_filters") or {}
    expected.update(tick_size=filters.get("tick_size", 0.0), step_size=filters.get("step_size", 0.0))
    if any(k not in settings or settings[k] != v for k, v in expected.items()):
        raise ValueError("execution settings conflict with frozen request/policy")
    for name, value in settings.items():
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            finite(value, name)
    return settings


def replay_config(request: dict[str, Any], funding_events: tuple[FundingEvent, ...]) -> GridConfig:
    from backtest.btk_unified_runner import build_training_config

    settings = dict(validate_execution_settings(request))
    identity = {name: settings.pop(name) for name in ("symbol", "lower", "upper", "num_grids")}
    config = build_training_config(**identity, **settings)
    # build_training_config intentionally ignores None overrides for legacy
    # callers. Exact replay must explicitly restore the saved None values too.
    for name, value in settings.items():
        if value is None:
            setattr(config, name, None)
    actual = asdict(config)
    actual.pop("arc01_policy")
    if content_hash(actual) != request["execution_settings_sha256"]:
        raise ValueError("execution settings could not be reconstructed exactly")
    config.arc01_policy = Arc01Policy(utc(request["start_utc"]), request["margin_usdt"], funding_events)
    return config
