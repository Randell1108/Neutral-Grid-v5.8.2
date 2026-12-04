"""Typed factual classifications for reported live ARC-01 observations.

Declaration consistency is checkable here. Private execution reconciliation is
not implied by caller flags, and a reported label is never a training target.
"""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from neutralgrid.backtest.arc01_contract import HORIZON, STOP_LOSS, TAKE_PROFIT, canonical_json, finite, utc


OBSERVATION_SCHEMA = "arc01_reported_terminal_v2"
FACT_FIELDS = (
    "strategy_id", "candidate_id", "closed_at_utc", "final_equity", "margin_usdt",
    "inventory_closed", "orders_cancelled", "execution_contract", "fees_funding_complete",
    "exit_reason", "tp_attained", "trigger_time_utc", "trigger_equity",
)


class OutcomeConflict(ValueError):
    """Contradictory identity/economic declarations must quarantine the outcome."""


def normalize_contract(value: dict[str, Any]) -> dict[str, Any]:
    contract = dict(value)
    for key in ("grid_lower", "grid_upper", "margin_usdt", "tp_return", "sl_return"):
        if key in contract:
            contract[key] = finite(contract[key], key)
    for key in ("num_grids", "leverage", "horizon_seconds"):
        if key in contract:
            number = finite(contract[key], key, positive=True)
            if not number.is_integer():
                raise ValueError(f"{key} must be an integer")
            contract[key] = int(number)
    for key in ("fees_and_funding_included", "geometry_fixed"):
        if key in contract and not isinstance(contract[key], bool):
            raise ValueError(f"{key} must be boolean")
    if "start_utc" in contract:
        contract["start_utc"] = utc(contract["start_utc"]).isoformat()
    return contract


def classify_reported_outcome(outcome: dict[str, Any], *, expected: dict[str, Any] | None,
                             deployed_at: datetime, observed_at: datetime) -> dict[str, Any]:
    deployed_at, observed_at = utc(deployed_at), utc(observed_at)
    closed = utc(outcome["closed_at_utc"])
    if closed < deployed_at:
        raise OutcomeConflict("live closure precedes deployment")
    if closed > observed_at:
        raise ValueError("future live closure")
    normalized = {k: outcome[k] for k in FACT_FIELDS if k in outcome}
    normalized["closed_at_utc"] = closed.isoformat()
    normalized["final_equity"] = finite(outcome["final_equity"], "final equity")
    normalized["margin_usdt"] = finite(outcome["margin_usdt"], "initial margin", positive=True)
    for key in ("inventory_closed", "orders_cancelled", "fees_funding_complete", "tp_attained"):
        if key in normalized and not isinstance(normalized[key], bool):
            raise ValueError(f"{key} must be boolean")
    supplied = outcome.get("execution_contract")
    if supplied is not None and not isinstance(supplied, dict):
        raise ValueError("execution_contract must be an object")
    contract = normalize_contract(supplied) if isinstance(supplied, dict) else {}
    if supplied is not None:
        normalized["execution_contract"] = contract
    if "margin_usdt" in contract and contract["margin_usdt"] != normalized["margin_usdt"]:
        raise OutcomeConflict("outcome margin conflicts with declared execution margin")

    declared_policy = geometry = clock = "unverified"
    if expected is not None:
        expected = normalize_contract(expected)
        policy_keys = ("policy_version", "tp_return", "sl_return", "horizon_seconds",
                       "valuation_source", "fees_and_funding_included", "geometry_fixed")
        geometry_keys = ("symbol", "grid_lower", "grid_upper", "num_grids", "mode",
                         "grid_count_semantics", "leverage", "margin_usdt")
        for keys, name in ((policy_keys, "policy"), (geometry_keys, "geometry")):
            if all(k in contract for k in keys):
                same = canonical_json({k: contract[k] for k in keys}) == canonical_json({k: expected[k] for k in keys})
                if name == "policy":
                    declared_policy = "same_policy" if same else "different_policy"
                else:
                    geometry = "declared_same_geometry" if same else "different_geometry"
        if "start_utc" in contract:
            stated_start = utc(contract["start_utc"])
            clock = "same_start" if stated_start == utc(expected["start_utc"]) else "different_start"
            if stated_start != deployed_at:
                clock = "conflicting_start"
    terminal_reported = all(normalized.get(k) is True for k in
                            ("inventory_closed", "orders_cancelled", "fees_funding_complete"))
    reason = normalized.get("exit_reason")
    if reason is not None and reason not in {"take_profit", "stop_loss", "expiry", "liquidation", "manual", "other"}:
        raise ValueError("unsupported exit reason")
    if "trigger_time_utc" in normalized:
        trigger_at = utc(normalized["trigger_time_utc"])
        if not deployed_at <= trigger_at <= closed:
            raise OutcomeConflict("trigger time outside deployment/closure interval")
        normalized["trigger_time_utc"] = trigger_at.isoformat()
    if "trigger_equity" in normalized:
        normalized["trigger_equity"] = finite(normalized["trigger_equity"], "trigger equity")

    # No latency tolerance is invented: late closure is explicitly off policy.
    deadline = deployed_at + HORIZON
    policy_status = "unverified"
    if closed > deadline or (reason == "expiry" and closed != deadline):
        policy_status = "off_policy_time"
    elif declared_policy == "different_policy" or reason in {"manual", "other"}:
        policy_status = "different_policy"
    elif declared_policy == "same_policy" and terminal_reported and reason is not None:
        policy_status = "declared_consistent"
        if reason in {"take_profit", "stop_loss"}:
            if "trigger_equity" not in normalized or "trigger_time_utc" not in normalized:
                policy_status = "unverified_trigger"
            else:
                trigger = Decimal(str(normalized["trigger_equity"]))
                margin = Decimal(str(normalized["margin_usdt"]))
                threshold = TAKE_PROFIT if reason == "take_profit" else STOP_LOSS
                barrier = margin * (Decimal(1) + Decimal(str(threshold)))
                met = trigger >= barrier if reason == "take_profit" else trigger <= barrier
                if not met:
                    policy_status = "off_policy_trigger"
        if reason == "take_profit" and normalized.get("tp_attained") is not True:
            policy_status = "unverified_trigger"
    normalized.update(
        observation_schema=OBSERVATION_SCHEMA, origin="observed_live", training_eligible=False,
        is_authoritative=False, declared_policy_match=declared_policy,
        live_policy_match="declared_same_policy" if declared_policy == "same_policy" else declared_policy,
        live_geometry_match=geometry, live_clock_match=clock, execution_policy_status=policy_status,
        terminal_status="reported_closed" if terminal_reported else "unverified",
        reported_profit_label=int(normalized["final_equity"] > normalized["margin_usdt"]) if terminal_reported else None,
        reported_net_return=normalized["final_equity"] / normalized["margin_usdt"] - 1 if terminal_reported else None,
        final_profit_label=None, label_status="reported_only" if terminal_reported else "unavailable",
    )
    return normalized
