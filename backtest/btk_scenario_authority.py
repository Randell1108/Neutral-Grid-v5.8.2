"""Restricted-scenario state equivalence and outcome-authority receipts.

The comparator is deliberately independent of the grid engine. It establishes
model-relative equivalence only; it does not claim that two OHLC scenarios
exhaust real tick paths.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from datetime import date, datetime
import hashlib
import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd


SCENARIO_MODEL_VERSION = "restricted_binary_direction_single_pass_v1"
AUTHORITY_PROJECTION_VERSION = "active_realized6h_and_legacy_first_touch_v1"
SCENARIO_REL_TOL = 1e-12
SCENARIO_ABS_TOL = 1e-12
_MAX_DIVERGENCES = 50
_FLOAT_TAG = "__scenario_float__"
_TYPE_TAG = "__scenario_type__"
_ITEMS_TAG = "__scenario_items__"
_FIELDS_TAG = "__scenario_fields__"


class ScenarioAuthorityError(ValueError):
    """Raised internally for state that cannot support a safe comparison."""


@dataclass(frozen=True)
class ScenarioComparison:
    """Deterministic result of comparing two complete branch snapshots."""

    mergeable: bool
    divergence_fields: tuple[str, ...]
    error: str | None
    up_state_hash: str
    down_state_hash: str
    up_projection_hash: str
    down_projection_hash: str

    @property
    def projection_hash(self) -> str:
        return self.up_projection_hash if self.mergeable else ""


def _class_name(value: Any) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _canonical(value: Any, path: str = "root") -> Any:
    """Return a JSON-safe, type-preserving representation or fail closed."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ScenarioAuthorityError(f"non-finite numeric value at {path}")
        return {_FLOAT_TAG: number}
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return {_TYPE_TAG: _class_name(value), "value": value.isoformat()}
    if isinstance(value, Path):
        return {_TYPE_TAG: _class_name(value), "value": str(value)}
    if isinstance(value, np.ndarray):
        return {
            _TYPE_TAG: "numpy.ndarray",
            _ITEMS_TAG: [_canonical(item, f"{path}[{index}]") for index, item in enumerate(value.tolist())],
        }
    if is_dataclass(value) and not isinstance(value, type):
        return {
            _TYPE_TAG: _class_name(value),
            _FIELDS_TAG: _canonical(asdict(value), f"{path}.fields"),
        }
    if isinstance(value, dict):
        items = [
            [_canonical(key, f"{path}.key"), _canonical(item, f"{path}.{key}")]
            for key, item in value.items()
        ]
        items.sort(key=lambda pair: json.dumps(pair[0], sort_keys=True, separators=(",", ":")))
        return {_TYPE_TAG: "mapping", _ITEMS_TAG: items}
    if isinstance(value, (list, tuple)):
        return {
            _TYPE_TAG: type(value).__name__,
            _ITEMS_TAG: [_canonical(item, f"{path}[{index}]") for index, item in enumerate(value)],
        }
    if isinstance(value, (set, frozenset)):
        items = [_canonical(item, f"{path}.item") for item in value]
        items.sort(key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
        return {_TYPE_TAG: type(value).__name__, _ITEMS_TAG: items}
    if hasattr(value, "__dict__"):
        return {
            _TYPE_TAG: _class_name(value),
            _FIELDS_TAG: _canonical(vars(value), f"{path}.attributes"),
        }
    raise ScenarioAuthorityError(f"unsupported value at {path}: {_class_name(value)}")


def _fingerprint(value: Any, path: str) -> str:
    canonical = _canonical(value, path)
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _record(divergences: list[str], path: str) -> None:
    if len(divergences) < _MAX_DIVERGENCES:
        divergences.append(path)


def _mapping_key(key: Any) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, dict) and set(key) == {_FLOAT_TAG}:
        return str(key[_FLOAT_TAG])
    return json.dumps(key, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _mapping_entries(value: dict[str, Any]) -> dict[str, tuple[Any, str]]:
    entries: dict[str, tuple[Any, str]] = {}
    for canonical_key, item in value[_ITEMS_TAG]:
        serialized = json.dumps(canonical_key, sort_keys=True, separators=(",", ":"))
        entries[serialized] = (item, _mapping_key(canonical_key))
    return entries


def _equivalent(up: Any, down: Any, path: str, divergences: list[str]) -> bool:
    """Compare canonical trees with the declared numerical-noise tolerance."""
    if isinstance(up, dict) and isinstance(down, dict):
        if set(up) == {_FLOAT_TAG} and set(down) == {_FLOAT_TAG}:
            equal = math.isclose(
                float(up[_FLOAT_TAG]), float(down[_FLOAT_TAG]),
                rel_tol=SCENARIO_REL_TOL, abs_tol=SCENARIO_ABS_TOL,
            )
            if not equal:
                _record(divergences, path)
            return equal
        if set(up) != set(down):
            _record(divergences, path)
            return False
        if up.get(_TYPE_TAG) == "mapping" and down.get(_TYPE_TAG) == "mapping":
            up_entries = _mapping_entries(up)
            down_entries = _mapping_entries(down)
            equal = True
            for serialized_key in sorted(up_entries.keys() | down_entries.keys()):
                label = (
                    up_entries.get(serialized_key, (None, serialized_key))[1]
                    if serialized_key in up_entries
                    else down_entries[serialized_key][1]
                )
                item_path = f"{path}.{label}"
                if serialized_key not in up_entries or serialized_key not in down_entries:
                    _record(divergences, item_path)
                    equal = False
                elif not _equivalent(
                    up_entries[serialized_key][0], down_entries[serialized_key][0],
                    item_path, divergences,
                ):
                    equal = False
            return equal
        equal = True
        for key in sorted(up):
            if key in {_TYPE_TAG} and up[key] != down[key]:
                _record(divergences, f"{path}.{key}")
                equal = False
            elif key not in {_TYPE_TAG} and not _equivalent(
                up[key], down[key], f"{path}.{key}", divergences
            ):
                equal = False
        return equal
    if isinstance(up, list) and isinstance(down, list):
        if len(up) != len(down):
            _record(divergences, path)
            return False
        equal = True
        for index, (up_item, down_item) in enumerate(zip(up, down)):
            if not _equivalent(up_item, down_item, f"{path}[{index}]", divergences):
                equal = False
        return equal
    if type(up) is not type(down) or up != down:
        _record(divergences, path)
        return False
    return True


def compare_scenario_snapshots(
    up_state: Any,
    up_projection: Any,
    down_state: Any,
    down_projection: Any,
) -> ScenarioComparison:
    """Compare complete future state and cumulative downstream projection.

    Serialization/comparison errors produce a non-mergeable receipt rather than
    propagating a late runtime failure into a production backtest.
    """
    try:
        hashes = (
            _fingerprint(up_state, "up_state"),
            _fingerprint(down_state, "down_state"),
            _fingerprint(up_projection, "up_projection"),
            _fingerprint(down_projection, "down_projection"),
        )
        canonical = (
            _canonical(up_state, "up_state"),
            _canonical(down_state, "down_state"),
            _canonical(up_projection, "up_projection"),
            _canonical(down_projection, "down_projection"),
        )
    except (ScenarioAuthorityError, TypeError, ValueError, OverflowError) as exc:
        return ScenarioComparison(False, (), str(exc), "", "", "", "")

    divergences: list[str] = []
    state_equal = _equivalent(canonical[0], canonical[1], "state", divergences)
    projection_equal = _equivalent(canonical[2], canonical[3], "projection", divergences)
    return ScenarioComparison(
        mergeable=state_equal and projection_equal,
        divergence_fields=tuple(divergences),
        error=None,
        up_state_hash=hashes[0],
        down_state_hash=hashes[1],
        up_projection_hash=hashes[2],
        down_projection_hash=hashes[3],
    )


def build_engine_state(engine: Any) -> dict[str, Any]:
    """Capture complete engine state while canonicalizing trade-list ordering.

    Trade content remains a sorted multiset: different prices, sides, sizes or
    timestamps still diverge. Only the literal order of otherwise identical
    ledger entries is excluded. All other mutable engine attributes are kept.
    Immutable run inputs (``execution_evidence``) are not replay state and are
    excluded: they are identical for both branches, and serializing a large
    evidence bundle would otherwise fail comparison outright.
    """
    if not hasattr(engine, "trades") or not hasattr(engine, "__dict__"):
        raise ScenarioAuthorityError("engine state requires trades and mutable attributes")
    attributes = {
        key: value
        for key, value in vars(engine).items()
        if key not in {"trades", "_execution_evidence"}
    }
    ledger = list(engine.trades)
    ledger.sort(key=lambda trade: _fingerprint(trade, "trade"))
    return {
        "engine_class": _class_name(engine),
        "engine_attributes": attributes,
        "trade_count": len(ledger),
        "trade_ledger_multiset": ledger,
    }


def validate_scenario_receipts(result: dict[str, Any]) -> bool:
    """Validate receipt shape and aggregate counts without trusting labels."""
    try:
        receipts = result.get("scenario_receipts", [])
        if not isinstance(receipts, list):
            return False
        if result.get("scenario_model_version") != SCENARIO_MODEL_VERSION:
            return False
        if result.get("authority_projection_version") != AUTHORITY_PROJECTION_VERSION:
            return False
        scenario_count = result.get("scenario_count")
        merge_count = result.get("scenario_merge_count")
        exclusion_count = result.get("scenario_exclusion_count")
        if not all(isinstance(value, int) and not isinstance(value, bool) and value >= 0
                   for value in (scenario_count, merge_count, exclusion_count)):
            return False
        if cast(int, scenario_count) != 2 * len(receipts):
            return False
        if cast(int, merge_count) + cast(int, exclusion_count) != len(receipts):
            return False
        outcome_authoritative = result.get("outcome_authoritative")
        if not isinstance(outcome_authoritative, bool):
            return False
        for receipt in receipts:
            if not isinstance(receipt, dict):
                return False
            if receipt.get("scenario_count") != 2:
                return False
            if receipt.get("model_version") != SCENARIO_MODEL_VERSION:
                return False
            if receipt.get("projection_version") != AUTHORITY_PROJECTION_VERSION:
                return False
            merged = receipt.get("merged")
            if not isinstance(merged, bool):
                return False
            if receipt.get("outcome_authoritative") is not merged:
                return False
            divergences = receipt.get("divergence_fields")
            if not isinstance(divergences, list) or not all(isinstance(item, str) for item in divergences):
                return False
            projection_hash = receipt.get("projection_hash")
            if merged:
                if divergences or receipt.get("error") is not None:
                    return False
                if not isinstance(projection_hash, str) or len(projection_hash) != 64:
                    return False
                int(projection_hash, 16)
            elif outcome_authoritative:
                return False
        return not outcome_authoritative or exclusion_count == 0
    except (TypeError, ValueError, OverflowError):
        return False
