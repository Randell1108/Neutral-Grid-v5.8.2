"""Explicit ARC-01 shadow policy; independent of legacy FASTWIN authority."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from typing import Any

import numpy as np


POLICY_VERSION = "arc01_shadow_6h_tp10_sl10_v1"
TARGET_CONTRACT = "arc01_final_net_positive_6h_v1"
EXECUTION_MODEL = "regular_engine_1m_close_diagnostic_v1"
REQUEST_SCHEMA_VERSION = 2
HORIZON = timedelta(hours=6)
TAKE_PROFIT = 0.10
STOP_LOSS = -0.10
SPACING_CAPS = {"medium": 0.015, "high": 0.025}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def utc(value: datetime | str) -> datetime:
    if not isinstance(value, (datetime, str)):
        raise ValueError("timestamp must be a datetime or ISO string")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp must carry a timezone")
    return parsed.astimezone(timezone.utc)


def finite(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not boolean")
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(number) or (positive and number <= 0):
        raise ValueError(f"{name} must be finite" + (" and positive" if positive else ""))
    return number


@dataclass(frozen=True)
class FundingEvent:
    timestamp: datetime
    rate: float
    mark_price: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", utc(self.timestamp))
        finite(self.rate, "funding rate")
        finite(self.mark_price, "funding mark", positive=True)


@dataclass(frozen=True)
class Arc01Policy:
    start: datetime
    margin: float
    funding_events: tuple[FundingEvent, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", utc(self.start))
        finite(self.margin, "initial margin", positive=True)
        if self.start.second or self.start.microsecond:
            raise ValueError("simulation start must be a complete minute boundary")
        times = [event.timestamp for event in self.funding_events]
        if times != sorted(set(times)):
            raise ValueError("funding events must be sorted and unique")
        if any(t < self.start or t > self.expiry for t in times):
            raise ValueError("funding event outside policy window")

    @property
    def expiry(self) -> datetime:
        return self.start + HORIZON
