"""Observed intrabar direction evidence for ambiguous wick bars.

The restricted-scenario comparator in :mod:`backtest.btk_scenario_authority`
can only establish that two opposite directional completions of a wick bar
agree. When they disagree the bar is excluded, because OHLC alone cannot say
which extreme was visited first. This module reads the append-only
aggregate-trade bundle produced by ``scripts/acquire_execution_evidence.py``
and exposes the observed direction for exactly those bars.

Evidence never marks a row authoritative by itself. The engine replays the
candidate with the observed direction and records one receipt per consumed
bar; :func:`validate_receipts` then fails closed unless every claimed use has
a well-formed receipt. Records are reduced to their scalar provenance here:
the raw per-trade list is not retained, so holding one bundle cannot inflate
engine copies or memory.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeGuard

logger = logging.getLogger(__name__)

EVIDENCE_RECEIPT_SCHEMA = "observed_bar_direction_receipt_v1"
_BAR_MILLISECONDS = 60_000
_HEX_DIGITS = frozenset("0123456789abcdef")
_OHLC_KEYS = ("open", "high", "low", "close")


def bar_open_ms(timestamp: datetime) -> int:
    """Return ``timestamp`` as epoch milliseconds, treating naive input as UTC.

    Candidate klines are stored as naive UTC (``pd.to_datetime(unit="ms")``).
    ``datetime.timestamp()`` would reinterpret a naive value in the host's
    local zone and silently miss every bundle key, so the UTC assumption is
    made explicit before conversion.
    """
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return int(timestamp.timestamp() * 1000)


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in _HEX_DIGITS for character in value.lower())
    )


def _is_ohlc_bar(value: Any) -> TypeGuard[dict[str, Any]]:
    if not isinstance(value, dict):
        return False
    try:
        open_, high, low, close = (float(value[key]) for key in _OHLC_KEYS)
    except (KeyError, TypeError, ValueError):
        return False
    if not all(math.isfinite(number) for number in (open_, high, low, close)):
        return False
    return (
        high >= max(open_, close)
        and low <= min(open_, close)
        and low <= high
    )


@dataclass(frozen=True)
class ExecutionEvidenceRecord:
    """One observed bar direction, with the provenance needed for a receipt."""

    symbol: str
    bar_open_ms: int
    direction_up: bool | None
    reason: str
    trade_count: int
    first_touch_ms: int | None
    archive_url: str
    archive_sha256: str
    bar: dict[str, float]

    @property
    def usable(self) -> bool:
        """True only when the direction was observed and all provenance is sane."""
        return (
            isinstance(self.direction_up, bool)
            and not self.reason
            and self.trade_count > 0
            and _is_int(self.first_touch_ms)
            and self.bar_open_ms <= self.first_touch_ms < self.bar_open_ms + _BAR_MILLISECONDS
            and bool(self.archive_url)
            and _is_sha256(self.archive_sha256)
            and _is_ohlc_bar(self.bar)
        )


class ExecutionEvidenceBundle:
    """Read-only, deduplicated lookup over an evidence JSONL bundle.

    Instances are immutable and shared across engine deep copies; copying one
    must not copy every record.
    """

    __slots__ = (
        "_records",
        "_path",
        "_sha256",
        "_records_read",
        "_rejected_records",
        "_conflicting_records",
        "_usable_records",
    )

    def __init__(
        self,
        records: dict[tuple[str, int], ExecutionEvidenceRecord],
        *,
        path: str = "",
        sha256: str = "",
        records_read: int = 0,
        rejected_records: int = 0,
        conflicting_records: int = 0,
    ) -> None:
        self._records = records
        self._path = path
        self._sha256 = sha256
        self._records_read = records_read
        self._rejected_records = rejected_records
        self._conflicting_records = conflicting_records
        self._usable_records = sum(
            1 for record in records.values() if record.usable
        )

    def __len__(self) -> int:
        return len(self._records)

    def __copy__(self) -> "ExecutionEvidenceBundle":
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> "ExecutionEvidenceBundle":
        return self

    @property
    def usable_count(self) -> int:
        return self._usable_records

    def lookup(self, symbol: str, bar_open_ms: int) -> ExecutionEvidenceRecord | None:
        """Return the record for ``(symbol, bar_open_ms)`` or ``None``."""
        try:
            key = (str(symbol), int(bar_open_ms))
        except (TypeError, ValueError):
            return None
        return self._records.get(key)

    def provenance(self) -> dict[str, Any]:
        """Return the bundle provenance for run manifests and logs."""
        return {
            "path": self._path,
            "sha256": self._sha256,
            "records_read": self._records_read,
            "records_retained": len(self._records),
            "usable_records": self._usable_records,
            "rejected_records": self._rejected_records,
            "conflicting_records": self._conflicting_records,
        }


def _parse_record(payload: Any) -> ExecutionEvidenceRecord | None:
    if not isinstance(payload, dict):
        return None
    symbol = payload.get("symbol")
    if not isinstance(symbol, str) or not symbol.strip():
        return None
    open_ms = payload.get("bar_open_ms")
    if not _is_int(open_ms) or open_ms <= 0:
        return None
    direction = payload.get("direction_up")
    if direction is not None and not isinstance(direction, bool):
        return None
    reason = payload.get("reason", "")
    if reason is None:
        reason = ""
    if not isinstance(reason, str):
        return None
    trade_count = payload.get("trade_count")
    if not _is_int(trade_count) or trade_count < 0:
        return None
    first_touch = payload.get("first_touch_ms")
    if first_touch is not None and (not _is_int(first_touch) or first_touch < 0):
        return None
    archive_url = payload.get("archive_url", "")
    if archive_url is None:
        archive_url = ""
    if not isinstance(archive_url, str):
        return None
    archive_sha256 = payload.get("archive_sha256", "")
    if archive_sha256 is None:
        archive_sha256 = ""
    if not isinstance(archive_sha256, str):
        return None
    bar = payload.get("bar")
    if not _is_ohlc_bar(bar):
        return None
    return ExecutionEvidenceRecord(
        symbol=symbol.strip(),
        bar_open_ms=open_ms,
        direction_up=direction,
        reason=reason,
        trade_count=trade_count,
        first_touch_ms=first_touch,
        archive_url=archive_url,
        archive_sha256=archive_sha256,
        bar={key: float(bar[key]) for key in _OHLC_KEYS},
    )


def load_execution_evidence(path: str | Path) -> ExecutionEvidenceBundle:
    """Load an evidence JSONL bundle, deduplicating by ``(symbol, bar_open_ms)``.

    Malformed lines are rejected and reported; a key seen twice with different
    content is dropped as a conflict. Both cases leave the affected bar without
    evidence, so the engine keeps its fail-closed comparison path.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"execution evidence bundle not found: {source}")

    digest = hashlib.sha256()
    records: dict[tuple[str, int], ExecutionEvidenceRecord] = {}
    conflicts: set[tuple[str, int]] = set()
    records_read = 0
    rejected_records = 0

    with source.open("rb") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            records_read += 1
            digest.update(raw)
            try:
                payload = json.loads(raw)
            except (TypeError, ValueError):
                rejected_records += 1
                continue
            record = _parse_record(payload)
            if record is None:
                rejected_records += 1
                continue
            key = (record.symbol, record.bar_open_ms)
            if key in conflicts:
                continue
            previous = records.get(key)
            if previous is None:
                records[key] = record
            elif previous != record:
                del records[key]
                conflicts.add(key)

    if rejected_records:
        logger.warning(
            "Execution evidence: rejected %d malformed records from %s",
            rejected_records,
            source,
        )
    if conflicts:
        logger.warning(
            "Execution evidence: %d conflicting duplicate keys left unusable in %s",
            len(conflicts),
            source,
        )

    bundle = ExecutionEvidenceBundle(
        records,
        path=str(source.resolve()),
        sha256=digest.hexdigest(),
        records_read=records_read,
        rejected_records=rejected_records,
        conflicting_records=len(conflicts),
    )
    logger.info(
        "Execution evidence: %d bars loaded from %s (usable=%d, sha256=%s)",
        len(bundle),
        source,
        bundle.usable_count,
        digest.hexdigest()[:16],
    )
    return bundle


def build_receipt(
    record: Any, *, bar_idx: Any, timestamp: Any
) -> dict[str, Any] | None:
    """Build the receipt for one consumed evidence bar, or ``None`` if unusable."""
    if not isinstance(record, ExecutionEvidenceRecord) or not record.usable:
        return None
    if not _is_int(bar_idx) or bar_idx < 0:
        return None
    if not isinstance(timestamp, str) or not timestamp:
        return None
    return {
        "schema": EVIDENCE_RECEIPT_SCHEMA,
        "bar_idx": int(bar_idx),
        "timestamp": timestamp,
        "symbol": record.symbol,
        "bar_open_ms": record.bar_open_ms,
        "direction_up": record.direction_up,
        "first_touch_ms": record.first_touch_ms,
        "trade_count": record.trade_count,
        "archive_url": record.archive_url,
        "archive_sha256": record.archive_sha256,
        "bar": dict(record.bar),
    }


def validate_receipts(receipts: Any, *, used: Any) -> bool:
    """Validate the engine's evidence receipts against the claimed use count.

    ``used == 0`` is vacuously valid only when there are no receipts. Any
    positive claim must match the receipt count exactly and every receipt must
    carry complete, internally consistent provenance. The contract fails
    closed: malformed containers or values return ``False``, never raise.
    """
    try:
        if not _is_int(used) or used < 0:
            return False
        if receipts is None:
            receipts = []
        if not isinstance(receipts, list):
            return False
        if used == 0:
            return len(receipts) == 0
        if used != len(receipts):
            return False

        seen: set[tuple[str, int]] = set()
        for receipt in receipts:
            if not isinstance(receipt, dict):
                return False
            if receipt.get("schema") != EVIDENCE_RECEIPT_SCHEMA:
                return False
            bar_idx = receipt.get("bar_idx")
            if not _is_int(bar_idx) or bar_idx < 0:
                return False
            timestamp = receipt.get("timestamp")
            if not isinstance(timestamp, str) or not timestamp:
                return False
            symbol = receipt.get("symbol")
            if not isinstance(symbol, str) or not symbol.strip():
                return False
            open_ms = receipt.get("bar_open_ms")
            if not _is_int(open_ms) or open_ms <= 0:
                return False
            direction = receipt.get("direction_up")
            if not isinstance(direction, bool):
                return False
            first_touch = receipt.get("first_touch_ms")
            if (
                not _is_int(first_touch)
                or not open_ms <= first_touch < open_ms + _BAR_MILLISECONDS
            ):
                return False
            trade_count = receipt.get("trade_count")
            if not _is_int(trade_count) or trade_count <= 0:
                return False
            archive_url = receipt.get("archive_url")
            if not isinstance(archive_url, str) or not archive_url:
                return False
            archive_sha256 = receipt.get("archive_sha256")
            if not _is_sha256(archive_sha256):
                return False
            if not _is_ohlc_bar(receipt.get("bar")):
                return False
            key = (symbol, open_ms)
            if key in seen:
                return False
            seen.add(key)
        return True
    except (TypeError, ValueError, KeyError, OverflowError):
        return False
