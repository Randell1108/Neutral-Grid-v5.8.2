"""Compare captured terminal evidence without rewriting historical measurements.

Display compatibility is deliberately weaker than settlement verification. Missing
cell updates are a separate, explicit operation; existing observations never lose
precision merely because a new UI report is rounded.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qs, urlparse

from neutralgrid.data.terminal_bot_ingestion import (
    TerminalIngestionError, exact_report_fields, financial_tokens, strategy_key,
    terminal_identity,
)
from neutralgrid.data.terminal_workbook import _normal


FINANCIAL_FIELDS = frozenset({
    "invested_margin_usdt", "total_profit_usdt", "pnl_pct", "realized_pnl_usdt",
    "unrealized_pnl_usdt", "funding_fee_usdt",
})


@dataclass(frozen=True)
class CapturedTerminalReport:
    text: str
    source: dict[str, Any]


def load_captured_terminal_report(path: Path) -> CapturedTerminalReport:
    """Validate the saved Brave drawer contract, including its native history link.

    Old captures have no capture time. Neither filesystem mtime nor review time
    is substituted for it. SVG/chart pixels are not numerical observations.
    """
    try:
        data = path.read_bytes()
        payload = json.loads(data.decode("utf-8-sig"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise TerminalIngestionError("capture_unreadable", f"cannot read captured terminal report: {path}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("text"), str) or not isinstance(payload.get("links"), list):
        raise TerminalIngestionError("capture_schema", "capture requires text and links")
    text = payload["text"]
    symbol, sid, _ = terminal_identity(text)
    fields = exact_report_fields(text)
    financial_tokens(text)
    links = []
    for link in payload["links"]:
        if not isinstance(link, str) or "strategyId=" not in link:
            continue
        parsed = urlparse(link)
        if ((parsed.scheme or parsed.netloc) and
                (parsed.scheme != "https" or parsed.netloc not in {"www.binance.com", "binance.com"})):
            raise TerminalIngestionError("capture_link", "history link must be relative or on Binance HTTPS")
        if parsed.path != "/en/my/orders/trading-bots/orderhistory/um":
            raise TerminalIngestionError("capture_link", "unexpected native history path")
        query = parse_qs(parsed.query, keep_blank_values=True)
        if any(len(query.get(key, [])) != 1 for key in ("strategyId", "bookTime", "endTime")):
            raise TerminalIngestionError("capture_link", "history link has missing or ambiguous identity/timestamps")
        if strategy_key(query["strategyId"][0]) != sid:
            raise TerminalIngestionError("capture_identity", "history link and report strategy differ")
        for key, field in (("bookTime", "start_time_utc"), ("endTime", "end_time_utc")):
            raw = query[key][0]
            stamp = fields.get(field)
            if not raw.isascii() or not raw.isdigit() or len(raw) > 16 or not isinstance(stamp, datetime):
                raise TerminalIngestionError("capture_lifetime", "native link requires exact millisecond times and explicit UI lifetime")
            if int(raw)//1000 != int(stamp.timestamp()):
                raise TerminalIngestionError("capture_lifetime", f"history link disagrees with {field}")
        links.append((query["bookTime"][0], query["endTime"][0], sid))
    if not links or len(set(links)) != 1:
        raise TerminalIngestionError("capture_link", "exactly one unambiguous native bot lifetime is required")
    # New capture producers may supply a genuine timestamp; legacy captures do not.
    captured = payload.get("captured_at_utc")
    if captured is not None:
        try:
            stamp = datetime.fromisoformat(captured.replace("Z", "+00:00"))
            if (stamp.tzinfo is None or stamp > datetime.now(timezone.utc)
                    or stamp.timestamp()*1000 < int(links[0][1])):
                raise ValueError("invalid capture time")
        except (AttributeError, TypeError, ValueError) as exc:
            raise TerminalIngestionError("capture_timestamp", "capture time must be aware, nonfuture, and no earlier than the native terminal end") from exc
        captured = stamp.astimezone(timezone.utc).isoformat()
    return CapturedTerminalReport(text, {
        "path": str(path.resolve()), "sha256": hashlib.sha256(data).hexdigest(),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "symbol": symbol, "strategy_id": sid, "captured_at_utc": captured,
        "capture_time_basis": "declared_in_source" if captured else "not_present_in_source",
        "measurement_basis": "terminal_reported_ui_pnl",
        "native_start_ms": int(links[0][0]), "native_end_ms": int(links[0][1]),
    })


def _decimal(value: Any) -> Decimal:
    if isinstance(value, bool) or type(value).__name__ == "bool":
        raise ValueError("boolean is not a financial observation")
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("nonfinite observation")
    return result


def compare_terminal_values(existing: Mapping[str, Any], observed: Mapping[str, Any],
                            tokens: Mapping[str, str], *,
                            calculation_precision: Mapping[str, int] | None = None) -> list[dict[str, Any]]:
    """Classify every supplied field; do not stop after the first discrepancy.

    A strict one-display-unit interval accounts for unknown rounding/truncation,
    matching the existing reported-arithmetic contract. It never grants authority
    to a historical funding settlement or proposes replacement of a stored value.
    """
    report = []
    for name, value in observed.items():
        prior = existing.get(name)
        token = tokens.get(name) if name in FINANCIAL_FIELDS else None
        if token is not None:
            try:
                if _decimal(token) != _decimal(value):
                    raise ValueError("token mismatch")
            except (ValueError, InvalidOperation) as exc:
                raise TerminalIngestionError("source_conflict", f"{name} value does not match its source token") from exc
        classification = "conflict"
        if name not in existing:
            classification = "column_not_in_schema"
        elif value is None:
            classification = "unobserved"
        elif prior is None or prior == "":
            classification = "missing_canonical"
        else:
            try:
                if (isinstance(value,(Real,Decimal)) and
                        (isinstance(prior,bool) or type(prior).__name__=="bool")):
                    raise ValueError("historical boolean is not a numeric observation")
                if _normal(prior, name) == _normal(value, name):
                    classification = "equal"
                elif token is not None:
                    displayed, stored = _decimal(token), _decimal(prior)
                    exponent = displayed.as_tuple().exponent
                    if isinstance(exponent, int) and abs(stored-displayed) < Decimal(10)**exponent:
                        classification = "display_compatible_unverified"
                elif name in (calculation_precision or {}):
                    digits = (calculation_precision or {})[name]
                    stored, calculated = _decimal(prior), _decimal(value)
                    if stored==Decimal(str(round(float(calculated),digits))) or calculated==Decimal(str(round(float(stored),digits))):
                        classification = "calculation_precision_compatible_unverified"
            except (ValueError, TypeError, InvalidOperation):
                pass  # Invalid historical evidence remains a field-level conflict.
        report.append({"field": name, "classification": classification,
                       "historical_value": prior, "reported_value": value,
                       "source_token": token})
    return report


def missing_field_updates(existing: Mapping[str, Any], proposed: Mapping[str, Any],
                          allowed: set[str]) -> dict[str, Any]:
    """Plan blank-only updates for an explicitly evidenced field allowlist."""
    updates = {}
    for name, value in proposed.items():
        if name not in allowed or name not in existing or existing[name] not in (None, "") or value is None:
            continue
        if isinstance(value, bool) or type(value).__name__ == "bool" or (isinstance(value, Real) and not math.isfinite(float(value))):
            raise TerminalIngestionError("reconciliation_value", f"invalid replacement value for {name}")
        updates[name] = value
    return updates
