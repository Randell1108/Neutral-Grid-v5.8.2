"""Evidence validation for terminal reports; never authorizes model admission.

The compatibility extractor owns parsing/calculation. This module owns identity,
provenance and admission, without importing the root-level compatibility code.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping

from neutralgrid.core.config import get_config


SCHEMA = "terminal_ingestion_v1"
LIMA = timezone(timedelta(hours=-5))
# Closed canonical vocabulary. "cancelled" is accepted only as a legacy input
# spelling and is folded to "canceled"; "ended" is ambiguous (the UI prints
# "Ended on" for both classes) and is refused rather than guessed.
CANONICAL_TERMINAL_STATUSES = ("expired", "canceled")
TERMINAL_STATUSES = {"expired", "canceled", "cancelled"}
_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    field: str | None = None


class TerminalIngestionError(ValueError):
    """An actionable rejection, optionally accompanied by preserved evidence."""

    def __init__(self, code: str, message: str, *, receipt_path: Path | None = None):
        self.issue = ValidationIssue(code, message)
        self.receipt_path = receipt_path
        super().__init__(f"{code}: {message}" + (f"; receipt={receipt_path}" if receipt_path else ""))


@dataclass
class ExtractionResult:
    row: dict[str, Any] = field(default_factory=dict)
    disposition: str = "quarantined"
    sources: dict[str, Any] = field(default_factory=dict)
    issues: list[ValidationIssue] = field(default_factory=list)
    enrichment: dict[str, Any] = field(default_factory=dict)
    reported: dict[str, Any] = field(default_factory=dict)
    comparisons: list[dict[str, Any]] = field(default_factory=list)
    receipt_path: Path | None = None

    def receipt(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "disposition": self.disposition,
                "row": self.row, "reported": self.reported, "sources": self.sources,
                "issues": [asdict(issue) for issue in self.issues],
                "enrichment": self.enrichment, "comparisons": self.comparisons,
                "training_admission": "not_assessed"}


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else get_config().base_dir / path


def strategy_key(value: Any) -> str:
    if isinstance(value, bool) or type(value).__name__ == "bool":
        raise TerminalIngestionError("identity_invalid", "boolean strategy ID")
    if isinstance(value, Integral):
        result = str(int(value))
    elif isinstance(value, Real):
        number = float(value)
        if not math.isfinite(number) or not number.is_integer() or abs(number) > 2**53:
            raise TerminalIngestionError("identity_invalid", "strategy ID is not an exact integer")
        result = str(int(number))
    elif isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
        result = str(int(value.strip()))
    else:
        raise TerminalIngestionError("identity_invalid", "strategy ID must contain decimal digits")
    if int(result) <= 0:
        raise TerminalIngestionError("identity_invalid", "strategy ID must be positive")
    return result


def symbol_key(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Z0-9]{1,24}USDT", value):
        raise TerminalIngestionError("identity_invalid", "invalid USDT symbol")
    return value


def terminal_identity(text: str) -> tuple[str, str, str]:
    """Classify the lifecycle header before any identity-derived persistence."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if sum(line.lower() == "futures grid" for line in lines) > 1:
        raise TerminalIngestionError("identity_ambiguous", "multiple native bot headers")
    header: list[str] = []
    for line in lines[:20]:
        if re.match(r"^(?:Time Created|Time Ended|Ended on|PNL|Duration)\b", line, re.I):
            break
        header.append(line)
    statuses = [m.group(1).lower() for line in header
                if (m := re.fullmatch(r"(?:Status\s*:\s*)?(Expired|Canceled|Cancelled|Ended|Working|Running|Active)", line, re.I))]
    if len(statuses) != 1 or statuses[0] not in TERMINAL_STATUSES:
        raise TerminalIngestionError("terminal_required", "one explicit terminal lifecycle header required; active reports belong in Live")
    symbols = set(re.findall(r"(?<![A-Za-z0-9])([A-Z0-9]{1,24}USDT)(?![A-Za-z0-9])", "\n".join(lines[:15])))
    ids = re.findall(r"(?im)^\s*Strategy\s*(?:ID|Number)\s*[:\s]+([^\s]+)", text)
    if len(symbols) != 1 or len(ids) != 1:
        raise TerminalIngestionError("identity_ambiguous", "exactly one bot symbol and strategy declaration required")
    return symbol_key(symbols.pop()), strategy_key(ids[0]), statuses[0].replace("cancelled", "canceled")


def exact_report_fields(text: str) -> dict[str, Any]:
    """Guard fields whose legacy regex could truncate or select the first value."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    rules = {
        "start_time_utc": r"Time Created|Created on|Created at",
        "end_time_utc": r"Time Ended|End Time|Ended on|Ended Time",
        "grids_count": r"Number of Grids|Grids",
        "leverage": r"Initial Leverage|Leverage",
        "matched_trades": r"Total Matched Trades",
        "total_trades": r"Total Trades",
        "mode": r"Mode",
        "price_range": r"Price Range",
    }
    result: dict[str, Any] = {}
    for index, line in enumerate(lines):
        for name, labels in rules.items():
            match = re.fullmatch(rf"(?:{labels})\s*:?[ \t]*(.*)", line, re.I)
            if match is None:
                continue
            raw = match[1] or (lines[index + 1] if index + 1 < len(lines) else "")
            value: Any
            if name.endswith("_utc"):
                if re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", raw) is None:
                    raise TerminalIngestionError("timestamp_invalid", f"invalid explicit {name}")
                value = datetime.strptime(raw, "%Y-%m-%d %H:%M:%S").replace(tzinfo=LIMA).astimezone(timezone.utc)
                if name in result:
                    raise TerminalIngestionError("timestamp_ambiguous", f"multiple {name} declarations")
            elif name == "mode":
                value = raw.lower()
                if value not in {"geometric", "arithmetic"}:
                    raise TerminalIngestionError("mode_invalid", "invalid declared grid mode")
            elif name == "price_range":
                bounds = re.fullmatch(rf"({_NUMBER})\s*[-–—]\s*({_NUMBER})(?:\s*USDT)?", raw)
                if bounds is None:
                    raise TerminalIngestionError("geometry_invalid", "malformed price range")
                value = (float(bounds[1].replace(",", "")), float(bounds[2].replace(",", "")))
            else:
                count = re.fullmatch(r"(\d+)(?:[xX])?" if name == "leverage" else r"(\d+)", raw)
                if count is None:
                    raise TerminalIngestionError("count_invalid", f"invalid declared {name}")
                value = int(count[1])
            if name in result and result[name] != value:
                raise TerminalIngestionError("source_conflict", f"conflicting {name}")
            result[name] = value
    return result


def finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or type(value).__name__ == "bool":
        raise TerminalIngestionError("numeric_invalid", f"{name} must be numeric, not boolean")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TerminalIngestionError("numeric_missing", f"{name} must be observed and finite") from exc
    if not math.isfinite(number):
        raise TerminalIngestionError("numeric_invalid", f"{name} must be finite")
    return number


def validate_terminal_bot(bot: Any) -> None:
    symbol_key(bot.symbol)
    strategy_key(bot.strategy_id)
    if bot.status not in TERMINAL_STATUSES:
        raise TerminalIngestionError("terminal_required", "explicit terminal status required")
    start, end = bot.start_time_utc, bot.end_time_utc
    if not isinstance(start, datetime) or not isinstance(end, datetime) or start.tzinfo is None or end.tzinfo is None:
        raise TerminalIngestionError("lifetime_missing", "explicit timezone-aware start and end required")
    if end < start or end > datetime.now(timezone.utc):
        raise TerminalIngestionError("lifetime_invalid", "end must follow start and not be in the future")
    if finite_number(bot.duration_hours, "duration_hours") < 0:
        raise TerminalIngestionError("lifetime_invalid", "negative duration")
    if finite_number(bot.invested_margin_usdt, "invested_margin_usdt") <= 0:
        raise TerminalIngestionError("margin_invalid", "invested margin must be positive")
    for name in ("pnl_pct", "total_profit_usdt"):
        finite_number(getattr(bot, name), name)
    for name in ("realized_pnl_usdt", "unrealized_pnl_usdt", "funding_fee_usdt",
                 "price_range_low", "price_range_high", "trigger_price", "grid_start_price",
                 "liq_price_long", "liq_price_short", "qty_per_order"):
        value = getattr(bot, name, None)
        if value is not None:
            number = finite_number(value, name)
            if name not in {"realized_pnl_usdt", "unrealized_pnl_usdt", "funding_fee_usdt"} and number <= 0:
                raise TerminalIngestionError("geometry_invalid", f"{name} must be positive")
    if bot.price_range_low is not None and bot.price_range_high is not None and bot.price_range_low >= bot.price_range_high:
        raise TerminalIngestionError("geometry_invalid", "grid lower must be below upper")
    for name, minimum in (("grids_count", 2), ("leverage", 1), ("total_trades", 0)):
        value = getattr(bot, name, None)
        if value is not None:
            number = finite_number(value, name)
            if not number.is_integer() or number < minimum:
                raise TerminalIngestionError("count_invalid", f"{name} must be an integer >= {minimum}")
    if bot.mode is not None and bot.mode not in {"arithmetic", "geometric"}:
        raise TerminalIngestionError("mode_invalid", "unrecognized grid mode")


def financial_tokens(text: str) -> dict[str, str]:
    """Read bounded field values, retaining precision and rejecting ambiguity."""
    aliases = {"Total Profit": "total_profit_usdt", "Invested Margin": "invested_margin_usdt",
               "Matched Profit": "realized_pnl_usdt", "Unmatched PNL": "unrealized_pnl_usdt",
               "Funding Fee": "funding_fee_usdt"}
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    result: dict[str, str] = {}
    for index, line in enumerate(lines):
        for label, field_name in aliases.items():
            match = re.fullmatch(rf"{re.escape(label)}(?:\s*\(USDT\))?\s*:?[ \t]*(.*)", line, re.I)
            if not match:
                continue
            value = match[1] or (lines[index + 1] if index + 1 < len(lines) else "")
            number = re.fullmatch(rf"({_NUMBER})(?:\s*USDT)?(?:\s*\(\s*({_NUMBER})%\s*\))?", value)
            if number is None or len(number[1]) > 128:
                raise TerminalIngestionError("numeric_invalid", f"malformed {label} value: {value[:80]!r}")
            token = number[1].replace(",", "")
            if field_name in result and Decimal(result[field_name]) != Decimal(token):
                raise TerminalIngestionError("source_conflict", f"conflicting {label} declarations")
            if field_name not in result or len(token.partition(".")[2]) > len(result[field_name].partition(".")[2]):
                result[field_name] = token
            if field_name == "total_profit_usdt" and number[2]:
                pct = number[2].replace(",", "")
                if "pnl_pct" in result and Decimal(result["pnl_pct"]) != Decimal(pct):
                    raise TerminalIngestionError("source_conflict", "conflicting reported ROI")
                if "pnl_pct" not in result or len(pct.partition(".")[2]) > len(result["pnl_pct"].partition(".")[2]):
                    result["pnl_pct"] = pct
    return result


def validate_reported_arithmetic(tokens: Mapping[str, str]) -> None:
    """Compare like-basis fields within the precision actually displayed.

    One display unit bounds either truncation or rounding; the input does not
    establish a particular rounding mode. This is not an economic tolerance.
    """
    def interval(name: str) -> tuple[Decimal, Decimal]:
        value = Decimal(tokens[name])
        exponent = value.as_tuple().exponent
        if not isinstance(exponent, int):
            raise TerminalIngestionError("numeric_invalid", "nonfinite financial decimal")
        unit = Decimal(10) ** exponent
        return value - unit, value + unit

    try:
        if {"pnl_pct", "total_profit_usdt", "invested_margin_usdt"} <= tokens.keys():
            total, margin, roi = interval("total_profit_usdt"), interval("invested_margin_usdt"), interval("pnl_pct")
            if margin[0] <= 0:
                raise TerminalIngestionError("margin_invalid", "reported margin precision includes non-positive capital")
            ratios = [a / b * 100 for a in total for b in margin]
            if max(ratios) < roi[0] or min(ratios) > roi[1]:
                raise TerminalIngestionError("outcome_conflict", "reported ROI and total/margin disagree beyond source precision; preserve and review measurement basis")
        components = ("realized_pnl_usdt", "unrealized_pnl_usdt", "funding_fee_usdt")
        if {"total_profit_usdt", *components} <= tokens.keys():
            lower = sum(interval(name)[0] for name in components)
            upper = sum(interval(name)[1] for name in components)
            total = interval("total_profit_usdt")
            if upper < total[0] or lower > total[1]:
                raise TerminalIngestionError("outcome_conflict", "reported profit components disagree beyond source precision")
    except InvalidOperation as exc:
        raise TerminalIngestionError("numeric_invalid", "invalid financial decimal") from exc


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_source_tree(value: Any) -> None:
    """Recheck nested Live ownership and original-source receipts before commit."""
    if isinstance(value, dict):
        if "path" in value and "sha256" in value:
            if digest_file(Path(value["path"])) != value["sha256"]:
                raise TerminalIngestionError("source_changed", "input source changed during ingestion")
        for child in value.values():
            verify_source_tree(child)
    elif isinstance(value, list):
        for child in value:
            verify_source_tree(child)


def json_bytes(value: Any) -> bytes:
    def convert(item: Any) -> Any:
        if isinstance(item, datetime):
            return item.isoformat()
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, Decimal):
            return str(item)
        if isinstance(item, Integral):
            return int(item)
        if isinstance(item, Real):
            return float(item)
        raise TypeError(f"Unsupported receipt value: {type(item).__name__}")
    return json.dumps(value, sort_keys=True, allow_nan=False, default=convert, ensure_ascii=True).encode("utf-8")


def immutable_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise TerminalIngestionError("archive_conflict", f"immutable source differs: {path}")
        return
    fd, name = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise TerminalIngestionError("archive_conflict", f"concurrent source differs: {path}")
        if path.read_bytes() != data:
            raise TerminalIngestionError("archive_verification", f"cannot verify {path}")
    finally:
        temporary.unlink(missing_ok=True)


def archive_text(text: str, symbol: str, strategy_id: Any, *, base_dir: Path,
                 ingested_at: datetime | None = None) -> Path:
    at = ingested_at or datetime.now(timezone.utc)
    if at.tzinfo is None:
        raise TerminalIngestionError("timestamp_invalid", "ingestion time must be aware")
    data = text.encode("utf-8")
    root = project_path(base_dir).resolve()
    path = root / at.astimezone(LIMA).date().isoformat() / f"{symbol_key(symbol)}_{strategy_key(strategy_id)}" / hashlib.sha256(data).hexdigest() / "source.txt"
    if root not in path.resolve().parents:
        raise TerminalIngestionError("archive_path", "source path escaped archive root")
    immutable_bytes(path, data)
    return path


def archive_receipt(source: Path, result: ExtractionResult) -> Path:
    data = json_bytes(result.receipt())
    path = source.parent / f"validation_{hashlib.sha256(data).hexdigest()}.json"
    immutable_bytes(path, data)
    result.receipt_path = path
    return path


def discover_terminal_evidence(bot: Any, live_root: Path, *, now: datetime) -> dict[str, Any]:
    """Read exact native terminal evidence only; ambiguity never selects newest."""
    from neutralgrid.live.decision.evidence_cohort import read_json
    from neutralgrid.live.decision.terminal_outcomes import load_terminal_outcome

    if not live_root.is_dir():
        return {}
    sid, symbol = strategy_key(bot.strategy_id), symbol_key(bot.symbol)
    candidates = []
    for path in sorted(live_root.glob(f"????-??-??/{symbol}/terminal_outcomes/*.json")):
        raw, _ = read_json(path)
        identity = raw.get("bot", {})
        if str(identity.get("strategy_id", "")) != sid:
            continue
        observation = load_terminal_outcome(path, live_root=live_root)
        if observation.bot.symbol != symbol or observation.captured_at > now:
            raise TerminalIngestionError("live_conflict", "terminal evidence identity/availability conflict")
        if bot.start_time_utc is not None and observation.bot.deployed_at != bot.start_time_utc:
            raise TerminalIngestionError("live_conflict", "terminal evidence deployment differs")
        candidates.append((path, observation))
    if not candidates:
        return {}
    economics = {json_bytes(item.stable_economics()) for _, item in candidates}
    if len(economics) != 1:
        raise TerminalIngestionError("live_conflict", "conflicting terminal records for strategy")
    path, observation = candidates[0]
    fields = {"start_time_utc": observation.bot.deployed_at, "end_time_utc": observation.ended_at,
              "invested_margin_usdt": float(observation.reported_invested_margin_usdt),
              "total_profit_usdt": float(observation.reported_total_pnl_usdt),
              "pnl_pct": float(observation.displayed_return_pct)}
    sources: dict[str, Any] = {}
    if bot.status.replace("cancelled", "canceled") != str(observation.status).replace("cancelled", "canceled"):
        raise TerminalIngestionError("live_conflict", "terminal status differs")
    for name, value in fields.items():
        existing = getattr(bot, name)
        if existing is not None and existing != value:
            raise TerminalIngestionError("live_conflict", f"terminal evidence conflicts with {name}")
        if existing is None:
            setattr(bot, name, value)
            sources[name] = {"path": str(path.resolve()), "sha256": digest_file(path),
                             "source": observation.source.model_dump(mode="json"),
                             "measurement_basis": observation.measurement_basis,
                             "training_eligible": False, "available_at": observation.captured_at}
    return sources


def exact_candidate(bot: Any, linkage_path: Path) -> str | None:
    """A deployment ledger binding is required; geometry is not bot identity."""
    import pandas as pd
    if not linkage_path.exists():
        return None
    frame = pd.read_csv(linkage_path, dtype=str, keep_default_na=False)
    required = {"strategy_id", "symbol", "candidate_id", "deploy_time_utc"}
    if not required <= set(frame.columns):
        raise TerminalIngestionError("linkage_schema", "deployment ledger is missing identity columns")
    # The ledger also supports legacy synthetic IDs. They cannot match a native
    # integer bot and must not block an unrelated native report.
    matches = [
        row for row in frame.to_dict("records")
        if re.fullmatch(r"[0-9]+", row["strategy_id"].strip())
        and strategy_key(row["strategy_id"]) == strategy_key(bot.strategy_id)
        and "match_method=geometry" not in row.get("notes", "").strip().lower()
        and not row.get("linkage_basis", "").strip().lower().startswith("forensic")
    ]
    if not matches:
        return None
    identities = set()
    for row in matches:
        candidate = row["candidate_id"]
        match = re.fullmatch(r"([A-Z0-9]+USDT)_(\d{8}_\d{6})_[0-9a-fA-F]{8}", candidate)
        deployed = pd.to_datetime(row["deploy_time_utc"], utc=True, errors="coerce")
        if match is None or match[1] != bot.symbol or row["symbol"] != bot.symbol or pd.isna(deployed) or deployed != bot.start_time_utc:
            raise TerminalIngestionError("linkage_conflict", "deployment identity does not match the terminal report")
        scan = datetime.strptime(match[2], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
        if scan > bot.start_time_utc:
            raise TerminalIngestionError("linkage_conflict", "candidate scan follows deployment")
        identities.add(candidate)
    if len(identities) != 1:
        raise TerminalIngestionError("linkage_conflict", "multiple candidates for one strategy")
    return identities.pop()


def live_pnl_curve(bot: Any, live_root: Path, *, now: datetime) -> tuple[list[float], list[dict[str, Any]]]:
    """Sampled UI observations, never a completeness or risk-ceiling proof."""
    from neutralgrid.live.decision.evidence_cohort import verify_observation_sources
    from neutralgrid.live.decision.pnl_history import load_pnl_observations

    records = load_pnl_observations(live_root=live_root, symbol=bot.symbol,
                                    strategy_id=strategy_key(bot.strategy_id), deploy_ts=bot.start_time_utc)
    values: list[float] = []
    references: list[dict[str, Any]] = []
    for record in records:
        captured = record["captured_at"]
        if captured > now:
            raise TerminalIngestionError("live_conflict", "future PnL observation")
        if not bot.start_time_utc <= captured <= bot.end_time_utc:
            continue
        sources = verify_observation_sources(record, live_root=live_root)
        value = record.get("pnl", {}).get("total_profit_usdt")
        if value is not None:
            values.append(finite_number(value, "live reported PnL"))
            references.append({"captured_at": captured, "sources": sources,
                               "measurement_basis": "sampled_reported_ui_pnl"})
    return values, references


def exact_private_facts(bot: Any, live_root: Path, *, now: datetime) -> list[Any]:
    from neutralgrid.live.decision.evidence_cohort import read_json
    from neutralgrid.live.decision.exact_bot_ledger import PrivateFact, verify_fact
    from neutralgrid.live.decision.state_action_reward import BotIdentity, fingerprint

    identity = BotIdentity(symbol=bot.symbol, strategy_id=strategy_key(bot.strategy_id), deployed_at=bot.start_time_utc)
    facts: dict[str, Any] = {}
    for path in sorted(live_root.glob(f"????-??-??/{bot.symbol}/exact_bot_ledger/{identity.key}/facts/*.json")):
        raw, _ = read_json(path)
        fact = PrivateFact.model_validate(raw.get("fact"))
        if (fact.bot != identity or fact.available_at > now or path.stem != fact.identity or
                raw.get("record_sha256") != fingerprint(fact.model_dump(mode="json"))):
            raise TerminalIngestionError("live_conflict", "invalid exact-bot ledger binding")
        verify_fact(fact, live_root=live_root)
        if fact.identity in facts and facts[fact.identity] != fact:
            raise TerminalIngestionError("live_conflict", "conflicting private fact")
        facts[fact.identity] = fact
    return list(facts.values())


def owned_trade_frame(frame: Any, bot: Any, facts: list[Any]) -> Any:
    """Select executions by verified order ownership and native trade identity."""
    import pandas as pd

    if frame.empty:
        return frame
    order_col = next((name for name in ("Order ID", "orderId", "order_id") if name in frame), None)
    trade_col = next((name for name in ("Trade ID", "id", "trade_id") if name in frame), None)
    if order_col is None or trade_col is None:
        raise TerminalIngestionError("ownership_missing", "account trade CSV requires order and trade IDs")
    owners = {fact.fields["order_id"] for fact in facts if fact.kind == "order_ownership"}
    if not owners:
        raise TerminalIngestionError("ownership_missing", "no verified exact-bot order ownership in Live")
    selected = frame.loc[frame[order_col].map(strategy_key).isin(owners)].copy()
    if selected.empty:
        raise TerminalIngestionError("ownership_missing", "no account executions belong to this bot")
    selected["_trade_key"] = selected[trade_col].map(strategy_key)
    for _, group in selected.groupby("_trade_key"):
        if len(group.drop_duplicates()) > 1:
            raise TerminalIngestionError("execution_conflict", "conflicting duplicate native trade ID")
    selected = selected.drop_duplicates("_trade_key").drop(columns="_trade_key")
    if "parsed_time" not in selected or bool(pd.isna(selected["parsed_time"]).any()):
        raise TerminalIngestionError("execution_time", "genuine execution timestamps required")
    if "Fee" in selected:
        asset_column = next((name for name in ("Fee Asset", "Commission Asset", "commissionAsset") if name in selected), None)
        if asset_column:
            if not bool(selected[asset_column].astype(str).str.upper().eq("USDT").all()):
                raise TerminalIngestionError("fee_currency", "non-USDT commissions require evidenced conversion")
        elif not bool(selected["Fee"].astype(str).str.contains(r"\bUSDT\b", regex=True).all()):
            raise TerminalIngestionError("fee_currency", "commission currency is not established")
    return selected
