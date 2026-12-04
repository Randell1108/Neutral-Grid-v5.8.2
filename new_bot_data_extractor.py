"""Focused manual-input bot data extractor.

This is the canonical extractor entrypoint. Shared helper logic is imported
from a private compatibility core so the public runtime stays decoupled from
the deprecated wrapper module.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import hashlib
import sys
import re
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np  # pyright: ignore[reportMissingImports]
import pandas as pd  # pyright: ignore[reportMissingImports]

from neutralgrid.api.binance_client import BinanceClient
from neutralgrid.data.terminal_bot_ingestion import (
    ExtractionResult, TerminalIngestionError, ValidationIssue, archive_receipt,
    archive_text, digest_file, discover_terminal_evidence, exact_candidate,
    exact_private_facts, exact_report_fields, financial_tokens, immutable_bytes, json_bytes, live_pnl_curve,
    owned_trade_frame, project_path, strategy_key, terminal_identity,
    validate_reported_arithmetic, validate_terminal_bot, verify_source_tree,
)
from neutralgrid.data.terminal_workbook import (
    commit_workbook, expand_tables, general_sheet, headers, read_duplicate,
)
from neutralgrid.data.terminal_reconciliation import (
    compare_terminal_values, load_captured_terminal_report, missing_field_updates,
)
from neutralgrid.data.funding_observation import replay_funding_observation
from neutralgrid.scanner.feature_extractor import compute_profile_feature_block

from neutralgrid.metrics.pnl_curve_features_v20260310 import extract_pnl_curve_features

from _bot_data_extractor_core import (
    ExtractedBotData,
    ParsedTradeFill,
    TechnicalIndicators,
    TradeMetrics,
    _compute_liquidation_features,
    auto_repair_coherence,
    build_bot_data_from_text,
    compute_indicators,
    compute_pnl_curve_excursions,
    compute_trade_metrics,
    extract_funding_fee_events_from_transactions,
    fetch_historical_klines,
    fetch_session_mark_klines,
    filter_trades_by_symbol_and_time,
    load_trade_history,
    load_transaction_history,
    parse_pnl_curve_from_text,
    parse_manual_ui_datetime_to_utc,
    parse_screenshot_text,
    parse_trade_fills_from_text,
    parse_user_text,
    prepare_entry_validation_row,
    search_candidate_match,
    text_fills_to_dataframe,
    validate_data_coherence,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Preserve legacy/public re-exports used by tests and compatibility scripts.
_COMPAT_REEXPORTS = (
    ParsedTradeFill,
    build_bot_data_from_text,
    auto_repair_coherence,
    fetch_session_mark_klines,
    search_candidate_match,
    text_fills_to_dataframe,
    TechnicalIndicators,
    _compute_liquidation_features,
    parse_pnl_curve_from_text,
    parse_screenshot_text,
    parse_trade_fills_from_text,
    parse_user_text,
)


MANUAL_INPUT_ARCHIVE_DIR = Path("data/manual_input")


def _persist_manual_input_text(
    text: str, symbol: str, strategy_id: Any, *, base_dir: Optional[Path] = None,
) -> Path:
    """Preserve each source revision; archival failure prevents publication."""
    return archive_text(text, symbol, strategy_id,
                        base_dir=project_path(base_dir or MANUAL_INPUT_ARCHIVE_DIR))


DEFAULT_WORKBOOK_COLUMNS: List[str] = [
    "strategy_id",
    "symbol",
    "strategy_type",
    "status",
    "start_time_utc",
    "end_time_utc",
    "duration_hours",
    "invested_margin_usdt",
    "leverage",
    "grids_count",
    "price_range_low",
    "price_range_high",
    "grid_spacing_pct",
    "total_profit_usdt",
    "pnl_pct",
    "realized_pnl_usdt",
    "unrealized_pnl_usdt",
    "funding_fee_usdt",
    "commission_usdt",
    "profit_factor",
    "maker_count",
    "taker_count",
    "total_trades",
    "executed_qty",
    "notional_completed",
    "holding_time_ok",
    "last_updated_utc",
    "adx_1h",
    "adx_15m",
    "adx_5m",
    "rsi_15m",
    "ema_slope_1h",
    "ema_crosses_5m",
    "vwap_crosses_5m",
    "range_size_pct",
    "bb_width",
    "trend_structure",
    "candidate_id",
    "mae",
    "mfe",
    "mae_pct_initial",
    "mfe_pct_initial",
    "liq_price_long",
    "liq_price_short",
    "dist_to_liq_long_pct",
    "dist_to_liq_short_pct",
    "liq_range_utilization",
    "liq_asymmetry",
    "parkinson_vol_ratio_4h_24h_pre",
    "variance_ratio_1m_15m_pre_2h",
    "funding_carry_expected_next_7h",
    "liquidity_stability_z_1h",
    "mode",
    "trigger_price",
    "range_prob",
    "trend_prob",
    "persistence_prob",
    "hmm_trained_at_utc",
    "hmm_artifact_version",
    "hmm_pipeline_version",
    "hmm_feature_semantics_version",
    "hmm_feature_source",
    "hmm_replay_scope",
    "hmm_feature_cutoff_utc",
    "feature_cutoff_utc",
    "hmm_calibration_status",
    "utility_score",
    "ev_score",
    "regime_conf",
    # Frozen historical HMM block: never rotated, used for validation and
    # permutation comparisons against the training lineage above.
    "hmm_validation_artifact_version",
    "hmm_validation_snapshot_json",
    # Preserved deployment-time lineage and pre-rotation outcome history.
    # These columns already exist in the canonical workbook; ingestion must not
    # reject or rewrite them when appending a newly finalized terminal bot.
    "prior_hmm_artifact_version",
    "prior_hmm_trained_at_utc",
    "prior_hmm_pipeline_version",
    "prior_hmm_feature_source",
    "prior_hmm_replay_scope",
    "prior_hmm_feature_cutoff_utc",
    "hmm_rebackfill_utc",
    "hmm_rebackfill_source",
    "prior_total_profit_usdt",
    "prior_pnl_pct",
    "prior_duration_hours",
    "prior_invested_margin_usdt",
    "prior_realized_pnl_usdt",
    "prior_unrealized_pnl_usdt",
    "prior_funding_fee_usdt",
]


@dataclass(frozen=True)
class MatchedProfitEvent:
    """A realized matched-profit event from the Binance manual export."""

    timestamp: datetime
    profit_usdt: float


def parse_matched_profit_events(text: str) -> List[MatchedProfitEvent]:
    """Extract realized matched-profit entries from the manual text dump."""
    sections = re.split(r"(?im)^\s*Time\s+Matched Profits\s*$", text)
    if len(sections) == 1:
        return []
    if len(sections) != 2:
        raise TerminalIngestionError("history_ambiguous", "multiple matched-profit history sections")
    text = re.split(r"(?im)^\s*(?:Grid Details|Transactions|Summary|Advanced)\s*$", sections[1], maxsplit=1)[0]
    pattern = re.compile(
        r"(?m)^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+([-+\d,.]+)\s*USDT\s*$",
        re.IGNORECASE,
    )

    events: List[MatchedProfitEvent] = []
    for timestamp_str, profit_str in pattern.findall(text):
        events.append(
            MatchedProfitEvent(
                timestamp=parse_manual_ui_datetime_to_utc(timestamp_str),
                profit_usdt=float(profit_str.replace(",", "")),
            )
        )
    return events


def _require_active_worksheet(workbook: Any) -> Any:
    return general_sheet(workbook)


def resolve_workbook_columns(output_path: Path, *, read_only: bool = False) -> List[str]:
    """Return the current workbook schema without mutating an existing file.

    Parameters
    ----------
    output_path
        Path to the workbook file.
    read_only
        Retained for API compatibility. Existing workbooks are never widened.
    """
    if not output_path.exists():
        return list(DEFAULT_WORKBOOK_COLUMNS)

    import openpyxl  # pyright: ignore[reportMissingModuleSource]

    workbook = openpyxl.load_workbook(output_path)
    try:
        worksheet = _require_active_worksheet(workbook)
        column_names = headers(worksheet)
    finally:
        workbook.close()

    header_set = set(column_names)
    if "strategy_id" not in header_set:
        raise TerminalIngestionError("workbook_schema", "missing strategy_id header")
    default_set = set(DEFAULT_WORKBOOK_COLUMNS)
    extras = [col for col in column_names if col not in default_set]

    if extras:
        raise ValueError(
            f"Workbook schema drift detected. Extra columns not in DEFAULT_WORKBOOK_COLUMNS: {extras}"
        )

    missing_defaults = [col for col in DEFAULT_WORKBOOK_COLUMNS if col not in header_set]
    if missing_defaults:
        logger.warning(
            "Workbook is missing %d default column(s); preserving existing schema: %s",
            len(missing_defaults),
            missing_defaults,
        )

    return column_names


def filter_row_to_schema(row: Dict[str, Any], columns: Sequence[str]) -> Dict[str, Any]:
    """Keep only workbook columns and preserve their order."""
    return {column: row.get(column) for column in columns}


def _expand_worksheet_tables_to_data(worksheet: Any) -> None:
    expand_tables(worksheet)


CANONICAL_TERMINAL_STATUSES: tuple[str, ...] = ("expired", "canceled")
_LEGACY_STATUS_ALIASES = {"cancelled": "canceled"}


def canonical_terminal_status(value: Any) -> str:
    """Classify one lifecycle token into the closed two-value vocabulary.

    "cancelled" is the legacy British spelling of the same class and is folded.
    "ended" is deliberately unmapped: the exchange prints "Ended on" for both
    expired and canceled bots, so classifying it would be a guess. Anything
    outside the vocabulary fails closed instead of being published.
    """
    if not isinstance(value, str) or not value.strip():
        raise TerminalIngestionError("status_missing", "terminal status is required")
    token = _LEGACY_STATUS_ALIASES.get(value.strip().lower(), value.strip().lower())
    if token not in CANONICAL_TERMINAL_STATUSES:
        raise TerminalIngestionError(
            "status_unclassified",
            f"status {value!r} is outside the closed vocabulary {CANONICAL_TERMINAL_STATUSES}",
        )
    return token


def _deduplicated_values_match(left: Any, right: Any) -> bool:
    """Compare scalar workbook values, treating all scalar missing values alike."""
    try:
        left_missing = bool(pd.isna(left))
        right_missing = bool(pd.isna(right))
    except (TypeError, ValueError):
        return bool(left == right)
    if left_missing or right_missing:
        return left_missing and right_missing
    return bool(left == right)


def deduplicate_rows_by_strategy_id(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collapse repeats by strategy_id; that field alone defines identity.

    Symbol, candidate_id and timestamps are attributes, never keys: two bots on
    the same symbol with different strategy IDs both survive. Repeats that
    disagree in any populated field raise rather than silently overwrite.
    """
    unique: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        key = strategy_key(row.get("strategy_id"))
        existing = unique.get(key)
        if existing is None:
            unique[key] = row
            continue
        conflicts = sorted(
            column for column in set(existing) | set(row)
            if column not in {"strategy_id", "last_updated_utc"}
            and not _deduplicated_values_match(existing.get(column), row.get(column))
        )
        if conflicts:
            raise TerminalIngestionError(
                "duplicate_conflict",
                f"strategy {key} repeats with conflicting {conflicts[:3]}",
            )
    return list(unique.values())


def append_rows_preserving_schema(output_path: Path, rows: Sequence[Dict[str, Any]],
                                  columns: Sequence[str]) -> List[bool]:
    """Deduplicate by strategy_id, then classify status, then publish in order."""
    flags: List[bool] = []
    for row in deduplicate_rows_by_strategy_id(rows):
        prepared = dict(filter_row_to_schema(row, columns))
        prepared["status"] = canonical_terminal_status(prepared.get("status"))
        flags.append(commit_workbook(output_path, prepared, columns))
    return flags


def append_row_preserving_schema(output_path: Path, row: Dict[str, Any], columns: Sequence[str]) -> bool:
    """Compatibility writer: atomic main-row publication, no independent curve write."""
    return append_rows_preserving_schema(output_path, [row], columns)[0]


_PNL_CURVE_SHEET = "PnL Curve Features"

_PNL_CURVE_SHEET_COLUMNS: List[str] = [
    "strategy_id",
    "symbol",
    "pnl_curve_fill_concentration",
    "pnl_curve_active_ratio",
    "pnl_curve_time_to_peak",
    "pnl_curve_flatline_pct",
    "pnl_curve_entropy",
    "pnl_curve_shape_class",
    "pnl_curve_points",
    "pnl_curve_raw_json",
]


def _append_pnl_curve_features(output_path: Path, strategy_id: Any, symbol: str, features: Any) -> None:
    """Independent auxiliary writes cannot prove they belong to a General row."""
    raise TerminalIngestionError("atomic_commit_required", "publish the General row and curve in one ingestion transaction")


def derive_profit_factor(profits: Sequence[float]) -> Optional[float]:
    """Compute profit factor from realized matched profits."""
    if len(profits) == 0 or not all(np.isfinite(profit) for profit in profits):
        return None
    non_zero = [profit for profit in profits if abs(profit) > 0]

    gross_profits = sum(profit for profit in non_zero if profit > 0)
    gross_losses = abs(sum(profit for profit in non_zero if profit < 0))
    if gross_losses > 0:
        return min(gross_profits / gross_losses, 999.99)
    if gross_profits > 0:
        return 999.99
    return 0.0


def enrich_trade_metrics_from_manual_sections(
    trade_metrics: TradeMetrics,
    matched_profit_events: Sequence[MatchedProfitEvent],
    bot_data: ExtractedBotData,
) -> TradeMetrics:
    """Backfill realized-trade metrics from the manual matched-profit section."""
    if not matched_profit_events:
        return trade_metrics

    profits = [event.profit_usdt for event in matched_profit_events]
    if not all(np.isfinite(profit) for profit in profits):
        raise TerminalIngestionError("numeric_invalid", "matched profits must be finite")
    profit_factor = derive_profit_factor(profits)
    gross_pnl = float(sum(profits))
    non_zero_count = len([profit for profit in profits if abs(profit) > 0])

    if trade_metrics.profit_factor is None and profit_factor is not None:
        trade_metrics.profit_factor = profit_factor
    if trade_metrics.gross_pnl is None:
        trade_metrics.gross_pnl = gross_pnl
    if trade_metrics.win_rate is None and non_zero_count > 0:
        winning = len([profit for profit in profits if profit > 0])
        trade_metrics.win_rate = (winning / non_zero_count) * 100


    return trade_metrics


def apply_pnl_curve_fallback(
    bot_data: ExtractedBotData,
    trade_metrics: TradeMetrics,
    pnl_curve: Sequence[float],
) -> TradeMetrics:
    """Use the user-provided PnL curve when MTM mark-price data is weak."""
    if len(pnl_curve) < 2:
        return trade_metrics

    curve_mae, curve_mfe = compute_pnl_curve_excursions(list(pnl_curve))
    mtm_unreliable = not trade_metrics.mtm_used_mark_prices

    if not all(np.isfinite(value) for value in pnl_curve):
        raise TerminalIngestionError("curve_invalid", "PnL curve must contain finite observations")
    if mtm_unreliable or trade_metrics.mae is None:
        trade_metrics.mae = curve_mae
    if mtm_unreliable or trade_metrics.mfe is None:
        trade_metrics.mfe = curve_mfe
    margin = bot_data.invested_margin_usdt
    if margin is not None and np.isfinite(margin) and margin > 0:
        trade_metrics.mae_pct_initial = None if trade_metrics.mae is None else trade_metrics.mae / margin * 100
        trade_metrics.mfe_pct_initial = None if trade_metrics.mfe is None else trade_metrics.mfe / margin * 100
    else:
        trade_metrics.mae_pct_initial = trade_metrics.mfe_pct_initial = None

    return trade_metrics


def validate_required_fields(bot_data: ExtractedBotData) -> None:
    validate_terminal_bot(bot_data)


def get_required_market_window(bot_data: ExtractedBotData) -> tuple[str, datetime, datetime]:
    """Return the validated market window as non-optional locals."""
    symbol = bot_data.symbol
    start_time_utc = bot_data.start_time_utc
    end_time_utc = bot_data.end_time_utc

    if not symbol or start_time_utc is None or end_time_utc is None:
        raise ValueError("Missing required market window fields after validation.")

    return symbol, start_time_utc, end_time_utc


def _curve_row(strategy_id: Any, symbol: str, curve: Sequence[float]) -> Optional[Dict[str, Any]]:
    if not curve:
        return None
    features = extract_pnl_curve_features(curve)
    if features is None:
        return None
    return {"strategy_id": strategy_id, "symbol": symbol, **features.to_dict()}


def _explicit_curve(text: str, curve: Sequence[float]) -> List[float]:
    # Raw DOM chart axes have no point identity. Only explicitly numbered manual
    # observations are accepted here; Live histories use their native validator.
    section = re.split(r"(?im)^\s*PnL Curve\s*:\s*$", text, maxsplit=1)
    if len(section) != 2:
        return []
    if re.search(r"(?m)^\s*\d+[.):]\s+[-+]?\d", section[1]) is None:
        return []
    return list(curve)


def review_terminal_capture(capture_path: Path, existing: Dict[str, Any], *,
                            curve_existing: Optional[Dict[str, Any]] = None,
                            live_root: Optional[Path] = None) -> ExtractionResult:
    """Read-only field review; neither duplicates nor rounding certify a row.

    Existing observed fields are compared together, before the append-only
    duplicate path could stop at its first conflict. Live curves remain separate
    diagnostic evidence until an explicit reconciliation transaction selects them.
    """
    capture = load_captured_terminal_report(project_path(capture_path))
    text = capture.text
    symbol, sid, status = terminal_identity(text)
    parsed, exact, tokens = parse_user_text(text), exact_report_fields(text), financial_tokens(text)
    names = {field.name for field in fields(ExtractedBotData)}
    bot = ExtractedBotData(**{key:value for key,value in parsed.items() if key in names})
    bot.symbol, bot.strategy_id, bot.status = symbol, int(sid), canonical_terminal_status(status)
    bot.start_time_utc, bot.end_time_utc = exact.get("start_time_utc"), exact.get("end_time_utc")
    for key in ("grids_count", "leverage", "total_trades", "mode"):
        if key in exact:
            setattr(bot, key, exact[key])
    if "price_range" in exact:
        bot.price_range_low, bot.price_range_high = exact["price_range"]
    for key in ("invested_margin_usdt", "total_profit_usdt", "pnl_pct", "realized_pnl_usdt", "unrealized_pnl_usdt", "funding_fee_usdt"):
        setattr(bot, key, float(tokens[key]) if key in tokens else None)
    if bot.start_time_utc is not None and bot.end_time_utc is not None:
        bot.duration_hours = (bot.end_time_utc-bot.start_time_utc).total_seconds()/3600
    result = ExtractionResult(disposition="reconciliation_review", sources={"capture":capture.source},
                              reported={"financial_tokens":tokens, "matched_trades":exact.get("matched_trades"),
                                        "matched_trades_basis":"reported_matched_grid_trades",
                                        "displayed_duration_hours":parsed.get("duration_hours")})
    try:
        validate_required_fields(bot)
        validate_reported_arithmetic(tokens)
        bot.compute_derived_fields()
    except TerminalIngestionError as exc:
        result.issues.append(exc.issue)
    observed = {key:getattr(bot,key) for key in (
        "strategy_id","symbol","status","start_time_utc","end_time_utc","duration_hours",
        "invested_margin_usdt","total_profit_usdt","pnl_pct","realized_pnl_usdt","unrealized_pnl_usdt",
        "funding_fee_usdt","mode","price_range_low","price_range_high","grids_count","leverage","total_trades",
        "grid_spacing_pct")}
    result.row = observed
    result.comparisons = compare_terminal_values(existing,observed,tokens,
                            calculation_precision={"duration_hours":2,"grid_spacing_pct":4})
    for comparison in result.comparisons:
        comparison["source_key"] = "capture"
        comparison["source_sha256"] = capture.source["sha256"]
        comparison["captured_at_utc"] = capture.source["captured_at_utc"]
        comparison["measurement_basis"] = ("elapsed_seconds_from_explicit_lifetime" if comparison["field"]=="duration_hours"
                                            else "derived_geometry_existing_grid_convention" if comparison["field"]=="grid_spacing_pct"
                                            else "terminal_reported_ui_field")
    result.issues.extend(ValidationIssue("historical_conflict", "captured value differs from the historical value", item["field"])
                         for item in result.comparisons if item["classification"]=="conflict")
    result.enrichment["canonical_missing_fields"] = [key for key,value in existing.items() if value is None or value==""]
    result.enrichment["unobserved_fields"] = [key for key in existing if observed.get(key) is None]
    if (live_root is not None and bot.start_time_utc is not None and bot.end_time_utc is not None
            and bot.start_time_utc <= bot.end_time_utc <= datetime.now(timezone.utc)):
        from neutralgrid.live.decision.pnl_history import PnlHistoryError

        try:
            curve, refs = live_pnl_curve(bot, project_path(live_root), now=datetime.now(timezone.utc))
            curve_row = _curve_row(sid,symbol,curve)
            result.sources["sampled_pnl"] = refs
            result.enrichment["sampled_pnl"] = {
                "measurement_basis":"sampled_reported_ui_pnl", "training_eligible":False,
                "values":curve, "calculated_features":curve_row,
                "canonical_comparisons":compare_terminal_values(curve_existing or {},curve_row or {},{}),
            }
        except TerminalIngestionError as exc:
            result.issues.append(exc.issue)
        except (PnlHistoryError, OSError, ValueError) as exc:
            result.issues.append(ValidationIssue("live_evidence_invalid", str(exc)))
    if result.issues:
        result.disposition = "quarantined"
    verify_source_tree(result.sources)
    return result


async def reconcile_terminal_capture(capture_path: Path, *, output_path: Path,
                                     dry_run: bool = True,
                                     allow_sampled_pnl: bool = False) -> ExtractionResult:
    """Explicitly fill evidenced blanks in an existing exact terminal record.

    This path cannot overwrite observations, repair historical source conflicts,
    or refresh HMM/Meta Features. Sampled Live PnL requires an explicit selection;
    it may fill an empty curve or accompany an identical existing raw series.
    """
    import openpyxl
    from neutralgrid.data.terminal_workbook import _rows
    from neutralgrid.data.terminal_reconciliation_commit import RECONCILABLE_GENERAL, commit_missing_cells

    output_path, capture_path = project_path(output_path), project_path(capture_path)
    capture = load_captured_terminal_report(capture_path)
    sid = capture.source["strategy_id"]
    source: Optional[Path] = None
    archived_capture: Optional[Path] = None
    if not dry_run:
        source = _persist_manual_input_text(capture.text,capture.source["symbol"],sid)
        captured_bytes = capture_path.read_bytes()
        if hashlib.sha256(captured_bytes).hexdigest()!=capture.source["sha256"]:
            raise TerminalIngestionError("capture_changed", "capture changed before reconciliation archival")
        archived_capture = source.parent/f"capture_{capture.source['sha256']}.json"
        immutable_bytes(archived_capture,captured_bytes)
    before = digest_file(output_path)
    workbook = openpyxl.load_workbook(output_path)
    try:
        existing = _rows(general_sheet(workbook)).get(sid)
        if existing is None:
            raise TerminalIngestionError("reconciliation_identity", "bot is absent; use ordinary terminal ingestion")
        curve_existing = _rows(workbook["PnL Curve Features"]).get(sid) if "PnL Curve Features" in workbook else None
        curve_columns = headers(workbook["PnL Curve Features"]) if "PnL Curve Features" in workbook else []
    finally:
        workbook.close()
    result = review_terminal_capture(capture_path,existing,curve_existing=curve_existing,
                                     live_root=Path("Live") if allow_sampled_pnl else None)
    if result.sources["capture"]["sha256"] != capture.source["sha256"]:
        raise TerminalIngestionError("capture_changed", "capture changed during reconciliation preparation")
    if archived_capture is not None:
        result.sources["capture"]["archived_path"] = str(archived_capture.resolve())
        result.sources["capture"]["archived_source"] = {"path":str(archived_capture.resolve()),"sha256":capture.source["sha256"]}
    if result.issues:
        if source is not None:
            archive_receipt(source,result)
        raise TerminalIngestionError("reconciliation_conflict", "; ".join(f"{i.field or i.code}: {i.message}" for i in result.issues),
                                     receipt_path=result.receipt_path)
    proposed = dict(result.row)
    bot = ExtractedBotData(**{key:value for key,value in result.row.items()
                              if key in {field.name for field in fields(ExtractedBotData)}})
    market_bytes: bytes | None = None
    indicator_fields = {field.name for field in fields(TechnicalIndicators)} & set(RECONCILABLE_GENERAL)
    profile_fields = {"liquidity_stability_z_1h","parkinson_vol_ratio_4h_24h_pre","variance_ratio_1m_15m_pre_2h"}
    entry_fields = indicator_fields | profile_fields
    if any(key in existing and existing[key] is None for key in entry_fields):
        symbol,start,_ = get_required_market_window(bot)
        client = BinanceClient()
        try:
            klines = await fetch_historical_klines(client,symbol,start)
            indicators = compute_indicators(klines,bot)
            enriched = prepare_entry_validation_row(bot,indicators,TradeMetrics())
            proposed.update({key:enriched.get(key) for key in indicator_fields})
            try:
                profile = compute_profile_feature_block(klines_15m=klines.get("15m",pd.DataFrame()),
                            klines_1m=klines.get("1m",pd.DataFrame()),funding_carry_expected_next_7h=None)
                proposed.update({key:profile.get(key) for key in profile_fields})
            except (ValueError,KeyError,TypeError,ArithmeticError) as exc:
                result.enrichment["profile_unavailable"] = str(exc)
            for key in entry_fields:
                value = proposed.get(key)
                if isinstance(value,(float,np.floating)) and not np.isfinite(value):
                    proposed[key] = None
            market_bytes = json_bytes({"symbol":symbol,"cutoff_utc":start,
                                       "candles":{tf:frame.to_dict("records") for tf,frame in klines.items()}})
            result.sources["entry_candles"] = {"sha256":hashlib.sha256(market_bytes).hexdigest(),
                                               "cutoff_utc":start,"measurement_basis":"fully_closed_pre_entry_ohlcv"}
            result.enrichment["candles"] = {tf:{"rows":len(frame),"unavailable_reason":frame.attrs.get("unavailable_reason")}
                                             for tf,frame in klines.items()}
        finally:
            try:
                await client.close()
            except Exception as exc:
                raise TerminalIngestionError("client_cleanup", "exchange client cleanup failed; reconciliation not published") from exc
    updates: Dict[str,Dict[str,Any]] = {}
    sampled = result.enrichment.get("sampled_pnl",{})
    sampled_row = sampled.get("calculated_features")
    if allow_sampled_pnl and sampled_row is not None:
        fields_for_curve = {key:value for key,value in sampled_row.items() if key.startswith("pnl_curve_")}
        empty_curve = curve_existing is None or all(curve_existing.get(key) in (None,"") for key in fields_for_curve)
        identical_curve = curve_existing is not None and all(
            item["classification"]=="equal" for item in compare_terminal_values(curve_existing,fields_for_curve,{})
        )
        if empty_curve and curve_columns:
            updates["PnL Curve Features"] = {key:value for key,value in fields_for_curve.items() if key in curve_columns}
        exact_margin = any(item["field"]=="invested_margin_usdt" and item["classification"] in {"equal","missing_canonical"}
                           for item in result.comparisons)
        if ((empty_curve and curve_columns) or identical_curve) and exact_margin:
            metrics = apply_pnl_curve_fallback(bot,TradeMetrics(),sampled["values"])
            excursions = {key:getattr(metrics,key) for key in ("mae","mfe","mae_pct_initial","mfe_pct_initial")}
            excursion_comparisons = compare_terminal_values(existing,excursions,{})
            result.enrichment["excursion_comparisons"] = excursion_comparisons
            if any(item["classification"]=="conflict" for item in excursion_comparisons):
                result.enrichment["excursion_reconciliation"] = "historical_excursion_differs; preserved_without_merging"
            else:
                proposed.update(excursions)
                result.enrichment["excursion_basis"] = "sampled_reported_ui_pnl_not_continuous_equity"
        else:
            result.enrichment["curve_reconciliation"] = "existing_series_differs_or_margin_not_exact_or_schema_absent; preserved_without_merging"
    general_updates = missing_field_updates(existing,proposed,set(RECONCILABLE_GENERAL))
    if general_updates:
        updates["General"] = general_updates
    reported_basis = {item["field"]:item["measurement_basis"] for item in result.comparisons}
    result.enrichment["update_evidence"] = {
        sheet:{key:{"source_keys":["sampled_pnl","capture"] if key.startswith("pnl_curve_") or key in {"mae","mfe","mae_pct_initial","mfe_pct_initial"}
                                    else ["entry_candles","capture"] if key in entry_fields
                                    else ["capture"],
                    "measurement_basis":"sampled_reported_ui_pnl" if key.startswith("pnl_curve_") or key in {"mae","mfe","mae_pct_initial","mfe_pct_initial"}
                                         else "fully_closed_pre_entry_ohlcv" if key in entry_fields else reported_basis.get(key,"terminal_reported_ui_field")}
               for key in values} for sheet,values in updates.items()}
    result.enrichment["reconciliation_updates"] = updates
    result.enrichment["historical_workbook_sha256"] = before
    result.enrichment["training_requirements"] = "existing candidate, lineage, completeness and governed-pool gates still apply"
    result.row = {**existing,**general_updates}
    missing_reasons = {}
    for key,value in result.row.items():
        if value is not None and value!="":
            continue
        if key in entry_fields:
            reason = "entry_calculation_prerequisites_not_met; see candle counts and availability"
        elif key.startswith("hmm_") or key in {"range_prob","trend_prob","persistence_prob","regime_conf"}:
            reason = "requires_established_backfill_and_keyed_meta_merge"
        elif key=="candidate_id":
            reason = "requires_exact_deployment_linkage"
        elif key in {"mae","mfe","mae_pct_initial","mfe_pct_initial"}:
            reason = "no_selected_compatible_pnl_series_and_exact_margin"
        elif key in {"profit_factor","maker_count","taker_count","total_trades","executed_qty","notional_completed","commission_usdt"}:
            reason = "requires_complete_owned_execution_history"
        elif key=="funding_carry_expected_next_7h":
            reason = "requires_entry_available_funding_forecast_receipt"
        else:
            reason = "not_supported_by_selected_sources"
        missing_reasons[key] = reason
    result.enrichment["remaining_missing_fields"] = missing_reasons
    result.disposition = "reconciliation_prepared" if updates else "no_supported_updates"
    verify_source_tree(result.sources)
    if digest_file(output_path)!=before:
        raise TerminalIngestionError("workbook_changed", "workbook changed during reconciliation preparation")
    if dry_run:
        return result
    assert source is not None and archived_capture is not None
    if market_bytes is not None:
        market_path = source.parent/f"entry_candles_{result.sources['entry_candles']['sha256']}.json"
        immutable_bytes(market_path,market_bytes)
        result.sources["entry_candles"]["path"] = str(market_path.resolve())
    receipt_data = json_bytes({**result.receipt(),"strategy_id":sid,"symbol":capture.source["symbol"],
                              "workbook_sha256":before,"updates":updates})
    receipt = source.parent/f"reconciliation_{hashlib.sha256(receipt_data).hexdigest()}.json"
    immutable_bytes(receipt,receipt_data)
    result.receipt_path = receipt
    if not updates:
        return result
    try:
        changed = commit_missing_cells(output_path,sid,before,updates,receipt=receipt)
    except OSError as exc:
        raise TerminalIngestionError("reconciliation_io", "reconciliation I/O failed; check its audit marker before retrying",
                                     receipt_path=receipt) from exc
    result.disposition = "reconciled_terminal" if changed else "duplicate"
    return result


async def process_manual_text_result(
    text: str, *, output_path: Path = Path("data/new_expired_bots.xlsx"),
    trade_csv: Optional[Path] = None, txn_csv: Optional[Path] = None,
    results_dir: Optional[Path] = Path("results"), verify: bool = True,
    allow_unresolved_coherence: bool = False, dry_run: bool = False,
    funding_observation: Optional[Path] = None,
    funding_max_age_seconds: Optional[float] = None,
    capture_path: Optional[Path] = None,
) -> ExtractionResult:
    """Validate terminal evidence, enrich optionally, and publish atomically."""
    if (funding_observation is None) != (funding_max_age_seconds is None):
        raise TerminalIngestionError("funding_arguments", "Supply both funding observation and explicit maximum age")
    capture = load_captured_terminal_report(project_path(capture_path)) if capture_path is not None else None
    if capture is not None and capture.text != text:
        raise TerminalIngestionError("capture_conflict", "supplied text differs from the bound native capture")
    symbol, sid, status = terminal_identity(text)
    output_path = project_path(output_path)
    live_root = project_path(Path("Live"))
    result = ExtractionResult(sources={"manual": {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                               "measurement_basis": "terminal_reported_ui_pnl",
                                               "ingested_at_utc": datetime.now(timezone.utc)}})
    source: Optional[Path] = None
    try:
        capture_bytes: bytes = b""
        if capture is not None:
            result.sources["capture"] = capture.source
            capture_bytes = Path(capture.source["path"]).read_bytes()
            if hashlib.sha256(capture_bytes).hexdigest() != capture.source["sha256"]:
                raise TerminalIngestionError("capture_changed", "native capture changed after validation")
        if not dry_run:
            source = _persist_manual_input_text(text, symbol, sid)
            result.sources["manual"]["path"] = str(source.resolve())
            if capture is not None:
                archived_capture = source.parent / f"capture_{capture.source['sha256']}.json"
                immutable_bytes(archived_capture, capture_bytes)
                result.sources["capture"]["archived_path"] = str(archived_capture.resolve())
        if allow_unresolved_coherence:
            logger.warning("--allow-unresolved-coherence is deprecated; canonical admission cannot be bypassed")
        if output_path.suffix.lower() != ".xlsx":
            raise TerminalIngestionError("workbook_format", "terminal output must be .xlsx")
        columns = resolve_workbook_columns(output_path, read_only=True)
        for name in ("strategy_id", "symbol", "status", "start_time_utc", "end_time_utc",
                     "duration_hours", "invested_margin_usdt", "total_profit_usdt", "pnl_pct"):
            if name not in columns:
                raise TerminalIngestionError("workbook_schema", f"canonical output is missing required {name}")
        input_paths = {"trades": trade_csv, "transactions": txn_csv, "funding": funding_observation}
        for name, path in input_paths.items():
            if path is None:
                continue
            path = project_path(path)
            if not path.is_file():
                raise TerminalIngestionError("input_missing", f"supplied {name} file not found: {path}")
            data = path.read_bytes()
            result.sources[name] = {"path": str(path.resolve()), "sha256": hashlib.sha256(data).hexdigest()}
            if source is not None:
                archived = source.parent / f"{name}_{result.sources[name]['sha256']}{path.suffix}"
                immutable_bytes(archived, data)
                result.sources[name]["archived_path"] = str(archived)
            input_paths[name] = path
        # Override permissive legacy parsing with bounded financial fields and
        # genuine timestamps. Approximate duration-derived starts are not entry evidence.
        parsed = parse_user_text(text)
        exact_fields = exact_report_fields(text)
        accepted_fields = {field.name for field in fields(ExtractedBotData)}
        bot_data = ExtractedBotData(**{name: value for name, value in parsed.items() if name in accepted_fields})
        trade_fills = parse_trade_fills_from_text(text)
        raw_curve = parse_pnl_curve_from_text(text)
        bot_data.symbol, bot_data.strategy_id, bot_data.status = symbol, int(sid), canonical_terminal_status(status)
        bot_data.start_time_utc = exact_fields.get("start_time_utc")
        bot_data.end_time_utc = exact_fields.get("end_time_utc")
        for name in ("grids_count", "leverage", "total_trades", "mode"):
            if name in exact_fields:
                setattr(bot_data, name, exact_fields[name])
        if "price_range" in exact_fields:
            bot_data.price_range_low, bot_data.price_range_high = exact_fields["price_range"]
        tokens = financial_tokens(text)
        for name in ("invested_margin_usdt", "total_profit_usdt", "pnl_pct",
                     "realized_pnl_usdt", "unrealized_pnl_usdt", "funding_fee_usdt"):
            setattr(bot_data, name, float(tokens[name]) if name in tokens else None)
        result.reported = {"financial_tokens": tokens, "duration_hours": parsed.get("duration_hours"),
                           "matched_trades": exact_fields.get("matched_trades")}
        if "matched_trades" in exact_fields:
            result.sources["matched_trades"] = {**result.sources["manual"],
                                                "measurement_basis": "reported_matched_grid_trades"}
        required = ("start_time_utc", "end_time_utc", "invested_margin_usdt", "total_profit_usdt", "pnl_pct")
        if any(getattr(bot_data, name) is None for name in required):
            result.sources.update(discover_terminal_evidence(bot_data, live_root, now=datetime.now(timezone.utc)))
        if bot_data.start_time_utc is not None and bot_data.end_time_utc is not None:
            bot_data.duration_hours = (bot_data.end_time_utc - bot_data.start_time_utc).total_seconds() / 3600
        validate_required_fields(bot_data)
        validate_reported_arithmetic(tokens)
        bot_data.compute_derived_fields()
        symbol, start, end = get_required_market_window(bot_data)
        if verify:
            bot_data.display_verification()
        curve = _explicit_curve(text, raw_curve)
        if not curve:
            curve, refs = live_pnl_curve(bot_data, live_root, now=datetime.now(timezone.utc))
            if refs:
                result.sources["pnl_curve"] = refs
        result.enrichment["excursion_basis"] = "sampled_ui_curve_not_continuous_equity" if curve else "unavailable"
        curve_row = _curve_row(bot_data.strategy_id, symbol, curve)
        # Compare observed outcome fields before API use; do not compare derived
        # features to historical values refreshed by another pipeline.
        observed = {name: getattr(bot_data, name) for name in (
            "strategy_id", "symbol", "status", "start_time_utc", "end_time_utc",
            "invested_margin_usdt", "total_profit_usdt", "pnl_pct",
            "realized_pnl_usdt", "unrealized_pnl_usdt", "funding_fee_usdt",
            "mode", "price_range_low", "price_range_high", "grids_count", "leverage", "total_trades")}
        for name, value in observed.items():
            if value is not None and name not in result.sources:
                result.sources[name] = dict(result.sources["manual"])
        existing = read_duplicate(output_path, observed, curve_row)
        linkage = project_path(Path("data/linkage/deploy_linkage_log.csv"))
        if linkage.exists():
            result.sources["deployment_ledger"] = {"path": str(linkage.resolve()), "sha256": digest_file(linkage)}
        candidate = exact_candidate(bot_data, linkage)
        result.enrichment["candidate_identity"] = "exact_deployment_ledger" if candidate else "unavailable"
        # results_dir remains a compatibility argument. Geometry-only matches
        # deliberately never populate the authoritative candidate_id.
        funding_value, funding_proof = None, None
        if input_paths["funding"] is not None and funding_max_age_seconds is not None:
            funding_value, funding_proof = replay_funding_observation(
                input_paths["funding"], symbol=symbol, cutoff=start,
                max_age_seconds=funding_max_age_seconds, strategy_id=sid)
            result.sources["funding_forecast"] = funding_proof
        facts = exact_private_facts(bot_data, live_root, now=datetime.now(timezone.utc)) if trade_csv or txn_csv else []
        if facts:
            result.sources["private_facts"] = [fact.model_dump(mode="json") for fact in facts]
        metrics = TradeMetrics()
        if input_paths["trades"] is not None:
            frame = load_trade_history(input_paths["trades"])
            if ("Symbol" not in frame or not {"Time(UTC)", "Time"}.intersection(frame.columns) or
                    not {"Order ID", "orderId", "order_id"}.intersection(frame.columns) or
                    not {"Trade ID", "id", "trade_id"}.intersection(frame.columns)):
                raise TerminalIngestionError("input_schema", "trade CSV requires Symbol, time, order ID and trade ID columns, even when empty")
            filtered = filter_trades_by_symbol_and_time(frame, symbol, start, end)
            owned = owned_trade_frame(filtered, bot_data, facts)
            partial = compute_trade_metrics(owned, investment_margin_usdt=bot_data.invested_margin_usdt)
            # The existing ledger explicitly leaves interval completeness
            # unproven. Observed subsets cannot populate lifetime metrics.
            result.enrichment["executions"] = {
                "basis": "owned_export_aggregates_only", "event_completeness": "unproven",
                "training_eligible": False, "observed_rows": len(owned),
                "observed_aggregates": asdict(partial)}
        elif trade_fills:
            # Manual UI fills lack native execution IDs and full-history coverage.
            # Keep them in the source; do not invent zero realized profit or maker status.
            result.enrichment["executions"] = "manual_fills_not_proven_complete"
        if input_paths["transactions"] is not None:
            transactions = load_transaction_history(input_paths["transactions"])
            if any(not names.intersection(transactions.columns) for names in (
                    {"Date(UTC)", "Time"}, {"Type", "type"}, {"Amount", "income"},
                    {"Symbol", "symbol"}, {"Transaction ID", "Transaction Id", "tranId", "transaction_id"})):
                raise TerminalIngestionError("input_schema", "funding CSV requires time, type, amount, symbol and native transaction ID columns, even when empty")
            events = extract_funding_fee_events_from_transactions(transactions, symbol, start, end)
            owned_income = [fact for fact in facts if fact.kind == "income" and
                            fact.fields["income_type"] == "FUNDING_FEE" and
                            start <= fact.occurred_at <= end]
            if events and not owned_income:
                raise TerminalIngestionError("ownership_missing", "funding CSV requires exact-bot income facts")
            if events:
                if any("transaction_id" not in event for event in events):
                    raise TerminalIngestionError("ownership_missing", "funding CSV requires native transaction IDs")
                expected = sorted((fact.fields["transaction_id"], int(fact.occurred_at.timestamp()*1000), float(fact.fields["amount"]))
                                  for fact in owned_income if fact.fields["asset"] == "USDT")
                actual = sorted(set((event["transaction_id"], event["time"], event["income"]) for event in events))
                if actual != expected:
                    raise TerminalIngestionError("funding_conflict", "CSV income does not match exact-bot facts")
                realized = sum(value for _, _, value in expected)
                result.enrichment["funding_settlements"] = {
                    "observed_usdt": realized, "event_completeness": "unproven",
                    "training_eligible": False}
        events = parse_matched_profit_events(text)
        if any(event.timestamp < start or event.timestamp > end for event in events):
            raise TerminalIngestionError("event_window", "matched-profit event lies outside bot lifetime")
        if exact_fields.get("matched_trades") is not None and len(events) > exact_fields["matched_trades"]:
            raise TerminalIngestionError("history_conflict", "matched-profit observations exceed the reported matched-trade count")
        # Histories lacking native IDs/coverage cannot establish complete PF.
        result.enrichment["matched_profit_history"] = "observed_partial" if events else "unavailable"
        metrics = apply_pnl_curve_fallback(bot_data, metrics, curve)
        warnings_found = validate_data_coherence(bot_data, metrics, None)
        unresolved = [message for message in warnings_found if not message.startswith(("PnL% mismatch", "Profit decomposition mismatch"))]
        if unresolved:
            raise TerminalIngestionError("coherence_unresolved", "Refusing to write unresolved coherence issues: " + "; ".join(unresolved))

        if existing is not None:
            # Explicit sources must still pass schema, ownership and conflict
            # checks on retries. A duplicate can never add auxiliary evidence.
            verify_source_tree(result.sources)
            result.row, result.disposition = existing, "duplicate"
            if source is not None:
                archive_receipt(source, result)
            return result

        client = BinanceClient()
        cleanup_error: Optional[Exception] = None
        try:
            klines = await fetch_historical_klines(client, symbol, start)
            market_bytes = json_bytes({"symbol": symbol, "cutoff_utc": start,
                                       "candles": {tf: frame.to_dict("records") for tf, frame in klines.items()}})
            market_hash = hashlib.sha256(market_bytes).hexdigest()
            result.sources["entry_candles"] = {"sha256": market_hash, "cutoff_utc": start,
                                                "measurement_basis": "fully_closed_pre_entry_ohlcv"}
            indicators = compute_indicators(klines, bot_data)
            row = prepare_entry_validation_row(bot_data, indicators, metrics, candidate)
            row["duration_hours"] = bot_data.duration_hours
            row["feature_cutoff_utc"] = start
            row["funding_carry_expected_next_7h"] = funding_value
            for tf, frame in klines.items():
                result.enrichment[f"candles_{tf}"] = {"rows": len(frame), "cutoff_utc": start,
                                                     "unavailable_reason": frame.attrs.get("unavailable_reason")}
                if tf in {"1h", "15m", "5m"} and len(frame) < 50:
                    result.enrichment[f"candles_{tf}"]["indicator_availability"] = "insufficient_history_for_existing_50_row_guard"
            profile: Dict[str, Any] = {}
            try:
                profile = compute_profile_feature_block(
                    klines_15m=klines.get("15m", pd.DataFrame()),
                    klines_1m=klines.get("1m", pd.DataFrame()),
                    funding_carry_expected_next_7h=funding_value)
                row.update({key: value for key, value in profile.items() if value is not None and np.isfinite(value)})
            except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
                result.enrichment["profile_unavailable"] = str(exc)
        finally:
            try:
                await client.close()
            except Exception as exc:
                cleanup_error = exc
                logger.warning("Client cleanup failed: %s", exc)
        if cleanup_error is not None:
            raise TerminalIngestionError("client_cleanup", "exchange client cleanup failed; workbook not published") from cleanup_error
        for key, value in list(row.items()):
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                row[key] = None
                result.enrichment[key] = "nonfinite_optional_value"
        result.row = filter_row_to_schema(row, columns)
        result.disposition = "validated_terminal"
        result.enrichment["hmm"] = "requires_established_backfill_and_keyed_meta_merge"
        # Every populated derived value points to its evidence bundle. The
        # bundle includes exact market rows rather than only API row counts.
        entry_fields = {field.name for field in fields(TechnicalIndicators)} | set(profile) | {"feature_cutoff_utc", "funding_carry_expected_next_7h"}
        for name, value in result.row.items():
            if value is not None and name not in result.sources:
                result.sources[name] = {
                    "measurement_basis": "entry_feature" if name in entry_fields else "outcome_or_configuration",
                    "manual_sha256": result.sources["manual"]["sha256"],
                    "entry_candles_sha256": market_hash,
                    "available_by_entry": name in entry_fields,
                    "feature_cutoff_utc": start if name in entry_fields else None,
                    "calculation": "prepare_entry_validation_row / compute_profile_feature_block; outcome excursions use declared sampled curve basis"}
        if dry_run:
            return result
        assert source is not None
        market_path = source.parent / f"entry_candles_{market_hash}.json"
        immutable_bytes(market_path, market_bytes)
        result.sources["entry_candles"]["path"] = str(market_path.resolve())
        # Verify every supplied file still matches the bytes used for this run.
        verify_source_tree(result.sources)
        receipt = archive_receipt(source, result)
        added = commit_workbook(output_path, result.row, columns, curve=curve_row,
                                curve_columns=_PNL_CURVE_SHEET_COLUMNS, receipt=receipt)
        result.disposition = "validated_terminal" if added else "duplicate"
        return result
    except Exception as exc:
        issue = exc.issue if isinstance(exc, TerminalIngestionError) else ValidationIssue("ingestion_failed", str(exc))
        result.issues.append(issue)
        result.disposition = "conflict" if "conflict" in issue.code else "quarantined"
        if source is not None:
            try:
                archive_receipt(source, result)
            except (OSError, ValueError, TypeError) as receipt_error:
                logger.error("Could not persist rejection receipt: %s; original rejection: %s", receipt_error, issue.message)
        raise TerminalIngestionError(issue.code, issue.message, receipt_path=result.receipt_path) from exc


async def process_manual_text(
    text: str, *, output_path: Path = Path("data/new_expired_bots.xlsx"),
    trade_csv: Optional[Path] = None, txn_csv: Optional[Path] = None,
    results_dir: Optional[Path] = Path("results"), verify: bool = True,
    allow_unresolved_coherence: bool = False, dry_run: bool = False,
    funding_observation: Optional[Path] = None, funding_max_age_seconds: Optional[float] = None,
    capture_path: Optional[Path] = None,
) -> Dict[str, Any]:
    result = await process_manual_text_result(
        text, output_path=output_path, trade_csv=trade_csv, txn_csv=txn_csv,
        results_dir=results_dir, verify=verify, allow_unresolved_coherence=allow_unresolved_coherence,
        dry_run=dry_run, funding_observation=funding_observation,
        funding_max_age_seconds=funding_max_age_seconds, capture_path=capture_path)
    return result.row


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Extract manual bot text into the current new_expired_bots.xlsx schema."
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text-file", type=Path, help="Path to text file with bot data")
    inputs.add_argument("--capture-json", type=Path, help="Saved Binance drawer text/links JSON; validates exact native strategy and lifetime")
    inputs.add_argument(
        "--text-input",
        action="store_true",
        help="Read bot data from stdin (paste, then Ctrl+Z Enter / Ctrl+D)",
    )
    parser.add_argument("--trade-csv", type=Path, help="Optional trade-history CSV")
    parser.add_argument("--txn-csv", type=Path, help="Optional transaction-history CSV")
    parser.add_argument("--funding-observation", type=Path, help="Original premium-index receipt; never a settlement-history file")
    parser.add_argument("--funding-max-age-seconds", type=float, help="Explicit maximum exchange-observation age at bot entry; required with --funding-observation")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/new_expired_bots.xlsx"),
        help="Workbook to append without changing its columns",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Compatibility argument; geometry files do not assign authoritative candidate identity",
    )
    parser.add_argument("--no-verify", action="store_true", help="Skip console verification output")
    parser.add_argument("--reconcile-missing", action="store_true", help="With --capture-json, explicitly fill source-supported blanks in an existing bot; preserve populated cells")
    parser.add_argument("--allow-sampled-pnl", action="store_true", help="With --reconcile-missing, select verified sampled Live PnL for empty curve diagnostics; not a continuous MTM history")
    parser.add_argument(
        "--allow-unresolved-coherence",
        action="store_true",
        help="Deprecated: unresolved evidence is quarantined; cannot bypass canonical admission",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and validate the row without writing to Excel",
    )
    return parser.parse_args()


def load_text_from_args(args: argparse.Namespace) -> str:
    """Resolve manual text from the selected CLI input."""
    if getattr(args, "capture_json", None) is not None:
        return load_captured_terminal_report(project_path(args.capture_json)).text
    if args.text_file:
        path = project_path(args.text_file)
        if not path.is_file():
            raise FileNotFoundError(f"Text file not found: {path}")
        return path.read_text(encoding="utf-8")

    if args.text_input:
        print("Paste bot data below, then press Ctrl+Z Enter (Windows) or Ctrl+D (Unix):")
        return sys.stdin.read()

    raise ValueError("Provide one of: --text-file or --text-input")


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    try:
        if args.allow_sampled_pnl and not args.reconcile_missing:
            raise TerminalIngestionError("reconciliation_arguments", "--allow-sampled-pnl requires --reconcile-missing")
        if args.reconcile_missing:
            if args.capture_json is None or any(value is not None for value in (args.trade_csv,args.txn_csv,args.funding_observation,args.funding_max_age_seconds)) or args.allow_unresolved_coherence:
                raise TerminalIngestionError("reconciliation_arguments", "reconciliation requires --capture-json; CSV/coherence/funding overrides are not accepted")
            result = asyncio.run(reconcile_terminal_capture(args.capture_json,output_path=args.output,
                                 dry_run=args.dry_run,allow_sampled_pnl=args.allow_sampled_pnl))
            logger.info("Terminal reconciliation %s: strategy_id=%s output=%s receipt=%s",result.disposition,result.row.get("strategy_id"),project_path(args.output),result.receipt_path)
            return
        text = load_text_from_args(args)
        result = asyncio.run(
            process_manual_text_result(
                text,
                output_path=args.output,
                trade_csv=args.trade_csv,
                txn_csv=args.txn_csv,
                results_dir=args.results_dir,
                verify=not args.no_verify,
                allow_unresolved_coherence=args.allow_unresolved_coherence,
                dry_run=args.dry_run,
                funding_observation=args.funding_observation,
                funding_max_age_seconds=args.funding_max_age_seconds,
                capture_path=args.capture_json,
            )
        )
    except Exception as exc:
        logger.error("%s", exc)
        raise SystemExit(1) from exc

    logger.info(
        "Terminal ingestion %s%s: strategy_id=%s symbol=%s output=%s receipt=%s",
        result.disposition,
        " (dry run; no publication)" if args.dry_run else "",
        result.row.get("strategy_id"),
        result.row.get("symbol"),
        project_path(args.output),
        result.receipt_path,
    )


if __name__ == "__main__":
    main()
