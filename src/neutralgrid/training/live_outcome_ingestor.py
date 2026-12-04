"""
Live outcome ingestor — joins expired bot data with deploy linkage.

Reads ``new_expired_bots.xlsx`` (or CSV) and the deploy linkage log to
produce outcome records keyed by execution (``strategy_id``), with a
``candidate_id`` reference. Canonical General/Meta identities transport the
canonical feature vector and its HMM provenance. Legacy inputs without a
Meta Features sheet retain linkage and forensic matching; forensic matches
remain ineligible for the governed training pool.

The output is a DataFrame with:
- candidate_id (from linkage or forensic match)
- scan-time features (from the deployment_ready CSV)
- live outcome fields (pnl_pct, duration, trades, etc.)
- provenance metadata (source="live", match_method, etc.)

Usage::

    from neutralgrid.training.live_outcome_ingestor import LiveOutcomeIngestor

    ingestor = LiveOutcomeIngestor(
        expired_bots_path="data/new_expired_bots.xlsx",
        linkage_dir="data/linkage",
        scanner_results_dir="results",
    )
    outcomes_df = ingestor.ingest()
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
import pandas as pd

from neutralgrid.core.config import get_config
from neutralgrid.data.historical_ev_replay import is_historical_analytical_ev
from neutralgrid.data.terminal_bot_ingestion import strategy_key
from neutralgrid.models.meta_labeler import (
    ACTIVE_SNAPSHOT_META_FEATURES,
    normalize_inference_feature_dict,
)
from neutralgrid.training.fastwin_labels import (
    TERMINAL_PNL_WITNESS_ERROR,
    TERMINAL_PNL_WITNESS_REFERENCE,
    _unique_json_object,
    validate_terminal_pnl_witness_reference,
)

logger = logging.getLogger(__name__)

_FILENAME_TS_RE = re.compile(r"(\d{8}_\d{6})")
_CANONICAL_CANDIDATE_RE = re.compile(r"([^_]+)_(\d{8}_\d{6})(?:_[0-9a-fA-F]{8})?")
_CANONICAL_TRANSPORT_FIELDS = tuple(dict.fromkeys([
    *ACTIVE_SNAPSHOT_META_FEATURES,
    "range_prob", "trend_prob", "persistence_prob", "survival_prob",
    "hmm_artifact_version", "hmm_trained_at_utc", "hmm_pipeline_version",
    "hmm_feature_semantics_version", "hmm_feature_source", "hmm_replay_scope",
    "hmm_feature_cutoff_utc", "feature_cutoff_utc", "hmm_calibration_status",
    "ev_contract_fingerprint",
]))
# The terminal extractor computes this pre-entry feature into General. Older
# canonical Meta sheets predate its promotion, so transport it only when both
# sheets prove the same causal feature cutoff.
_GENERAL_PRE_ENTRY_FEATURE_FIELDS = ("parkinson_vol_ratio_4h_24h_pre",)

# Fields to extract from scanner CSVs as scan-time features
_SCAN_FEATURE_FIELDS = [
    "score",
    "range_prob",
    "trend_prob",
    "hmm_range_prob",
    "hmm_trend_prob",
    "utility_score",
    "regime_utility",
    "survival_prob",
    "hurst_exponent",
    "ou_halflife",
    "profit_per_grid_pct",
    "num_grids",
    "range_size_pct",
    "adx_1h",
    "adx_15m",
    "adx_5m",
    "rsi_15m",
    "ema_slope_1h",
    "ema_crosses_5m",
    "vwap_crosses_5m",
    "bb_width",
    "atr_pct_15m",
    "parkinson_vol_ratio_4h_24h_pre",
    "funding_rate",
    "open_interest",
    "quote_volume_24h",
    "ev_score",
    "ev_horizon_pct",
    "ev_24h",  # legacy scanner CSV alias; retained for read compatibility
    "meta_prob",
    "meta_prob_source",
    "deployment_score",
    "scan_meta_prob",
    "winner_proba",
    "grid_lower",
    "grid_upper",
    "grid_spacing_pct",
    "leverage",
    "regime_conf",
    "micro_round_trip_cost_pct",
    "net_edge_pct",
    "capital_fraction",
    # Step 7: enriched/context fields for live→training parity
    "long_short_ratio",
    "funding_rate_zscore",
    "open_interest_change_pct",
    "bb_width_ratio_1h_15m",
    "tos_gcf",
    "hmm_tail_cvar_95",
    "persistence_prob",
]

# Live outcome fields from expired bots
_OUTCOME_FIELDS = [
    "strategy_id",
    "symbol",
    "pnl_pct",
    "total_profit_usdt",
    "realized_pnl_usdt",
    "unrealized_pnl_usdt",
    "commission_usdt",
    "funding_fee_usdt",
    "duration_hours",
    "reported_duration_hours",
    "max_holding_bars",
    "historical_lineage",
    "time_to_target_hours",
    "target_reached",
    "total_trades",
    "maker_count",
    "taker_count",
    "grids_count",
    "invested_margin_usdt",
    "leverage",
    "price_range_low",
    "price_range_high",
    "grid_spacing_pct",
    "profit_factor",
    "mae",
    "mfe",
    "mae_pct_initial",
    "mfe_pct_initial",
    "start_time_utc",
    "end_time_utc",
    "trend_structure",
    "liq_price_long",
    "liq_price_short",
    "dist_to_liq_long_pct",
    "dist_to_liq_short_pct",
    "liq_range_utilization",
    "liq_asymmetry",
    "trigger_price",
    "parkinson_vol_ratio_4h_24h_pre",
]


class LiveOutcomeIngestor:
    """Joins expired bot outcomes with scanner candidate data.

    Parameters
    ----------
    expired_bots_path : Path
        Path to ``new_expired_bots.xlsx`` or CSV with live bot results.
    linkage_dir : Path, optional
        Directory containing ``deploy_linkage_log.csv``.
    scanner_results_dir : Path, optional
        Directory containing ``deployment_ready_*.csv`` files.
    min_bot_date : str
        Only process bots with ``start_time_utc >= min_bot_date``.
    """

    def __init__(
        self,
        expired_bots_path: Path,
        linkage_dir: Optional[Path] = None,
        scanner_results_dir: Optional[Path] = None,
        min_bot_date: str = "2026-02-01",
        project_root: Optional[Path] = None,
    ) -> None:
        self._bots_path = Path(expired_bots_path)
        self._linkage_dir = Path(linkage_dir) if linkage_dir else Path("data/linkage")
        self._scanner_dir = Path(scanner_results_dir) if scanner_results_dir else Path("results")
        self._min_date = min_bot_date
        self._project_root = Path(project_root if project_root is not None else get_config().base_dir).absolute()
        self._linkage_conflict_strategy_ids: set[str] = set()

    def ingest(self) -> pd.DataFrame:
        """Run the full ingestion pipeline.

        Returns
        -------
        pd.DataFrame
            Outcome records with candidate_id, scan features, and live results.
        """
        workbook_sha_before = (
            hashlib.sha256(self._bots_path.read_bytes()).hexdigest()
            if self._bots_path.is_file() and self._bots_path.suffix.lower() in {".xlsx", ".xls"}
            else None
        )
        bots_df = self._load_bots()
        if bots_df.empty:
            logger.warning("No bots loaded — returning empty DataFrame")
            return pd.DataFrame()

        # Try linkage-based join first
        linkage_df = self._load_linkage()
        canonical, canonical_errors, canonical_sha = self._load_canonical_features(bots_df)
        if workbook_sha_before is not None:
            workbook_sha_after = hashlib.sha256(self._bots_path.read_bytes()).hexdigest()
            if workbook_sha_before != workbook_sha_after or (
                canonical_sha and canonical_sha != workbook_sha_before
            ):
                raise ValueError("Canonical workbook changed during identity/feature read")
        scanner_csvs = self._parse_scanner_csvs()

        rows: List[Dict[str, Any]] = []
        linked_count = 0
        canonical_count = 0
        forensic_count = 0
        unmatched_count = 0
        conflict_count = 0

        for _, bot in bots_df.iterrows():
            strategy_id = str(bot.get("strategy_id", ""))
            _symbol = str(bot["symbol"])

            canonical_row = canonical.get(strategy_id)
            if strategy_id in canonical_errors:
                candidate_id, scan_features = "", {}
                match_method = "canonical_conflict"
                conflict_count += 1
            elif strategy_id in self._linkage_conflict_strategy_ids:
                candidate_id = ""
                scan_features = {}
                match_method = "linkage_conflict"
                conflict_count += 1
            elif canonical_row is not None:
                candidate_id = str(canonical_row["candidate_id"])
                linked = linkage_df.loc[linkage_df["strategy_id"].astype(str).eq(strategy_id)] if not linkage_df.empty else pd.DataFrame()
                if not linked.empty and not bool(linked["candidate_id"].astype(str).eq(candidate_id).all()):
                    canonical_errors[strategy_id] = "canonical_ledger_candidate_disagreement"
                    candidate_id, scan_features = "", {}
                    match_method = "canonical_conflict"
                    conflict_count += 1
                    canonical_row = None
                else:
                    scan_features = {}
                    match_method = "linkage" if not linked.empty else "canonical_workbook"
                    linked_count += int(match_method == "linkage")
                    canonical_count += int(match_method == "canonical_workbook")
            else:
                # Method 1: Direct linkage (deploy_linkage_log.csv)
                candidate_id, scan_features = self._match_via_linkage(
                    strategy_id, linkage_df, scanner_csvs
                )
                if candidate_id is not None:
                    match_method = "linkage"
                    linked_count += 1
                else:
                    # Method 2: Forensic timestamp matching
                    candidate_id, scan_features = self._match_via_forensic(
                        bot, scanner_csvs
                    )
                    if candidate_id is not None:
                        match_method = "forensic"
                        forensic_count += 1
                    else:
                        match_method = "unmatched"
                        candidate_id = ""
                        scan_features = {}
                        unmatched_count += 1

            row = self._build_outcome_row(
                bot, candidate_id, scan_features, match_method
            )
            if canonical_row is not None and match_method in {"linkage", "canonical_workbook"}:
                # Carry values and lineage together, with no stale scanner fallback.
                row.update({field: canonical_row.get(field, np.nan) for field in _CANONICAL_TRANSPORT_FIELDS})
                general_pre_entry = canonical_row.get("_general_pre_entry_feature_fields", ())
                row["feature_binding_source"] = (
                    "canonical_meta_features+general_pre_entry"
                    if general_pre_entry
                    else "canonical_meta_features"
                )
                row["feature_binding_sha256"] = canonical_sha
            if strategy_id in canonical_errors:
                row["canonical_rejection_reason"] = canonical_errors[strategy_id]
            rows.append(row)

        logger.info(
            "Ingested %d bots: %d linkage, %d canonical, %d forensic, %d unmatched, %d identity conflicts",
            len(rows), linked_count, canonical_count, forensic_count, unmatched_count, conflict_count,
        )

        out = pd.DataFrame(rows)
        # Backward-compat schema stabilization: always expose known outcome fields.
        for field in _OUTCOME_FIELDS:
            if field not in out.columns:
                out[field] = np.nan

        # Schema 1 provenance: derive the same event-record contract the
        # backtest producer stamps, so real/live outcomes can join the same
        # training cohort as backtest rows. Fail closed without crashing: if any
        # row cannot prove the contract, the whole batch is left without a
        # schema version rather than claiming provenance it does not have.
        try:
            from neutralgrid.training.event_schema import (
                enrich_event_schema,
                validate_event_schema,
            )

            out = enrich_event_schema(out)
            try:
                validate_event_schema(out)
                logger.info(
                    "Schema-1 event records emitted for %d live outcome row(s)",
                    len(out),
                )
            except ValueError as exc:
                logger.warning(
                    "Live outcome rows do not satisfy Schema 1 (%s); "
                    "reverting the schema stamp so downstream fails closed rather "
                    "than over-claiming provenance",
                    exc,
                )
                out["event_schema_version"] = ""
        except Exception as exc:  # never let provenance enrichment crash ingestion
            logger.warning(
                "Schema-1 enrichment unavailable (%s); live rows keep legacy provenance",
                exc,
            )
        return out

    # ── Internal methods ─────────────────────────────────────────────────

    def _load_canonical_features(
        self, bots: pd.DataFrame,
    ) -> tuple[Dict[str, Dict[str, Any]], Dict[str, str], str]:
        """Bind the canonical General identity to Meta Features by strategy ID.

        Canonical workbook provenance is distinct from authenticated receipts.
        Conflicts cannot fall back to an older scanner vector. Legacy inputs
        without Meta Features keep their existing linkage behavior.
        """
        if self._bots_path.suffix.lower() not in {".xlsx", ".xls"}:
            return {}, {}, ""
        before = hashlib.sha256(self._bots_path.read_bytes()).hexdigest()
        with pd.ExcelFile(self._bots_path) as workbook:
            if "Meta Features" not in workbook.sheet_names:
                return {}, {}, ""
            meta = pd.read_excel(workbook, sheet_name="Meta Features")
        checksum = hashlib.sha256(self._bots_path.read_bytes()).hexdigest()
        if before != checksum:
            raise ValueError("Canonical workbook changed during feature read")
        required = {"strategy_id", "candidate_id", "symbol"}
        if not required.issubset(meta.columns) or not required.issubset(bots.columns):
            ids = cast(pd.Series, bots["strategy_id"]) if "strategy_id" in bots else pd.Series(dtype=str)
            return {}, {str(sid): "canonical_identity_schema_missing" for sid in ids}, checksum
        meta_ids = cast(pd.Series, meta["strategy_id"]).astype(str)
        bot_ids = cast(pd.Series, bots["strategy_id"]).astype(str)
        duplicates = set(meta_ids[meta_ids.duplicated(keep=False)]) | set(bot_ids[bot_ids.duplicated(keep=False)])
        meta = meta.assign(_strategy_key=meta_ids).set_index("_strategy_key")
        rows: Dict[str, Dict[str, Any]] = {}
        errors: Dict[str, str] = {}
        for _, bot in bots.iterrows():
            sid = str(bot["strategy_id"])
            value = bot["candidate_id"]
            cid = str(value).strip() if isinstance(value, str) else ""
            if sid in duplicates:
                errors[sid] = "duplicate_canonical_strategy_id"
                continue
            if sid in meta.index and is_historical_analytical_ev(
                cast(pd.Series, meta.loc[sid]).get("ev_contract_fingerprint")
            ):
                # A separately versioned analytical replay is auditable stored
                # arithmetic, not authority to mix predictor contracts. Check
                # before identity/fallback so a linkage cannot replace it with
                # a stale scanner vector. The terminal outcome is still kept.
                errors[sid] = "historical_analytical_ev_contract_not_active"
                continue
            if not cid:
                continue
            if sid not in meta.index:
                errors[sid] = "canonical_meta_strategy_missing"
                continue
            feature_row = cast(pd.Series, meta.loc[sid])
            if str(feature_row.get("candidate_id", "")).strip() != cid or str(feature_row.get("symbol", "")) != str(bot["symbol"]):
                errors[sid] = "canonical_candidate_or_symbol_disagreement"
                continue
            match = _CANONICAL_CANDIDATE_RE.fullmatch(cid)
            if match is None or match[1] != str(bot["symbol"]):
                errors[sid] = "invalid_canonical_candidate_id"
                continue
            scan = pd.to_datetime(match[2], format="%Y%m%d_%H%M%S", utc=True, errors="coerce")
            start = pd.to_datetime(cast(Any, bot.get("start_time_utc")), utc=True, errors="coerce")
            if pd.isna(scan) or pd.isna(start) or scan > start:
                errors[sid] = "canonical_candidate_after_bot_start"
                continue
            invalid_cutoff = False
            for field in ("feature_cutoff_utc", "hmm_feature_cutoff_utc"):
                value = feature_row.get(field)
                if value is None or pd.isna(value):
                    continue
                if not isinstance(value, (str, datetime, pd.Timestamp)):
                    invalid_cutoff = True
                    continue
                cutoff = pd.to_datetime(value, utc=True, errors="coerce")
                if pd.isna(cutoff) or cutoff > start:
                    invalid_cutoff = True
            if invalid_cutoff:
                errors[sid] = "canonical_feature_cutoff_invalid_or_future"
                continue
            canonical_row = cast(Dict[str, Any], feature_row.to_dict())
            general_pre_entry_fields: list[str] = []
            for field in _GENERAL_PRE_ENTRY_FEATURE_FIELDS:
                canonical_value = feature_row.get(field)
                if canonical_value is not None and not pd.isna(canonical_value):
                    continue
                numeric = cast(
                    pd.Series,
                    pd.to_numeric(pd.Series([bot.get(field)]), errors="coerce"),
                ).iloc[0]
                if pd.isna(numeric) or not np.isfinite(float(numeric)):
                    continue
                general_cutoff_value = bot.get("feature_cutoff_utc")
                canonical_cutoff_value = feature_row.get("feature_cutoff_utc")
                if not isinstance(general_cutoff_value, (str, datetime, pd.Timestamp)) or not isinstance(
                    canonical_cutoff_value, (str, datetime, pd.Timestamp)
                ):
                    errors[sid] = "canonical_general_feature_cutoff_mismatch"
                    break
                general_cutoff = pd.to_datetime(general_cutoff_value, utc=True, errors="coerce")
                canonical_cutoff = pd.to_datetime(canonical_cutoff_value, utc=True, errors="coerce")
                if (
                    pd.isna(general_cutoff)
                    or pd.isna(canonical_cutoff)
                    or general_cutoff != canonical_cutoff
                    or general_cutoff > start
                ):
                    errors[sid] = "canonical_general_feature_cutoff_mismatch"
                    break
                canonical_row[field] = float(numeric)
                general_pre_entry_fields.append(field)
            if sid in errors:
                continue
            canonical_row["_general_pre_entry_feature_fields"] = tuple(general_pre_entry_fields)
            rows[sid] = canonical_row
        return rows, errors, checksum

    def _load_bots(self) -> pd.DataFrame:
        """Load expired bots from Excel or CSV."""
        path = self._bots_path
        if not path.exists():
            logger.error("Expired bots file not found: %s", path)
            return pd.DataFrame()

        audit = pd.DataFrame()
        if path.suffix.lower() in (".xlsx", ".xls"):
            with pd.ExcelFile(path) as workbook:
                if "General" in workbook.sheet_names:
                    sheet = "General"
                elif len(workbook.sheet_names) == 1:
                    sheet = workbook.sheet_names[0]
                else:
                    raise ValueError("Multi-sheet expired-bot workbook requires General")
                df = pd.read_excel(workbook, sheet_name=sheet)
                if "Canonical Audit" in workbook.sheet_names:
                    audit = pd.read_excel(workbook, sheet_name="Canonical Audit")
            excel_serial = True
        else:
            df = pd.read_csv(path)
            excel_serial = False

        if "start_time_utc" in df.columns:
            df["start_time_utc"] = self._parse_utc_times(
                cast(pd.Series, df["start_time_utc"]), excel_serial=excel_serial
            )
        if "end_time_utc" in df.columns:
            df["end_time_utc"] = self._parse_utc_times(
                cast(pd.Series, df["end_time_utc"]), excel_serial=excel_serial
            )

        if {"start_time_utc", "end_time_utc"}.issubset(df.columns):
            start = cast(pd.Series, df["start_time_utc"])
            end = cast(pd.Series, df["end_time_utc"])
            invalid_window = start.isna() | end.isna() | (end < start)
            if bool(invalid_window.any()):
                examples = (
                    cast(pd.Series, df.loc[invalid_window, "strategy_id"]).astype(str).head(10).tolist()
                    if "strategy_id" in df.columns
                    else list(cast(pd.Index, df.loc[invalid_window].head(10).index))
                )
                logger.error(
                    "Excluded %d finalized bot row(s) with missing or impossible life windows "
                    "from %s; example strategy IDs: %s",
                    int(invalid_window.sum()), path, examples,
                )
                df = cast(pd.DataFrame, df.loc[~invalid_window].copy())

        # Filter by date only after invalid source windows have been reported.
        if self._min_date and "start_time_utc" in df.columns:
            cutoff = pd.Timestamp(self._min_date, tz="UTC")
            df = df[df["start_time_utc"] >= cutoff]

        # General/CSV values cannot impersonate a validated audit reference.
        df = cast(pd.DataFrame, df.drop(columns=[TERMINAL_PNL_WITNESS_REFERENCE, TERMINAL_PNL_WITNESS_ERROR], errors="ignore"))
        self._attach_terminal_pnl_witnesses(df, audit)
        logger.info("Loaded %d expired bots from %s", len(df), path.name)
        return cast(pd.DataFrame, df.reset_index(drop=True))

    def _attach_terminal_pnl_witnesses(self, bots: pd.DataFrame, audit: pd.DataFrame) -> None:
        """Transport only uniquely marked, source-verified outcome evidence."""
        if audit.empty or "metric" not in audit or "strategy_id" not in bots:
            return
        metrics = cast(pd.Series, audit["metric"]).astype(str)
        keys: list[str | None] = []
        for value in cast(pd.Series, bots["strategy_id"]):
            try:
                keys.append(strategy_key(value))
            except ValueError:
                keys.append(None)
        for position, (_, bot) in enumerate(bots.iterrows()):
            sid = keys[position]
            if sid is None:
                continue
            markers = audit.loc[metrics.eq(f"terminal_pnl_witness:{sid}")]
            if markers.empty:
                continue
            for column in (TERMINAL_PNL_WITNESS_REFERENCE, TERMINAL_PNL_WITNESS_ERROR):
                if column not in bots:
                    bots[column] = pd.Series(None, index=bots.index, dtype=object)
            index = bots.index[position]
            if len(markers) != 1:
                bots.at[index, TERMINAL_PNL_WITNESS_ERROR] = "terminal_pnl_witness_duplicate_marker"
                continue
            if keys.count(sid) != 1:
                bots.at[index, TERMINAL_PNL_WITNESS_ERROR] = "terminal_pnl_witness_duplicate_identity"
                continue
            try:
                raw = markers.iloc[0].get("value")
                if not isinstance(raw, str):
                    raise ValueError("terminal_pnl_witness_reference_invalid")
                try:
                    reference = json.loads(raw, object_pairs_hook=_unique_json_object)
                except (ValueError, RecursionError):
                    raise ValueError("terminal_pnl_witness_reference_invalid") from None
                if not isinstance(reference, dict) or set(reference) != {"schema", "receipt_path", "receipt_sha256"}:
                    raise ValueError("terminal_pnl_witness_reference_invalid")
                reference["project_root"] = str(self._project_root)
                validate_terminal_pnl_witness_reference(reference, expected_row=bot.to_dict())
            except ValueError as exc:
                bots.at[index, TERMINAL_PNL_WITNESS_ERROR] = str(exc)
                continue
            bots.at[index, TERMINAL_PNL_WITNESS_REFERENCE] = reference

    @staticmethod
    def _parse_utc_times(values: pd.Series, *, excel_serial: bool = False) -> pd.Series:
        """Parse ISO/datetime cells and Excel day serials without mixing epochs."""
        numeric = values.map(
            lambda value: isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
        )
        parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")
        if bool(numeric.any()):
            if not excel_serial:
                raise ValueError("numeric CSV timestamps have no declared epoch or unit")
            numeric_values = cast(pd.Series, pd.to_numeric(values.loc[numeric]))
            parsed.loc[numeric] = pd.to_datetime(
                numeric_values,
                unit="D", origin="1899-12-30", utc=True, errors="coerce",
            )
        if bool((~numeric).any()):
            parsed.loc[~numeric] = pd.to_datetime(
                values.loc[~numeric], utc=True, errors="coerce", format="mixed"
            )
        return parsed

    def _load_linkage(self) -> pd.DataFrame:
        """Load deploy linkage log if it exists."""
        self._linkage_conflict_strategy_ids.clear()
        path = self._linkage_dir / "deploy_linkage_log.csv"
        if not path.exists():
            logger.info("No deploy linkage file found at %s", path)
            return pd.DataFrame()

        df = pd.read_csv(path)
        required = {"strategy_id", "candidate_id"}
        if not required.issubset(df.columns):
            logger.error(
                "Deploy linkage file is missing required columns %s: %s",
                sorted(required - set(df.columns)),
                path,
            )
            return pd.DataFrame()

        strategy = cast(pd.Series, df["strategy_id"]).fillna("").astype(str).str.strip()
        candidate = cast(pd.Series, df["candidate_id"]).fillna("").astype(str).str.strip()
        notes = (
            cast(pd.Series, df["notes"]).fillna("").astype(str).str.lower()
            if "notes" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        basis = (
            cast(pd.Series, df["linkage_basis"]).fillna("").astype(str).str.lower()
            if "linkage_basis" in df.columns
            else pd.Series("", index=df.index, dtype="string")
        )
        forensic_mask = notes.str.contains("match_method=geometry", regex=False) | basis.str.startswith(
            "forensic"
        )
        invalid_identity = (
            strategy.eq("")
            | strategy.str.lower().isin({"nan", "none", "null"})
            | candidate.eq("")
            | candidate.str.lower().isin({"nan", "none", "null"})
        )
        direct = cast(pd.DataFrame, df.loc[~forensic_mask & ~invalid_identity].copy())
        if direct.empty:
            logger.warning(
                "Loaded %d linkage records from %s, but none are direct identity links",
                len(df),
                path.name,
            )
            return direct

        direct_strategy = cast(pd.Series, direct["strategy_id"]).astype(str).str.strip()
        direct_candidate = cast(pd.Series, direct["candidate_id"]).astype(str).str.strip()
        pairs = pd.DataFrame(
            {"strategy_id": direct_strategy, "candidate_id": direct_candidate},
            index=direct.index,
        )
        candidate_counts = pairs.groupby("strategy_id")["candidate_id"].nunique()
        self._linkage_conflict_strategy_ids = set(
            candidate_counts.loc[candidate_counts > 1].index.astype(str)
        )
        if self._linkage_conflict_strategy_ids:
            direct = cast(
                pd.DataFrame,
                direct.loc[~direct_strategy.isin(self._linkage_conflict_strategy_ids)].copy(),
            )
            logger.error(
                "Rejected direct linkage for %d strategy_id conflict(s): %s",
                len(self._linkage_conflict_strategy_ids),
                sorted(self._linkage_conflict_strategy_ids),
            )

        logger.info(
            "Loaded %d governed direct linkage records from %s "
            "(excluded forensic=%d, invalid_identity=%d)",
            len(direct),
            path.name,
            int(forensic_mask.sum()),
            int(invalid_identity.sum()),
        )
        return direct

    def _parse_scanner_csvs(self) -> List[Tuple[datetime, Path]]:
        """Parse all deployment_ready CSVs with their timestamps."""
        pattern = re.compile(r"deployment_ready_(\d{8}_\d{6})\.csv$")
        entries: List[Tuple[datetime, Path]] = []

        if not self._scanner_dir.exists():
            logger.warning("Scanner results dir not found: %s", self._scanner_dir)
            return entries

        for f in sorted(self._scanner_dir.rglob("deployment_ready_*.csv")):
            m = pattern.search(f.name)
            if m:
                ts = datetime.strptime(m.group(1), "%Y%m%d_%H%M%S").replace(
                    tzinfo=timezone.utc
                )
                entries.append((ts, f))

        entries.sort(key=lambda x: x[0])
        logger.info("Found %d scanner CSVs", len(entries))
        return entries

    def _match_via_linkage(
        self,
        strategy_id: str,
        linkage_df: pd.DataFrame,
        scanner_csvs: List[Tuple[datetime, Path]],
    ) -> Tuple[Optional[str], Dict[str, Any]]:
        """Try to match bot to candidate via deploy linkage log."""
        if linkage_df.empty or not strategy_id:
            return None, {}

        strategy_ids = cast(pd.Series, linkage_df["strategy_id"]).astype(str)
        match = linkage_df.loc[strategy_ids == strategy_id]
        if match.empty:
            return None, {}

        # deploy_linkage_log.csv is append-only. A strategy_id can reappear
        # after a re-deploy, so use the latest row just like MonitorContext.
        row = match.iloc[-1]
        candidate_id = str(row.get("candidate_id", "")).strip()
        if not candidate_id or candidate_id.lower() == "nan":
            return None, {}

        # Extract scan features from the corresponding scanner CSV
        scan_ts_str = str(row.get("scan_ts", ""))
        scan_features = self._extract_scan_features(
            str(row.get("symbol", "")),
            scan_ts_str,
            scanner_csvs,
            candidate_id=candidate_id,
        )

        # Also include config fields from the linkage itself as fallback
        for field in _SCAN_FEATURE_FIELDS:
            if field not in scan_features and field in row.index:
                val = row[field]
                if pd.notna(val):
                    scan_features[field] = val

        return candidate_id, scan_features

    @staticmethod
    def _grid_match_score(
        bot_low: float,
        bot_high: float,
        bot_grids: int,
        cand_low: float,
        cand_high: float,
        cand_grids: int,
    ) -> float:
        """Distance score between bot geometry and candidate geometry."""
        low_scale = max(abs(bot_low), 1e-9)
        high_scale = max(abs(bot_high), 1e-9)
        grids_scale = max(abs(bot_grids), 1)
        low_err = abs(cand_low - bot_low) / low_scale
        high_err = abs(cand_high - bot_high) / high_scale
        grids_err = abs(cand_grids - bot_grids) / grids_scale
        return float(low_err + high_err + 0.5 * grids_err)

    def _match_via_forensic(
        self,
        bot: Any,
        scanner_csvs: List[Tuple[datetime, Path]],
    ) -> Tuple[Optional[str], Dict[str, Any]]:
        """
        Forensic matching: closest preceding scanner CSV by time and
        closest candidate by grid geometry (lower/upper/num_grids).
        """
        symbol = str(bot.get("symbol", ""))
        bot_start = bot.get("start_time_utc")
        if not scanner_csvs:
            return None, {}

        try:
            bot_start_ts = pd.Timestamp(bot_start)
            if bot_start_ts.tzinfo is None:
                bot_start_ts = bot_start_ts.tz_localize("UTC")
        except Exception:
            bot_start_ts = None
        if bot_start_ts is None:
            return None, {}

        # Find CSVs that precede this bot
        preceding = [
            (ts, path) for ts, path in scanner_csvs if ts < bot_start_ts
        ]
        preceding.sort(key=lambda x: x[0], reverse=True)

        # Try a small rolling window of preceding scans.
        for _, csv_path in preceding[:5]:
            try:
                df = pd.read_csv(csv_path)
            except Exception:
                continue

            row_match = cast(pd.DataFrame, df[df["symbol"] == symbol].copy())
            if row_match.empty:
                continue

            # Keep only valid grid candidates.
            if "grid_is_valid" in row_match.columns:
                _gv = row_match["grid_is_valid"]
                if _gv.dtype == object:
                    row_match = cast(
                        pd.DataFrame,
                        row_match[_gv.astype(str).str.strip().str.lower() == "true"].copy(),
                    )
                else:
                    row_match = cast(pd.DataFrame, row_match[_gv == True].copy())  # noqa: E712
            if row_match.empty:
                continue

            # If geometry is available on both sides, match by grid boundaries/count.
            bot_low = cast(pd.Series, pd.to_numeric(pd.Series([bot.get("price_range_low")]), errors="coerce")).iloc[0]
            bot_high = cast(pd.Series, pd.to_numeric(pd.Series([bot.get("price_range_high")]), errors="coerce")).iloc[0]
            bot_grids = cast(pd.Series, pd.to_numeric(pd.Series([bot.get("grids_count")]), errors="coerce")).iloc[0]

            if (
                pd.notna(bot_low)
                and pd.notna(bot_high)
                and pd.notna(bot_grids)
                and {"grid_lower", "grid_upper", "num_grids"}.issubset(set(row_match.columns))
            ):
                _tmp = row_match.copy()
                _tmp["grid_lower"] = pd.to_numeric(_tmp["grid_lower"], errors="coerce")
                _tmp["grid_upper"] = pd.to_numeric(_tmp["grid_upper"], errors="coerce")
                _tmp["num_grids"] = pd.to_numeric(_tmp["num_grids"], errors="coerce")
                _tmp = cast(pd.DataFrame, _tmp.dropna(subset=["grid_lower", "grid_upper", "num_grids"]))
                if not _tmp.empty:
                    _tmp["grid_match_score"] = _tmp.apply(
                        lambda r: self._grid_match_score(
                            float(bot_low),
                            float(bot_high),
                            int(float(bot_grids)),
                            float(r["grid_lower"]),
                            float(r["grid_upper"]),
                            int(float(r["num_grids"])),
                        ),
                        axis=1,
                    )
                    _tmp = cast(pd.DataFrame, _tmp.sort_values("grid_match_score", ascending=True))
                    row = _tmp.iloc[0]
                    # If nearest geometry is too far, skip this CSV and keep searching.
                    if float(row["grid_match_score"]) > 0.08:
                        continue
                else:
                    row = row_match.iloc[0]
            else:
                row = row_match.iloc[0]

            # Build candidate_id from the scanner row
            m = _FILENAME_TS_RE.search(csv_path.stem)
            file_ts = m.group(1) if m else csv_path.stem

            # Use existing candidate_id if present, otherwise synthesise
            cid = row.get("candidate_id")
            if cid is None or (isinstance(cid, float) and np.isnan(cid)):
                cid = f"{symbol}_{file_ts}"

            normalized_row = normalize_inference_feature_dict(
                cast(Dict[str, Any], row.to_dict())
            )
            scan_features = {
                f: normalized_row[f] for f in _SCAN_FEATURE_FIELDS
                if f in normalized_row and pd.notna(normalized_row[f])
            }

            return str(cid), scan_features

        return None, {}

    def _extract_scan_features(
        self,
        symbol: str,
        scan_ts_str: str,
        scanner_csvs: List[Tuple[datetime, Path]],
        *,
        candidate_id: str = "",
    ) -> Dict[str, Any]:
        """Extract scan-time features from the matching scanner CSV."""
        if not scan_ts_str or not scanner_csvs:
            return {}

        # Find the CSV matching scan_ts
        try:
            target_ts = datetime.strptime(scan_ts_str, "%Y%m%d_%H%M%S").replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            return {}

        for csv_ts, csv_path in scanner_csvs:
            if abs((csv_ts - target_ts).total_seconds()) < 60:
                try:
                    df = pd.read_csv(csv_path)
                    row: pd.DataFrame
                    if candidate_id and "candidate_id" in df.columns:
                        candidate_ids = cast(pd.Series, df["candidate_id"]).fillna("").astype(str)
                        row = cast(pd.DataFrame, df.loc[candidate_ids == candidate_id])
                        if row.empty:
                            continue
                    elif "symbol" in df.columns:
                        symbols = cast(pd.Series, df["symbol"]).fillna("").astype(str)
                        row = cast(pd.DataFrame, df.loc[symbols == symbol])
                    else:
                        row = pd.DataFrame()
                    if not row.empty:
                        r = row.iloc[0]
                        normalized_row = normalize_inference_feature_dict(
                            cast(Dict[str, Any], r.to_dict())
                        )
                        return {
                            f: normalized_row[f] for f in _SCAN_FEATURE_FIELDS
                            if f in normalized_row and pd.notna(normalized_row[f])
                        }
                except Exception:
                    pass

        return {}

    def _build_outcome_row(
        self,
        bot: Any,
        candidate_id: str,
        scan_features: Dict[str, Any],
        match_method: str,
    ) -> Dict[str, Any]:
        """Build a single outcome row combining bot data + scan features."""
        row: Dict[str, Any] = {
            "candidate_id": candidate_id,
            "match_method": match_method,
            "source": "live",
            "sample_weight_override": 1.0,
            "training_event_id": f"live:{bot.get('strategy_id')}",
        }

        # Copy outcome fields from bot
        for field in (*_OUTCOME_FIELDS, TERMINAL_PNL_WITNESS_REFERENCE, TERMINAL_PNL_WITNESS_ERROR):
            val = bot.get(field)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                # Keep timestamps as strings for clean DataFrame construction
                if field in ("start_time_utc", "end_time_utc") and hasattr(val, "isoformat"):
                    row[field] = str(val)
                else:
                    row[field] = val

        # Preserve the deployment-time HMM lineage from the canonical General
        # row before any active-HMM transport/backfill can overwrite
        # hmm_artifact_version. If an explicit historical_lineage column already
        # exists, it wins; otherwise the row's current HMM version is the
        # original at first contact.
        _historical = bot.get("historical_lineage")
        if _historical is None or (isinstance(_historical, float) and np.isnan(_historical)):
            _historical = bot.get("hmm_artifact_version", np.nan)
        row["historical_lineage"] = _historical

        # Copy scan-time features (prefixed with scan_ for clarity)
        for field, val in scan_features.items():
            row[f"scan_{field}"] = val

        start = pd.to_datetime(bot.get("start_time_utc"), utc=True, errors="coerce")
        end = pd.to_datetime(bot.get("end_time_utc"), utc=True, errors="coerce")
        if pd.notna(start) and pd.notna(end) and end >= start:
            row["t1"] = end.isoformat()
            row["t1_source"] = "recorded_bot_end"
            row["t1_is_synthetic"] = False
            row["reported_duration_hours"] = bot.get("duration_hours", np.nan)
            row["duration_hours"] = float((end - start).total_seconds() / 3600.0)

        return row
