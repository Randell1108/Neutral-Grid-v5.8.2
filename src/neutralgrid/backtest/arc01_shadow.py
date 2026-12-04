"""Pipeline-owned ARC-01 simulation queue and deployment-linked evidence store.

All outputs are quarantined shadow evidence. Admission here is permission to
analyse an observation, never permission to train FASTWIN or deploy a new gate.
"""
from __future__ import annotations

import asyncio
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import io
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any, cast

import pandas as pd

from neutralgrid.backtest.arc01_contract import (
    EXECUTION_MODEL, FundingEvent, HORIZON, POLICY_VERSION, REQUEST_SCHEMA_VERSION,
    SPACING_CAPS, STOP_LOSS, TAKE_PROFIT, TARGET_CONTRACT, canonical_json, content_hash, finite, utc,
)
from neutralgrid.backtest.arc01_execution import freeze_execution_settings, replay_config, validate_execution_settings
from neutralgrid.backtest.arc01_geometry import freeze_geometry, validate_geometry
from neutralgrid.backtest.arc01_artifact import atomic_write as _atomic_write, initialize_revision, publish_shadow_artifact
from neutralgrid.backtest.shadow_approved import assert_diagnostic_output_root, backtest_window_start_utc
from neutralgrid.backtest.arc01_queue import ShadowQueue
from neutralgrid.backtest.arc01_outcomes import OBSERVATION_SCHEMA, OutcomeConflict, classify_reported_outcome
from neutralgrid.backtest.arc01_receipts import initialize_receipts, record_provenance, receipt_eligible
from neutralgrid.backtest.arc01_replay_compat import resolve_replay_compatibility
from neutralgrid.core.config import get_config
from neutralgrid.core.constants import ENGINE_VERSION

logger = logging.getLogger(__name__)


def _json(value: Any) -> str:
    return canonical_json(value)


def _hash(value: Any) -> str:
    return content_hash(value)


def engine_source_hash() -> str:
    components = {}
    for name in ("backtest.backtest_realistic", "backtest.btk_unified_runner",
                 "backtest.btk_label_contract", "neutralgrid.grid.formulas",
                 "neutralgrid.backtest.arc01_contract", "neutralgrid.backtest.arc01_execution",
                 "neutralgrid.backtest.arc01_geometry",
                 "neutralgrid.backtest.arc01_replay_compat", "neutralgrid.backtest.arc01_receipts",
                 "neutralgrid.backtest.arc01_shadow"):
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            raise ValueError(f"shadow execution dependency is not installed: {name}")
        components[name] = hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest()
    return _hash(components)


def execution_contract(request: dict[str, Any]) -> dict[str, Any]:
    """Fields that a factual live record must prove before claiming policy parity."""
    return {**{k: request[k] for k in ("symbol", "grid_lower", "grid_upper", "num_grids", "mode",
                                      "grid_count_semantics", "leverage", "margin_usdt", "start_utc")},
            "policy_version": POLICY_VERSION, "tp_return": TAKE_PROFIT, "sl_return": STOP_LOSS,
            "horizon_seconds": int(HORIZON.total_seconds()), "valuation_source": "mark",
            "fees_and_funding_included": True, "geometry_fixed": True}


def build_shadow_request(
    row: dict[str, Any], *, available_at: datetime, source_sha256: str,
    exchange_info_snapshot: dict[str, Any] | None = None,
    exchange_info_observed_at: datetime | None = None,
) -> dict[str, Any]:
    """Freeze only decision-time inputs. Never derive a start from file mtime."""
    available = utc(available_at)
    start = backtest_window_start_utc(available)
    tier = str(row.get("hmm_volatility_tier_ka", "")).strip().lower()
    if tier not in SPACING_CAPS:
        raise ValueError(f"unsupported or missing kurtosis-aware tier: {tier}")
    candidate_id, symbol = str(row.get("candidate_id", "")).strip(), str(row.get("symbol", "")).strip()
    if not candidate_id or not symbol or not candidate_id.startswith(symbol + "_"):
        raise ValueError("candidate identity/symbol missing or inconsistent")
    lower = finite(row.get("grid_lower"), "grid_lower", positive=True)
    upper = finite(row.get("grid_upper"), "grid_upper", positive=True)
    count = finite(row.get("num_grids"), "num_grids", positive=True)
    leverage = finite(row.get("leverage"), "leverage", positive=True)
    if upper <= lower or not count.is_integer() or count < 2 or not leverage.is_integer():
        raise ValueError("invalid geometry/count/leverage")
    mode = str(row.get("mode", row.get("grid_mode", "geometric"))).lower()
    if mode != "geometric":
        raise ValueError("ARC-01 requires geometric candidate geometry")
    # The pipeline already resolved PositionSizer/Kelly ownership into this value.
    margin = finite(row.get("deploy_margin_usdt"), "resolved deploy_margin_usdt", positive=True)
    spacing = (upper / lower) ** (1 / count) - 1
    if spacing > SPACING_CAPS[tier]:
        raise ValueError("candidate geometry exceeds shadow tier spacing cap")
    lineage = str(row.get("active_hmm_artifact_version", "")).strip()
    if not lineage or lineage.lower() in {"nan", "none"}:
        raise ValueError("missing HMM lineage")
    request_id = _hash({"candidate_id": candidate_id, "policy": POLICY_VERSION})
    filters = None
    if exchange_info_snapshot is not None:
        from neutralgrid.backtest.candidate_pipeline import extract_exchange_filter_settings

        if exchange_info_observed_at is None or utc(exchange_info_observed_at) > available:
            raise ValueError("exchange filters were not observed by candidate availability")
        filters = extract_exchange_filter_settings(exchange_info_snapshot, symbol)
        if filters["exchange_filter_validation_status"] != "valid":
            raise ValueError("missing decision-time exchange filters")
    settings = freeze_execution_settings(symbol=symbol, lower=lower, upper=upper, count=int(count),
                                         margin=margin, leverage=int(leverage), filters=filters)
    geometry = freeze_geometry(row, settings, SPACING_CAPS[tier])
    return {
        "request_id": request_id, "candidate_id": candidate_id, "symbol": symbol,
        "available_at_utc": available.isoformat(), "start_utc": start.isoformat(),
        "expiry_utc": (start + HORIZON).isoformat(), "source_sha256": source_sha256,
        "policy_version": POLICY_VERSION, "target_contract": TARGET_CONTRACT,
        "execution_model": EXECUTION_MODEL, "engine_version": ENGINE_VERSION,
        "request_schema_version": REQUEST_SCHEMA_VERSION,
        "execution_settings": settings, "execution_settings_sha256": _hash(settings),
        "execution_geometry": geometry, "execution_geometry_sha256": _hash(geometry),
        "engine_source_sha256": engine_source_hash(),
        "exchange_filters": filters,
        "exchange_info_sha256": _hash(exchange_info_snapshot) if exchange_info_snapshot is not None else None,
        "exchange_info_observed_at_utc": utc(exchange_info_observed_at).isoformat() if exchange_info_observed_at is not None else None,
        "hmm_artifact_version": lineage, "tier": tier, "mode": mode,
        "grid_lower": lower, "grid_upper": upper, "num_grids": int(count),
        "grid_count_semantics": "binance_displayed_intervals", "leverage": int(leverage),
        "margin_usdt": margin, "spacing_decimal": spacing,
        "spacing_cap_decimal": SPACING_CAPS[tier],
        "is_authoritative": False, "training_eligible": False,
    }


def _candles(rows: list[list], start: datetime, name: str) -> dict[datetime, list[float]]:
    expected = {start + timedelta(minutes=i) for i in range(360)}
    result: dict[datetime, list[float]] = {}
    for row in rows:
        if len(row) < 7:
            raise ValueError(f"{name}: missing candle close time")
        timestamp = datetime.fromtimestamp(finite(row[0], "open time") / 1000, timezone.utc)
        close_ms = finite(row[6], "close time")
        if timestamp not in expected or close_ms != timestamp.timestamp() * 1000 + 59999:
            raise ValueError(f"{name}: unexpected candle interval")
        if timestamp in result:
            raise ValueError(f"{name}: duplicate candle")
        values = [finite(row[i], f"{name} OHLC", positive=True) for i in range(1, 5)]
        op, high, low, close = values
        if not low <= min(op, close) <= max(op, close) <= high:
            raise ValueError(f"{name}: inconsistent OHLC")
        result[timestamp] = values
    if set(result) != expected:
        raise ValueError(f"{name}: incomplete coverage")
    return result


def prepare_market_frame(last: list[list], marks: list[list], start: datetime) -> pd.DataFrame:
    """Require a one-to-one six-hour grid; timestamp closes at their availability.

    Row zero is the first candle's OPEN at the simulation start, never its
    future close. Subsequent points are closed one-minute observations.
    """
    start = utc(start)
    price_rows = _candles(last, start, "last")
    mark_rows = _candles(marks, start, "mark")
    rows: list[dict[str, Any]] = []
    opening, mark_open = price_rows[start][0], mark_rows[start][0]
    rows.append({"timestamp": start, "open": opening, "high": opening, "low": opening,
                 "close": opening, "volume": 0.0, "mark_open": mark_open,
                 "mark_high": mark_open, "mark_low": mark_open, "mark_close": mark_open})
    for t in sorted(price_rows):
        op, high, low, close = price_rows[t]
        mo, mh, ml, mc = mark_rows[t]
        rows.append({"timestamp": t + timedelta(minutes=1), "open": op, "high": high,
                     "low": low, "close": close, "volume": 0.0,
                     "mark_open": mo, "mark_high": mh, "mark_low": ml, "mark_close": mc})
    return pd.DataFrame(rows)


def simulate_request(request: dict[str, Any], frame: pd.DataFrame,
                     funding_events: tuple[FundingEvent, ...],
                     *, exchange_filters: dict[str, float] | None = None) -> dict[str, Any]:
    """Call the regular unified engine, never the legacy floor specialization."""
    from backtest.btk_unified_runner import run_backtest

    replay_provenance = resolve_replay_compatibility(request, engine_source_hash())

    frozen_filters = request.get("exchange_filters")
    filters = frozen_filters or {}
    if exchange_filters is not None and (not isinstance(frozen_filters, dict) or
            any(exchange_filters.get(k) != frozen_filters.get(k) for k in ("tick_size", "step_size", "min_notional"))):
        raise ValueError("execution filter override differs from decision snapshot")
    cfg = replay_config(request, funding_events)
    geometry = validate_geometry(request)
    raw = run_backtest(cfg, frame)
    if frozen_filters is not None and (raw["position_size"] <= 0 or
            raw["position_size"] * request["grid_lower"] < filters.get("min_notional", 0.0)):
        raise ValueError("resolved margin cannot fund exchange-valid orders")
    levels = raw["arc01_grid_levels"]
    if levels != geometry["levels"]:
        raise ValueError("engine ladder differs from frozen execution geometry")
    if any((b / a - 1) > request["spacing_cap_decimal"] + 1e-12 for a, b in zip(levels, levels[1:])):
        raise ValueError("rounded ladder exceeds tier cap")
    result = {
        "status": "ambiguous" if raw["arc01_ambiguous"] else "complete",
        "replay_provenance": replay_provenance,
        "origin": "counterfactual_simulation", "execution_model": EXECUTION_MODEL,
        "request_schema_version": REQUEST_SCHEMA_VERSION,
        "execution_settings": dict(request["execution_settings"]),
        "execution_settings_sha256": request["execution_settings_sha256"],
        "execution_geometry": geometry, "execution_geometry_sha256": request["execution_geometry_sha256"],
        "policy_version": POLICY_VERSION, "target_contract": TARGET_CONTRACT,
        "is_authoritative": False, "training_eligible": False,
        "exit_reason": raw["arc01_exit_reason"], "exit_time_utc": raw["arc01_exit_time_utc"],
        "positions_remaining": raw["arc01_positions_remaining"],
        "final_equity": raw["final_equity"], "net_return": raw["net_pnl_pct"] / 100,
        "simulated_profit_label": None if raw["arc01_ambiguous"] else int(raw["net_pnl_pct"] > 0),
        "tp_attained": raw["arc01_exit_reason"] == "take_profit",
        "capital_preservation_floor_adjustment_usdt": raw["capital_preservation_floor_adjustment_usdt"],
        "ambiguity": raw["arc01_ambiguity"], "grid_levels": levels,
        "costs": {"fees_paid": raw["fees_paid"], "funding_fees": raw["funding_fees"]},
        "exchange_filters_verified": frozen_filters is not None,
        "live_policy_match": "unverified",
    }
    # These are valuation envelopes for held inventory, NOT certified bounds on
    # every possible intrabar fill path. A certain training target is withheld.
    return result


class ShadowStore:
    """SQLite uniqueness and transactions make repeated pipeline runs idempotent."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS requests (
                id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL UNIQUE, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS simulations (
                request_id TEXT PRIMARY KEY, body TEXT NOT NULL, conflict INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS deployments (
                strategy_id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL, deployed_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS live_outcomes (
                strategy_id TEXT PRIMARY KEY, body TEXT NOT NULL, conflict INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS observations (
                identity TEXT NOT NULL, digest TEXT NOT NULL, body TEXT NOT NULL,
                PRIMARY KEY(identity, digest));
            CREATE TABLE IF NOT EXISTS attempts (
                request_id TEXT NOT NULL, observed_at TEXT NOT NULL, status TEXT NOT NULL, reason TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS quarantines (identity TEXT PRIMARY KEY, reason TEXT NOT NULL);
        """)
        self.queue = ShadowQueue(self.db)
        initialize_receipts(self.db)
        initialize_revision(self.db)

    def __enter__(self) -> ShadowStore:
        return self

    def __exit__(self, *args: Any) -> None:
        self.db.close()

    def register(self, request: dict[str, Any]) -> bool:
        body = _json(request)
        conflict = False
        with self.db:
            existing = self.db.execute("SELECT body FROM requests WHERE id=? OR candidate_id=?",
                                       (request["request_id"], request["candidate_id"])).fetchone()
            if existing:
                if existing["body"] != body:
                    conflict = True
                    self.db.execute("INSERT OR IGNORE INTO quarantines VALUES (?,?)",
                                    ("candidate:" + request["candidate_id"], "snapshot conflict"))
            else:
                self.db.execute("INSERT INTO requests VALUES (?,?,?)",
                                (request["request_id"], request["candidate_id"], body))
                self.queue.enqueue(request["request_id"])
        if conflict:
            raise ValueError("candidate snapshot conflict; quarantined")
        return existing is None

    def requests(self) -> list[dict[str, Any]]:
        return [json.loads(r[0]) for r in self.db.execute("SELECT body FROM requests ORDER BY rowid")]

    def scheduled_requests(self) -> list[dict[str, Any]]:
        # Unattempted work precedes retries; previously attempted work rotates
        # by last attempt rather than monopolising the insertion-order prefix.
        return [json.loads(r[0]) for r in self.db.execute("""SELECT r.body FROM requests r
            JOIN request_lifecycle q ON q.request_id=r.id
            WHERE q.state NOT IN ('blocked','complete')
            ORDER BY q.last_attempt_at IS NOT NULL,q.last_attempt_at,r.rowid""")]

    def quarantined(self, candidate_id: str) -> bool:
        return self.db.execute("SELECT 1 FROM quarantines WHERE identity=?",
                               ("candidate:" + candidate_id,)).fetchone() is not None

    def _observation(self, identity: str, value: dict[str, Any]) -> None:
        self.db.execute("INSERT OR IGNORE INTO observations VALUES (?,?,?)", (identity, _hash(value), _json(value)))

    def record_simulation(self, request_id: str, result: dict[str, Any], *, lease_token: str | None = None) -> bool:
        if not self.db.execute("SELECT 1 FROM requests WHERE id=?", (request_id,)).fetchone():
            raise ValueError("unknown simulation request")
        if result.get("status") not in {"complete", "ambiguous"}:
            raise ValueError("only completed simulation attempts may be recorded")
        body = _json(result)
        conflict = False
        with self.db:
            if lease_token is not None:
                updated = self.db.execute("""UPDATE request_lifecycle SET state='complete',reason='',
                    lease_token=NULL,lease_until=NULL,next_attempt_at=NULL
                    WHERE request_id=? AND state='running' AND lease_token=?""", (request_id, lease_token))
                if updated.rowcount != 1:
                    raise ValueError("simulation worker no longer owns request")
            self._observation("simulation:" + request_id, result)
            old = self.db.execute("SELECT body FROM simulations WHERE request_id=?", (request_id,)).fetchone()
            if old:
                conflict = old["body"] != body
                if conflict:
                    self.db.execute("UPDATE simulations SET conflict=1 WHERE request_id=?", (request_id,))
            else:
                self.db.execute("INSERT INTO simulations(request_id,body) VALUES (?,?)", (request_id, body))
        if conflict:
            raise ValueError("simulation evidence conflict; quarantined")
        return old is None

    def record_deployment(self, candidate_id: str, strategy_id: str, deployed_at: datetime,
                          *, observed_at: datetime, provenance: dict[str, Any] | None = None) -> None:
        deployed, observed = utc(deployed_at), utc(observed_at)
        candidate_id, strategy_id = candidate_id.strip(), strategy_id.strip()
        if (candidate_id.lower() in {"", "nan", "none", "null"}
                or strategy_id.lower() in {"", "nan", "none", "null"} or deployed > observed):
            raise ValueError("invalid/future deployment receipt")
        request = self.db.execute("SELECT body FROM requests WHERE candidate_id=?", (candidate_id,)).fetchone()
        if request and deployed < utc(json.loads(request[0])["available_at_utc"]):
            raise ValueError("deployment precedes candidate availability")
        conflict = False
        with self.db:
            facts = dict(provenance) if provenance is not None else {"linkage_basis": "direct_identity",
                                                                     "source": "record_deployment_api"}
            self._observation("deployment:" + strategy_id, {**facts, "candidate_id": candidate_id,
                "strategy_id": strategy_id, "deploy_time_utc": deployed.isoformat()})
            record_provenance(self.db, strategy_id, facts)
            old = self.db.execute("SELECT candidate_id,deployed_at FROM deployments WHERE strategy_id=?", (strategy_id,)).fetchone()
            if old and (old[0] != candidate_id or old[1] != deployed.isoformat()):
                conflict = True
                self.db.execute("INSERT OR IGNORE INTO quarantines VALUES (?,?)",
                                ("deployment:" + strategy_id, "deployment identity conflict"))
            else:
                self.db.execute("INSERT OR IGNORE INTO deployments VALUES (?,?,?)", (strategy_id, candidate_id, deployed.isoformat()))
        if conflict:
            raise ValueError("deployment identity conflict; quarantined")

    def record_live_outcome(self, outcome: dict[str, Any], *, observed_at: datetime | None = None) -> bool:
        """Observe a linked terminal outcome without calling it an ARC-01 label."""
        strategy = str(outcome.get("strategy_id", ""))
        deployment = self.db.execute("SELECT * FROM deployments WHERE strategy_id=?", (strategy,)).fetchone()
        if deployment is None:
            raise ValueError("live evidence requires its own confirmed deployment")
        if not receipt_eligible(self.db, strategy):
            raise ValueError("deployment provenance is unavailable or quarantined")
        if self.db.execute("SELECT 1 FROM quarantines WHERE identity=?", ("deployment:" + strategy,)).fetchone():
            raise ValueError("deployment is quarantined")
        if self.db.execute("SELECT 1 FROM quarantines WHERE identity=?", ("live:" + strategy,)).fetchone():
            raise ValueError("live outcome is quarantined")
        if outcome.get("candidate_id") != deployment["candidate_id"]:
            raise ValueError("live candidate/deployment mismatch")
        closed = utc(outcome["closed_at_utc"])
        if closed < utc(deployment["deployed_at"]):
            raise ValueError("live closure precedes deployment")
        finite(outcome.get("final_equity"), "final equity")
        finite(outcome.get("margin_usdt"), "initial margin", positive=True)
        source = str(outcome.get("source_sha256", ""))
        if len(source) != 64 or any(c not in "0123456789abcdef" for c in source):
            raise ValueError("live outcome needs a source hash")
        request_row = self.db.execute("SELECT body FROM requests WHERE candidate_id=?", (deployment["candidate_id"],)).fetchone()
        try:
            normalized = classify_reported_outcome(
                outcome, expected=execution_contract(json.loads(request_row[0])) if request_row else None,
                deployed_at=utc(deployment["deployed_at"]), observed_at=observed_at or datetime.now(timezone.utc),
            )
        except OutcomeConflict as exc:
            with self.db:
                self._observation("live:" + strategy, outcome)
                self.db.execute("INSERT OR IGNORE INTO quarantines VALUES (?,?)", ("live:" + strategy, str(exc)))
            raise
        body = _json(normalized)
        conflict = False
        with self.db:
            self._observation("live:" + strategy, outcome)
            old = self.db.execute("SELECT body FROM live_outcomes WHERE strategy_id=?", (strategy,)).fetchone()
            if old:
                conflict = old[0] != body
                if conflict:
                    self.db.execute("UPDATE live_outcomes SET conflict=1 WHERE strategy_id=?", (strategy,))
            else:
                self.db.execute("INSERT INTO live_outcomes(strategy_id,body) VALUES (?,?)", (strategy, body))
        if conflict:
            raise ValueError("live terminal conflict; quarantined")
        return old is None

    def admitted_evidence(self) -> list[dict[str, Any]]:
        """Evidence admission requires deployment of the SAME candidate.

        One simulation stays one simulation even if the candidate has multiple
        deployments; one factual outcome is keyed by its distinct strategy ID.
        No output of this foundation is authoritative model-training data.
        """
        evidence: list[dict[str, Any]] = []
        rows = self.db.execute("""SELECT r.id,r.candidate_id,s.body FROM requests r
            JOIN simulations s ON s.request_id=r.id WHERE s.conflict=0
            AND NOT EXISTS (SELECT 1 FROM quarantines q WHERE q.identity='candidate:' || r.candidate_id)
            AND EXISTS (SELECT 1 FROM deployments d WHERE d.candidate_id=r.candidate_id
              AND d.deployed_at>=json_extract(r.body,'$.available_at_utc')
              AND NOT EXISTS (SELECT 1 FROM quarantines q WHERE q.identity='deployment:' || d.strategy_id))""")
        for row in rows:
            body = json.loads(row["body"])
            receipts = [dict(d) for d in self.db.execute("""SELECT strategy_id,deployed_at FROM deployments d
                WHERE candidate_id=?
                AND deployed_at >= (SELECT json_extract(body,'$.available_at_utc') FROM requests
                                    WHERE candidate_id=d.candidate_id)
                AND NOT EXISTS (SELECT 1 FROM quarantines q
                WHERE q.identity='deployment:' || d.strategy_id) ORDER BY deployed_at,strategy_id""", (row["candidate_id"],))]
            receipts = [r for r in receipts if receipt_eligible(self.db, r["strategy_id"])]
            if not receipts:
                continue
            body.update(evidence_id="simulation:" + row["id"], candidate_id=row["candidate_id"],
                        origin="counterfactual_simulation", training_eligible=False,
                        is_authoritative=False, live_policy_match="unverified",
                        deployment_receipts=receipts, first_deployment_at_utc=receipts[0]["deployed_at"],
                        admission_class="deployed_candidate_simulation")
            evidence.append(body)
        for row in self.db.execute("""SELECT l.strategy_id,l.body FROM live_outcomes l
            JOIN deployments d ON d.strategy_id=l.strategy_id
            JOIN requests r ON r.candidate_id=d.candidate_id WHERE l.conflict=0
            AND d.deployed_at>=json_extract(r.body,'$.available_at_utc')
            AND NOT EXISTS (SELECT 1 FROM quarantines q WHERE q.identity='deployment:' || l.strategy_id
                OR q.identity='live:' || l.strategy_id
                OR q.identity='candidate:' || d.candidate_id)"""):
            if not receipt_eligible(self.db, row["strategy_id"]):
                continue
            body = json.loads(row["body"])
            if body.get("observation_schema") != OBSERVATION_SCHEMA:
                # Existing reports are preserved, but obsolete derived labels
                # cannot survive into a new evidence artifact as verified fact.
                body.update(final_profit_label=None, label_status="unverified_legacy",
                            terminal_status="unverified", live_policy_match="unverified")
            body.update(training_eligible=False, is_authoritative=False)
            body["evidence_id"] = "live:" + row["strategy_id"]
            body["admission_class"] = "deployed_candidate_live_observation"
            evidence.append(body)
        return evidence

    def attempt(self, request_id: str, now: datetime, status: str, reason: str) -> None:
        with self.db:
            self.db.execute("INSERT INTO attempts VALUES (?,?,?,?)", (request_id, utc(now).isoformat(), status, reason))

    def has_simulation(self, request_id: str) -> bool:
        return self.db.execute("SELECT 1 FROM simulations WHERE request_id=?", (request_id,)).fetchone() is not None


def ingest_deployment_links(store: ShadowStore, path: Path, *, now: datetime) -> None:
    """Consume the existing deployment source-of-truth, never CSV creation as deployment."""
    if not path.exists():
        return
    source_bytes = path.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    rows = list(csv.DictReader(io.StringIO(source_bytes.decode("utf-8-sig"))))
    # Validate all identities first so a conflicting duplicate cannot unlock
    # admission merely because its first occurrence happened to be read first.
    identities: dict[str, tuple[str, str]] = {}
    for row in rows:
        strategy = str(row.get("strategy_id", "")).strip()
        candidate_id = str(row.get("candidate_id", "")).strip()
        timestamp = utc(row.get("deploy_time_utc", "")).isoformat()
        identity = (candidate_id, timestamp)
        if strategy in identities and identities[strategy] != identity:
            with store.db:
                store.db.execute("INSERT OR IGNORE INTO quarantines VALUES (?,?)",
                                 ("deployment:" + strategy, "conflicting deployment linkage ledger"))
            raise ValueError("conflicting deployment linkage ledger")
        identities[strategy] = identity
    # Preserve every row's provenance, including mixed direct/inferred duplicates.
    # Revocation is sticky, so input order cannot unlock a rejected identity.
    for row in rows:
        strategy = str(row.get("strategy_id", "")).strip()
        candidate_id, timestamp = identities[strategy]
        store.record_deployment(candidate_id, strategy, utc(timestamp), observed_at=now,
                                provenance={**row, "source_sha256": source_hash})


async def _fetch_and_simulate(client: Any, request: dict[str, Any]) -> dict[str, Any]:
    start, end = utc(request["start_utc"]), utc(request["expiry_utc"])
    start_ms, end_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    symbol = request["symbol"]
    filters = request.get("exchange_filters")
    if not isinstance(filters, dict) or filters.get("exchange_filter_validation_status") != "valid":
        raise ValueError("missing decision-time exchange filters; retrospective substitution prohibited")
    # Six hours is 360 candles, within the endpoint limit. Exact coverage is
    # still checked; a truncated response is never accepted as a shorter run.
    last = await client.get_klines(symbol, "1m", limit=1000, start_time=start_ms, end_time=end_ms - 1)
    marks = await client.get_mark_price_klines_all(symbol, interval="1m", start_time=start_ms, end_time=end_ms - 1)
    funding = await client.get_funding_rate(symbol, limit=1000, start_time=start_ms, end_time=end_ms)
    if len(funding) >= 1000:
        raise ValueError("funding response may be truncated")
    events = tuple(sorted((FundingEvent(
        datetime.fromtimestamp(finite(r["fundingTime"], "funding time") / 1000, timezone.utc),
        finite(r["fundingRate"], "funding rate"), finite(r["markPrice"], "funding mark", positive=True),
    ) for r in funding), key=lambda e: e.timestamp))
    data = prepare_market_frame(last, marks, start)
    result = simulate_request(request, data, events, exchange_filters={
        "tick_size": filters["tick_size"], "step_size": filters["step_size"],
        "min_notional": filters["min_notional"],
    })
    result["market_data_sha256"] = _hash({"last": last, "mark": marks, "funding": funding})
    result["market_data"] = {"last": last, "mark": marks, "funding": funding}
    result["exchange_filters"] = filters
    return result


def request_incompatibility(request: dict[str, Any], source_hash: str) -> str | None:
    """Immutable failures must be decided before spending work or market I/O."""
    if request.get("policy_version") != POLICY_VERSION or request.get("target_contract") != TARGET_CONTRACT:
        return "incompatible policy/target; explicit versioned replay required"
    try:
        resolve_replay_compatibility(request, source_hash)
        validate_execution_settings(request)
        validate_geometry(request)
    except (ValueError, TypeError, KeyError) as exc:
        return str(exc)
    filters = request.get("exchange_filters")
    if not isinstance(filters, dict) or filters.get("exchange_filter_validation_status") != "valid":
        return "missing decision-time exchange filters; retrospective substitution prohibited"
    try:
        for field in ("tick_size", "step_size", "min_notional"):
            finite(filters.get(field), field, positive=True)
    except ValueError as exc:
        return str(exc)
    return None


async def run_pipeline_shadow(
    candidates: pd.DataFrame, *, available_at: datetime, source_path: Path,
    output_dir: Path, client: Any, linkage_path: Path,
    now: datetime | None = None, max_simulations: int = 20,
    live_outcomes_path: Path | None = None,
    exchange_info_snapshot: dict[str, Any] | None = None,
    exchange_info_observed_at: datetime | None = None,
) -> dict[str, Any]:
    """Register this run and simulate matured queue entries without mutating inputs."""
    now = utc(now or datetime.now(timezone.utc))
    if utc(available_at) > now or max_simulations < 0:
        raise ValueError("future publication or negative work limit")
    output_dir = assert_diagnostic_output_root(output_dir, get_config().base_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_bytes = source_path.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    _atomic_write(output_dir / "inputs" / (source_hash + ".csv"), source_bytes)
    if exchange_info_snapshot is not None:
        _atomic_write(output_dir / "inputs" / (_hash(exchange_info_snapshot) + ".exchange_info.json"),
                      _json(exchange_info_snapshot).encode())
    summary: dict[str, Any] = {"registered": 0, "simulated": 0, "pending": 0, "unavailable": [],
                               "policy_version": POLICY_VERSION, "deployment_gating": False}
    with ShadowStore(output_dir / "evidence.sqlite3") as store:
        for row in candidates.to_dict(orient="records"):
            try:
                request = build_shadow_request(cast(dict[str, Any], row), available_at=available_at, source_sha256=source_hash,
                                               exchange_info_snapshot=exchange_info_snapshot,
                                               exchange_info_observed_at=exchange_info_observed_at)
                summary["registered"] += int(store.register(request))
            except (ValueError, TypeError) as exc:
                summary["unavailable"].append({"candidate_id": row.get("candidate_id"), "reason": str(exc)})
        links_valid = True
        try:
            ingest_deployment_links(store, linkage_path, now=now)
        except (ValueError, KeyError, TypeError, OSError, UnicodeError) as exc:
            links_valid = False
            summary["deployment_admission_error"] = str(exc)
        if live_outcomes_path is not None and links_valid:
            live_rows: list[Any] = []
            try:
                raw_live = live_outcomes_path.read_bytes()
                live_source_hash = hashlib.sha256(raw_live).hexdigest()
                decoded = json.loads(raw_live)
                if not isinstance(decoded, list):
                    raise ValueError("live outcomes must be a JSON list of terminal observations")
                # Keep original operator live data in its Live/YYYY-MM-DD/SYMBOL
                # source location. The store retains derived observations and
                # the source digest; do not copy the raw dump into diagnostics.
                live_rows = decoded
            except (ValueError, TypeError, OSError, UnicodeError) as exc:
                summary["live_admission_error"] = str(exc)
            for outcome in live_rows:
                try:
                    if not isinstance(outcome, dict):
                        raise ValueError("live observation must be an object")
                    if utc(outcome["closed_at_utc"]) > now:
                        raise ValueError("future live closure")
                    store.record_live_outcome({**outcome, "source_sha256": live_source_hash}, observed_at=now)
                except (ValueError, KeyError, TypeError) as exc:
                    summary["unavailable"].append({"strategy_id": outcome.get("strategy_id") if isinstance(outcome, dict) else None,
                                                   "reason": str(exc)})
        attempted = 0
        source_hash_current = engine_source_hash()
        for request in store.scheduled_requests():
            if store.has_simulation(request["request_id"]):
                continue
            incompatibility = ("candidate snapshot quarantined" if store.quarantined(request["candidate_id"])
                               else request_incompatibility(request, source_hash_current))
            if incompatibility is not None:
                if store.queue.block(request["request_id"], now, incompatibility):
                    store.attempt(request["request_id"], now, "blocked", incompatibility)
                summary["unavailable"].append({"candidate_id": request["candidate_id"], "reason": incompatibility})
                continue
            if now < utc(request["expiry_utc"]):
                summary["pending"] += 1
                continue
            if attempted >= max_simulations:
                summary["pending"] += 1
                continue
            token = store.queue.claim(request["request_id"], now)
            if token is None:
                summary["pending"] += 1
                continue
            attempted += 1
            try:
                result = await asyncio.wait_for(_fetch_and_simulate(client, request), timeout=60)
                # A restarted worker may have reclaimed an abandoned lease.
                # Serialize ownership validation and the result write together.
                store.db.execute("BEGIN IMMEDIATE")
                if not store.queue.owns(request["request_id"], token):
                    store.db.rollback()
                    continue
                market_data = result.pop("market_data")
                _atomic_write(output_dir / "market" / (result["market_data_sha256"] + ".json"), _json(market_data).encode())
                store.record_simulation(request["request_id"], result, lease_token=token)
                store.attempt(request["request_id"], now, result["status"], "")
                summary["simulated"] += 1
            except Exception as exc:
                store.db.rollback()
                logger.warning("ARC-01 unavailable for %s: %s", request["candidate_id"], type(exc).__name__)
                store.queue.retry(request["request_id"], token, now, type(exc).__name__ + ": " + str(exc))
                store.attempt(request["request_id"], now, "unavailable", type(exc).__name__ + ": " + str(exc))
                summary["unavailable"].append({"candidate_id": request["candidate_id"], "reason": type(exc).__name__})
        summary["lifecycle"] = store.queue.counts()
        summary["blocked"] = summary["lifecycle"].get("blocked", 0)
        summary["training_eligible"] = False
        summary["available_at_utc"] = utc(available_at).isoformat()
        summary["source_sha256"] = source_hash
        publish_shadow_artifact(store, output_dir, summary, links_valid=links_valid)
    return summary
