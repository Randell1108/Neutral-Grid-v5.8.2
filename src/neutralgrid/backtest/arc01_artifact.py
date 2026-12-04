"""Versioned, integrity-checked shadow collector snapshots; never model authority.

The database is the admission source of truth. Its revision revokes exports as
soon as evidence changes, including quarantine. Readers require the companion
database; a copied JSON file is not a current training or promotion artifact.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, TYPE_CHECKING

from neutralgrid.backtest.arc01_contract import POLICY_VERSION, TARGET_CONTRACT, canonical_json, content_hash
from neutralgrid.backtest.arc01_execution import validate_execution_settings
from neutralgrid.backtest.arc01_geometry import validate_geometry
from neutralgrid.backtest.arc01_receipts import RECEIPT_POLICY, receipt_eligible
from neutralgrid.backtest.arc01_replay_compat import validate_replay_provenance

if TYPE_CHECKING:
    from neutralgrid.backtest.arc01_shadow import ShadowStore


ARTIFACT_SCHEMA = "arc01_collector_artifact_v2"


def atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def initialize_revision(db: sqlite3.Connection) -> None:
    db.executescript("""CREATE TABLE IF NOT EXISTS evidence_revision (
        singleton INTEGER PRIMARY KEY CHECK(singleton=1), revision INTEGER NOT NULL);
        INSERT OR IGNORE INTO evidence_revision VALUES (1,0);""")
    # Table/event names are internal constants, never interpolated user input.
    for table in ("requests", "simulations", "deployments", "deployment_provenance", "observations",
                  "live_outcomes", "quarantines"):
        for event in ("INSERT", "UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS arc01_revision_{table}_{event}
                AFTER {event} ON {table} BEGIN
                UPDATE evidence_revision SET revision=revision+1 WHERE singleton=1; END""")
    db.commit()


def publish_shadow_artifact(store: ShadowStore, root: Path, summary: dict[str, Any],
                            *, links_valid: bool) -> dict[str, Any]:
    """Serialize admission and publication under one writer lock.

    Content-addressed bundles precede the atomic pointer. A crash may leave an
    unreferenced bundle, but cannot expose half of a new artifact as current.
    """
    with store.db:
        store.db.execute("BEGIN IMMEDIATE")
        revision = int(store.db.execute("SELECT revision FROM evidence_revision WHERE singleton=1").fetchone()[0])
        requests = {r["candidate_id"]: r for r in store.requests()}
        evidence = store.admitted_evidence() if links_valid else []
        for row in evidence:
            request = requests[row["candidate_id"]]
            row["request"] = request
            row["request_sha256"] = content_hash(request)
            observation_id = row["evidence_id"]
            row["observation_receipts"] = [dict(receipt) for receipt in store.db.execute(
                "SELECT digest,body FROM observations WHERE identity=? ORDER BY digest", (observation_id,))]
            if row["origin"] == "counterfactual_simulation":
                row["replay_lineage_status"] = ("recorded" if "replay_provenance" in row
                                                 else "legacy_unrecorded_runtime")
                row["label_status"] = ("ambiguous" if row.get("status") == "ambiguous" else
                                       "diagnostic_simulated" if row.get("simulated_profit_label") in (0, 1)
                                       else "unavailable")
            row["cohort_eligible"] = False
            row["cohort_exclusion_reason"] = ("counterfactual_diagnostic" if row["origin"] == "counterfactual_simulation"
                                               else "independent_execution_reconciliation_required")
        evidence.sort(key=lambda r: r["evidence_id"])
        summary["admitted_shadow_evidence"] = len(evidence)
        summary["artifact_schema"] = ARTIFACT_SCHEMA
        summary["evidence_revision"] = revision
        bundle = {"schema": ARTIFACT_SCHEMA, "artifact_kind": "shadow_evidence_collector",
                  "receipt_policy_version": RECEIPT_POLICY,
                  "policy_version": POLICY_VERSION, "target_contract": TARGET_CONTRACT,
                  "deployment_gating": False, "training_eligible": False, "is_authoritative": False,
                  "promotion_status": "collecting_evidence", "evidence_revision": revision,
                  "summary": dict(summary), "evidence": evidence}
        raw = canonical_json(bundle).encode()
        digest = hashlib.sha256(raw).hexdigest()
        atomic_write(root / "artifacts" / (digest + ".json"), raw)
        # Compatibility reports remain diagnostics; the verified reader below
        # accepts only the versioned pointer and its database revision.
        atomic_write(root / (summary["source_sha256"] + ".report.json"), canonical_json(summary).encode())
        atomic_write(root / "admitted_shadow_evidence.json", canonical_json(evidence).encode())
        atomic_write(root / "shadow_artifact.json", canonical_json({
            "schema": ARTIFACT_SCHEMA, "sha256": digest, "evidence_revision": revision,
        }).encode())
    return bundle


def load_shadow_artifact(root: Path) -> dict[str, Any]:
    """Fail closed on stale, corrupted, foreign or purported training artifacts."""
    db_path = root.resolve() / "evidence.sqlite3"
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
        db.execute("BEGIN")
        revision = int(db.execute("SELECT revision FROM evidence_revision WHERE singleton=1").fetchone()[0])
        pointer = json.loads((root / "shadow_artifact.json").read_bytes())
        if pointer.get("schema") != ARTIFACT_SCHEMA:
            raise ValueError("unsupported shadow artifact schema")
        if pointer.get("evidence_revision") != revision:
            raise ValueError("stale shadow artifact; republish from current evidence")
        digest = pointer.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("invalid artifact digest")
        raw = (root / "artifacts" / (digest + ".json")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("shadow artifact digest mismatch")
        bundle = json.loads(raw)
        if (bundle.get("schema") != ARTIFACT_SCHEMA or bundle.get("evidence_revision") != revision
                or bundle.get("receipt_policy_version") != RECEIPT_POLICY
                or bundle.get("artifact_kind") != "shadow_evidence_collector"
                or bundle.get("policy_version") != POLICY_VERSION or bundle.get("target_contract") != TARGET_CONTRACT):
            raise ValueError("incompatible shadow artifact contract")
        for field in ("training_eligible", "is_authoritative", "deployment_gating"):
            if bundle.get(field) is not False:
                raise ValueError("shadow artifact cannot grant training/deployment authority")
        identities: set[str] = set()
        for row in bundle["evidence"]:
            identity = row["evidence_id"]
            if identity in identities:
                raise ValueError("duplicate shadow evidence identity")
            identities.add(identity)
            if row.get("origin") not in {"counterfactual_simulation", "observed_live"}:
                raise ValueError("unknown shadow evidence origin")
            receipts = (row.get("deployment_receipts", []) if row["origin"] == "counterfactual_simulation"
                        else [{"strategy_id": row["strategy_id"]}])
            if not receipts or any(not receipt_eligible(db, r["strategy_id"]) for r in receipts):
                raise ValueError("shadow evidence lacks eligible deployment provenance")
            if any(row.get(f) is not False for f in ("training_eligible", "is_authoritative", "cohort_eligible")):
                raise ValueError("shadow evidence cannot grant training authority")
            request = row["request"]
            if content_hash(request) != row["request_sha256"] or request["candidate_id"] != row["candidate_id"]:
                raise ValueError("shadow request lineage mismatch")
            # The request's archived publication is required for reconstructing
            # decision-time inputs. A source hash without its bytes is not proof.
            _verify_file(root / "inputs", request["source_sha256"], ".csv")
            if row["origin"] == "counterfactual_simulation":
                if "replay_provenance" in row:
                    validate_replay_provenance(request, row["replay_provenance"])
                validate_execution_settings(request)
                validate_geometry(request)
                _verify_file(root / "market", row["market_data_sha256"], ".json")
                if row.get("execution_settings_sha256") != request["execution_settings_sha256"]:
                    raise ValueError("simulation economics lineage mismatch")
                if row.get("execution_geometry_sha256") != request["execution_geometry_sha256"]:
                    raise ValueError("simulation geometry lineage mismatch")
        return bundle


def _verify_file(directory: Path, digest: str, suffix: str) -> None:
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid evidence source digest")
    if hashlib.sha256((directory / (digest + suffix)).read_bytes()).hexdigest() != digest:
        raise ValueError("evidence source digest mismatch")
