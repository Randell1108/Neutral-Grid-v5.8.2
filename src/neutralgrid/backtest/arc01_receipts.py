"""Versioned deployment provenance, independent of simulated economics."""
from __future__ import annotations

import re
import sqlite3
from typing import Any

RECEIPT_POLICY = "arc01_direct_receipt_v2"
_DIRECT = {"direct", "direct_identity", "exact_candidate_id", "operator_confirmed"}


def classify_provenance(provenance: dict[str, Any]) -> str:
    """An explicit inference marker always wins over a direct-link declaration."""
    basis = str(provenance.get("linkage_basis", "")).strip().lower()
    notes = str(provenance.get("notes", "")).lower()
    markers = re.findall(r"(?:linkage_basis|identity_basis|match_method)\s*=\s*([^;\s]+)", notes)
    if basis.startswith("forensic") or any(m.startswith("forensic") or m == "geometry" for m in markers):
        return "forensic"
    if (basis and basis not in _DIRECT) or any(m not in _DIRECT for m in markers):
        return "unverified"
    # The existing ledger API declares exact identities, including legacy CSVs
    # without a basis column. This is not authenticated exchange verification.
    return "direct"


def initialize_receipts(db: sqlite3.Connection) -> None:
    db.executescript("""
        CREATE TABLE IF NOT EXISTS deployment_provenance (
            strategy_id TEXT PRIMARY KEY, status TEXT NOT NULL, policy_version TEXT NOT NULL);
    """)
    # Old rows deliberately start unavailable: the old importer dropped notes.
    # Re-reading the source ledger, not guessing from the old row, revalidates it.
    db.execute("""INSERT OR IGNORE INTO deployment_provenance
        SELECT strategy_id,'unverified',? FROM deployments""", (RECEIPT_POLICY,))
    db.commit()


def record_provenance(db: sqlite3.Connection, strategy_id: str, provenance: dict[str, Any]) -> str:
    status = classify_provenance(provenance)
    db.execute("""INSERT INTO deployment_provenance VALUES (?,?,?)
        ON CONFLICT(strategy_id) DO UPDATE SET status=excluded.status,policy_version=excluded.policy_version
        WHERE deployment_provenance.status!=excluded.status
           OR deployment_provenance.policy_version!=excluded.policy_version""",
        (strategy_id, status, RECEIPT_POLICY))
    if status != "direct":
        # Sticky revocation retains all observations and both outcome origins.
        # A later unmarked CSV must not silently rehabilitate inferred linkage.
        db.execute("INSERT OR IGNORE INTO quarantines VALUES (?,?)",
                   ("deployment:" + strategy_id, "unconfirmed deployment provenance: " + status))
    return status


def receipt_eligible(db: sqlite3.Connection, strategy_id: str) -> bool:
    return db.execute("""SELECT 1 FROM deployment_provenance p
        WHERE p.strategy_id=? AND p.status='direct' AND p.policy_version=?
        AND NOT EXISTS (SELECT 1 FROM quarantines q WHERE q.identity='deployment:' || p.strategy_id)""",
        (strategy_id, RECEIPT_POLICY)).fetchone() is not None
