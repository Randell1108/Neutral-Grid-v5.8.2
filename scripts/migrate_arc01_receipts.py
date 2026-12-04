"""Back up and revalidate stored ARC receipts without replaying or changing requests."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from neutralgrid.backtest.arc01_artifact import publish_shadow_artifact, load_shadow_artifact
from neutralgrid.backtest.arc01_shadow import ShadowStore, ingest_deployment_links
from neutralgrid.backtest.shadow_approved import assert_diagnostic_output_root
from neutralgrid.core.config import get_config


def migrate_receipts(root: Path, linkage: Path, backup: Path) -> dict[str, Any]:
    root = assert_diagnostic_output_root(root, get_config().base_dir)
    pointer = json.loads((root / "shadow_artifact.json").read_bytes())
    digest = pointer["sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid prior artifact pointer")
    raw = (root / "artifacts" / (digest + ".json")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("prior artifact digest mismatch")
    bundle = json.loads(raw)
    if bundle.get("schema") not in {"arc01_collector_artifact_v1", "arc01_collector_artifact_v2"}:
        raise ValueError("unsupported prior artifact")
    backup = backup.resolve()
    if backup == root or root in backup.parents or backup in root.parents:
        raise ValueError("backup must be separate from the collector")
    backup.mkdir(parents=True, exist_ok=False)
    with closing(sqlite3.connect((root / "evidence.sqlite3").as_uri() + "?mode=ro", uri=True)) as source:
        with closing(sqlite3.connect(backup / "evidence.sqlite3")) as dest:
            source.backup(dest)
    for path in root.iterdir():
        if path.name.startswith("evidence.sqlite3"):
            continue
        if path.is_dir():
            shutil.copytree(path, backup / path.name)
        else:
            shutil.copy2(path, backup / path.name)
    with closing(sqlite3.connect((backup / "evidence.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        requests_before = db.execute("SELECT id,body FROM requests ORDER BY id").fetchall()
        simulations_before = db.execute("SELECT request_id,body FROM simulations ORDER BY request_id").fetchall()
    now = datetime.now(timezone.utc)
    with ShadowStore(root / "evidence.sqlite3") as store:
        links_valid = True
        error = None
        try:
            if not linkage.is_file():
                raise ValueError("receipt migration requires the original linkage source")
            ingest_deployment_links(store, linkage, now=now)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            links_valid, error = False, str(exc)
        assert [tuple(r) for r in store.db.execute("SELECT id,body FROM requests ORDER BY id")] == requests_before
        assert [tuple(r) for r in store.db.execute("SELECT request_id,body FROM simulations ORDER BY request_id")] == simulations_before
        summary = dict(bundle["summary"])
        summary.update(receipt_migration_at_utc=now.isoformat(), receipt_migration_error=error,
                       registered=0, simulated=0, pending=len(store.scheduled_requests()),
                       lifecycle=store.queue.counts())
        artifact = publish_shadow_artifact(store, root, summary, links_valid=links_valid)
        statuses = dict(store.db.execute("SELECT status,COUNT(*) FROM deployment_provenance GROUP BY status"))
    load_shadow_artifact(root)
    result = {"success": links_valid, "error": error, "backup": str(backup),
              "requests_preserved": len(requests_before), "simulations_preserved": len(simulations_before),
              "provenance_status_counts": statuses, "evidence_rows": len(artifact["evidence"]),
              "artifact_schema": artifact["schema"], "receipt_policy_version": artifact["receipt_policy_version"]}
    (backup / "migration_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shadow-dir", type=Path, required=True)
    parser.add_argument("--linkage", type=Path, required=True)
    parser.add_argument("--backup-dir", type=Path, required=True)
    args = parser.parse_args()
    result = migrate_receipts(args.shadow_dir, args.linkage, args.backup_dir)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
