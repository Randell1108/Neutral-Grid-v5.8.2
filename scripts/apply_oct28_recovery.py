"""Rebuild 15m stores from Binance Vision archives plus receipted Oct-28 rows.

Only the 92 symbols with a valid hash-bound October 28 receipt are touched.
Existing parquet data is preserved; missing daily archives after the current
store end are ingested; the Oct-28 REST rows fill the archive gap. A store is
written only if the merged result passes canonical coverage validation. The
previous parquet directory and manifest are backed up first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from neutralgrid.data.binance_vision.ingest import (  # noqa: E402
    KLINE_COLUMNS,
    ingest_zips,
    normalize_dataframe,
)
from neutralgrid.data.binance_vision.store import (  # noqa: E402
    load_parquet_range,
    normalize_kline_rows,
    parquet_root,
    write_partitioned,
)
from neutralgrid.data.binance_vision.validate import validate_kline_store  # noqa: E402

RECOVERY_SOURCE = "binance_vision_plus_receipted_binance_futures_rest"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_receipt(report: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    receipt = report["rest_receipt"]
    path = Path(receipt["path"])
    if not path.exists():
        raise ValueError(f"receipt missing: {path}")
    if _sha256(path) != receipt["sha256"]:
        raise ValueError(f"receipt hash mismatch: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    frame = pd.DataFrame(payload, columns=KLINE_COLUMNS)
    for column in KLINE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame = normalize_dataframe(frame)
    start = pd.Timestamp("2026-10-28T00:00:00Z")
    end = pd.Timestamp("2026-10-29T00:00:00Z")
    frame = frame.loc[frame["open_time"].ge(start) & frame["open_time"].lt(end)].copy()
    if len(frame) != int(report["rest_rows_inserted"]):
        raise ValueError(
            f"receipt row count mismatch for {report['symbol']}: "
            f"{len(frame)} != {report['rest_rows_inserted']}"
        )
    return frame, receipt


def _daily_archives_after(store_dir: Path, after: pd.Timestamp, through: pd.Timestamp) -> list[Path]:
    paths: list[Path] = []
    for path in (store_dir / "daily").glob("*.zip"):
        try:
            day = pd.Timestamp(path.stem[-10:], tz="UTC")
        except ValueError:
            continue
        if after.normalize() < day <= through.normalize():
            paths.append(path)
    return sorted(paths)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery-results", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=_ROOT / "data/cache/klines")
    parser.add_argument("--backup-dir", type=Path, default=_ROOT / "data/retrain_all_20261108/oct28_recovery/backup")
    parser.add_argument("--report", type=Path, default=_ROOT / "data/retrain_all_20261108/oct28_recovery/recovery_report.json")
    parser.add_argument("--through-date", default="2026-11-06")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    through = pd.Timestamp(args.through_date, tz="UTC")

    reports = json.loads(args.recovery_results.read_text(encoding="utf-8"))
    selected = [report for report in reports if report.get("status") == "valid"]
    if len(selected) != 92:
        raise SystemExit(f"Expected 92 valid recovery receipts, found {len(selected)}")
    args.backup_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for report in selected:
        symbol = str(report["symbol"])
        entry: dict[str, Any] = {"symbol": symbol, "status": "skipped"}
        try:
            receipt_frame, receipt = _load_receipt(report)
            root = parquet_root(str(args.cache_root), "futures_um", symbol, "15m")
            store_dir = root.parent
            existing = load_parquet_range(root)
            if existing.empty:
                entry["reason"] = "production_store_missing"
                results.append(entry)
                continue
            existing_times = pd.to_datetime(existing["open_time"], utc=True)
            after = existing_times.max()
            archive_paths = _daily_archives_after(store_dir, after, through)
            archive_hashes: dict[str, str] = {}
            for path in archive_paths:
                checksum = path.with_name(path.name + ".CHECKSUM")
                if not checksum.exists():
                    raise ValueError(f"archive checksum missing: {path}")
                digest = _sha256(path)
                if digest != checksum.read_text(encoding="utf-8").split()[0].lower():
                    raise ValueError(f"archive hash mismatch: {path}")
                archive_hashes[str(path)] = digest
            parts = [existing]
            if archive_paths:
                archive_frame, archive_report = ingest_zips(archive_paths)
                if archive_report.get("parse_errors"):
                    raise ValueError(f"archive parse errors: {archive_report['parse_errors']}")
                parts.append(archive_frame)
            parts.append(receipt_frame)
            merged = normalize_kline_rows(pd.concat(parts, ignore_index=True))
            check = validate_kline_store(merged, interval="15m", min_rows=17280)
            entry.update({
                "existing_rows": int(len(existing)),
                "existing_end_utc": str(after),
                "daily_archives": len(archive_paths),
                "receipt_rows": int(len(receipt_frame)),
                "rows_after": int(len(merged)),
                "validation": {"passed": bool(check.passed), "checks": check.checks, "metrics": check.metrics},
            })
            if not check.passed:
                entry["reason"] = "merged_store_failed_validation"
                results.append(entry)
                continue
            manifest_path = store_dir / "manifest.json"
            symbol_backup = args.backup_dir / symbol
            if symbol_backup.exists():
                shutil.rmtree(symbol_backup)
            symbol_backup.mkdir(parents=True, exist_ok=True)
            if manifest_path.exists():
                shutil.copy2(manifest_path, symbol_backup / "manifest.json")
            if root.exists():
                shutil.copytree(root, symbol_backup / "parquet")
            entry["backup_dir"] = str(symbol_backup)
            if not args.dry_run:
                write_partitioned(merged, root)
                manifest = (
                    json.loads(manifest_path.read_text(encoding="utf-8"))
                    if manifest_path.exists() else {}
                )
                manifest.update({
                    "schema_version": manifest.get("schema_version", "1.0.0"),
                    "symbol": symbol,
                    "interval": "15m",
                    "market": "futures_um",
                    "parquet_root": str(root),
                    "start_ms": int(pd.Timestamp(merged["open_time"].min()).timestamp() * 1000),
                    "end_ms": int(pd.Timestamp(merged["open_time"].max()).timestamp() * 1000),
                    "bar_count": int(len(merged)),
                    "gap_report": check.metrics["time_cadence"],
                    "validation_summary": {"passed": bool(check.passed), "checks": check.checks},
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                    "canonical_source": RECOVERY_SOURCE,
                    "source_receipts_path": str(args.recovery_results),
                    "source_receipts_sha256": _sha256(args.recovery_results),
                    "supplemental_rest": {
                        **receipt,
                        "inserted_rows": int(len(receipt_frame)),
                        "inserted_start_utc": str(receipt_frame["open_time"].min()),
                        "inserted_end_utc": str(receipt_frame["open_time"].max()),
                    },
                    "daily_archive_hashes": archive_hashes,
                })
                _write_json(manifest_path, manifest)
                after_frame = load_parquet_range(root)
                if len(after_frame) != len(merged):
                    raise ValueError(
                        f"round-trip row count mismatch: {len(after_frame)} != {len(merged)}"
                    )
                entry["manifest_sha256"] = _sha256(manifest_path)
            entry["status"] = "applied" if not args.dry_run else "dry_run_ok"
        except Exception as exc:  # keep processing; record exact failure
            entry["status"] = "error"
            entry["reason"] = f"{type(exc).__name__}:{exc}"
        results.append(entry)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "recovery_results": str(args.recovery_results),
        "recovery_results_sha256": _sha256(args.recovery_results),
        "cache_root": str(args.cache_root),
        "through_date": args.through_date,
        "dry_run": bool(args.dry_run),
        "selected": len(selected),
        "applied": sum(1 for item in results if item["status"] == "applied"),
        "dry_run_ok": sum(1 for item in results if item["status"] == "dry_run_ok"),
        "already_present": sum(1 for item in results if item["status"] == "already_present"),
        "failed": sum(1 for item in results if item["status"] in {"error", "skipped"}),
        "results": results,
    }
    _write_json(args.report, summary)
    print(json.dumps({k: summary[k] for k in (
        "selected", "applied", "dry_run_ok", "already_present", "failed"
    )}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
