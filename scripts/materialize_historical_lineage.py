"""Materialize immutable historical HMM lineage and deployment-symbol cohorts.

Builds the training union (backtest + canonical/live rows), attaches the
deployment-time ``historical_lineage`` from raw sources, classifies symbols as
deployment-and-training or training-only, computes the realized-6h label, and
writes a deduplicated training-ready pool plus a full audit pool.

Unmatched historical rows become the literal ``unknown``; the active HMM is
never copied into ``historical_lineage``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from neutralgrid.training.data_generator import LabelConfig  # noqa: E402
from neutralgrid.training.historical_lineage import (  # noqa: E402
    DEPLOYMENT_AND_TRAINING,
    HISTORICAL_LINEAGE_COLUMN,
    UNKNOWN_LINEAGE,
    attach_historical_lineage,
    attach_symbol_cohort,
)
from neutralgrid.models.meta_labeler import ACTIVE_SNAPSHOT_META_FEATURES  # noqa: E402
from neutralgrid.training.meta_pool_contract import (  # noqa: E402
    AUTHORITATIVE_POOL_MANIFEST,
    POOL_CONTRACT_VERSION,
)
from neutralgrid.training.training_events import (  # noqa: E402
    assign_training_event_ids,
    deduplicate_labeled_events,
)
from neutralgrid.training.unified_training_builder import UnifiedTrainingBuilder  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _build_union(
    *, backtest_results_dir: Path, workbook: Path, snapshot_dir: Path,
    max_rows_per_symbol: int,
) -> pd.DataFrame:
    builder = UnifiedTrainingBuilder(
        backtest_results_dir=backtest_results_dir,
        snapshot_dir=snapshot_dir,
        label_config=LabelConfig(meta_hurdle_pct=3.0, sl_pct=-12.0, horizon_hours=6.0),
    )
    frame = builder.build_meta_labeler_pool(
        include_live_outcomes=True,
        use_canonical_simulation_labels=True,
        live_expired_bots_path=str(workbook),
        max_rows_per_symbol=int(max_rows_per_symbol),
    )
    if frame.empty:
        raise SystemExit("Union builder returned an empty training frame")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Existing union/finalized CSV; omit to build the union")
    parser.add_argument("--backtest-results-dir", type=Path, help="Finalized/raw backtest directory for --build-union")
    parser.add_argument("--snapshot-dir", type=Path, default=_ROOT / "data/training_snapshots")
    parser.add_argument("--workbook", required=True, type=Path, help="Canonical workbook used to build the union")
    parser.add_argument("--deployment-workbook", type=Path, help="Current deployment workbook for symbol reconciliation; defaults to --workbook")
    parser.add_argument("--source-manifest", type=Path, help="Source manifest for active HMM; defaults to artifact_manifest.json")
    parser.add_argument("--backtest-lineage", required=True, type=Path, help="Raw backtest CSV with original hmm_artifact_version")
    parser.add_argument("--canonical-lineage", required=True, type=Path, help="Canonical-original CSV with hmm_artifact_version")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pool-name", default="training_data_20261107.csv")
    parser.add_argument("--max-rows-per-symbol", type=int, default=0)
    parser.add_argument("--symbol-cohort", choices=["all", DEPLOYMENT_AND_TRAINING], default=DEPLOYMENT_AND_TRAINING)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.output_dir.exists() and not args.force:
        raise SystemExit(f"Output directory already exists: {args.output_dir} (use --force to replace)")
    if not args.workbook.exists():
        raise SystemExit(f"Workbook not found: {args.workbook}")
    deployment_workbook = args.deployment_workbook or args.workbook
    if not deployment_workbook.exists():
        raise SystemExit(f"Deployment workbook not found: {deployment_workbook}")

    if args.input is not None:
        frame = pd.read_csv(args.input, low_memory=False)
    else:
        if args.backtest_results_dir is None:
            raise SystemExit("--backtest-results-dir is required when --input is omitted")
        frame = _build_union(
            backtest_results_dir=args.backtest_results_dir,
            workbook=args.workbook,
            snapshot_dir=args.snapshot_dir,
            max_rows_per_symbol=args.max_rows_per_symbol,
        )
    if frame.empty:
        raise SystemExit("Input training frame is empty")

    frame, lineage_report = attach_historical_lineage(
        frame,
        backtest_lineage_csv=args.backtest_lineage,
        canonical_lineage_csv=args.canonical_lineage,
    )
    frame, symbol_report = attach_symbol_cohort(frame, workbook_path=deployment_workbook)
    frame = assign_training_event_ids(frame)
    if frame[HISTORICAL_LINEAGE_COLUMN].isna().any():
        raise SystemExit("Materialized historical_lineage contains nulls")
    if lineage_report.get("active_hmm_restamped"):
        raise SystemExit("Refusing to materialize: historical_lineage equals the active HMM for every row")

    import retrain_meta_labeler as rm  # local CLI module; target contract authority

    target_summary, labelable_mask, target = rm._compute_realized_fast_target_population(
        frame, pnl_col="net_pnl_pct"
    )
    if labelable_mask is None or target is None or target_summary["eligible_rows"] <= 0:
        raise SystemExit("Realized target found no labelable rows")
    frame["fast_winner_realized_target"] = np.nan
    frame.loc[labelable_mask, "fast_winner_realized_target"] = target.loc[labelable_mask].astype(int)

    full_pool = frame.copy()
    training_pool = frame.loc[labelable_mask].copy()
    training_pool, dedup_report = deduplicate_labeled_events(
        training_pool, label_column="fast_winner_realized_target"
    )
    if args.symbol_cohort == DEPLOYMENT_AND_TRAINING:
        training_pool = training_pool.loc[
            training_pool["symbol_cohort"].eq(DEPLOYMENT_AND_TRAINING)
        ].copy()
    if training_pool.empty:
        raise SystemExit("Materialized training pool is empty after dedup/cohort selection")
    if training_pool["candidate_id"].duplicated().any():
        raise SystemExit("Deduplicated training pool still has duplicate candidate_id rows")
    if not set(training_pool["fast_winner_realized_target"].unique()).issubset({0, 1}):
        raise SystemExit("Training pool has non-binary realized labels")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pool_path = args.output_dir / args.pool_name
    full_pool_path = args.output_dir / "materialized_full_pool_20261107.csv"
    _write_csv(training_pool, pool_path)
    _write_csv(full_pool, full_pool_path)
    pool_sha256 = _sha256(pool_path)

    if args.source_manifest is not None:
        if not args.source_manifest.exists():
            raise SystemExit(f"Source manifest not found: {args.source_manifest}")
        source_manifest = json.loads(args.source_manifest.read_text(encoding="utf-8"))
        active_hmm = source_manifest.get("active_hmm")
    else:
        manifest_path = _ROOT / "artifact_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        hmm = manifest.get("hmm") if isinstance(manifest.get("hmm"), dict) else {}
        active_hmm = {"artifact_version": hmm.get("active_version"), "artifact_dir": hmm.get("artifact_dir")}
    if not isinstance(active_hmm, dict) or not str(active_hmm.get("artifact_version", "")).strip():
        raise SystemExit("Could not resolve active_hmm.artifact_version")

    manifest_payload = {
        "pool_contract_version": POOL_CONTRACT_VERSION,
        "generation_mode": "fresh_full_pool",
        "full_pool": True,
        "source_path": str(args.input.resolve()) if args.input is not None else str(args.backtest_results_dir),
        "source_sha256": _sha256(args.input) if args.input is not None else None,
        "source_manifest_path": str(args.source_manifest.resolve()) if args.source_manifest else str(_ROOT / "artifact_manifest.json"),
        "active_hmm": active_hmm,
        "feature_cutoff_contract": "candidate_id_scan_time",
        "input_rows": int(len(frame)),
        "eligible_rows": int(len(training_pool)),
        "unique_eligible_candidate_ids": int(training_pool["candidate_id"].nunique()),
        "selected_features": list(ACTIVE_SNAPSHOT_META_FEATURES),
        "allow_active_feature_imputation": False,
        "missing_active_features": {},
        "historical_lineage_present": True,
        "historical_lineage_unknown_rows": int(
            (training_pool[HISTORICAL_LINEAGE_COLUMN] == UNKNOWN_LINEAGE).sum()
        ),
        "full_pool_historical_lineage_unknown_rows": int(lineage_report["unknown_rows"]),
        "historical_lineage_distinct_versions": int(lineage_report["distinct_versions"]),
        "historical_lineage_report": lineage_report,
        "symbol_universe_report": symbol_report,
        "training_symbol_cohort": args.symbol_cohort,
        "dedup_report": dedup_report,
        "realized_target_summary": target_summary,
        "pool_file": pool_path.name,
        "pool_sha256": pool_sha256,
        "full_pool_file": full_pool_path.name,
        "full_pool_sha256": _sha256(full_pool_path),
    }
    _write_json(args.output_dir / AUTHORITATIVE_POOL_MANIFEST, manifest_payload)

    reconciliation = {
        "schema": "historical_lineage_materialization_v1",
        "workbook_path": str(deployment_workbook.resolve()),
        "workbook_sha256": _sha256(deployment_workbook),
        "workbook_bound_in_pool_manifest": False,
        "note": "Workbook hash is recorded for provenance; manifest binding is deferred until an accuracy test proves value.",
        "lineage": lineage_report,
        "symbol_universe": symbol_report,
        "dedup": dedup_report,
        "realized_target": target_summary,
        "full_pool_rows": int(len(full_pool)),
        "training_pool_rows": int(len(training_pool)),
        "unknown_rows": int(lineage_report["unknown_rows"]),
    }
    _write_json(args.output_dir / "historical_lineage_reconciliation.json", reconciliation)

    print(json.dumps({
        "output_dir": str(args.output_dir.resolve()),
        "pool_file": pool_path.name,
        "full_pool_rows": len(full_pool),
        "training_rows": len(training_pool),
        "positive_count": int(training_pool["fast_winner_realized_target"].sum()),
        "negative_count": int((1 - training_pool["fast_winner_realized_target"]).sum()),
        "unknown_rows": int(lineage_report["unknown_rows"]),
        "distinct_versions": int(lineage_report["distinct_versions"]),
        "dedup": {k: dedup_report[k] for k in (
            "duplicate_groups", "conflicting_groups", "conflicting_rows_excluded",
            "duplicate_rows_collapsed", "source_precedence_applied_groups"
        )},
        "symbol_cohort": args.symbol_cohort,
        "symbol_intersection": symbol_report["intersection"],
        "training_only": symbol_report["training_only"],
        "deployment_only": symbol_report["deployment_only"],
        "pool_sha256": pool_sha256,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
