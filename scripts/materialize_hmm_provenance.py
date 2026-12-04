#!/usr/bin/env python3
"""Materialize normalized provenance for sealed HMM artifacts (no retraining).

Writes one sidecar per sealed bundle under ROOT/provenance/hmm and rebuilds the
comparison index. The sealed artifact directory and its bundle contract are
never modified; the sidecar is deterministic, so re-running is a no-op when
nothing changed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from neutralgrid.models.hmm.provenance import (
    build_hmm_provenance,
    materialize_hmm_provenance,
    provenance_path,
)


def _bundles(hmm_root: Path):
    for candidate in sorted(hmm_root.iterdir()):
        if candidate.is_dir() and candidate.name.startswith("rolling_180d_"):
            yield candidate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hmm-root",
        type=Path,
        default=_ROOT / "artifacts" / "hmm",
        help="Directory containing sealed rolling_180d_* HMM bundles.",
    )
    parser.add_argument(
        "--provenance-root",
        type=Path,
        default=_ROOT / "artifacts" / "provenance" / "hmm",
        help="Directory for provenance sidecars and the index.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify sidecars match the bundles without writing anything.",
    )
    args = parser.parse_args()
    hmm_root = Path(args.hmm_root)
    provenance_root = Path(args.provenance_root)
    if not hmm_root.is_dir():
        print(f"HMM root not found: {hmm_root}", file=sys.stderr)
        return 2

    if args.check:
        missing = 0
        stale = 0
        for bundle in _bundles(hmm_root):
            target = provenance_path(provenance_root, bundle.name)
            if not target.is_file():
                missing += 1
                print(f"MISSING {bundle.name}")
                continue
            try:
                existing = json.loads(target.read_text(encoding="utf-8"))
                current = build_hmm_provenance(bundle)
            except (OSError, ValueError) as exc:
                stale += 1
                print(f"UNREADABLE {bundle.name}: {exc}")
                continue
            if existing.get("content_sha256") != current["content_sha256"]:
                stale += 1
                print(f"STALE {bundle.name}")
        print(f"check: missing={missing} stale={stale}")
        return 0 if missing == 0 and stale == 0 else 1

    counts = materialize_hmm_provenance(hmm_root, provenance_root)
    print(
        json.dumps(
            {
                "counts": counts,
                "provenance_root": str(provenance_root),
                "index": str(provenance_root / "index.json"),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
