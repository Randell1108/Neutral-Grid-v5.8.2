"""Run an explicit frozen-manifest static-HMM research evaluation offline."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def require_clean_research_root(root: Path) -> None:
    """Reject dotenv entries using metadata only, before application imports."""
    try:
        (root / ".env").lstat()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise RuntimeError("Cannot establish absence of research-root .env") from exc
    raise ValueError("Research-root .env entry is forbidden for offline evaluation")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        require_clean_research_root(ROOT)
        os.environ["NEUTRALGRID_BASE_DIR"] = str(ROOT)
        sys.path.insert(0, str(ROOT / "src"))
        from neutralgrid.validation.chronological_hmm import run_manifest

        result = run_manifest(args.manifest, args.output)
    except Exception as exc:
        print(json.dumps({"status": "not_evaluated", "exception": type(exc).__name__, "reason": str(exc)}))
        return 2
    print(json.dumps({key:result[key] for key in ("status", "artifact_version", "forecast_pairs", "evaluated_symbols", "utc_days")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
