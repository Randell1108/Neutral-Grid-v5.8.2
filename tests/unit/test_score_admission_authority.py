"""Policy A2: unpromoted profile score has ordering/telemetry authority only."""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from pathlib import Path

import pandas as pd
import pytest

from neutralgrid.scanner.enrich_grid_params import (
    EnrichConfig,
    resolve_admission_masks,
    score_admission_is_effective,
)
from neutralgrid.scanner.pattern_resolver import resolve_active_pattern_profile


@pytest.fixture()
def workdir():
    path = Path(".pytest_local_tmp") / f"score_authority_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _write_profile(profile_dir: Path, name: str = "pattern_profile.json") -> Path:
    profile = profile_dir / name
    profile.write_text("{}", encoding="utf-8")
    return profile


def test_bootstrap_without_current_json_is_unpromoted(workdir: Path) -> None:
    _write_profile(workdir)
    path, promoted = resolve_active_pattern_profile(workdir)
    assert promoted is False
    assert path.name == "pattern_profile.json"


def test_current_json_pointer_is_promoted(workdir: Path) -> None:
    profile = _write_profile(workdir, "pattern_profile_2026.json")
    digest = hashlib.sha256(profile.read_bytes()).hexdigest()
    (workdir / "current.json").write_text(
        json.dumps(
            {
                "active_pattern_profile": profile.name,
                "pattern_profile_sha256": digest,
            }
        ),
        encoding="utf-8",
    )
    path, promoted = resolve_active_pattern_profile(workdir)
    assert promoted is True
    assert path.name == profile.name


def test_corrupt_pointer_is_unpromoted_sentinel(workdir: Path) -> None:
    _write_profile(workdir)
    (workdir / "current.json").write_text("{not json", encoding="utf-8")
    path, promoted = resolve_active_pattern_profile(workdir)
    assert promoted is False
    assert not path.exists()


def test_pointer_to_declared_bootstrap_stays_unpromoted(workdir: Path) -> None:
    profile = _write_profile(workdir)
    digest = hashlib.sha256(profile.read_bytes()).hexdigest()
    (workdir / "current.json").write_text(
        json.dumps(
            {"active_pattern_profile": profile.name, "pattern_profile_sha256": digest}
        ),
        encoding="utf-8",
    )
    (workdir / "pattern_profile_bootstrap_manifest.json").write_text(
        json.dumps({"safety": {"unpromoted": True}}), encoding="utf-8"
    )
    path, promoted = resolve_active_pattern_profile(workdir)
    assert path.name == "pattern_profile.json"
    assert promoted is False


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": ["HIGHSCORE", "RANGEONLY", "BYPASS"],
            "score": [90.0, 10.0, 10.0],
            "range_prob": [0.01, 0.90, 0.01],
            "micro_osc_score": [0.0, 0.0, 0.90],
            "survival_prob": [0.10, 0.10, 0.90],
        }
    )


def test_score_admission_enabled_keeps_score_predicate() -> None:
    score_mask, range_mask, micro_mask = resolve_admission_masks(
        _frame(), EnrichConfig(), score_admission_enabled=True
    )
    assert score_mask.tolist() == [True, False, False]
    assert range_mask.tolist() == [False, True, False]
    assert micro_mask.tolist() == [False, False, True]


def test_withheld_score_authority_drops_score_predicate_only() -> None:
    score_mask, range_mask, micro_mask = resolve_admission_masks(
        _frame(), EnrichConfig(), score_admission_enabled=False
    )
    assert not score_mask.any()
    # Range and micro-oscillator admission remain authoritative.
    assert range_mask.tolist() == [False, True, False]
    assert micro_mask.tolist() == [False, False, True]
    eligible = score_mask | range_mask | micro_mask
    assert eligible.tolist() == [False, True, True]


def test_discovery_mode_keeps_legacy_score_admission() -> None:
    """Discovery mode exists to generate below-threshold training rows."""
    cfg = EnrichConfig(discovery_mode=True)
    score_mask, _, _ = resolve_admission_masks(
        _frame(), cfg, score_admission_enabled=False
    )
    assert score_mask.tolist() == [True, False, False]
    assert score_admission_is_effective(False, cfg) is True
    assert score_admission_is_effective(False, EnrichConfig()) is False
