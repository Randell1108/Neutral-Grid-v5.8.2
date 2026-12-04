"""Conformal quantile must be bound to the model that produced its scores."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest

from neutralgrid.calibration.conformal_risk_control_v20260311 import (
    ConformalQuantile,
    ConformalRiskController,
)


@pytest.fixture()
def workdir():
    """Workspace-local scratch dir (tmp_path is unavailable under the harness)."""
    path = Path(".pytest_local_tmp") / f"conformal_binding_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _scores(seed: int, offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=400).astype(float)
    p = np.clip(0.2 + 0.4 * y + rng.normal(0.0, 0.1, size=400) + offset, 0.01, 0.99)
    return y, p


def test_fit_records_model_version(workdir: Path) -> None:
    y, p = _scores(1)
    ctrl = ConformalRiskController()
    quantile = ctrl.fit(y, p, gate_type="meta_prob", model_artifact_version="20261128_070920")
    assert quantile.model_artifact_version == "20261128_070920"

    path = workdir / "conformal.json"
    ctrl.save(quantile, path)
    payload = json.loads(path.read_text())
    assert payload["model_artifact_version"] == "20261128_070920"


def test_load_accepts_matching_model(workdir: Path) -> None:
    y, p = _scores(2)
    ctrl = ConformalRiskController()
    path = workdir / "conformal.json"
    ctrl.save(ctrl.fit(y, p, model_artifact_version="modelA"), path)

    loaded = ConformalRiskController.load(
        path, expected_gate_type="meta_prob", expected_model_version="modelA"
    )
    assert loaded is not None
    assert loaded.model_artifact_version == "modelA"


def test_load_refuses_mismatched_model(workdir: Path) -> None:
    y, p = _scores(3)
    ctrl = ConformalRiskController()
    path = workdir / "conformal.json"
    ctrl.save(ctrl.fit(y, p, model_artifact_version="modelA"), path)

    assert (
        ConformalRiskController.load(
            path, expected_gate_type="meta_prob", expected_model_version="modelB"
        )
        is None
    )


def test_load_refuses_unbound_artifact_when_model_expected(workdir: Path) -> None:
    """An artifact written before model binding existed cannot be proven current."""
    y, p = _scores(4)
    ctrl = ConformalRiskController()
    path = workdir / "conformal.json"
    ctrl.save(ctrl.fit(y, p, model_artifact_version=None), path)

    assert (
        ConformalRiskController.load(
            path, expected_gate_type="meta_prob", expected_model_version="modelA"
        )
        is None
    )
    # Backward compatibility: no declared model means no binding check.
    assert ConformalRiskController.load(path) is not None


def test_should_deploy_reports_bound_model() -> None:
    quantile = ConformalQuantile(
        quantile_value=0.5,
        alpha=0.2,
        n_calibration=100,
        coverage_guarantee=0.79,
        computed_at_utc="2026-11-28T00:00:00+00:00",
        gate_type="meta_prob",
        model_artifact_version="modelA",
    )
    deploy, details = ConformalRiskController().should_deploy(0.6, quantile)
    assert deploy is True
    assert details["model_artifact_version"] == "modelA"
