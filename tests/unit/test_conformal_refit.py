"""Retrain-time conformal refit must bind the quantile to the new model."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest

import retrain_meta_labeler as R
from neutralgrid.calibration.conformal_risk_control_v20260311 import (
    ConformalRiskController,
)


@pytest.fixture()
def workdir():
    path = Path(".pytest_local_tmp") / f"conformal_refit_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _oof() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=300).astype(float)
    p = np.clip(0.25 + 0.4 * y + rng.normal(0.0, 0.1, size=300), 0.01, 0.99)
    return y, p


class _StubLabeler:
    def __init__(self, scores):
        self._scores = scores

    def get_last_oof_scores(self):
        return self._scores


def test_refit_binds_quantile_to_new_model(monkeypatch, workdir: Path) -> None:
    monkeypatch.setattr(
        "neutralgrid.models.meta_labeler.get_deployed_artifact_version",
        lambda *args, **kwargs: "modelZ",
    )
    path = R.refit_conformal_quantile(
        _StubLabeler(_oof()), artifact_path=workdir / "conformal.json"
    )
    assert path is not None
    payload = json.loads(Path(path).read_text())
    assert payload["model_artifact_version"] == "modelZ"
    assert (
        ConformalRiskController.load(
            Path(path), expected_gate_type="meta_prob", expected_model_version="modelZ"
        )
        is not None
    )
    assert (
        ConformalRiskController.load(
            Path(path), expected_gate_type="meta_prob", expected_model_version="modelA"
        )
        is None
    )


def test_refit_skips_without_oof(monkeypatch, workdir: Path) -> None:
    monkeypatch.setattr(
        "neutralgrid.models.meta_labeler.get_deployed_artifact_version",
        lambda *args, **kwargs: "modelZ",
    )
    assert (
        R.refit_conformal_quantile(
            _StubLabeler(None), artifact_path=workdir / "conformal.json"
        )
        is None
    )


def test_refit_skips_without_model_version(monkeypatch, workdir: Path) -> None:
    monkeypatch.setattr(
        "neutralgrid.models.meta_labeler.get_deployed_artifact_version",
        lambda *args, **kwargs: None,
    )
    assert (
        R.refit_conformal_quantile(
            _StubLabeler(_oof()), artifact_path=workdir / "conformal.json"
        )
        is None
    )
