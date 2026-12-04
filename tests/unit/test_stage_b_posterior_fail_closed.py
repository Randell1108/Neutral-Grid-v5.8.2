"""Gate 4 must not fail open to the loosest tier when posteriors are unusable."""

from __future__ import annotations

import numpy as np

from neutralgrid.core.config import TwoStageConfig
from neutralgrid.scanner.two_stage_selector import TwoStageSelector


def _base_kwargs() -> dict:
    return dict(
        hard_gate_passed=True,
        hard_gate_reason="hard_gate_pass",
        tos=100.0,
        position_size_fraction=0.20,
        range_prob=0.40,
        trend_prob=0.50,
        meta_prob=None,
        symbol="TESTUSDT",
    )


def test_missing_posteriors_use_configured_deployment_floor() -> None:
    cfg = TwoStageConfig(meta_gate_enabled=False)
    selector = TwoStageSelector(cfg)

    for posteriors in (None, [], np.array([]), np.array([np.nan, np.nan])):
        result = selector.approve(posteriors=posteriors, **_base_kwargs())
        assert result.approved is False, posteriors
        assert any(
            code.startswith("range_prob_below_threshold")
            for code in result.rejection_codes
        )


def test_valid_posteriors_allow_entropy_tier() -> None:
    cfg = TwoStageConfig(meta_gate_enabled=False)
    selector = TwoStageSelector(cfg)

    result = selector.approve(
        posteriors=np.array([0.97, 0.01, 0.01, 0.01]), **_base_kwargs()
    )
    assert result.approved is True
    assert result.details["entropy_adaptive_threshold"] <= cfg.min_range_prob


def _survival_kwargs(**overrides) -> dict:
    kwargs = dict(
        hard_gate_passed=True,
        hard_gate_reason="hard_gate_pass",
        tos=100.0,
        position_size_fraction=0.20,
        range_prob=None,
        trend_prob=0.50,
        meta_prob=None,
        symbol="TESTUSDT",
        micro_osc_bypass=True,
        micro_osc_score=0.90,
    )
    kwargs.update(overrides)
    return kwargs


def test_survival_gate_names_the_post_grid_measurement() -> None:
    selector = TwoStageSelector(TwoStageConfig(meta_gate_enabled=False))
    result = selector.approve(
        survival_prob=0.70, scan_survival_prob=0.62, **_survival_kwargs()
    )
    assert result.approved is True
    assert result.details["gate4_survival_measurement"] == "post_grid"
    assert result.details["gate4_survival_prob"] == 0.70
    assert result.details["gate4_scan_survival_prob"] == 0.62


def test_survival_gate_rejects_on_post_grid_despite_scan_pass() -> None:
    selector = TwoStageSelector(TwoStageConfig(meta_gate_enabled=False))
    result = selector.approve(
        survival_prob=0.40, scan_survival_prob=0.90, **_survival_kwargs()
    )
    assert result.approved is False
    assert any(
        code.startswith("micro_osc_survival_below_min")
        for code in result.rejection_codes
    )
    assert result.details["gate4_scan_survival_prob"] == 0.90


def test_bypass_and_gate_survival_thresholds_are_independent() -> None:
    from neutralgrid.core.config import MicroOscConfig

    cfg = MicroOscConfig(min_bypass_survival_prob=0.50)
    assert cfg.min_survival_prob == 0.60
    assert cfg.min_bypass_survival_prob == 0.50
