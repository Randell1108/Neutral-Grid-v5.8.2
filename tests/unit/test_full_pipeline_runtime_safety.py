from __future__ import annotations

import logging
import math

import pandas as pd
import pytest

from run_full_pipeline import (
    _apply_deployment_sizing,
    _assert_ready_deployment_sizing,
    _close_client_safely,
)


class _ClosingClient:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.closed = False

    async def close(self) -> None:
        self.closed = True
        if self.fail:
            raise RuntimeError("close failed")


@pytest.mark.asyncio
async def test_close_client_safely_closes_client() -> None:
    client = _ClosingClient()

    await _close_client_safely(client)

    assert client.closed is True


@pytest.mark.asyncio
async def test_close_client_safely_preserves_primary_failure(caplog: pytest.LogCaptureFixture) -> None:
    client = _ClosingClient(fail=True)
    caplog.set_level(logging.WARNING, logger="full_pipeline")

    await _close_client_safely(client)

    assert client.closed is True
    assert "Failed to close Binance client cleanly" in caplog.text


def test_http_request_line_loggers_do_not_emit_info() -> None:
    assert logging.getLogger("httpx").getEffectiveLevel() >= logging.WARNING
    assert logging.getLogger("httpcore").getEffectiveLevel() >= logging.WARNING


def test_deployment_sizing_rejects_invalid_rows_without_blocking_valid_siblings() -> None:
    fractions = [0.10, None, float("nan"), "bad", float("inf"), -0.1, 1.1, 0.0, 0.20]
    frame = pd.DataFrame({
        "capital_fraction": fractions,
        "deployment_ready": True,
        "deployment_status": "ready",
        "deployment_override": True,
    })

    result = _apply_deployment_sizing(frame, base_capital=400.0)

    assert result.loc[0, "deployment_ready"]
    assert result.loc[0, "deploy_margin_usdt"] == 40.0
    assert result.loc[8, "deployment_ready"]
    assert result.loc[8, "deploy_margin_usdt"] == 80.0
    for index in range(1, 7):
        assert not result.loc[index, "deployment_ready"]
        assert result.loc[index, "deployment_status"] == "invalid_sizing"
        assert not result.loc[index, "deployment_override"]
        assert math.isnan(result.loc[index, "deploy_margin_usdt"])
        assert result.loc[index, "deployment_sizing_error"]
    assert not result.loc[7, "deployment_ready"]
    assert result.loc[7, "deploy_margin_usdt"] == 0.0
    _assert_ready_deployment_sizing(result)


def test_ready_sizing_invariant_rejects_publication_bypass() -> None:
    frame = pd.DataFrame({
        "capital_fraction": [float("nan")],
        "capital_base_usdt": [400.0],
        "deploy_margin_usdt": [400.0],
        "deployment_ready": [True],
    })

    with pytest.raises(ValueError, match="deployment-ready sizing"):
        _assert_ready_deployment_sizing(frame)
