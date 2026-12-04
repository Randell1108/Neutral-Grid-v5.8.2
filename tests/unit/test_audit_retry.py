"""Mocked retry-budget and structured-error regressions."""

from __future__ import annotations

from unittest.mock import AsyncMock

import httpx
import pytest

from neutralgrid.api.binance_client import BinanceAPIError, BinanceClient


def _client(responses):
    client = object.__new__(BinanceClient)
    client.base_url = "https://example.invalid"
    client._circuit_open_until = 0.0
    client._check_rate_limit = AsyncMock()
    client._update_weight_from_response = AsyncMock()
    transport = AsyncMock()
    transport.get.side_effect = responses
    transport.post.side_effect = responses
    client._get_client = AsyncMock(return_value=transport)
    client.sync_time = AsyncMock()
    return client, transport


def _response(code, status=400):
    return httpx.Response(status, json={"code": code, "msg": "mock error"},
                          request=httpx.Request("GET", "https://example.invalid/test"))


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "POST"])
@pytest.mark.parametrize("code", [-1021, -1022])
async def test_exhausted_timestamp_error_retains_structured_error(method, code):
    client, transport = _client([_response(code)])
    with pytest.raises(BinanceAPIError) as caught:
        await client._do_request(method, "/test", {"symbol": "TEST"}, False, 0)
    assert caught.value.code == code
    assert caught.value.status == 400
    assert caught.value.endpoint == "/test"
    assert caught.value.params_snippet == "{'symbol': 'TEST'}"
    assert isinstance(caught.value.__cause__, httpx.HTTPStatusError)
    client.sync_time.assert_not_awaited()
    assert getattr(transport, method.lower()).await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [-1021, -1022])
async def test_timestamp_on_final_attempt_does_not_raise_stale_error(monkeypatch, code):
    monkeypatch.setattr("neutralgrid.api.binance_client.asyncio.sleep", AsyncMock())
    client, transport = _client([_response(-1000, 500), _response(code)])
    with pytest.raises(BinanceAPIError) as caught:
        await client._do_request("GET", "/test", {}, False, 1)
    assert caught.value.code == code
    assert caught.value.status == 400
    assert transport.get.await_count == 2
    client.sync_time.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [-1021, -1022])
async def test_timestamp_with_budget_syncs_once_and_succeeds(code):
    success = httpx.Response(200, json={"ok": True}, request=httpx.Request(
        "GET", "https://example.invalid/test"))
    client, transport = _client([_response(code), success])
    assert await client._do_request("GET", "/test", {}, False, 1) == {"ok": True}
    assert transport.get.await_count == 2
    client.sync_time.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_fails", [False, True])
async def test_repeated_timestamp_error_does_not_reset_budget(sync_fails):
    client, transport = _client([_response(-1021), _response(-1021)])
    if sync_fails:
        client.sync_time.side_effect = RuntimeError("mock sync failure")
    with pytest.raises(BinanceAPIError) as caught:
        await client._do_request("GET", "/test", {}, False, 3)
    assert caught.value.code == -1021
    assert transport.get.await_count == 2
    client.sync_time.assert_awaited_once()
