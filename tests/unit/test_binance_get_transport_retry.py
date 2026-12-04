"""Bounded GET transport recovery without expanding mutation retries."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest

from neutralgrid.api.binance_client import BinanceClient


LEGACY_RETRY_ERRORS = (httpx.ConnectError, httpx.ReadTimeout, httpx.WriteTimeout)
GET_RETRY_ERRORS = LEGACY_RETRY_ERRORS + (
    httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ReadError,
    httpx.WriteError, httpx.CloseError, httpx.RemoteProtocolError,
)
PERMANENT_ERRORS = (
    httpx.LocalProtocolError, httpx.UnsupportedProtocol, httpx.ProxyError,
    httpx.DecodingError, ValueError,
)


def _client(side_effect):
    client = object.__new__(BinanceClient)
    client.base_url = "https://example.invalid"
    client._circuit_open_until = 0.0
    client._check_rate_limit = AsyncMock()
    client._update_weight_from_response = AsyncMock()
    transport = AsyncMock()
    transport.get.side_effect = side_effect
    transport.post.side_effect = side_effect
    client._get_client = AsyncMock(return_value=transport)
    return client, transport


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", GET_RETRY_ERRORS)
async def test_get_recovers_after_transient_transport_failure(monkeypatch, error_type):
    sleep = AsyncMock()
    monkeypatch.setattr("neutralgrid.api.binance_client.asyncio.sleep", sleep)
    response = httpx.Response(200, json={"ok": True}, request=httpx.Request(
        "GET", "https://example.invalid/test"))
    client, transport = _client([error_type("injected"), response])

    assert await client._request("/test", max_retries=2) == {"ok": True}
    assert transport.get.await_count == 2
    transport.post.assert_not_awaited()
    sleep.assert_awaited_once_with(1)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "POST"])
@pytest.mark.parametrize("error_type", GET_RETRY_ERRORS)
async def test_retry_exhaustion_preserves_error_and_post_policy(monkeypatch, method, error_type):
    sleep = AsyncMock()
    monkeypatch.setattr("neutralgrid.api.binance_client.asyncio.sleep", sleep)
    failure = error_type("injected")
    client, transport = _client(failure)

    with pytest.raises(error_type) as caught:
        await client._do_request(method, "/test", {}, False, 2)

    retries = method == "GET" or error_type in LEGACY_RETRY_ERRORS
    assert caught.value is failure
    assert getattr(transport, method.lower()).await_count == (3 if retries else 1)
    assert [call.args for call in sleep.await_args_list] == ([(1,), (2,)] if retries else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "POST"])
@pytest.mark.parametrize("error_type", GET_RETRY_ERRORS)
async def test_zero_retry_budget_makes_one_attempt(monkeypatch, method, error_type):
    sleep = AsyncMock()
    monkeypatch.setattr("neutralgrid.api.binance_client.asyncio.sleep", sleep)
    client, transport = _client(error_type("injected"))

    with pytest.raises(error_type):
        await client._do_request(method, "/test", {}, False, 0)

    assert getattr(transport, method.lower()).await_count == 1
    sleep.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "POST"])
@pytest.mark.parametrize("error_type", PERMANENT_ERRORS)
async def test_other_failures_are_not_retried(monkeypatch, method, error_type):
    sleep = AsyncMock()
    monkeypatch.setattr("neutralgrid.api.binance_client.asyncio.sleep", sleep)
    failure = error_type("injected")
    client, transport = _client(failure)

    with pytest.raises(error_type) as caught:
        await client._do_request(method, "/test", {}, False, 2)

    assert caught.value is failure
    assert getattr(transport, method.lower()).await_count == 1
    sleep.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "POST"])
@pytest.mark.parametrize("during_backoff", [False, True])
async def test_cancellation_propagates_without_another_attempt(monkeypatch, method, during_backoff):
    sleep = AsyncMock(side_effect=asyncio.CancelledError())
    monkeypatch.setattr("neutralgrid.api.binance_client.asyncio.sleep", sleep)
    failure = httpx.ReadTimeout("injected") if during_backoff else asyncio.CancelledError()
    client, transport = _client(failure)

    with pytest.raises(asyncio.CancelledError):
        await client._do_request(method, "/test", {}, False, 2)

    assert getattr(transport, method.lower()).await_count == 1
    assert sleep.await_count == int(during_backoff)
