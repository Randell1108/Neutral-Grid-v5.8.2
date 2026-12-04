from __future__ import annotations

import asyncio
import json
import socket
from types import SimpleNamespace
from typing import Any

import aiohttp
import pytest
from aiohttp import web

from neutralgrid.api.binance_client import BinanceClient


class _LifecycleSocket:
    def __init__(self, frames: list[tuple[aiohttp.WSMsgType, Any]]) -> None:
        self.frames = list(frames)
        self.sent: list[dict[str, Any]] = []
        self.close_code = 1006
        self.receives = 0

    async def __aenter__(self) -> _LifecycleSocket:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)

    async def receive(self) -> Any:
        self.receives += 1
        if not self.frames:
            await asyncio.Event().wait()
        frame_type, data = self.frames.pop(0)
        if frame_type == aiohttp.WSMsgType.TEXT and isinstance(data, dict):
            data = dict(data)
            data.setdefault("id", self.sent[0]["id"])
            data = json.dumps(data)
        return SimpleNamespace(type=frame_type, data=data)


def _mock_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    frames: list[tuple[aiohttp.WSMsgType, Any]],
) -> tuple[BinanceClient, _LifecycleSocket]:
    websocket = _LifecycleSocket(frames)

    class Session:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> Session:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        def ws_connect(self, *args: Any, **kwargs: Any) -> _LifecycleSocket:
            return websocket

    monkeypatch.setattr(aiohttp, "ClientSession", Session)
    monkeypatch.setattr(aiohttp, "TCPConnector", lambda **kwargs: None)
    return BinanceClient(api_key="fixture-api-key", api_secret="fixture-secret"), websocket


@pytest.mark.asyncio
async def test_lifecycle_control_frames_do_not_replace_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, websocket = _mock_lifecycle(monkeypatch, [
        (aiohttp.WSMsgType.PING, b"fixture-control"),
        (aiohttp.WSMsgType.PONG, b"fixture-control"),
        (aiohttp.WSMsgType.TEXT, {"status": 200, "result": {"listenKey": "fixture-listen-key"}}),
    ])

    assert await client.start_user_data_stream() == "fixture-listen-key"
    assert websocket.receives == 3
    assert len(websocket.sent) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("frame_type", [aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.BINARY])
async def test_lifecycle_non_text_diagnostics_withhold_frame_data(
    monkeypatch: pytest.MonkeyPatch, frame_type: aiohttp.WSMsgType,
) -> None:
    client, _ = _mock_lifecycle(monkeypatch, [(frame_type, "fixture-sensitive-frame")])

    with pytest.raises(ValueError, match="non-text frame") as caught:
        await client.start_user_data_stream()

    diagnostic = getattr(caught.value, "diagnostic")()
    assert diagnostic["failure_kind"] == "non_text_frame"
    assert diagnostic["frame_type"] == frame_type.name
    assert diagnostic["close_code"] == 1006
    assert "fixture" not in str(caught.value)
    assert "fixture" not in json.dumps(diagnostic)


@pytest.mark.asyncio
async def test_lifecycle_rejection_keeps_safe_status_and_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, websocket = _mock_lifecycle(monkeypatch, [(aiohttp.WSMsgType.TEXT, {
        "status": 401, "error": {"code": -2015, "msg": "fixture-sensitive-server-message"},
    })])

    with pytest.raises(ValueError, match="status=401, code=-2015") as caught:
        await client.start_user_data_stream()

    diagnostic = getattr(caught.value, "diagnostic")()
    assert diagnostic["failure_kind"] == "response_rejected"
    assert diagnostic["response_status"] == 401
    assert diagnostic["binance_error_code"] == -2015
    assert "fixture" not in str(caught.value)
    assert len(websocket.sent) == 1


@pytest.mark.asyncio
async def test_lifecycle_untrusted_status_and_code_are_not_rendered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _mock_lifecycle(monkeypatch, [(aiohttp.WSMsgType.TEXT, {
        "status": "fixture-sensitive-status", "error": {"code": "fixture-sensitive-code"},
    })])

    with pytest.raises(ValueError) as caught:
        await client.start_user_data_stream()

    assert "fixture" not in str(caught.value)


@pytest.mark.asyncio
async def test_lifecycle_control_frames_have_a_finite_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, websocket = _mock_lifecycle(monkeypatch, [(aiohttp.WSMsgType.PONG, b"fixture-control")] * 20)

    with pytest.raises(ValueError) as caught:
        await client.start_user_data_stream()

    assert getattr(caught.value, "diagnostic")()["failure_kind"] == "control_frame_limit"
    assert websocket.receives <= 5


@pytest.mark.asyncio
async def test_lifecycle_response_wait_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neutralgrid.api.binance_client as module
    monkeypatch.setattr(module, "_USER_DATA_LIFECYCLE_TIMEOUT_SECONDS", 0.01, raising=False)
    client, _ = _mock_lifecycle(monkeypatch, [])

    with pytest.raises(ValueError) as caught:
        await asyncio.wait_for(client.start_user_data_stream(), timeout=0.5)

    assert getattr(caught.value, "diagnostic")()["failure_kind"] == "timeout"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "failure_kind"),
    [
        ("fixture-invalid-json", "invalid_json"),
        ({"id": "fixture-wrong-request", "status": 200, "result": {}}, "invalid_response"),
        ({"status": 200, "result": "fixture-sensitive-result"}, "invalid_result"),
        ({"status": True, "result": {"listenKey": "fixture-listen-key"}}, "response_rejected"),
    ],
)
async def test_lifecycle_malformed_response_remains_fail_closed(
    monkeypatch: pytest.MonkeyPatch, payload: Any, failure_kind: str,
) -> None:
    client, _ = _mock_lifecycle(monkeypatch, [(aiohttp.WSMsgType.TEXT, payload)])

    with pytest.raises(ValueError) as caught:
        await client.start_user_data_stream()

    assert getattr(caught.value, "diagnostic")()["failure_kind"] == failure_kind
    assert "fixture" not in str(caught.value)


@pytest.mark.asyncio
async def test_listen_key_lifecycle_uses_current_websocket_api(
) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    calls: list[dict[str, Any]] = []
    listen_key = "secret-listen-key"

    async def lifecycle(request: web.Request) -> web.WebSocketResponse:
        websocket = web.WebSocketResponse()
        await websocket.prepare(request)
        payload = await websocket.receive_json()
        calls.append(payload)
        method = payload["method"]
        result = (
            {"listenKey": listen_key}
            if method in {"userDataStream.start", "userDataStream.ping"}
            else {}
        )
        await websocket.send_json(
            {"id": payload["id"], "status": 200, "result": result}
        )
        await websocket.close()
        return websocket

    app = web.Application()
    app.router.add_get("/ws-fapi/v1", lifecycle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    client = BinanceClient(
        api_key="api-key",
        api_secret="api-secret",
        user_data_ws_api_url=f"ws://127.0.0.1:{port}/ws-fapi/v1",
    )
    try:
        observed_key = await client.start_user_data_stream()
        await client.keepalive_user_data_stream(observed_key)
        await client.close_user_data_stream(observed_key)
    finally:
        await client.close()
        await runner.cleanup()

    assert observed_key == listen_key
    assert [item["method"] for item in calls] == [
        "userDataStream.start",
        "userDataStream.ping",
        "userDataStream.stop",
    ]
    assert all(item["params"] == {"apiKey": "api-key"} for item in calls)
    assert len({item["id"] for item in calls}) == 3


@pytest.mark.asyncio
async def test_listen_key_lifecycle_fails_closed_without_api_key() -> None:
    client = BinanceClient(api_key="", api_secret="")
    client.api_key = ""

    with pytest.raises(ValueError, match="API key"):
        await client.start_user_data_stream()
    with pytest.raises(ValueError, match="API key"):
        await client.keepalive_user_data_stream("listen-key")
    with pytest.raises(ValueError, match="API key"):
        await client.close_user_data_stream("listen-key")


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [{}, {"listenKey": ""}, [], None])
async def test_start_user_data_stream_rejects_invalid_response(
    payload: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = BinanceClient(api_key="api-key", api_secret="")

    async def fake_ws_call(method: str) -> Any:
        assert method == "userDataStream.start"
        return payload

    monkeypatch.setattr(client, "_user_data_stream_ws_call", fake_ws_call)

    with pytest.raises(ValueError, match="response"):
        await client.start_user_data_stream()


@pytest.mark.asyncio
async def test_keepalive_rejects_changed_listen_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = BinanceClient(api_key="api-key", api_secret="")

    async def fake_ws_call(method: str) -> dict[str, str]:
        assert method == "userDataStream.ping"
        return {"listenKey": "different-key"}

    monkeypatch.setattr(client, "_user_data_stream_ws_call", fake_ws_call)

    with pytest.raises(ValueError, match="different listenKey"):
        await client.keepalive_user_data_stream("expected-key")
