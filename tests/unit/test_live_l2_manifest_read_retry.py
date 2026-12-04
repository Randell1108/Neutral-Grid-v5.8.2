from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from neutralgrid.data.diff_depth import MANIFEST_SCHEMA_VERSION
from neutralgrid.live.decision.l2_risk import (
    L2RiskError,
    L2StreamRef,
    load_validated_l2_manifest,
)


@pytest.fixture
def manifest(tmp_path: Path) -> tuple[Path, dict[str, Any], datetime]:
    now = datetime(2026, 10, 27, 19, 0, tzinfo=timezone.utc)
    path = tmp_path / "manifest.json"
    payload: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "symbol": "TESTUSDT",
        "run_id": "run-1",
        "status": "running",
        "current_phase": "live",
        "updated_at_utc": now.isoformat(),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path, payload, now


def _ref(path: Path) -> L2StreamRef:
    return L2StreamRef(
        feature_path=path.parent / "l2_risk_snapshots.jsonl",
        manifest_path=path,
        symbol="TESTUSDT",
        run_id="run-1",
        max_age_seconds=15,
    )


def _deny_then_read(
    monkeypatch: pytest.MonkeyPatch, path: Path, failures: int
) -> tuple[list[Path], list[float]]:
    original = Path.read_text
    calls: list[Path] = []
    delays: list[float] = []

    def read(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == path:
            calls.append(self)
            if len(calls) <= failures:
                raise PermissionError(13, "simulated busy manifest", str(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(time, "sleep", delays.append)
    return calls, delays


@pytest.mark.parametrize("failures", [1, 3])
def test_transient_denial_rereads_exact_manifest(
    manifest: tuple[Path, dict[str, Any], datetime],
    monkeypatch: pytest.MonkeyPatch,
    failures: int,
) -> None:
    path, payload, now = manifest
    calls, delays = _deny_then_read(monkeypatch, path, failures)

    assert load_validated_l2_manifest(_ref(path), now=now) == payload
    assert len(calls) == failures + 1
    assert delays == [0.05, 0.1, 0.2][:failures]


def test_persistent_denial_exhausts_small_budget_and_fails_closed(
    manifest: tuple[Path, dict[str, Any], datetime],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, _, now = manifest
    calls, delays = _deny_then_read(monkeypatch, path, 100)

    with pytest.raises(L2RiskError, match="cannot read L2 symbol manifest") as error:
        load_validated_l2_manifest(_ref(path), now=now)
    assert isinstance(error.value.__cause__, PermissionError)
    assert len(calls) == 4
    assert delays == [0.05, 0.1, 0.2]
    assert sum(delays) == pytest.approx(0.35)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", "wrong", "unsupported L2 symbol manifest schema"),
        ("symbol", "OTHERUSDT", "symbol mismatch"),
        ("run_id", "other-run", "run_id mismatch"),
        ("current_phase", "buffering", "not in a running contiguous live segment"),
        ("status", "stopped", "not in a running contiguous live segment"),
        ("updated_at_utc", -16, "stale or future-dated"),
        ("updated_at_utc", 6, "stale or future-dated"),
    ],
)
def test_retry_keeps_original_identity_phase_and_time_gates(
    manifest: tuple[Path, dict[str, Any], datetime],
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: Any,
    message: str,
) -> None:
    path, payload, now = manifest
    payload[field] = (
        (now + timedelta(seconds=value)).isoformat()
        if field == "updated_at_utc"
        else value
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    calls, delays = _deny_then_read(monkeypatch, path, 1)

    with pytest.raises(L2RiskError, match=message):
        load_validated_l2_manifest(_ref(path), now=now)
    assert len(calls) == 2
    assert delays == [0.05]


def test_malformed_content_after_retry_is_not_retried_or_cached(
    manifest: tuple[Path, dict[str, Any], datetime],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, _, now = manifest
    assert load_validated_l2_manifest(_ref(path), now=now) is not None
    path.write_text("{bad json", encoding="utf-8")
    calls, delays = _deny_then_read(monkeypatch, path, 1)

    with pytest.raises(L2RiskError, match="cannot read L2 symbol manifest") as error:
        load_validated_l2_manifest(_ref(path), now=now)
    assert isinstance(error.value.__cause__, json.JSONDecodeError)
    assert len(calls) == 2
    assert delays == [0.05]


def test_other_io_failure_is_not_retried(
    manifest: tuple[Path, dict[str, Any], datetime],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, _, now = manifest
    path.unlink()
    calls, delays = _deny_then_read(monkeypatch, path, 0)

    with pytest.raises(L2RiskError, match="cannot read L2 symbol manifest") as error:
        load_validated_l2_manifest(_ref(path), now=now)
    assert isinstance(error.value.__cause__, FileNotFoundError)
    assert len(calls) == 1
    assert delays == []
