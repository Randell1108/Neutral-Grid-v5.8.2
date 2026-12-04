"""Exact, request-scoped replay exceptions backed by packaged equivalence evidence.

The registry is versioned code-review data, not a caller-provided override.
Frozen requests are never rewritten and compatibility is never transitive.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from neutralgrid.backtest.arc01_contract import (
    EXECUTION_MODEL, POLICY_VERSION, REQUEST_SCHEMA_VERSION, TARGET_CONTRACT, content_hash,
)

REGISTRY = Path(__file__).with_name("arc01_replay_compatibility_v1.json")
EVIDENCE_NAME = "arc01_replay_equivalence_v1.json"
PROOFS = Path(__file__).with_name("arc01_replay_proofs")


def _digest(value: Any) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("invalid replay compatibility digest")
    return value


def resolve_replay_compatibility(request: dict[str, Any], runtime_source_sha256: str) -> dict[str, Any]:
    return _resolve(request, runtime_source_sha256, REGISTRY)


def _resolve(request: dict[str, Any], runtime_source_sha256: str, registry_path: Path) -> dict[str, Any]:
    decision = _digest(request.get("engine_source_sha256"))
    runtime = _digest(runtime_source_sha256)
    result: dict[str, Any] = {"decision_source_sha256": decision, "execution_source_sha256": runtime,
                              "compatibility_id": None, "registry_sha256": None,
                              "equivalence_evidence_sha256": None}
    if decision == runtime:
        return result
    try:
        raw = registry_path.read_bytes()
        registry = json.loads(raw)
        if registry["schema"] != "arc01_replay_compatibility_v1":
            raise ValueError("unsupported replay compatibility schema")
        entries = registry["entries"]
        pairs: set[tuple[str, str]] = set()
        identifiers: set[str] = set()
        matched = None
        for entry in entries:
            pair = (_digest(entry["decision_source_sha256"]), _digest(entry["execution_source_sha256"]))
            identity = entry["compatibility_id"]
            if not isinstance(identity, str) or not identity or pair in pairs or identity in identifiers:
                raise ValueError("duplicate/invalid replay compatibility entry")
            pairs.add(pair); identifiers.add(identity)
            if pair == (decision, runtime):
                matched = entry
        if matched is None:
            raise ValueError("engine changed since decision snapshot; explicit replay version required")
        scope = {"policy_version": POLICY_VERSION, "target_contract": TARGET_CONTRACT,
                 "request_schema_version": REQUEST_SCHEMA_VERSION, "execution_model": EXECUTION_MODEL}
        if matched["scope"] != scope or any(request.get(k) != v for k, v in scope.items()):
            raise ValueError("replay compatibility contract mismatch")
        if matched["evidence_file"] != EVIDENCE_NAME:
            raise ValueError("invalid replay evidence location")
        evidence_raw = (PROOFS / (_digest(matched["equivalence_evidence_sha256"]) + ".json")).read_bytes()
        evidence_hash = hashlib.sha256(evidence_raw).hexdigest()
        if evidence_hash != _digest(matched["equivalence_evidence_sha256"]):
            raise ValueError("replay equivalence evidence digest mismatch")
        evidence = json.loads(evidence_raw)
        if (evidence["schema"] != "arc01_replay_equivalence_v1"
                or evidence["decision_source_sha256"] != decision
                or evidence["execution_source_sha256"] != runtime
                or evidence["excluded_result_fields"] != ["replay_provenance"]):
            raise ValueError("invalid replay equivalence evidence")
        approved: set[str] = set()
        for row in evidence["requests"]:
            digest = _digest(row["request_sha256"])
            if digest in approved or _digest(row["before_result_sha256"]) != _digest(row["after_result_sha256"]):
                raise ValueError("duplicate/non-equivalent replay evidence")
            approved.add(digest)
        if content_hash(request) not in approved:
            raise ValueError("request is outside reviewed replay compatibility scope")
        result.update(compatibility_id=matched["compatibility_id"],
                      registry_sha256=hashlib.sha256(raw).hexdigest(),
                      equivalence_evidence_sha256=evidence_hash)
        return result
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("replay compatibility evidence unavailable or malformed") from exc


def validate_replay_provenance(request: dict[str, Any], recorded: dict[str, Any]) -> None:
    # Validate the historical runtime, not today's source. Later deployments
    # must not relabel a valid archived replay as if executed by their code.
    path = REGISTRY
    if recorded.get("compatibility_id") is not None:
        digest = _digest(recorded.get("registry_sha256"))
        path = PROOFS / (digest + ".json")
        try:
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("archived replay registry digest mismatch")
        except OSError as exc:
            raise ValueError("archived replay registry unavailable") from exc
    expected = _resolve(request, recorded.get("execution_source_sha256", ""), path)
    if recorded != expected:
        raise ValueError("replay provenance mismatch")
