"""Replay exceptions cannot become a generic source-hash bypass."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from test_arc01_lifecycle import request
from neutralgrid.backtest.arc01_contract import content_hash
from neutralgrid.backtest.arc01_shadow import engine_source_hash, request_incompatibility
from neutralgrid.backtest import arc01_replay_compat as compat


def registry(tmp_path: Path, monkeypatch):
    row = request('compat'); runtime = engine_source_hash()
    row['engine_source_sha256'] = 'a'*64
    evidence = {'schema': 'arc01_replay_equivalence_v1', 'decision_source_sha256': 'a'*64,
        'execution_source_sha256': runtime, 'excluded_result_fields': ['replay_provenance'],
        'requests': [{'request_sha256': content_hash(row), 'before_result_sha256': 'b'*64,
                      'after_result_sha256': 'b'*64}]}
    raw = json.dumps(evidence).encode()
    (tmp_path/compat.EVIDENCE_NAME).write_bytes(raw)
    proofs=tmp_path/'proofs';proofs.mkdir()
    (proofs/(hashlib.sha256(raw).hexdigest()+'.json')).write_bytes(raw)
    monkeypatch.setattr(compat,'PROOFS',proofs)
    entry = {'compatibility_id': 'fixture_explicit_pair', 'decision_source_sha256': 'a'*64,
        'execution_source_sha256': runtime, 'evidence_file': compat.EVIDENCE_NAME,
        'equivalence_evidence_sha256': hashlib.sha256(raw).hexdigest(),
        'scope': {key: row[key] for key in ['policy_version','target_contract','request_schema_version','execution_model']}}
    path = tmp_path/'registry.json'
    path.write_text(json.dumps({'schema': 'arc01_replay_compatibility_v1','entries': [entry]}))
    (proofs/(hashlib.sha256(path.read_bytes()).hexdigest()+'.json')).write_bytes(path.read_bytes())
    monkeypatch.setattr(compat,'REGISTRY',path)
    return row,runtime,path,entry


def test_reviewed_pair_preserves_request_and_is_accepted_by_scheduler(tmp_path, monkeypatch):
    row,runtime,_,_ = registry(tmp_path,monkeypatch); original=copy.deepcopy(row)
    result=compat.resolve_replay_compatibility(row,runtime)
    assert result['compatibility_id']=='fixture_explicit_pair'
    assert request_incompatibility(row,runtime) is None
    assert row==original
    compat.validate_replay_provenance(row,result)


@pytest.mark.parametrize('mutation', ['request','runtime','duplicate','evidence','path','contract'])
def test_unreviewed_or_corrupt_exception_is_rejected(tmp_path,monkeypatch,mutation):
    row,runtime,path,entry=registry(tmp_path,monkeypatch)
    if mutation=='request': row['candidate_id']='other'
    elif mutation=='runtime': runtime='c'*64
    elif mutation=='duplicate':
        path.write_text(json.dumps({'schema':'arc01_replay_compatibility_v1','entries':[entry,entry]}))
    elif mutation=='evidence': (compat.PROOFS/(entry['equivalence_evidence_sha256']+'.json')).write_bytes(b'{}')
    elif mutation=='path':
        entry['evidence_file']='../elsewhere.json'
        path.write_text(json.dumps({'schema':'arc01_replay_compatibility_v1','entries':[entry]}))
    else: row['target_contract']='different'
    with pytest.raises(ValueError): compat.resolve_replay_compatibility(row,runtime)
    assert request_incompatibility(row,runtime) is not None


def test_native_request_does_not_require_registry_and_metadata_cannot_lie(tmp_path,monkeypatch):
    monkeypatch.setattr(compat,'REGISTRY',tmp_path/'absent.json')
    row=request('native'); result=compat.resolve_replay_compatibility(row,engine_source_hash())
    assert result['compatibility_id'] is None
    result['decision_source_sha256']='f'*64
    with pytest.raises(ValueError,match='provenance'): compat.validate_replay_provenance(row,result)


def test_historical_proof_survives_active_registry_extension(tmp_path,monkeypatch):
    row,runtime,path,entry=registry(tmp_path,monkeypatch)
    recorded=compat.resolve_replay_compatibility(row,runtime)
    new=dict(entry,compatibility_id='other',decision_source_sha256='d'*64,execution_source_sha256='e'*64)
    path.write_text(json.dumps({'schema':'arc01_replay_compatibility_v1','entries':[entry,new]}))
    compat.validate_replay_provenance(row,recorded)
    (compat.PROOFS/(recorded['registry_sha256']+'.json')).write_bytes(b'{}')
    with pytest.raises(ValueError,match='digest'):compat.validate_replay_provenance(row,recorded)
