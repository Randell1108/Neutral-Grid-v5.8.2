"""Receipt provenance is required on fresh and persisted admission paths."""
from __future__ import annotations

import csv
from datetime import timedelta
from pathlib import Path

import pytest

from test_arc01_lifecycle import START, MATURE, request
from neutralgrid.backtest.arc01_shadow import ShadowStore, ingest_deployment_links


def ledger(path: Path, rows: list[dict]) -> Path:
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['strategy_id', 'candidate_id', 'deploy_time_utc',
                                                   'linkage_basis', 'notes'])
        writer.writeheader()
        for row in rows:
            writer.writerow({'strategy_id': 'bot', 'candidate_id': 'TESTUSDT_provenance',
                             'deploy_time_utc': START.isoformat(), **row})
    return path


@pytest.mark.parametrize('fields', [
    {'linkage_basis': 'forensic_geometry'},
    {'notes': 'match_method=geometry'},
    {'notes': 'LINKAGE_BASIS = FORENSIC_GEOMETRY'},
    {'linkage_basis': ' Forensic_Geometry ', 'notes': 'identity_basis=exact_candidate_id'},
    {'linkage_basis': 'unknown_method'},
])
def test_unconfirmed_receipts_never_unlock_evidence(tmp_path: Path, fields: dict) -> None:
    with ShadowStore(tmp_path/'store.sqlite3') as store:
        row = request('provenance'); store.register(row)
        store.record_simulation(row['request_id'], {'status': 'complete'})
        ingest_deployment_links(store, ledger(tmp_path/'links.csv', [fields]), now=MATURE)
        assert store.admitted_evidence() == []
        with pytest.raises(ValueError, match='provenance|quarantined'):
            store.record_live_outcome({'strategy_id': 'bot', 'candidate_id': row['candidate_id'],
                'closed_at_utc': MATURE.isoformat(), 'final_equity': 401, 'margin_usdt': 400,
                'source_sha256': 'a'*64}, observed_at=MATURE)


@pytest.mark.parametrize('reverse', [False, True])
def test_mixed_direct_and_forensic_never_depend_on_order(tmp_path: Path, reverse: bool) -> None:
    rows = [{'notes': 'identity_basis=exact_candidate_id'}, {'notes': 'match_method=geometry'}]
    with ShadowStore(tmp_path/'store.sqlite3') as store:
        row = request('provenance'); store.register(row)
        store.record_simulation(row['request_id'], {'status': 'complete'})
        ingest_deployment_links(store, ledger(tmp_path/'links.csv', rows[::-1] if reverse else rows), now=MATURE)
        assert store.admitted_evidence() == []


def test_previously_stored_receipt_revokes_both_origins_and_stays_revoked(tmp_path: Path) -> None:
    path = tmp_path/'store.sqlite3'
    with ShadowStore(path) as store:
        row = request('provenance'); store.register(row)
        store.record_simulation(row['request_id'], {'status': 'complete'})
        store.record_deployment(row['candidate_id'], 'bot', START, observed_at=MATURE)
        store.record_live_outcome({'strategy_id': 'bot', 'candidate_id': row['candidate_id'],
            'closed_at_utc': (START+timedelta(hours=6)).isoformat(), 'final_equity': 401,
            'margin_usdt': 400, 'source_sha256': 'a'*64}, observed_at=MATURE)
        assert len(store.admitted_evidence()) == 2
        ingest_deployment_links(store, ledger(tmp_path/'links.csv', [{'notes': 'match_method=geometry'}]), now=MATURE)
        assert store.admitted_evidence() == []
    with ShadowStore(path) as store:
        ingest_deployment_links(store, ledger(tmp_path/'links.csv', [{'notes': 'identity_basis=exact_candidate_id'}]), now=MATURE)
        assert store.admitted_evidence() == []
        assert store.db.execute('SELECT COUNT(*) FROM live_outcomes').fetchone()[0] == 1
        assert store.db.execute('SELECT COUNT(*) FROM simulations').fetchone()[0] == 1


def test_legacy_receipt_without_retained_provenance_requires_revalidation(tmp_path: Path) -> None:
    path = tmp_path/'store.sqlite3'
    with ShadowStore(path) as store:
        row = request('provenance'); store.register(row)
        store.record_simulation(row['request_id'], {'status': 'complete'})
        # Reproduce the old table contract; provenance was not retained there.
        with store.db:
            store.db.execute('INSERT INTO deployments VALUES (?,?,?)', ('bot', row['candidate_id'], START.isoformat()))
    with ShadowStore(path) as store:
        assert store.admitted_evidence() == []
        ingest_deployment_links(store, ledger(tmp_path/'links.csv', [{'notes': 'identity_basis=exact_candidate_id'}]), now=MATURE)
        assert len(store.admitted_evidence()) == 1
        before = store.db.execute('SELECT revision FROM evidence_revision').fetchone()[0]
        ingest_deployment_links(store, tmp_path/'links.csv', now=MATURE)
        assert store.db.execute('SELECT revision FROM evidence_revision').fetchone()[0] == before


@pytest.mark.asyncio
async def test_revocation_invalidates_export_then_republishes_empty(tmp_path: Path) -> None:
    from test_arc01_artifact import collect
    from neutralgrid.backtest.arc01_artifact import load_shadow_artifact, publish_shadow_artifact
    links=ledger(tmp_path/'links.csv',[{'candidate_id':'TESTUSDT_artifact'}])
    summary=await collect(tmp_path,links=links)
    root=tmp_path/'diagnostics'
    assert len(load_shadow_artifact(root)['evidence'])==1
    with ShadowStore(root/'evidence.sqlite3') as store:
        ingest_deployment_links(store,ledger(links,[{'candidate_id':'TESTUSDT_artifact',
                                                    'notes':'match_method=geometry'}]),now=MATURE)
        with pytest.raises(ValueError,match='stale'):
            load_shadow_artifact(root)
        publish_shadow_artifact(store,root,summary,links_valid=True)
    assert load_shadow_artifact(root)['evidence']==[]


def test_direct_api_also_checks_provenance_and_identity(tmp_path: Path) -> None:
    with ShadowStore(tmp_path/'store.sqlite3') as store:
        row=request('provenance');store.register(row)
        store.record_simulation(row['request_id'],{'status':'complete'})
        store.record_deployment(row['candidate_id'],'bot',START,observed_at=MATURE,
                                provenance={'linkage_basis':'forensic_geometry'})
        assert store.admitted_evidence()==[]
        with pytest.raises(ValueError,match='invalid'):
            store.record_deployment('nan','other',START,observed_at=MATURE)


@pytest.mark.asyncio
async def test_true_v1_store_migrates_with_backup_and_immutable_requests(tmp_path: Path) -> None:
    import hashlib
    import json
    import sqlite3
    from test_arc01_artifact import collect
    from neutralgrid.backtest.arc01_artifact import load_shadow_artifact
    from scripts.migrate_arc01_receipts import migrate_receipts
    links=ledger(tmp_path/'links.csv',[{'candidate_id':'TESTUSDT_artifact'}])
    await collect(tmp_path,links=links)
    root=tmp_path/'diagnostics'
    pointer=json.loads((root/'shadow_artifact.json').read_bytes())
    bundle=json.loads((root/'artifacts'/(pointer['sha256']+'.json')).read_bytes())
    bundle['schema']='arc01_collector_artifact_v1'
    bundle.pop('receipt_policy_version')
    raw=json.dumps(bundle).encode();digest=hashlib.sha256(raw).hexdigest()
    (root/'artifacts'/(digest+'.json')).write_bytes(raw)
    (root/'shadow_artifact.json').write_text(json.dumps({**pointer,'schema':bundle['schema'],'sha256':digest}))
    db=sqlite3.connect(root/'evidence.sqlite3')
    db.execute('DROP TABLE deployment_provenance')
    db.commit();db.close()
    with pytest.raises(ValueError,match='schema'):load_shadow_artifact(root)
    with ShadowStore(root/'evidence.sqlite3') as store:
        assert store.admitted_evidence()==[]
    result=migrate_receipts(root,links,tmp_path/'backup1')
    assert result['requests_preserved']==1 and result['simulations_preserved']==1
    assert len(load_shadow_artifact(root)['evidence'])==1
    first=load_shadow_artifact(root)['evidence_revision']
    migrate_receipts(root,links,tmp_path/'backup2')
    assert load_shadow_artifact(root)['evidence_revision']==first
