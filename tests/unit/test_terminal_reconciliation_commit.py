"""A missing-cell reconciliation is one source-bound, compare-and-swap commit."""
from __future__ import annotations

import hashlib
import json

import openpyxl
import pytest

from neutralgrid.data.terminal_bot_ingestion import TerminalIngestionError
from neutralgrid.data.terminal_reconciliation_commit import commit_missing_cells


def _fixture(tmp_path):
    path=tmp_path/'canonical.xlsx'
    wb=openpyxl.Workbook()
    ws=wb.active
    assert ws is not None
    ws.title='General'
    ws.append(['strategy_id','symbol','rsi_15m','mae','funding_fee_usdt','hmm_artifact_version'])
    ws.append(['415214343','CVXUSDT',None,None,-.01743821,None])
    ws['C2'].number_format='0.00'
    pnl=wb.create_sheet('PnL Curve Features')
    pnl.append(['strategy_id','symbol','pnl_curve_points','pnl_curve_raw_json'])
    pnl.append([415214343,'CVXUSDT',None,None])
    audit=wb.create_sheet('Canonical Audit')
    audit.append(['metric','value','evidence_or_rule'])
    aux=wb.create_sheet('Unrelated')
    aux.append(['=1+2','keep'])
    wb.save(path)
    wb.close()
    source=tmp_path/'source.txt'
    source.write_text('observed evidence')
    changes={'General':{'rsi_15m':42.5},'PnL Curve Features':{'pnl_curve_points':3,'pnl_curve_raw_json':'[0,-1,2]'}}
    expected=hashlib.sha256(path.read_bytes()).hexdigest()
    receipt=tmp_path/'receipt.json'
    receipt.write_text(json.dumps({'strategy_id':'415214343','symbol':'CVXUSDT','workbook_sha256':expected,
        'updates':changes,'sources':{'observed':{'path':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest()}},
        'training_admission':'not_assessed'}))
    return path,receipt,source,changes,expected


def test_reconcile_commits_all_cells_and_audit_together_and_retry_is_noop(tmp_path):
    path,receipt,_,changes,expected=_fixture(tmp_path)
    assert commit_missing_cells(path,'415214343',expected,changes,receipt=receipt)
    after=path.read_bytes()
    assert not commit_missing_cells(path,'415214343',expected,changes,receipt=receipt)
    assert path.read_bytes()==after
    wb=openpyxl.load_workbook(path)
    try:
        assert wb['General']['C2'].value==42.5
        assert wb['General']['C2'].number_format=='0.00'
        assert wb['General']['E2'].value==-.01743821
        assert wb['General']['F2'].value is None
        assert wb['PnL Curve Features']['C2'].value==3
        assert wb['Unrelated']['A1'].value=='=1+2'
        assert wb['Canonical Audit'].max_row==2
        assert wb['General'].max_row==2
    finally:
        wb.close()
    assert not list(tmp_path.glob('.ingest-*'))


@pytest.mark.parametrize('failure',['save','replace'])
def test_reconcile_failure_preserves_original_bytes(tmp_path,monkeypatch,failure):
    import neutralgrid.data.terminal_reconciliation_commit as commit
    path,receipt,_,changes,expected=_fixture(tmp_path)
    before=path.read_bytes()
    def fail(*args,**kwargs):
        raise OSError('injected failure')
    if failure=='save':
        monkeypatch.setattr(openpyxl.Workbook,'save',fail)
    else:
        monkeypatch.setattr(commit.os,'replace',fail)
    with pytest.raises(OSError):
        commit_missing_cells(path,'415214343',expected,changes,receipt=receipt)
    assert path.read_bytes()==before
    assert not list(tmp_path.glob('.ingest-*'))


def test_reconcile_rejects_changed_source_and_changed_workbook(tmp_path):
    path,receipt,source,changes,expected=_fixture(tmp_path)
    before=path.read_bytes()
    source.write_text('altered')
    with pytest.raises(TerminalIngestionError,match='source_changed'):
        commit_missing_cells(path,'415214343',expected,changes,receipt=receipt)
    assert path.read_bytes()==before
    source.write_text('observed evidence')
    with pytest.raises(TerminalIngestionError,match='workbook_changed'):
        commit_missing_cells(path,'415214343','0'*64,changes,receipt=receipt)
    assert path.read_bytes()==before


def test_reconcile_cannot_replace_observed_value(tmp_path):
    path,receipt,_,changes,expected=_fixture(tmp_path)
    changes['General']={'funding_fee_usdt':-.01}
    raw=json.loads(receipt.read_text())
    raw['updates']=changes
    receipt.write_text(json.dumps(raw))
    before=path.read_bytes()
    with pytest.raises(TerminalIngestionError,match='reconciliation_conflict'):
        commit_missing_cells(path,'415214343',expected,changes,receipt=receipt)
    assert path.read_bytes()==before


def test_reconcile_cannot_fabricate_HMM_lineage(tmp_path):
    path,receipt,_,changes,expected=_fixture(tmp_path)
    changes['General']={'hmm_artifact_version':'invented'}
    raw=json.loads(receipt.read_text())
    raw['updates']=changes
    receipt.write_text(json.dumps(raw))
    before=path.read_bytes()
    with pytest.raises(TerminalIngestionError,match='reconciliation_field'):
        commit_missing_cells(path,'415214343',expected,changes,receipt=receipt)
    assert path.read_bytes()==before


@pytest.mark.parametrize('payload', ['not json', '[]', 'null', '{}'])
def test_reconcile_malformed_receipt_is_a_typed_rejection(tmp_path, payload):
    path,receipt,_,changes,expected=_fixture(tmp_path)
    receipt.write_text(payload)
    before=path.read_bytes()
    with pytest.raises(TerminalIngestionError,match='reconciliation_receipt'):
        commit_missing_cells(path,'415214343',expected,changes,receipt=receipt)
    assert path.read_bytes()==before
    assert not list(tmp_path.glob('.ingest-*'))


def test_reconcile_rejects_a_merged_target(tmp_path):
    path,receipt,_,changes,_=_fixture(tmp_path)
    wb=openpyxl.load_workbook(path)
    wb['General'].merge_cells('C2:D2')
    wb.save(path)
    wb.close()
    expected=hashlib.sha256(path.read_bytes()).hexdigest()
    raw=json.loads(receipt.read_text())
    raw['workbook_sha256']=expected
    receipt.write_text(json.dumps(raw))
    before=path.read_bytes()
    with pytest.raises(TerminalIngestionError,match='reconciliation_field'):
        commit_missing_cells(path,'415214343',expected,changes,receipt=receipt)
    assert path.read_bytes()==before


def test_reconcile_can_add_missing_curve_row_without_duplicating_general(tmp_path):
    path,receipt,_,changes,_=_fixture(tmp_path)
    wb=openpyxl.load_workbook(path)
    wb['PnL Curve Features'].delete_rows(2)
    wb.save(path)
    wb.close()
    expected=hashlib.sha256(path.read_bytes()).hexdigest()
    raw=json.loads(receipt.read_text())
    raw['workbook_sha256']=expected
    receipt.write_text(json.dumps(raw))
    assert commit_missing_cells(path,'415214343',expected,changes,receipt=receipt)
    wb=openpyxl.load_workbook(path)
    try:
        assert wb['General'].max_row==2
        assert str(wb['PnL Curve Features']['A2'].value)=='415214343'
        assert wb['PnL Curve Features']['B2'].value=='CVXUSDT'
        assert wb['PnL Curve Features']['C2'].value==3
    finally:
        wb.close()


@pytest.mark.parametrize('corruption',['value','column_width','source','table_style'])
def test_reconcile_rejects_changes_during_staging(tmp_path,monkeypatch,corruption):
    import neutralgrid.data.terminal_reconciliation_commit as commit
    path,receipt,source,changes,expected=_fixture(tmp_path)
    if corruption=='table_style':
        from openpyxl.worksheet.table import Table, TableStyleInfo
        wb=openpyxl.load_workbook(path)
        table=Table(displayName='GeneralData',ref='A1:F2')
        table.tableStyleInfo=TableStyleInfo(name='TableStyleMedium2',showRowStripes=True)
        wb['General'].add_table(table)
        wb.save(path)
        wb.close()
        expected=hashlib.sha256(path.read_bytes()).hexdigest()
        raw=json.loads(receipt.read_text())
        raw['workbook_sha256']=expected
        receipt.write_text(json.dumps(raw))
    before=path.read_bytes()
    preserve=commit._preserve_unrelated_sheet_xml
    def corrupt(original,staged,sheets,cells):
        preserve(original,staged,sheets,cells)
        if corruption=='source':
            source.write_text('changed after staging')
        else:
            wb=openpyxl.load_workbook(staged)
            if corruption=='value':
                wb['General']['C2']=999
            elif corruption=='table_style':
                wb['General'].tables['GeneralData'].tableStyleInfo.name='TableStyleDark1'
            else:
                wb['General'].column_dimensions['A'].width=999
            wb.save(staged)
            wb.close()
    monkeypatch.setattr(commit,'_preserve_unrelated_sheet_xml',corrupt)
    with pytest.raises(TerminalIngestionError,match='write_verification|preservation_failed|source_changed'):
        commit_missing_cells(path,'415214343',expected,changes,receipt=receipt)
    assert path.read_bytes()==before
    assert not list(tmp_path.glob('.ingest-*'))


def test_reconcile_rejects_competing_writer(tmp_path):
    from neutralgrid.data.terminal_workbook import workbook_lock
    path,receipt,_,changes,expected=_fixture(tmp_path)
    before=path.read_bytes()
    with workbook_lock(path):
        with pytest.raises(TerminalIngestionError,match='workbook_busy'):
            commit_missing_cells(path,'415214343',expected,changes,receipt=receipt)
    assert path.read_bytes()==before


@pytest.mark.parametrize('corruption',['table_style','column_width','sheet_order'])
def test_append_rejects_changed_table_metadata(tmp_path,monkeypatch,corruption):
    import neutralgrid.data.terminal_workbook as writer
    from openpyxl.worksheet.table import Table, TableStyleInfo

    path,receipt,_,_,_=_fixture(tmp_path)
    wb=openpyxl.load_workbook(path)
    table=Table(displayName='GeneralData',ref='A1:F2')
    table.tableStyleInfo=TableStyleInfo(name='TableStyleMedium2',showRowStripes=True)
    wb['General'].add_table(table)
    columns=writer.headers(wb['General'])
    wb.save(path)
    wb.close()
    before=path.read_bytes()
    preserve=writer._preserve_unrelated_sheet_xml

    def corrupt(original,staged,sheets):
        preserve(original,staged,sheets)
        changed=openpyxl.load_workbook(staged)
        if corruption=='table_style':
            changed['General'].tables['GeneralData'].tableStyleInfo.name='TableStyleDark1'
        elif corruption=='column_width':
            changed['General'].column_dimensions['A'].width=999
        else:
            changed.move_sheet('Unrelated',offset=-3)
        changed.save(staged)
        changed.close()

    monkeypatch.setattr(writer,'_preserve_unrelated_sheet_xml',corrupt)
    with pytest.raises(TerminalIngestionError,match='preservation_failed'):
        writer.commit_workbook(path,{'strategy_id':415214344,'symbol':'CVXUSDT'},columns,receipt=receipt)
    assert path.read_bytes()==before
    assert not list(tmp_path.glob('.ingest-*'))
