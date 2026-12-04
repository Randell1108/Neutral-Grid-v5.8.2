"""Evidence-aware reconciliation must preserve historical observations."""
from __future__ import annotations

from datetime import datetime, timezone
import json

import pytest

from neutralgrid.data.terminal_bot_ingestion import TerminalIngestionError
from neutralgrid.data.terminal_reconciliation import (
    compare_terminal_values, load_captured_terminal_report, missing_field_updates,
)


TEXT = """CVXUSDT
Perp
Futures Grid
Canceled
Time Created
2026-10-21 10:11:07
Time Ended
2026-10-21 17:04:48
Strategy Number
415214343
Invested Margin (USDT)
100.00
Total Profit (USDT)
6.44 (6.44%)
Funding Fee (USDT)
-0.01 (-0.01%)
"""


def _capture(tmp_path, *, text=TEXT, link=None):
    if link is None:
        start = int(datetime(2026, 10, 21, 15, 11, 7, tzinfo=timezone.utc).timestamp()*1000)
        end = int(datetime(2026, 10, 21, 22, 4, 48, tzinfo=timezone.utc).timestamp()*1000)
        link = f"/en/my/orders/trading-bots/orderhistory/um?bookTime={start+123}&endTime={end+456}&strategyId=415214343"
    path = tmp_path / "capture.json"
    path.write_text(json.dumps({"text": text, "links": [link], "svg": "<svg>axis labels only</svg>"}))
    return path


def test_capture_binds_text_to_native_identity_and_lifetime(tmp_path):
    path = _capture(tmp_path)
    result = load_captured_terminal_report(path)
    assert result.text == TEXT
    assert result.source["captured_at_utc"] is None
    assert result.source["capture_time_basis"] == "not_present_in_source"
    assert result.source["strategy_id"] == "415214343"
    assert result.source["symbol"] == "CVXUSDT"
    assert result.source["measurement_basis"] == "terminal_reported_ui_pnl"
    assert len(result.source["sha256"]) == 64
    assert "curve_values" not in result.source


@pytest.mark.parametrize("replace", [
    ("strategyId=415214343", "strategyId=415214344"),
    ("bookTime=", "bookTime=9"),
    ("strategyId=415214343", "strategyId=415214343&strategyId=415214344"),
])
def test_capture_rejects_conflicting_native_link(tmp_path, replace):
    path = _capture(tmp_path)
    path.write_text(path.read_text().replace(*replace))
    with pytest.raises(TerminalIngestionError):
        load_captured_terminal_report(path)


@pytest.mark.parametrize("link", [
    "https://example.org/en/my/orders/trading-bots/orderhistory/um?strategyId=415214343",
    "https://www.binance.com.evil.test/en/my/orders/trading-bots/orderhistory/um?strategyId=415214343",
    "/en/my/orders/trading-bots/orderhistory/um?strategyId=415214343",
])
def test_capture_rejects_unverified_link(tmp_path, link):
    with pytest.raises(TerminalIngestionError):
        load_captured_terminal_report(_capture(tmp_path, link=link))


def test_capture_requires_terminal_lifecycle(tmp_path):
    with pytest.raises(TerminalIngestionError, match="terminal_required"):
        load_captured_terminal_report(_capture(tmp_path, text=TEXT.replace("Canceled", "Running")))


@pytest.mark.parametrize('captured_at', [
    '2026-10-21T22:04:48+00:00',  # Before the native end's subsecond component.
    '2026-10-21T22:04:47+00:00',
    '2026-10-21T22:04:49',
    '2099-01-01T00:00:00+00:00',
])
def test_capture_rejects_unavailable_terminal_evidence_timestamp(tmp_path, captured_at):
    path = _capture(tmp_path)
    payload = json.loads(path.read_text())
    payload['captured_at_utc'] = captured_at
    path.write_text(json.dumps(payload))
    with pytest.raises(TerminalIngestionError, match='capture_timestamp'):
        load_captured_terminal_report(path)


def test_capture_accepts_declared_time_after_native_end(tmp_path):
    path = _capture(tmp_path)
    payload = json.loads(path.read_text())
    payload['captured_at_utc'] = '2026-10-21T22:04:48.456+00:00'
    path.write_text(json.dumps(payload))
    result=load_captured_terminal_report(path).source['captured_at_utc']
    assert datetime.fromisoformat(result) == datetime.fromisoformat(payload['captured_at_utc'])


def test_report_lists_all_conflicts_not_only_first():
    report = compare_terminal_values(
        {"strategy_id": "415214343", "symbol": "CVXUSDT", "funding_fee_usdt": -1, "total_profit_usdt": 8},
        {"strategy_id": 415214343, "symbol": "CVXUSDT", "funding_fee_usdt": -.01, "total_profit_usdt": 6.44},
        {"funding_fee_usdt": "-0.01", "total_profit_usdt": "6.44"},
    )
    assert [item["field"] for item in report if item["classification"] == "conflict"] == ["funding_fee_usdt", "total_profit_usdt"]
    assert report[0]["classification"] == "equal"


def test_display_precision_does_not_claim_settlement_identity_or_replace_value():
    existing = {"funding_fee_usdt": -.01743821}
    report = compare_terminal_values(existing, {"funding_fee_usdt": -.01}, {"funding_fee_usdt": "-0.01"})
    assert report[0]["classification"] == "display_compatible_unverified"
    assert report[0]["historical_value"] == -.01743821
    assert report[0]["reported_value"] == -.01
    assert missing_field_updates(existing, {"funding_fee_usdt": -.01}, {"funding_fee_usdt"}) == {}


@pytest.mark.parametrize("value", [-.02, .0, float("nan"), float("inf"), True, "bad"])
def test_precision_does_not_hide_invalid_or_boundary_conflicts(value):
    report = compare_terminal_values({"funding_fee_usdt": value}, {"funding_fee_usdt": -.01}, {"funding_fee_usdt": "-0.01"})
    assert report[0]["classification"] == "conflict"


def test_precision_token_must_match_observed_value():
    with pytest.raises(TerminalIngestionError, match="source_conflict"):
        compare_terminal_values({"funding_fee_usdt": -.017}, {"funding_fee_usdt": -.01}, {"funding_fee_usdt": "0.50"})


def test_unknown_historical_precision_is_not_equality():
    report = compare_terminal_values({"funding_fee_usdt": -.017}, {"funding_fee_usdt": -.01}, {})
    assert report[0]["classification"] == "conflict"


def test_historical_boolean_cannot_equal_a_financial_one():
    result=compare_terminal_values({'invested_margin_usdt':True},{'invested_margin_usdt':1},{'invested_margin_usdt':'1.00'})
    assert result[0]['classification']=='conflict'


@pytest.mark.parametrize('field,old,new,digits',[
    ('duration_hours',6.89,24821/3600,2),
    ('grid_spacing_pct',.75362156455554,.7536,4),
    ('grid_spacing_pct',.7536,.75362156455554,4),
])
def test_documented_calculation_rounding_is_compatible_not_equal(field,old,new,digits):
    result=compare_terminal_values({field:old},{field:new},{},calculation_precision={field:digits})
    assert result[0]['classification']=='calculation_precision_compatible_unverified'
    assert result[0]['historical_value']==old


def test_unrelated_calculation_difference_remains_a_conflict():
    result=compare_terminal_values({'duration_hours':6.88},{'duration_hours':24821/3600},{},calculation_precision={'duration_hours':2})
    assert result[0]['classification']=='conflict'


def test_missing_values_classified_individually():
    report = compare_terminal_values({"a": None, "b": 0, "c": 3}, {"a": 2, "b": 0, "c": None, "d": 5}, {})
    assert {r["field"]:r["classification"] for r in report} == {
        "a": "missing_canonical", "b": "equal", "c": "unobserved", "d": "column_not_in_schema"}


def test_fill_plan_only_changes_whitelisted_blank_fields():
    old = {"rsi_15m": None, "adx_1h": 0, "hmm_artifact_version": None, "candidate_id": None}
    proposed = {"rsi_15m": 40, "adx_1h": 20, "hmm_artifact_version": "invented", "candidate_id": "invented", "new_col": 5}
    updates = missing_field_updates(old, proposed, {"rsi_15m", "adx_1h"})
    assert updates == {"rsi_15m": 40}
    assert old["rsi_15m"] is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True])
def test_fill_plan_rejects_nonfinite_and_boolean_values(value):
    with pytest.raises(TerminalIngestionError):
        missing_field_updates({"rsi_15m": None}, {"rsi_15m": value}, {"rsi_15m"})


@pytest.mark.asyncio
async def test_capture_is_archived_with_report_provenance(tmp_path, monkeypatch):
    import hashlib
    import pandas as pd
    import new_bot_data_extractor as extractor

    class Client:
        async def close(self):
            pass

    async def history(*args):
        return {tf:pd.DataFrame() for tf in ('1h','15m','5m','1m')}

    monkeypatch.setattr(extractor, 'project_path', lambda p: p if p.is_absolute() else tmp_path/p)
    monkeypatch.setattr(extractor, 'BinanceClient', Client)
    monkeypatch.setattr(extractor, 'fetch_historical_klines', history)
    capture = _capture(tmp_path)
    result = await extractor.process_manual_text_result(TEXT, capture_path=capture, output_path=tmp_path/'bots.xlsx', verify=False)
    source = result.sources['capture']
    assert source['sha256'] == hashlib.sha256(capture.read_bytes()).hexdigest()
    assert source['captured_at_utc'] is None
    from pathlib import Path
    assert Path(source['archived_path']).read_bytes() == capture.read_bytes()


@pytest.mark.asyncio
async def test_capture_and_passed_text_cannot_disagree(tmp_path):
    import new_bot_data_extractor as extractor
    with pytest.raises(TerminalIngestionError, match='capture_conflict'):
        await extractor.process_manual_text_result(TEXT.replace('6.44 (6.44%)','8.00 (8.00%)'),capture_path=_capture(tmp_path),output_path=tmp_path/'bots.xlsx',verify=False,dry_run=True)
    assert not (tmp_path/'bots.xlsx').exists()


def test_review_exposes_both_outcome_conflicts_in_one_pass(tmp_path):
    import new_bot_data_extractor as extractor
    result = extractor.review_terminal_capture(_capture(tmp_path),{
        'strategy_id':415214343,'symbol':'CVXUSDT','funding_fee_usdt':-1,'total_profit_usdt':8,
    })
    assert {i.field for i in result.issues} == {'funding_fee_usdt','total_profit_usdt'}
    assert result.disposition == 'quarantined'
    assert result.receipt()['training_admission'] == 'not_assessed'


def test_review_keeps_invalid_optional_geometry_and_outcome_conflict_visible(tmp_path):
    import new_bot_data_extractor as extractor
    result = extractor.review_terminal_capture(_capture(tmp_path,text=TEXT+'\nGrid Start Price\n0 USDT\n'),{
        'strategy_id':415214343,'symbol':'CVXUSDT','funding_fee_usdt':-1,
    })
    assert {i.code for i in result.issues} == {'geometry_invalid','historical_conflict'}
    assert any(i.field=='funding_fee_usdt' for i in result.issues)


def test_review_never_treats_svg_axes_as_curve_values(tmp_path):
    import new_bot_data_extractor as extractor
    result = extractor.review_terminal_capture(_capture(tmp_path),{'strategy_id':415214343,'symbol':'CVXUSDT'})
    assert 'sampled_pnl' not in result.enrichment
    assert result.disposition == 'reconciliation_review'


@pytest.fixture
def existing_capture_workbook(tmp_path,monkeypatch):
    import openpyxl
    import pandas as pd
    import new_bot_data_extractor as extractor
    from neutralgrid.data.terminal_bot_ingestion import exact_report_fields

    calls=[]
    class Client:
        async def close(self):
            calls.append('close')
    async def history(*args):
        calls.append('history')
        return {tf:pd.DataFrame() for tf in ('1h','15m','5m','1m')}
    monkeypatch.setattr(extractor,'project_path',lambda p:p if p.is_absolute() else tmp_path/p)
    monkeypatch.setattr(extractor,'BinanceClient',Client)
    monkeypatch.setattr(extractor,'fetch_historical_klines',history)
    capture=_capture(tmp_path)
    times=exact_report_fields(TEXT)
    values={'strategy_id':415214343,'symbol':'CVXUSDT','status':'cancelled',
            'start_time_utc':times['start_time_utc'].replace(tzinfo=None),
            'end_time_utc':times['end_time_utc'].replace(tzinfo=None),
            'duration_hours':(times['end_time_utc']-times['start_time_utc']).total_seconds()/3600,
            'invested_margin_usdt':100,'total_profit_usdt':6.44,'funding_fee_usdt':-.01743821}
    wb=openpyxl.Workbook()
    ws=wb.active
    assert ws is not None
    ws.title='General'
    ws.append(extractor.DEFAULT_WORKBOOK_COLUMNS)
    ws.append([values.get(name) for name in extractor.DEFAULT_WORKBOOK_COLUMNS])
    pnl=wb.create_sheet('PnL Curve Features')
    pnl.append(extractor._PNL_CURVE_SHEET_COLUMNS)
    pnl.append([415214343,'CVXUSDT'])
    audit=wb.create_sheet('Canonical Audit')
    audit.append(['metric','value','evidence_or_rule'])
    path=tmp_path/'canonical.xlsx'
    wb.save(path)
    wb.close()
    return capture,path,calls


@pytest.mark.asyncio
async def test_explicit_reconciliation_fills_supported_blank_and_preserves_precise_funding(existing_capture_workbook):
    import openpyxl
    import new_bot_data_extractor as extractor
    capture,path,_=existing_capture_workbook
    before=path.read_bytes()
    prepared=await extractor.reconcile_terminal_capture(capture,output_path=path)
    assert prepared.disposition=='reconciliation_prepared'
    assert prepared.enrichment['reconciliation_updates']=={'General':{'pnl_pct':6.44}}
    assert path.read_bytes()==before
    assert not (path.parent/'data').exists()
    committed=await extractor.reconcile_terminal_capture(capture,output_path=path,dry_run=False)
    assert committed.disposition=='reconciled_terminal'
    wb=openpyxl.load_workbook(path)
    try:
        headers=[c.value for c in wb['General'][1]]
        row=dict(zip(headers,next(wb['General'].iter_rows(min_row=2,values_only=True))))
        assert row['pnl_pct']==6.44
        assert row['funding_fee_usdt']==-.01743821
        assert row['candidate_id'] is None and row['hmm_artifact_version'] is None
        assert wb['Canonical Audit'].max_row==2
    finally:
        wb.close()
    after=path.read_bytes()
    retry=await extractor.reconcile_terminal_capture(capture,output_path=path,dry_run=False)
    assert retry.disposition=='no_supported_updates' and path.read_bytes()==after


@pytest.mark.asyncio
async def test_reconciliation_conflict_prevents_market_fetch(existing_capture_workbook):
    import openpyxl
    import new_bot_data_extractor as extractor
    capture,path,calls=existing_capture_workbook
    wb=openpyxl.load_workbook(path)
    names=[c.value for c in wb['General'][1]]
    wb['General'].cell(2,names.index('total_profit_usdt')+1,9)
    wb.save(path)
    wb.close()
    before=path.read_bytes()
    with pytest.raises(TerminalIngestionError,match='reconciliation_conflict'):
        await extractor.reconcile_terminal_capture(capture,output_path=path,dry_run=False)
    assert not calls and path.read_bytes()==before


def _sampled_evidence(path,monkeypatch):
    import hashlib
    import new_bot_data_extractor as extractor
    source=path.parent/'sampled_pnl.json'
    source.write_text('[0,-1,2]')
    refs=[{'sources':[{'path':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest()}],
           'measurement_basis':'sampled_reported_ui_pnl'}]
    monkeypatch.setattr(extractor,'live_pnl_curve',lambda *args,**kwargs:([0,-1,2],refs))


@pytest.mark.asyncio
async def test_sampled_curve_reconciliation_requires_explicit_selection(existing_capture_workbook,monkeypatch):
    import new_bot_data_extractor as extractor
    capture,path,_=existing_capture_workbook
    _sampled_evidence(path,monkeypatch)
    ordinary=await extractor.reconcile_terminal_capture(capture,output_path=path)
    assert 'PnL Curve Features' not in ordinary.enrichment['reconciliation_updates']
    selected=await extractor.reconcile_terminal_capture(capture,output_path=path,allow_sampled_pnl=True)
    updates=selected.enrichment['reconciliation_updates']
    assert updates['PnL Curve Features']['pnl_curve_points']==3
    assert updates['General']['mae']==updates['General']['mae_pct_initial']==1
    assert updates['General']['mfe']==updates['General']['mfe_pct_initial']==3
    assert selected.enrichment['excursion_basis']=='sampled_reported_ui_pnl_not_continuous_equity'
    assert selected.row['total_trades'] is None
    assert selected.row['profit_factor'] is None


@pytest.mark.asyncio
async def test_sampled_series_never_mixes_with_a_different_canonical_curve(existing_capture_workbook,monkeypatch):
    import openpyxl
    import new_bot_data_extractor as extractor
    capture,path,_=existing_capture_workbook
    _sampled_evidence(path,monkeypatch)
    curve=extractor._curve_row(415214343,'CVXUSDT',[0,-10,2])
    assert curve is not None
    wb=openpyxl.load_workbook(path)
    for column,name in enumerate(extractor._PNL_CURVE_SHEET_COLUMNS,1):
        wb['PnL Curve Features'].cell(2,column,curve[name])
    wb.save(path)
    wb.close()
    before=path.read_bytes()
    result=await extractor.reconcile_terminal_capture(capture,output_path=path,allow_sampled_pnl=True)
    assert result.enrichment['reconciliation_updates']=={'General':{'pnl_pct':6.44}}
    assert path.read_bytes()==before


@pytest.mark.asyncio
async def test_percent_excursions_require_the_same_exact_margin(existing_capture_workbook,monkeypatch):
    import openpyxl
    import new_bot_data_extractor as extractor
    capture,path,_=existing_capture_workbook
    _sampled_evidence(path,monkeypatch)
    wb=openpyxl.load_workbook(path)
    names=[c.value for c in wb['General'][1]]
    wb['General'].cell(2,names.index('invested_margin_usdt')+1,100.009)
    wb.save(path)
    wb.close()
    result=await extractor.reconcile_terminal_capture(capture,output_path=path,allow_sampled_pnl=True)
    updates=result.enrichment['reconciliation_updates']
    assert updates['General']=={'pnl_pct':6.44}
    assert updates['PnL Curve Features']['pnl_curve_points']==3
    assert result.row['mae'] is None and result.row['mae_pct_initial'] is None


@pytest.mark.asyncio
async def test_sampled_curve_cannot_fill_percent_from_a_different_existing_dollar_value(existing_capture_workbook,monkeypatch):
    import openpyxl
    import new_bot_data_extractor as extractor
    capture,path,_=existing_capture_workbook
    _sampled_evidence(path,monkeypatch)
    wb=openpyxl.load_workbook(path)
    names=[c.value for c in wb['General'][1]]
    wb['General'].cell(2,names.index('mae')+1,9)
    wb.save(path)
    wb.close()
    result=await extractor.reconcile_terminal_capture(capture,output_path=path,allow_sampled_pnl=True)
    updates=result.enrichment['reconciliation_updates']
    assert updates['General']=={'pnl_pct':6.44}
    assert result.row['mae']==9 and result.row['mae_pct_initial'] is None
    assert result.enrichment['excursion_reconciliation']=='historical_excursion_differs; preserved_without_merging'


def test_invalid_native_live_history_is_classified_without_crashing_review(tmp_path):
    import new_bot_data_extractor as extractor
    from neutralgrid.data.terminal_bot_ingestion import exact_report_fields
    from neutralgrid.live.decision.pnl_history import pnl_bot_identity
    capture=_capture(tmp_path)
    start=exact_report_fields(TEXT)['start_time_utc']
    identity=pnl_bot_identity(symbol='CVXUSDT',strategy_id='415214343',deploy_ts=start)
    live=tmp_path/'Live'
    folder=live/'2026-10-21'/'CVXUSDT'/'pnl_history'/identity/'observations'
    folder.mkdir(parents=True)
    source=folder/'invalid.json'
    source.write_text('not JSON')
    result=extractor.review_terminal_capture(capture,{},live_root=live)
    assert result.disposition=='quarantined'
    assert any(issue.code=='live_evidence_invalid' for issue in result.issues)
    assert source.read_text()=='not JSON'


@pytest.mark.parametrize('failure',[ValueError('raw snapshot hash mismatch'),OSError('source unreadable')])
def test_live_verifier_rejection_remains_a_structured_issue(tmp_path,monkeypatch,failure):
    import new_bot_data_extractor as extractor
    def reject(*args,**kwargs):
        raise failure
    monkeypatch.setattr(extractor,'live_pnl_curve',reject)
    result=extractor.review_terminal_capture(_capture(tmp_path),{},live_root=tmp_path/'Live')
    assert result.disposition=='quarantined'
    assert any(issue.code=='live_evidence_invalid' for issue in result.issues)


def test_cli_reconciliation_dry_run_preserves_every_input(existing_capture_workbook,monkeypatch,caplog):
    import logging
    import sys
    import new_bot_data_extractor as extractor
    capture,path,calls=existing_capture_workbook
    before={p.relative_to(path.parent):p.read_bytes() for p in path.parent.rglob('*') if p.is_file()}
    monkeypatch.setattr(sys,'argv',['new_bot_data_extractor.py','--capture-json',str(capture),
                                  '--output',str(path),'--reconcile-missing','--dry-run'])
    with caplog.at_level(logging.INFO):
        extractor.main()
    after={p.relative_to(path.parent):p.read_bytes() for p in path.parent.rglob('*') if p.is_file()}
    assert after==before
    assert calls==['history','close']
    assert 'Terminal reconciliation reconciliation_prepared' in caplog.text
    assert 'strategy_id=415214343' in caplog.text


@pytest.mark.parametrize('arguments',[
    ['--capture-json','absent.json','--allow-sampled-pnl'],
    ['--text-file','absent.txt','--reconcile-missing'],
    ['--capture-json','absent.json','--reconcile-missing','--trade-csv','absent.csv'],
    ['--capture-json','absent.json','--reconcile-missing','--txn-csv','absent.csv'],
    ['--capture-json','absent.json','--reconcile-missing','--funding-observation','absent.json'],
    ['--capture-json','absent.json','--reconcile-missing','--funding-max-age-seconds','60'],
    ['--capture-json','absent.json','--reconcile-missing','--allow-unresolved-coherence'],
])
def test_cli_rejects_incompatible_reconciliation_arguments_before_ingestion(monkeypatch,caplog,arguments):
    import logging
    import sys
    import new_bot_data_extractor as extractor
    def forbidden(*args,**kwargs):
        pytest.fail('invalid CLI arguments reached ingestion')
    monkeypatch.setattr(extractor,'reconcile_terminal_capture',forbidden)
    monkeypatch.setattr(extractor,'process_manual_text_result',forbidden)
    monkeypatch.setattr(sys,'argv',['new_bot_data_extractor.py',*arguments,'--dry-run'])
    with caplog.at_level(logging.ERROR),pytest.raises(SystemExit) as exc:
        extractor.main()
    assert exc.value.code==1
    assert 'reconciliation_arguments' in caplog.text
