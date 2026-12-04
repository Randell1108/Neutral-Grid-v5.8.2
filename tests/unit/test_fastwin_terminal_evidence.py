from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neutralgrid.models.meta_labeler import (
    ACTIVE_META_TARGET_CONTRACT,
    LEGACY_FASTWIN_TARGET_CONTRACT,
)
from neutralgrid.training.unified_training_builder import UnifiedTrainingBuilder

_spec = importlib.util.spec_from_file_location('terminal_fastwin_cli', Path(__file__).resolve().parents[2] / 'retrain_meta_labeler.py')
assert _spec is not None and _spec.loader is not None
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)


def terminal(**changes):
    row = dict(source='live', strategy_id='123', candidate_id='BTCUSDT_20261101_000000_deadbeef',
        symbol='BTCUSDT', match_method='canonical_workbook', duration_hours=6., net_pnl_pct=3.,
        start_time_utc='2026-11-01T00:00:00Z', end_time_utc='2026-11-01T06:00:00Z',
        t1='2026-11-01T06:00:00Z', t1_source='recorded_bot_end', t1_is_synthetic=False,
        time_to_target_hours=np.nan, target_reached=None)
    return {**row, **changes}


def mixed(row):
    return pd.DataFrame([dict(source='backtest',candidate_id='other',symbol='BTCUSDT',duration_hours=7.,
        max_holding_bars=360.,net_pnl_pct=-1.,time_to_target_hours=np.nan,
        source_class='backtest',version_gated=False,is_authoritative=True),row])


def test_terminal_positive_is_admitted_without_inventing_crossing_time():
    frame=mixed(terminal())
    selected, summary=cli.prepare_fast_target_training_frame(
        frame, pnl_col='net_pnl_pct',
        target_contract=LEGACY_FASTWIN_TARGET_CONTRACT,
    )
    assert selected[cli.LEGACY_FASTWIN_TARGET_LABEL_COLUMN].tolist()==[0,1]
    assert pd.isna(selected.iloc[1].time_to_target_hours)
    assert selected.iloc[1]['hlabel_detail_fastwin_evidence_basis']=='terminal_net_pnl_within_horizon'
    assert selected.iloc[1]['hlabel_detail_fastwin_upper_bound_hours']==6.
    assert summary['terminal_evidence_positive_count']==1
    assert pd.isna(frame.iloc[1].time_to_target_hours)


@pytest.mark.parametrize('changes,admitted',[
    ({'end_time_utc':'2026-11-01T07:00:00Z','t1':'2026-11-01T07:00:00Z','duration_hours':7.},True),
    ({'end_time_utc':'2026-11-01T07:00:00.000001Z','t1':'2026-11-01T07:00:00.000001Z'},False),
    ({'end_time_utc':'2026-11-01T07:00:00.000000001Z','t1':'2026-11-01T07:00:00.000000001Z'},False),
    ({'net_pnl_pct':np.nextafter(3.,0.)},False),({'net_pnl_pct':np.inf},False),
    ({'net_pnl_pct':'bad'},False),({'net_pnl_pct':True},False),
    ({'end_time_utc':None},False),({'start_time_utc':None},False),
    ({'end_time_utc':'2026-10-31T23:00:00Z'},False),
    ({'t1_is_synthetic':True},False),({'t1_source':'derived_duration'},False),
    ({'time_to_target_hours':8.},False),({'time_to_target_hours':-1.},False),
    ({'time_to_target_hours':np.inf},False),({'time_to_target_hours':'bad'},False),
    ({'target_reached':False},False),
    ({'target_reached':'False'},False),({'target_reached':[]},False),
])
def test_terminal_evidence_boundaries_and_conflicts(changes,admitted):
    from neutralgrid.training.fastwin_labels import classify_live_fastwin_evidence
    result=classify_live_fastwin_evidence(pd.DataFrame([terminal(**changes)]),pnl_col='net_pnl_pct')
    assert bool(pd.notna(result.iloc[0]['label'])) is admitted


def test_unresolved_live_is_excluded_not_assigned_a_negative():
    frame=pd.concat([mixed(terminal()),pd.DataFrame([terminal(strategy_id='456',net_pnl_pct=-1.)])],ignore_index=True)
    result,summary=cli.prepare_fast_target_training_frame(
        frame, pnl_col='net_pnl_pct',
        target_contract=LEGACY_FASTWIN_TARGET_CONTRACT,
    )
    assert result.index.tolist()==[0,1]
    assert summary['excluded_unresolved_live_count']==1
    assert summary['negative_count']==1


def test_path_positive_after_terminal_loss_is_preserved():
    result,_=cli.prepare_fast_target_training_frame(
        mixed(terminal(net_pnl_pct=-1.,time_to_target_hours=2.,target_reached=True)),
        pnl_col='net_pnl_pct',
        target_contract=LEGACY_FASTWIN_TARGET_CONTRACT,
    )
    assert result[cli.LEGACY_FASTWIN_TARGET_LABEL_COLUMN].tolist()==[0,1]
    assert result.iloc[1].time_to_target_hours==2.


def test_unresolved_live_does_not_replace_backtest_or_consume_cap(monkeypatch):
    builder=UnifiedTrainingBuilder()
    backtest=mixed(terminal()).iloc[:1].copy()
    backtest['candidate_id']='unknown_candidate'
    lives=pd.DataFrame([
        terminal(candidate_id='zz_valid'),
        terminal(strategy_id='456',candidate_id='unknown_candidate',net_pnl_pct=-1.,
                 end_time_utc=None,t1=None),
    ])
    monkeypatch.setattr(builder,'_load_backtest_rows',lambda:backtest.copy())
    monkeypatch.setattr(builder,'_load_live_outcome_rows',lambda **kw:lives.copy())
    pool=builder.build_meta_labeler_pool(include_live_outcomes=True,live_target_contract=ACTIVE_META_TARGET_CONTRACT,max_rows_per_symbol=1)
    assert set(pool.candidate_id)=={'unknown_candidate','zz_valid'}
    assert pool.attrs['live_fastwin_admission']['excluded_unresolved_live_count']==1
    assert pool.attrs['live_fastwin_admission']['admitted_live_count']==1


def test_active_route_requests_all_canonical_dates(monkeypatch):
    builder=UnifiedTrainingBuilder()
    monkeypatch.setattr(builder,'_load_backtest_rows',lambda:mixed(terminal()).iloc[:1].copy())
    seen={}
    def load(**kwargs):
        seen.update(kwargs)
        return pd.DataFrame([terminal()])
    monkeypatch.setattr(builder,'_load_live_outcome_rows',load)
    builder.build_meta_labeler_pool(include_live_outcomes=True,live_target_contract=ACTIVE_META_TARGET_CONTRACT)
    assert seen['min_bot_date']==''


def test_compatibility_route_preserves_existing_date_default(monkeypatch):
    import inspect
    from neutralgrid.training.live_outcome_ingestor import LiveOutcomeIngestor
    builder=UnifiedTrainingBuilder()
    monkeypatch.setattr(builder,'_load_backtest_rows',lambda:mixed(terminal()).iloc[:1].copy())
    seen={}
    def load(**kwargs):
        seen.update(kwargs)
        return pd.DataFrame([terminal()])
    monkeypatch.setattr(builder,'_load_live_outcome_rows',load)
    builder.build_meta_labeler_pool(include_live_outcomes=True)
    assert seen['min_bot_date']==inspect.signature(LiveOutcomeIngestor).parameters['min_bot_date'].default


def test_evidence_columns_are_outcomes_not_predictors():
    from neutralgrid.models.meta_labeler import _is_label_column, ACTIVE_SNAPSHOT_META_FEATURES
    for name in ['hlabel_detail_fastwin_target','hlabel_detail_fastwin_evidence_basis','hlabel_detail_fastwin_upper_bound_hours']:
        assert _is_label_column(name)
        assert name not in ACTIVE_SNAPSHOT_META_FEATURES


def test_verified_slow_path_is_a_negative_and_terminal_loss_does_not_override_fast_path():
    from neutralgrid.training.fastwin_labels import classify_live_fastwin_evidence
    row=terminal(net_pnl_pct=4.,time_to_target_hours=8.,target_reached=True,
                 end_time_utc='2026-11-01T09:00:00Z',t1='2026-11-01T09:00:00Z')
    result=classify_live_fastwin_evidence(pd.DataFrame([row]),pnl_col='net_pnl_pct')
    assert result.iloc[0]['label']==0


def test_terminal_observation_uses_verified_timestamps_not_rounded_display_duration():
    from neutralgrid.training.fastwin_labels import classify_live_fastwin_evidence
    row=terminal(duration_hours=7.,end_time_utc='2026-11-01T07:00:01Z',t1='2026-11-01T07:00:01Z')
    result=classify_live_fastwin_evidence(pd.DataFrame([row]),pnl_col='net_pnl_pct')
    assert pd.isna(result.iloc[0]['label'])


@pytest.mark.parametrize('target',[ACTIVE_META_TARGET_CONTRACT, 'final_net_pnl_ge_3pct_v1'])
def test_cli_passes_selected_contract_to_builder(monkeypatch,tmp_path,target):
    import neutralgrid.training.unified_training_builder as module
    seen={}
    class Builder:
        def __init__(self,**kwargs): pass
        def build_meta_labeler_pool(self,**kwargs):
            seen.update(kwargs)
            return pd.DataFrame([{'source':'backtest','sample_weight_override':1.}])
    monkeypatch.setattr(module,'UnifiedTrainingBuilder',Builder)
    monkeypatch.setattr(cli,'validate_retrain_pool_source',lambda *a,**kw:{})
    monkeypatch.setattr(cli,'load_pool_manifest',lambda *a,**kw:{})
    monkeypatch.setattr('sys.argv',['retrain_meta_labeler.py','--backtest-results-dir',str(tmp_path),'--include-live-outcomes','--target-contract',target])
    cli._build_unified_training_data(cli.parse_args())
    assert seen['live_target_contract']==target
    assert seen['include_live_outcomes'] is True


def test_active_contract_labels_realized_pnl_under_six_hours():
    frame = mixed(terminal(net_pnl_pct=3.0, end_time_utc='2026-11-01T06:00:00Z',
                           t1='2026-11-01T06:00:00Z'))
    # The active contract measures the observed 6h interval. The shared fixture
    # carries a 7h observation window, whose 6h outcome was never recorded, so
    # for this active-contract case the negative is a genuine 6h backtest.
    frame.loc[0, 'duration_hours'] = 6.0
    selected, summary = cli.prepare_fast_target_training_frame(
        frame, pnl_col='net_pnl_pct',
        target_contract=ACTIVE_META_TARGET_CONTRACT,
    )
    assert selected[cli.FAST_TARGET_LABEL_COLUMN].tolist() == [0, 1]
    assert selected.iloc[1]['hlabel_detail_fastwin_evidence_basis'] == (
        'realized_net_pnl_within_holding_limit'
    )
    assert summary['label_basis'] == 'realized_net_pnl_under_holding_limit'


def test_active_contract_labels_completed_below_three_as_negative():
    from neutralgrid.training.fastwin_labels import classify_live_realized_fastwin_evidence
    row = terminal(net_pnl_pct=2.999999, end_time_utc='2026-11-01T06:00:00Z',
                   t1='2026-11-01T06:00:00Z')
    result = classify_live_realized_fastwin_evidence(
        pd.DataFrame([row]), pnl_col='net_pnl_pct'
    )
    assert result.iloc[0]['label'] == 0
    assert result.iloc[0]['basis'] == 'realized_net_pnl_below_threshold'


def test_prepare_excludes_conflicting_candidate_outcomes_before_training():
    frame = pd.DataFrame([
        {"source": "backtest", "candidate_id": "A", "symbol": "AUSDT",
         "max_holding_bars": 360., "net_pnl_pct": 5.0},
        {"source": "backtest", "candidate_id": "A", "symbol": "AUSDT",
         "max_holding_bars": 360., "net_pnl_pct": -5.0},
        {"source": "backtest", "candidate_id": "B", "symbol": "BUSDT",
         "max_holding_bars": 360., "net_pnl_pct": 5.0},
        {"source": "backtest", "candidate_id": "C", "symbol": "CUSDT",
         "max_holding_bars": 360., "net_pnl_pct": -5.0},
    ])
    selected, summary = cli.prepare_fast_target_training_frame(
        frame, pnl_col="net_pnl_pct",
        target_contract=ACTIVE_META_TARGET_CONTRACT,
    )
    assert selected["candidate_id"].tolist() == ["B", "C"]
    assert summary["dedup"]["conflicting_candidate_ids"] == ["A"]
    assert summary["dedup"]["conflicting_rows_excluded"] == 2
    assert summary["positive_count"] == 1
    assert summary["negative_count"] == 1


def test_active_contract_excludes_bot_that_ran_past_six_hours():
    from neutralgrid.training.fastwin_labels import classify_live_realized_fastwin_evidence
    row = terminal(net_pnl_pct=5.0, end_time_utc='2026-11-01T06:00:01Z',
                   t1='2026-11-01T06:00:01Z')
    result = classify_live_realized_fastwin_evidence(
        pd.DataFrame([row]), pnl_col='net_pnl_pct'
    )
    assert pd.isna(result.iloc[0]['label'])
    assert result.iloc[0]['reason'] == 'outside_holding_limit'
