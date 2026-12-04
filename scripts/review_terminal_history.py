"""Review a captured history range completely without changing the workbook."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import logging
from pathlib import Path
import sys

import openpyxl

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from new_bot_data_extractor import review_terminal_capture
from neutralgrid.data.terminal_bot_ingestion import (
    TerminalIngestionError, digest_file, immutable_bytes, json_bytes, project_path, strategy_key, verify_source_tree,
)
from neutralgrid.data.terminal_workbook import _rows, general_sheet

logger = logging.getLogger(__name__)


def review_history(workbook_path: Path, captures: Path, first: str, last: str,
                   *, live_root: Path | None = None) -> dict:
    workbook_path, captures = project_path(workbook_path), project_path(captures)
    code_root=Path(__file__).resolve().parents[1]
    code_paths=[Path(__file__),code_root/'new_bot_data_extractor.py',code_root/'_bot_data_extractor_core.py',
                code_root/'src/neutralgrid/data/terminal_reconciliation.py',code_root/'src/neutralgrid/data/terminal_bot_ingestion.py']
    source_hashes={str(path):digest_file(path) for path in code_paths}
    before = digest_file(workbook_path)
    workbook = openpyxl.load_workbook(workbook_path,read_only=True,data_only=False)
    try:
        rows = _rows(general_sheet(workbook))
        curves = _rows(workbook['PnL Curve Features']) if 'PnL Curve Features' in workbook.sheetnames else {}
        ids = list(rows)
        try:
            start,end = ids.index(strategy_key(first)),ids.index(strategy_key(last))
        except ValueError as exc:
            raise TerminalIngestionError('history_range','requested endpoint is absent from General') from exc
        if start>end:
            raise TerminalIngestionError('history_range','requested endpoints are reversed in General')
        records=[]
        for sid in ids[start:end+1]:
            path = captures/f'{sid}_ui.json'
            try:
                result = review_terminal_capture(path,rows[sid],curve_existing=curves.get(sid),live_root=live_root)
                record = result.receipt()
            except TerminalIngestionError as exc:
                record = {'disposition':'quarantined','issues':[asdict(exc.issue)]}
            record.update(strategy_id=sid,symbol=rows[sid]['symbol'],capture_path=str(path))
            records.append(record)
    finally:
        workbook.close()
    for record in records:
        verify_source_tree(record.get('sources',{}))
    if digest_file(workbook_path)!=before:
        raise TerminalIngestionError('workbook_changed','workbook changed during history review')
    if source_hashes!={str(path):digest_file(path) for path in code_paths}:
        raise TerminalIngestionError('code_changed','implementation changed during history review; rerun a stable snapshot')
    return {'workbook_sha256':before,'source_hashes':source_hashes,'selected':len(records),
            'dispositions':dict(Counter(r['disposition'] for r in records)),
            'field_classifications':dict(Counter(c['classification'] for r in records for c in r.get('comparisons',[]))),
            'records':records}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workbook',type=Path,default=Path('data/new_expired_bots.xlsx'))
    parser.add_argument('--captures',type=Path,required=True)
    parser.add_argument('--first-strategy',required=True)
    parser.add_argument('--last-strategy',required=True)
    parser.add_argument('--live-root',type=Path)
    parser.add_argument('--output-json',type=Path,required=True,help='Fresh review destination; conflicting existing reports are preserved')
    args=parser.parse_args()
    output=project_path(args.output_json)
    if output.resolve()==project_path(args.workbook).resolve() or output.suffix.lower()!='.json':
        raise TerminalIngestionError('review_output','review output must be a separate JSON file')
    result=review_history(args.workbook,args.captures,args.first_strategy,args.last_strategy,live_root=args.live_root)
    output.parent.mkdir(parents=True,exist_ok=True)
    immutable_bytes(output,json_bytes(result))
    logger.info('Reviewed %s captured strategies; workbook unchanged; report=%s',result['selected'],output)


if __name__=='__main__':
    main()
