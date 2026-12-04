"""Explicit blank-cell reconciliation; never relax terminal or training admission."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping
import warnings

import openpyxl

from neutralgrid.data.terminal_bot_ingestion import (
    TerminalIngestionError, digest_file, json_bytes, strategy_key, verify_source_tree,
)
from neutralgrid.data.terminal_workbook import (
    AUDIT_COLUMNS, PNL_SHEET, _normal, _preserve_unrelated_sheet_xml, _rows, _snapshot,
    expand_tables, headers, workbook_lock,
)
from neutralgrid.data.workbook_timestamps import END_TIME_NUMBER_FORMAT


RECONCILABLE_GENERAL = frozenset({
    "start_time_utc", "end_time_utc", "duration_hours", "invested_margin_usdt", "leverage",
    "grids_count", "mode", "price_range_low", "price_range_high", "grid_spacing_pct",
    "total_profit_usdt", "pnl_pct", "realized_pnl_usdt", "unrealized_pnl_usdt", "funding_fee_usdt",
    "commission_usdt", "mae", "mfe", "mae_pct_initial", "mfe_pct_initial", "profit_factor",
    "maker_count", "taker_count", "total_trades", "executed_qty", "notional_completed",
    "adx_1h", "adx_15m", "adx_5m", "rsi_15m", "ema_slope_1h", "ema_crosses_5m",
    "vwap_crosses_5m", "range_size_pct", "bb_width", "trend_structure", "trigger_price",
    "liquidity_stability_z_1h", "parkinson_vol_ratio_4h_24h_pre", "variance_ratio_1m_15m_pre_2h",
})


def commit_missing_cells(path: Path, strategy_id: str, expected_sha256: str,
                         updates: Mapping[str, Mapping[str, Any]], *, receipt: Path) -> bool:
    """Fill only blanks, bound to an unchanged workbook and preserved receipt.

    Source validation and derivation belong to the caller. This transaction
    verifies that its exact proposed updates are the ones archived in the receipt,
    that all referenced files are unchanged, and that no unrelated cell changes.
    Meta Features and HMM/candidate authority cannot be written through this API.
    """
    if path.suffix.lower() != ".xlsx" or not path.is_file():
        raise TerminalIngestionError("workbook_format", "reconciliation requires an existing .xlsx workbook")
    sid = strategy_key(strategy_id)
    try:
        raw = json.loads(receipt.read_bytes())
    except (OSError,UnicodeError,ValueError) as exc:
        raise TerminalIngestionError("reconciliation_receipt", "reconciliation receipt is missing, unreadable or invalid JSON") from exc
    if (not isinstance(raw,dict) or not {"workbook_sha256","strategy_id","symbol","updates","sources","training_admission"}.issubset(raw)
            or not isinstance(raw["updates"],dict) or not isinstance(raw["sources"],dict)):
        raise TerminalIngestionError("reconciliation_receipt", "reconciliation receipt has an invalid schema")
    if raw.get("workbook_sha256") != expected_sha256:
        raise TerminalIngestionError("workbook_changed", "receipt and expected workbook fingerprint differ")
    if (strategy_key(raw.get("strategy_id")) != sid or json_bytes(raw.get("updates")) != json_bytes(updates)
            or not raw.get("sources") or raw.get("training_admission") != "not_assessed"):
        raise TerminalIngestionError("reconciliation_receipt", "updates must match a source-bound non-training receipt")
    verify_source_tree(raw["sources"])
    receipt_hash = digest_file(receipt)
    fingerprint = hashlib.sha256(json_bytes({"receipt_sha256":receipt_hash,"strategy_id":sid,"updates":updates})).hexdigest()
    marker = [f"terminal_reconcile:{sid}",fingerprint,f"{receipt.resolve()} sha256={receipt_hash}"]
    with workbook_lock(path):
        before = digest_file(path)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=UserWarning, module="openpyxl.*")
            workbook = openpyxl.load_workbook(path)
        temporary: Path | None = None
        closed = False
        try:
            if "General" not in workbook or "Canonical Audit" not in workbook:
                raise TerminalIngestionError("workbook_schema", "reconciliation requires General and Canonical Audit")
            general = _rows(workbook["General"]).get(sid)
            if general is None or general.get("symbol") != raw.get("symbol"):
                raise TerminalIngestionError("reconciliation_identity", "receipt does not match an existing exact bot")
            audit = workbook["Canonical Audit"]
            if headers(audit) != AUDIT_COLUMNS:
                raise TerminalIngestionError("workbook_schema", "Canonical Audit header mismatch")
            already = any(list(row)==marker for row in audit.iter_rows(min_row=2,values_only=True))
            if before != expected_sha256 and not already:
                raise TerminalIngestionError("workbook_changed", "workbook changed after reconciliation review")
            preserved = _snapshot(workbook)
            changed_cells: dict[str,set[str]] = {}
            expected_cells: dict[tuple[str,str],Any] = {}
            for sheet, fields in updates.items():
                if sheet not in {"General",PNL_SHEET} or sheet not in workbook:
                    raise TerminalIngestionError("reconciliation_field", "only existing General and PnL sheets can be reconciled")
                ws = workbook[sheet]
                names = headers(ws)
                records = _rows(ws)
                row = records.get(sid)
                if row is None:
                    if sheet != PNL_SHEET or already:
                        raise TerminalIngestionError("reconciliation_identity", "reconciliation row is missing")
                    ws.append([sid if name=="strategy_id" else raw["symbol"] if name=="symbol" else None for name in names])
                    row_index = ws.max_row
                    for identity_field in ("strategy_id","symbol"):
                        identity_cell = ws.cell(row_index,names.index(identity_field)+1)
                        expected_cells[(sheet,identity_cell.coordinate)] = identity_cell.value
                else:
                    if row.get("symbol") != raw["symbol"]:
                        raise TerminalIngestionError("reconciliation_identity", "auxiliary identity differs")
                    id_column = names.index("strategy_id")+1
                    row_index = next(i for i in range(2,ws.max_row+1) if ws.cell(i,id_column).value is not None and strategy_key(ws.cell(i,id_column).value)==sid)
                for field,value in fields.items():
                    allowed = field in RECONCILABLE_GENERAL if sheet=="General" else field.startswith("pnl_curve_")
                    if not allowed or field not in names:
                        raise TerminalIngestionError("reconciliation_field", f"field is not eligible: {sheet}.{field}")
                    if (value is None or isinstance(value,bool) or type(value).__name__=="bool"
                            or isinstance(value,Real) and not math.isfinite(float(value))
                            or isinstance(value,str) and value.startswith("=")):
                        raise TerminalIngestionError("reconciliation_value", f"invalid proposed value for {field}")
                    cell = ws.cell(row_index,names.index(field)+1)
                    if any(cell.coordinate in merged for merged in ws.merged_cells.ranges):
                        raise TerminalIngestionError("reconciliation_field", "a target cell overlaps a merged range")
                    if already:
                        if _normal(cell.value,field) != _normal(value,field):
                            raise TerminalIngestionError("reconciliation_conflict", "published reconciliation cells changed")
                        continue
                    if cell.value not in (None,""):
                        raise TerminalIngestionError("reconciliation_conflict", f"refusing to replace observed {sheet}.{field}")
                    if isinstance(value,datetime) and value.tzinfo is not None:
                        value = value.astimezone(timezone.utc).replace(tzinfo=None)
                    if isinstance(value,Integral):
                        value = int(value)
                    elif isinstance(value,Real):
                        value = float(value)
                    ws.cell(row_index,names.index(field)+1,value=value)
                    if field=="end_time_utc":
                        cell.number_format = END_TIME_NUMBER_FORMAT
                    changed_cells.setdefault(sheet,set()).add(cell.coordinate)
                    expected_cells[(sheet,cell.coordinate)] = value
                expand_tables(ws)
            if already or not expected_cells:
                return False
            audit.append(marker)
            expand_tables(audit)
            prepared_snapshot = _snapshot(workbook)
            sheet_order = list(workbook.sheetnames)
            changed = set(changed_cells)|{"Canonical Audit"}
            fd,name = tempfile.mkstemp(prefix=".ingest-",suffix=".xlsx",dir=path.parent)
            os.close(fd)
            temporary = Path(name)
            workbook.save(temporary)
            if digest_file(path)!=before:
                raise TerminalIngestionError("workbook_changed", "workbook changed during reconciliation staging")
            _preserve_unrelated_sheet_xml(path,temporary,changed,changed_cells)
            with temporary.open("r+b") as stream:
                os.fsync(stream.fileno())
            verified = openpyxl.load_workbook(temporary)
            try:
                after = _snapshot(verified)
                if verified.sheetnames != sheet_order:
                    raise TerminalIngestionError("preservation_failed", "worksheet identities or order changed")
                for sheet,prior in preserved.items():
                    if sheet not in changed and after.get(sheet)!=prior:
                        raise TerminalIngestionError("preservation_failed", f"unrelated sheet changed: {sheet}")
                    for coord,value in prior["cells"].items():
                        if coord not in changed_cells.get(sheet,set()) and after[sheet]["cells"].get(coord)!=value:
                            raise TerminalIngestionError("preservation_failed", f"unrelated cell changed: {sheet}!{coord}")
                    for attribute in ("merged","tables","widths","heights"):
                        if after[sheet][attribute] != prepared_snapshot[sheet][attribute]:
                            raise TerminalIngestionError("preservation_failed", f"worksheet {attribute} changed: {sheet}")
                for (sheet,coord),value in expected_cells.items():
                    if _normal(verified[sheet][coord].value,"") != _normal(value,""):
                        raise TerminalIngestionError("write_verification", f"reconciled value differs: {sheet}!{coord}")
                for sheet in updates:
                    verified_row = _rows(verified[sheet]).get(sid)
                    if verified_row is None or verified_row.get("symbol") != raw["symbol"]:
                        raise TerminalIngestionError("write_verification", "reconciled bot identity differs")
                if list(next(verified["Canonical Audit"].iter_rows(min_row=verified["Canonical Audit"].max_row,values_only=True)))!=marker:
                    raise TerminalIngestionError("write_verification", "reconciliation audit marker differs")
            finally:
                verified.close()
            verify_source_tree(raw["sources"])
            if digest_file(receipt)!=receipt_hash or digest_file(path)!=before:
                raise TerminalIngestionError("workbook_changed", "receipt or workbook changed before reconciliation publication")
            workbook.close()
            closed = True
            os.replace(temporary,path)
            return True
        finally:
            if not closed:
                workbook.close()
            if temporary is not None:
                temporary.unlink(missing_ok=True)
