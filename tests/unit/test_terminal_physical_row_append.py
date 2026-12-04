"""Append must not overwrite physical empty rows retained by the package writer."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import openpyxl
from openpyxl.worksheet.table import Table
import pytest

from neutralgrid.data.terminal_workbook import (
    AUDIT_COLUMNS, _append_after_preserved_rows, _rows, _sheet_parts, commit_workbook,
)
from neutralgrid.data.terminal_bot_ingestion import TerminalIngestionError

_NS = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


@pytest.mark.parametrize('sheet_name', ['General', 'PnL Curve Features', 'Canonical Audit'])
@pytest.mark.parametrize('styled', [False, True])
def test_terminal_append_retains_physical_empty_rows(tmp_path: Path, sheet_name: str, styled: bool) -> None:
    path = tmp_path / 'canonical.xlsx'
    workbook = openpyxl.Workbook()
    general = workbook.active
    assert general is not None
    general.title = 'General'
    general.append(['strategy_id', 'symbol', 'total_profit_usdt'])
    general.append(['111', 'BTCUSDT', 1.0])
    curve = workbook.create_sheet('PnL Curve Features')
    curve.append(['strategy_id', 'symbol', 'pnl_curve_points'])
    curve.append(['111', 'BTCUSDT', 3])
    audit = workbook.create_sheet('Canonical Audit')
    audit.append(AUDIT_COLUMNS)
    audit.append(['existing', 'retained', 'original evidence'])
    for index, worksheet in enumerate(workbook.worksheets):
        worksheet.add_table(Table(displayName=f'TerminalTable{index}', ref='A1:C2'))
    workbook.save(path)
    workbook.close()

    with ZipFile(path) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
        sheet_part = _sheet_parts(archive)[sheet_name]
    root = ET.fromstring(parts[sheet_part])
    data = root.find('s:sheetData', _NS)
    assert data is not None
    for number in range(3, 9):
        attrs = {'r': str(number)}
        if styled:
            attrs.update(ht='20', customHeight='1', hidden='1')
        ET.SubElement(data, f"{{{_NS['s']}}}row", attrs)
    dimension = root.find('s:dimension', _NS)
    assert dimension is not None
    dimension.set('ref', 'A1:C8')
    parts[sheet_part] = ET.tostring(root)
    old_rows = {row.attrib['r']: ET.tostring(row) for row in data}
    with ZipFile(path, 'w', compression=ZIP_DEFLATED) as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
    workbook = openpyxl.load_workbook(path)
    assert workbook[sheet_name].max_row == 2
    workbook.close()

    receipt = tmp_path / 'receipt.json'
    receipt.write_text('{"fixture":"append-only terminal"}', encoding='utf-8')
    row = {'strategy_id': '222', 'symbol': 'ETHUSDT', 'total_profit_usdt': 2.0}
    pnl_row = {'strategy_id': '222', 'symbol': 'ETHUSDT', 'pnl_curve_points': 4}
    assert commit_workbook(path, row, list(row), curve=pnl_row,
                           curve_columns=list(pnl_row), receipt=receipt)
    workbook = openpyxl.load_workbook(path)
    try:
        assert set(_rows(workbook['General'])) == {'111', '222'}
        assert set(_rows(workbook['PnL Curve Features'])) == {'111', '222'}
        for name in workbook.sheetnames:
            expected_row = 9 if name == sheet_name else 3
            assert workbook[name].max_row == expected_row
            assert workbook[name].cell(expected_row, 1).value == (
                'terminal_ingest:222' if name == 'Canonical Audit' else '222')
            assert next(iter(workbook[name].tables.values())).ref == f'A1:C{expected_row}'
    finally:
        workbook.close()
    with ZipFile(path) as archive:
        updated = ET.fromstring(archive.read(sheet_part)).find('s:sheetData', _NS)
        assert updated is not None
        new_rows = {item.attrib['r']: ET.tostring(item) for item in updated}
        assert all(new_rows[number] == content for number, content in old_rows.items())
    committed = path.read_bytes()
    assert not commit_workbook(path, row, list(row), curve=pnl_row,
                               curve_columns=list(pnl_row), receipt=receipt)
    assert path.read_bytes() == committed


@pytest.mark.parametrize('extent_source', ['cells', 'row_dimensions', 'physical_xml'])
def test_append_at_excel_row_limit_fails_before_writing(extent_source: str) -> None:
    worksheet = SimpleNamespace(
        max_row=1048576 if extent_source == 'cells' else 1,
        row_dimensions={1048576: object()} if extent_source == 'row_dimensions' else {},
        cell=lambda **kwargs: pytest.fail('A full worksheet must fail before writing any cell'),
    )
    with pytest.raises(TerminalIngestionError, match='no worksheet row available'):
        _append_after_preserved_rows(worksheet, ['222', 'ETHUSDT'],
                                     1048576 if extent_source == 'physical_xml' else 0)


@pytest.mark.parametrize('untouched_name', ['Auxiliary', 'PnL Curve Features', 'Canonical Audit'])
def test_implicit_rows_in_unmodified_sheets_do_not_block_append(tmp_path: Path, untouched_name: str) -> None:
    path = tmp_path / 'canonical.xlsx'
    workbook = openpyxl.Workbook()
    general = workbook.active
    assert general is not None
    general.title = 'General'
    general.append(['strategy_id', 'symbol'])
    general.append(['111', 'BTCUSDT'])
    untouched = workbook.create_sheet(untouched_name)
    if untouched_name == 'PnL Curve Features':
        untouched.append(['strategy_id', 'symbol'])
        untouched.append(['111', 'BTCUSDT'])
    elif untouched_name == 'Canonical Audit':
        untouched.append(AUDIT_COLUMNS)
        untouched.append(['original', 'retained', 'evidence'])
    else:
        untouched.append(['original'])
        untouched.append(['retained'])
    workbook.save(path)
    workbook.close()
    with ZipFile(path) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    root = ET.fromstring(parts['xl/worksheets/sheet2.xml'])
    rows = root.findall('s:sheetData/s:row', _NS)
    del rows[1].attrib['r']  # The installed reader infers the next sequential row.
    parts['xl/worksheets/sheet2.xml'] = ET.tostring(root)
    with ZipFile(path, 'w', compression=ZIP_DEFLATED) as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
    assert commit_workbook(path, {'strategy_id': '222', 'symbol': 'ETHUSDT'}, ['strategy_id', 'symbol'])
    with ZipFile(path) as archive:
        assert archive.read('xl/worksheets/sheet2.xml') == parts['xl/worksheets/sheet2.xml']


def test_legacy_single_sheet_append_uses_its_physical_extent(tmp_path: Path) -> None:
    path = tmp_path / 'legacy.xlsx'
    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    assert worksheet is not None
    worksheet.title = 'Sheet1'
    worksheet.append(['strategy_id', 'symbol'])
    worksheet.append(['111', 'BTCUSDT'])
    workbook.save(path)
    workbook.close()
    with ZipFile(path) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    root = ET.fromstring(parts['xl/worksheets/sheet1.xml'])
    data = root.find('s:sheetData', _NS)
    assert data is not None
    for number in range(3, 9):
        ET.SubElement(data, f"{{{_NS['s']}}}row", {'r': str(number)})
    parts['xl/worksheets/sheet1.xml'] = ET.tostring(root)
    with ZipFile(path, 'w', compression=ZIP_DEFLATED) as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
    assert commit_workbook(path, {'strategy_id': '222', 'symbol': 'ETHUSDT'}, ['strategy_id', 'symbol'])
    workbook = openpyxl.load_workbook(path)
    try:
        assert workbook.sheetnames == ['Sheet1']
        assert workbook['Sheet1']['A9'].value == '222'
    finally:
        workbook.close()
