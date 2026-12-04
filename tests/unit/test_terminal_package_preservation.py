"""Exercise OPC metadata that openpyxl does not retain on a normal save."""
from __future__ import annotations

from pathlib import Path
from datetime import datetime
from zipfile import ZipFile, ZIP_DEFLATED
import xml.etree.ElementTree as ET

import openpyxl
import pytest

from neutralgrid.data.terminal_workbook import _preserve_unrelated_sheet_xml
from neutralgrid.data.terminal_bot_ingestion import TerminalIngestionError


def _source(path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = 'General'
    ws.append(['strategy_id', 'mae'])
    ws.append(['123', None])
    wb.save(path)
    wb.close()
    with ZipFile(path) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    parts['xl/sharedStrings.xml'] = b'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="1" uniqueCount="1"><si><t>123</t></si></sst>'
    parts['xl/worksheets/sheet1.xml'] = parts['xl/worksheets/sheet1.xml'].replace(
        b'<c r="A2" t="inlineStr"><is><t>123</t></is></c>', b'<c r="A2" t="s"><v>0</v></c>')
    parts['xl/custom-retained.xml'] = b'<retained xmlns="urn:test">untouched</retained>'
    parts['xl/_rels/workbook.xml.rels'] = parts['xl/_rels/workbook.xml.rels'].replace(b'</Relationships>',
        b'<Relationship Id="rId50" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>'
        b'<Relationship Id="rId51" Type="urn:test:retained" Target="custom-retained.xml"/></Relationships>')
    parts['[Content_Types].xml'] = parts['[Content_Types].xml'].replace(b'</Types>',
        b'<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
        b'<Override PartName="/xl/custom-retained.xml" ContentType="application/xml"/></Types>')
    with ZipFile(path, 'w', compression=ZIP_DEFLATED) as archive:
        for name, data in parts.items():
            archive.writestr(name, data)


def test_reconciliation_retains_package_graph_and_shared_strings(tmp_path):
    source, staged = tmp_path / 'original.xlsx', tmp_path / 'staged.xlsx'
    _source(source)
    wb = openpyxl.load_workbook(source)
    wb['General']['B2'] = 0
    wb.save(staged)
    wb.close()
    _preserve_unrelated_sheet_xml(source, staged, {'General'}, {'General': {'B2'}})
    with ZipFile(source) as original, ZipFile(staged) as updated:
        assert set(updated.namelist()) == set(original.namelist())
        for name in original.namelist():
            if name != 'xl/worksheets/sheet1.xml':
                assert updated.read(name) == original.read(name), name
    wb = openpyxl.load_workbook(staged)
    assert wb['General']['A2'].value == '123'
    assert wb['General']['B2'].value == 0
    wb.close()


def test_append_shared_string_content_types_use_default_namespace(tmp_path):
    source, staged = tmp_path / 'original.xlsx', tmp_path / 'staged.xlsx'
    _source(source)
    # Separate the OPC serialization regression from the unsupported extension.
    with ZipFile(source) as original:
        parts = {name: original.read(name) for name in original.namelist() if name != 'xl/custom-retained.xml'}
    with ZipFile(source, 'w', compression=ZIP_DEFLATED) as archive:
        for name, data in parts.items():
            if name.endswith('.rels'):
                data = data.replace(b'<Relationship Id="rId51" Type="urn:test:retained" Target="custom-retained.xml"/>', b'')
            if name == '[Content_Types].xml':
                data = data.replace(b'<Override PartName="/xl/custom-retained.xml" ContentType="application/xml"/>', b'')
            archive.writestr(name, data)
    wb = openpyxl.load_workbook(source)
    wb['General'].append(['124', 1])
    wb.create_sheet('Canonical Audit')
    wb.save(staged)
    wb.close()
    _preserve_unrelated_sheet_xml(source, staged, {'General'})
    with ZipFile(staged) as archive:
        data = archive.read('[Content_Types].xml')
        assert b'<Types xmlns=' in data
        assert ET.fromstring(data).tag == '{http://schemas.openxmlformats.org/package/2006/content-types}Types'


def test_reconciliation_appends_date_style_without_losing_original_parts(tmp_path):
    source, staged = tmp_path / 'original.xlsx', tmp_path / 'staged.xlsx'
    _source(source)
    value = datetime(2026, 11, 3, 1, 2, 3)
    wb = openpyxl.load_workbook(source)
    wb['General']['B2'] = value
    wb['General']['B2'].number_format = 'yyyy-mm-dd hh:mm:ss'
    wb.save(staged)
    wb.close()
    _preserve_unrelated_sheet_xml(source, staged, {'General'}, {'General': {'B2'}})
    wb = openpyxl.load_workbook(staged)
    assert wb['General']['B2'].value == value
    assert wb['General']['B2'].number_format == 'yyyy-mm-dd hh:mm:ss'
    wb.close()
    with ZipFile(source) as original, ZipFile(staged) as updated:
        for name in original.namelist():
            if name not in {'xl/worksheets/sheet1.xml', 'xl/styles.xml'}:
                assert updated.read(name) == original.read(name)


def test_append_preserves_unknown_parts_with_an_unchanged_sheet_graph(tmp_path):
    source, staged = tmp_path / 'original.xlsx', tmp_path / 'staged.xlsx'
    _source(source)
    before = source.read_bytes()
    wb = openpyxl.load_workbook(source)
    wb['General'].append(['124', 1])
    wb.save(staged)
    wb.close()
    _preserve_unrelated_sheet_xml(source, staged, {'General'})
    with ZipFile(source) as original, ZipFile(staged) as updated:
        assert set(original.namelist()) == set(updated.namelist())
        assert original.read('xl/custom-retained.xml') == updated.read('xl/custom-retained.xml')
    wb = openpyxl.load_workbook(staged)
    assert wb['General']['A3'].value == '124'
    wb.close()
    assert source.read_bytes() == before


def test_new_sheet_fails_before_dropping_unsupported_package_parts(tmp_path):
    source, staged = tmp_path / 'original.xlsx', tmp_path / 'staged.xlsx'
    _source(source)
    before = source.read_bytes()
    wb = openpyxl.load_workbook(source)
    wb.create_sheet('Canonical Audit')
    wb.save(staged)
    wb.close()
    with pytest.raises(TerminalIngestionError, match='unsupported package parts'):
        _preserve_unrelated_sheet_xml(source, staged, {'Canonical Audit'})
    assert source.read_bytes() == before
