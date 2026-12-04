"""Patch reconciliation cells without round-tripping the surrounding OPC package."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import Mapping
from xml.dom import minidom
import zipfile

import openpyxl
from openpyxl.utils import coordinate_to_tuple

from neutralgrid.data.terminal_bot_ingestion import TerminalIngestionError

_S = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'


def _children(node: minidom.Element, name: str) -> list[minidom.Element]:
    return [child for child in node.childNodes if isinstance(child, minidom.Element)
            and child.namespaceURI == _S and child.localName == name]


def _root(document: minidom.Document) -> minidom.Element:
    root = document.documentElement
    if root is None:
        raise TerminalIngestionError('preservation_failed', 'XML document has no root')
    return root


def _cell_node(document: minidom.Document, node: minidom.Node,
               styles: Mapping[int, int] | None = None) -> minidom.Element | minidom.Text:
    """New rows/cells use the destination's worksheet namespace, not staging prefixes."""
    if isinstance(node, minidom.Text):
        return document.createTextNode(node.data)
    if not isinstance(node, minidom.Element) or node.namespaceURI != _S:
        raise TerminalIngestionError('preservation_failed', 'unsupported new cell XML')
    prefix = _root(document).prefix
    result = document.createElementNS(_S, f'{prefix}:{node.localName}' if prefix else node.localName)
    for attribute in node.attributes.values():
        if attribute.namespaceURI is None:
            result.setAttribute(attribute.name, attribute.value)
        elif attribute.namespaceURI == 'http://www.w3.org/XML/1998/namespace':
            result.setAttributeNS(attribute.namespaceURI, attribute.name, attribute.value)
        elif attribute.namespaceURI != 'http://www.w3.org/2000/xmlns/':
            raise TerminalIngestionError('preservation_failed', 'unsupported new cell attribute')
    for child in node.childNodes:
        result.appendChild(_cell_node(document, child, styles))
    if node.localName == 'c' and result.hasAttribute('s') and styles is not None:
        result.setAttribute('s', str(styles[int(result.getAttribute('s'))]))
    if node.localName == 'col' and result.hasAttribute('style') and styles is not None:
        result.setAttribute('style', str(styles[int(result.getAttribute('style'))]))
    return result


def patch_reconciliation_package(source: Path, staged: Path, parts: Mapping[str, str],
                                 changed: set[str], updated_cells: Mapping[str, set[str]],
                                 *, append_rows: bool = False) -> None:
    """Retain every original package part; only cells, row extent and table extent vary.

    Reconciliation cannot introduce sheets, relationships or table objects.
    New numeric/date styles may append to existing definitions without renumbering them.
    The caller reopens the result and compares every intended value/style before publishing.
    """
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(staged) as fresh:
        replacements: dict[str, bytes] = {}
        with ExitStack() as resources:
            old_wb = openpyxl.load_workbook(source)
            resources.callback(old_wb.close)
            new_wb = openpyxl.load_workbook(staged)
            resources.callback(new_wb.close)
            for attribute in ('_fonts', '_fills', '_borders', '_alignments', '_protections', '_named_styles'):
                if getattr(old_wb, attribute) != getattr(new_wb, attribute):
                    raise TerminalIngestionError('preservation_failed', 'reconciliation changed style components')
            for attribute in ('_cell_styles', '_number_formats'):
                previous, current = getattr(old_wb, attribute), getattr(new_wb, attribute)
                if list(current[:len(previous)]) != list(previous):
                    raise TerminalIngestionError('preservation_failed', 'reconciliation renumbered existing styles')
            old_styles, new_styles = list(getattr(old_wb, '_cell_styles')), list(getattr(new_wb, '_cell_styles'))
            style_map = {index: old_styles.index(style) for index, style in enumerate(new_styles) if style in old_styles}
            additions = [index for index in range(len(new_styles)) if index not in style_map]
        if additions:
            old_doc = minidom.parseString(original.read('xl/styles.xml'))
            new_doc = minidom.parseString(fresh.read('xl/styles.xml'))
            try:
                old_formats = _children(_root(old_doc), 'numFmts')
                new_formats = _children(_root(new_doc), 'numFmts')
                by_code = {item.getAttribute('formatCode'): int(item.getAttribute('numFmtId'))
                           for group in old_formats for item in _children(group, 'numFmt')}
                remapped_formats: dict[int, int] = {}
                for group in new_formats:
                    for item in _children(group, 'numFmt'):
                        code = item.getAttribute('formatCode')
                        if code not in by_code:
                            if not old_formats:
                                container = old_doc.createElementNS(_S, 'numFmts')
                                _root(old_doc).insertBefore(container, _root(old_doc).firstChild)
                                old_formats = [container]
                            by_code[code] = max([163, *by_code.values()]) + 1
                            addition = _cell_node(old_doc, item)
                            assert isinstance(addition, minidom.Element)
                            addition.setAttribute('numFmtId', str(by_code[code]))
                            old_formats[0].appendChild(addition)
                            old_formats[0].setAttribute('count', str(len(_children(old_formats[0], 'numFmt'))))
                        remapped_formats[int(item.getAttribute('numFmtId'))] = by_code[code]
                old_xfs = _children(_root(old_doc), 'cellXfs')[0]
                new_xfs = _children(_children(_root(new_doc), 'cellXfs')[0], 'xf')
                for index in additions:
                    addition = _cell_node(old_doc, new_xfs[index])
                    assert isinstance(addition, minidom.Element)
                    number = int(addition.getAttribute('numFmtId') or '0')
                    addition.setAttribute('numFmtId', str(remapped_formats.get(number, number)))
                    style_map[index] = len(_children(old_xfs, 'xf'))
                    old_xfs.appendChild(addition)
                old_xfs.setAttribute('count', str(len(_children(old_xfs, 'xf'))))
                replacements['xl/styles.xml'] = old_doc.toxml(encoding='utf-8')
            finally:
                old_doc.unlink()
                new_doc.unlink()
        for name in changed:
            part = parts[name]
            old_doc, new_doc = minidom.parseString(original.read(part)), minidom.parseString(fresh.read(part))
            try:
                old_data = _children(_root(old_doc), 'sheetData')[0]
                new_data = _children(_root(new_doc), 'sheetData')[0]
                if append_rows:
                    old_cols, new_cols = _children(_root(old_doc), 'cols'), _children(_root(new_doc), 'cols')
                    if new_cols and not old_cols:
                        _root(old_doc).insertBefore(_cell_node(old_doc, new_cols[0], style_map), old_data)
                    elif old_cols and new_cols:
                        existing = {(int(col.getAttribute('min')), int(col.getAttribute('max'))): col
                                    for col in _children(old_cols[0], 'col')}
                        for col in _children(new_cols[0], 'col'):
                            span = (int(col.getAttribute('min')), int(col.getAttribute('max')))
                            if span in existing:
                                if col.hasAttribute('style'):
                                    existing[span].setAttribute('style', str(style_map[int(col.getAttribute('style'))]))
                            else:
                                if any(span[0] <= end and start <= span[1] for start, end in existing):
                                    raise TerminalIngestionError('preservation_failed', 'overlapping column definitions changed')
                                old_cols[0].appendChild(_cell_node(old_doc, col, style_map))
                old_rows = {row.getAttribute('r'): row for row in _children(old_data, 'row')}
                new_rows = {row.getAttribute('r'): row for row in _children(new_data, 'row')}
                if not old_rows.keys() <= new_rows.keys():
                    raise TerminalIngestionError('preservation_failed', 'reconciliation removed rows')
                for key, row in new_rows.items():
                    if key not in old_rows:
                        if not append_rows and name not in {'Canonical Audit', 'PnL Curve Features'}:
                            raise TerminalIngestionError('preservation_failed', 'reconciliation added data rows')
                        old_data.appendChild(_cell_node(old_doc, row, style_map))
                        continue
                    prior = old_rows[key]
                    for cell in _children(row, 'c'):
                        coordinate = cell.getAttribute('r')
                        if coordinate not in updated_cells.get(name, set()):
                            continue
                        for previous in _children(prior, 'c'):
                            if previous.getAttribute('r') == coordinate:
                                prior.removeChild(previous)
                        column = coordinate_to_tuple(coordinate)[1]
                        following = next((item for item in _children(prior, 'c')
                                          if coordinate_to_tuple(item.getAttribute('r'))[1] > column), None)
                        prior.insertBefore(_cell_node(old_doc, cell, style_map), following)
                old_dimensions = _children(_root(old_doc), 'dimension')
                new_dimensions = _children(_root(new_doc), 'dimension')
                if old_dimensions and new_dimensions:
                    old_dimensions[0].setAttribute('ref', new_dimensions[0].getAttribute('ref'))
                replacements[part] = old_doc.toxml(encoding='utf-8')
            finally:
                old_doc.unlink()
                new_doc.unlink()
        # Table identities and definitions stay original; only explicit range growth survives.
        for part in original.namelist():
            if not part.startswith('xl/tables/') or not part.endswith('.xml'):
                continue
            old_doc, new_doc = minidom.parseString(original.read(part)), minidom.parseString(fresh.read(part))
            try:
                old_root, new_root = _root(old_doc), _root(new_doc)
                if old_root.getAttribute('name') != new_root.getAttribute('name'):
                    raise TerminalIngestionError('preservation_failed', 'table part identity changed')
                if old_root.getAttribute('ref') != new_root.getAttribute('ref'):
                    old_root.setAttribute('ref', new_root.getAttribute('ref'))
                    old_filter, new_filter = _children(old_root, 'autoFilter'), _children(new_root, 'autoFilter')
                    if old_filter and new_filter:
                        old_filter[0].setAttribute('ref', new_filter[0].getAttribute('ref'))
                    replacements[part] = old_doc.toxml(encoding='utf-8')
            finally:
                old_doc.unlink()
                new_doc.unlink()
        entries = [(info, replacements.get(info.filename, original.read(info.filename)))
                   for info in original.infolist()]
    with zipfile.ZipFile(staged, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for info, data in entries:
            archive.writestr(info, data)
