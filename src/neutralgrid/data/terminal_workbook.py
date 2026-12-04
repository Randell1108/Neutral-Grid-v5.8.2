"""Single-transaction terminal workbook publication with conservative retries."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import os
from pathlib import Path
import posixpath
import tempfile
from typing import Any, Iterator, Mapping, Sequence
import warnings
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import openpyxl
from openpyxl.utils import coordinate_to_tuple, get_column_letter, range_boundaries
from openpyxl.styles.cell_style import StyleArray

from neutralgrid.data.terminal_bot_ingestion import (
    TerminalIngestionError, digest_file, immutable_bytes, json_bytes, strategy_key,
)
from neutralgrid.data.workbook_timestamps import END_TIME_NUMBER_FORMAT, normalize_end_time_utc
from neutralgrid.data.terminal_package_patch import patch_reconciliation_package


PNL_SHEET = "PnL Curve Features"
AUDIT_COLUMNS = ["metric", "value", "evidence_or_rule"]
_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_REL = "http://schemas.openxmlformats.org/package/2006/relationships"


def _package_xml(root: ET.Element, namespace: str) -> bytes:
    """OPC readers require default-namespace package control elements."""
    for element in root.iter():
        if not element.tag.startswith(f"{{{namespace}}}"):
            raise TerminalIngestionError("preservation_failed", "unexpected package control namespace")
        element.tag = element.tag.split("}", 1)[1]
    root.set("xmlns", namespace)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _sheet_parts(archive: zipfile.ZipFile) -> dict[str, str]:
    rels = {item.attrib["Id"]: item.attrib["Target"] for item in ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    sheets = workbook.find("s:sheets", _NS)
    if sheets is None:
        raise TerminalIngestionError("workbook_schema", "workbook has no sheet declarations")
    result = {}
    for sheet in sheets:
        target = rels[sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]]
        result[sheet.attrib["name"]] = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/" + target)
    return result


def _preserve_unrelated_sheet_xml(source: Path, staged: Path, changed: set[str],
                                  updated_cells: Mapping[str, set[str]] | None = None) -> None:
    """Keep untouched sheet XML, including formula caches, byte-for-byte.

    Relationship-bearing untouched sheets require unchanged part names; complex
    package rewrites are refused rather than guessing how to remap references.
    """
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(staged) as new:
        old_parts, new_parts = _sheet_parts(original), _sheet_parts(new)
    if updated_cells is not None:
        if old_parts != new_parts:
            raise TerminalIngestionError("preservation_failed", "reconciliation changed worksheet parts")
        patch_reconciliation_package(source, staged, old_parts, changed, updated_cells)
        return
    if old_parts == new_parts:
        patch_reconciliation_package(source, staged, old_parts, changed, {}, append_rows=True)
        return
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(staged) as new:
        omitted = set(original.namelist()) - set(new.namelist()) - {"xl/sharedStrings.xml"}
        if omitted:
            raise TerminalIngestionError("preservation_failed", f"unsupported package parts would be lost: {sorted(omitted)}")
        replacements: dict[str, bytes] = {}
        for name, old_part in old_parts.items():
            if name in changed:
                # Append-only publication keeps every old cell. Explicit blank-
                # cell reconciliation supplies a coordinate allowlist; all other
                # formula caches, rich text and cell metadata remain intact.
                old_xml = ET.fromstring(original.read(old_part))
                new_xml = ET.fromstring(new.read(new_parts[name]))
                old_data = old_xml.find("s:sheetData", _NS)
                new_data = new_xml.find("s:sheetData", _NS)
                if old_data is None or new_data is None:
                    raise TerminalIngestionError("preservation_failed", "worksheet data section missing")
                old_rows = {item.attrib["r"]: item for item in old_data}
                for index, item in enumerate(list(new_data)):
                    if item.attrib["r"] in old_rows:
                        prior = old_rows[item.attrib["r"]]
                        permitted = (updated_cells or {}).get(name,set())
                        replacements_for_row = [cell for cell in item if cell.attrib.get("r") in permitted]
                        if replacements_for_row:
                            prior = ET.fromstring(ET.tostring(prior))
                            for cell in replacements_for_row:
                                coord = cell.attrib["r"]
                                for old_cell in list(prior):
                                    if old_cell.attrib.get("r") == coord:
                                        prior.remove(old_cell)
                                column = coordinate_to_tuple(coord)[1]
                                position = next((i for i,c in enumerate(prior)
                                                 if "r" not in c.attrib or coordinate_to_tuple(c.attrib["r"])[1]>column),len(prior))
                                prior.insert(position,cell)
                        new_data.remove(item)
                        new_data.insert(index, prior)
                replacements[new_parts[name]] = ET.tostring(new_xml)
                continue
            new_part = new_parts[name]
            replacements[new_part] = original.read(old_part)
            rel_part = posixpath.dirname(old_part) + "/_rels/" + posixpath.basename(old_part) + ".rels"
            if rel_part in original.namelist():
                if old_part != new_part:
                    raise TerminalIngestionError("preservation_failed", "cannot safely remap unrelated worksheet relationships")
                replacements[rel_part] = original.read(rel_part)
                for relation in ET.fromstring(replacements[rel_part]):
                    if relation.attrib.get("TargetMode") == "External":
                        continue
                    target = relation.attrib["Target"]
                    part = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.dirname(old_part) + "/" + target)
                    if part not in new.namelist() or original.read(part) != new.read(part):
                        # Tables can be reserialized harmlessly, but preserve their
                        # actual original bytes. Other changed referenced objects
                        # need a dedicated preservation workflow.
                        if "/table" not in part:
                            raise TerminalIngestionError("preservation_failed", f"unrelated referenced object changed: {part}")
                        replacements[part] = original.read(part)
        if "xl/sharedStrings.xml" in original.namelist():
            replacements["xl/sharedStrings.xml"] = original.read("xl/sharedStrings.xml")
            relationships = ET.fromstring(new.read("xl/_rels/workbook.xml.rels"))
            if not any(item.attrib["Type"].endswith("/sharedStrings") for item in relationships):
                ids = {item.attrib["Id"] for item in relationships}
                index = 1
                while f"rId{index}" in ids:
                    index += 1
                ET.SubElement(relationships, f"{{{_REL}}}Relationship", {
                    "Id": f"rId{index}", "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings",
                    "Target": "sharedStrings.xml"})
                replacements["xl/_rels/workbook.xml.rels"] = _package_xml(relationships, _REL)
                types = ET.fromstring(new.read("[Content_Types].xml"))
                if not any(item.attrib.get("PartName") == "/xl/sharedStrings.xml" for item in types):
                    ET.SubElement(types, "{http://schemas.openxmlformats.org/package/2006/content-types}Override", {
                        "PartName": "/xl/sharedStrings.xml", "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"})
                replacements["[Content_Types].xml"] = _package_xml(types, "http://schemas.openxmlformats.org/package/2006/content-types")
        entries = [(info, replacements.pop(info.filename, new.read(info.filename))) for info in new.infolist()]
    # This file is staging only; failure here cannot damage the canonical file.
    with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for info, data in entries:
            archive.writestr(info, data)
        for name, data in replacements.items():
            archive.writestr(name, data)


def general_sheet(workbook: Any) -> Any:
    if "General" in workbook.sheetnames:
        return workbook["General"]
    if len(workbook.sheetnames) == 1:
        return workbook.worksheets[0]
    raise TerminalIngestionError("workbook_schema", "multi-sheet workbook requires General")


def headers(worksheet: Any) -> list[str]:
    values = list(next(worksheet.iter_rows(min_row=1, max_row=1, values_only=True)))
    # Styled trailing columns are not schema, but interior holes are corruption.
    while values and values[-1] is None:
        values.pop()
    if not values or any(not isinstance(v, str) or not v.strip() for v in values):
        raise TerminalIngestionError("workbook_schema", "blank or non-text workbook header")
    if len(values) != len(set(values)):
        raise TerminalIngestionError("workbook_schema", "duplicate workbook header")
    return values


def expand_tables(worksheet: Any) -> None:
    width = len(headers(worksheet))
    for table in worksheet.tables.values():
        left, top, right, _ = range_boundaries(table.ref)
        if (left, top, right) == (1, 1, width):
            table.ref = f"A1:{get_column_letter(width)}{worksheet.max_row}"
            if table.autoFilter is not None:
                table.autoFilter.ref = table.ref


def _normal(value: Any, column: str) -> Any:
    if column == "strategy_id":
        return strategy_key(value)
    if value == "":
        return None  # Empty text cells deserialize as blank in openpyxl.
    if column == "status" and isinstance(value, str):
        return value.lower().replace("cancelled", "canceled")
    if isinstance(value, datetime):
        return value.replace(tzinfo=timezone.utc).isoformat() if value.tzinfo is None else value.astimezone(timezone.utc).isoformat()
    if column.endswith("_utc") and isinstance(value, str):
        try:
            return _normal(datetime.fromisoformat(value.replace("Z", "+00:00")), column)
        except ValueError:
            return value
    if isinstance(value, (int, float, Decimal)) and not isinstance(value, bool):
        # openpyxl serializes a float to at most 16 significant decimal digits,
        # so a 17-digit binary tail can read back as a neighbouring double whose
        # 15-digit form disagrees with the written value. Compare the numeric
        # contract at 12 significant digits: far below any real field difference
        # and far above the one-unit-in-the-last-place serialization artifact.
        return Decimal(format(value, ".12g")) if isinstance(value, float) else Decimal(str(value))
    return value


def _rows(worksheet: Any) -> dict[str, dict[str, Any]]:
    names = headers(worksheet)
    if "strategy_id" not in names:
        raise TerminalIngestionError("workbook_schema", "missing strategy_id header")
    result = {}
    for values in worksheet.iter_rows(min_row=2, max_col=len(names), values_only=True):
        if all(v is None for v in values):
            continue
        row = dict(zip(names, values))
        key = strategy_key(row["strategy_id"])
        if key in result:
            raise TerminalIngestionError("duplicate_identity", f"existing duplicate strategy {key} in {worksheet.title}")
        result[key] = row
    return result


def duplicate_in_workbook(workbook: Any, row: Mapping[str, Any],
                          curve: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    key = strategy_key(row.get("strategy_id"))
    existing = _rows(general_sheet(workbook)).get(key)
    curve_existing = _rows(workbook[PNL_SHEET]).get(key) if PNL_SHEET in workbook.sheetnames else None
    if existing is None:
        if curve_existing is not None:
            raise TerminalIngestionError("orphan_curve", f"curve without General row for {key}")
        return None
    for column, value in row.items():
        if value is None or column == "last_updated_utc" or column not in existing:
            continue
        if _normal(existing.get(column), column) != _normal(value, column):
            raise TerminalIngestionError("duplicate_conflict", f"strategy {key} differs in {column}; existing row preserved")
    if curve is not None:
        if curve_existing is None:
            raise TerminalIngestionError("duplicate_conflict", "existing row has no curve; explicit reconciliation required")
        for column, value in curve.items():
            if _normal(curve_existing.get(column), column) != _normal(value, column):
                raise TerminalIngestionError("duplicate_conflict", f"strategy {key} curve differs in {column}")
    return existing


def read_duplicate(path: Path, row: Mapping[str, Any],
                   curve: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    if not path.exists():
        return None
    before = digest_file(path)
    workbook = openpyxl.load_workbook(path)
    try:
        result = duplicate_in_workbook(workbook, row, curve)
    finally:
        workbook.close()
    if digest_file(path) != before:
        raise TerminalIngestionError("workbook_changed", "workbook changed during duplicate preflight; retry")
    return result


@contextmanager
def workbook_lock(path: Path) -> Iterator[None]:
    """Persistent lock inode; never delete a lock another process may open."""
    lock = path.with_name(path.name + ".ingest.lock")
    try:
        if not lock.exists():
            immutable_bytes(lock, b"terminal-workbook-lock-v1\n")
    except OSError as exc:
        raise TerminalIngestionError("workbook_busy", "writer lock is being initialized or held; retry") from exc
    with lock.open("rb") as stream:
        try:
            if os.fstat(stream.fileno()).st_size == 0:
                raise OSError("empty lock file")
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise TerminalIngestionError("workbook_busy", "another ingestion writer holds the workbook lock; retry") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _snapshot(workbook: Any) -> dict[str, Any]:
    """Preservation check includes formulas, formats and table definitions."""
    return {ws.title: {
        "cells": {(cell.coordinate): (cell.value, cell.data_type, str(cell._style or StyleArray()), cell.number_format)
                  for row in ws for cell in row if cell.value is not None or cell.has_style},
        "merged": str(ws.merged_cells),
        "tables": {table.name: ET.tostring(table.to_tree(), encoding="unicode") for table in ws.tables.values()},
        "widths": {key: dim.width for key, dim in ws.column_dimensions.items()},
        "heights": {key: dim.height for key, dim in ws.row_dimensions.items()},
    } for ws in workbook.worksheets}


def _physical_row_ends(path: Path, sheet_names: set[str]) -> dict[str, int]:
    """Include empty XML rows that openpyxl does not count as cells."""
    result = {}
    with zipfile.ZipFile(path) as archive:
        for name, part in _sheet_parts(archive).items():
            if name not in sheet_names:
                continue
            data = ET.fromstring(archive.read(part)).find("s:sheetData", _NS)
            if data is None:
                raise TerminalIngestionError("workbook_schema", "worksheet data section missing")
            try:
                numbers = [int(row.attrib["r"]) for row in data.findall("s:row", _NS)]
            except (KeyError, ValueError) as exc:
                raise TerminalIngestionError("workbook_schema", "invalid physical worksheet row") from exc
            if any(number < 1 or number > 1048576 for number in numbers):
                raise TerminalIngestionError("workbook_schema", "physical worksheet row outside Excel limits")
            result[name] = max(numbers, default=0)
    return result


def _append_after_preserved_rows(worksheet: Any, values: Sequence[Any], original_end: int) -> None:
    """Keep existing empty rows and their metadata outside the appended payload."""
    row = max(worksheet.max_row, max(worksheet.row_dimensions, default=0), original_end) + 1
    if row > 1048576:
        raise TerminalIngestionError("workbook_schema", "no worksheet row available for append")
    for column, value in enumerate(values, 1):
        worksheet.cell(row=row, column=column, value=value)


def commit_workbook(path: Path, row: Mapping[str, Any], columns: Sequence[str], *,
                    curve: Mapping[str, Any] | None = None,
                    curve_columns: Sequence[str] = (), receipt: Path | None = None) -> bool:
    """Publish row, curve and audit together. False means identical duplicate."""
    if path.suffix.lower() != ".xlsx":
        raise TerminalIngestionError("workbook_format", "terminal output must be .xlsx")
    path.parent.mkdir(parents=True, exist_ok=True)
    with workbook_lock(path):
        before = digest_file(path) if path.exists() else None
        with warnings.catch_warnings():
            # Unsupported extensions must not silently vanish on save.
            warnings.filterwarnings("error", category=UserWarning, module="openpyxl.*")
            workbook = openpyxl.load_workbook(path) if before else openpyxl.Workbook()
        temporary: Path | None = None
        workbook_closed = False
        try:
            ws = general_sheet(workbook)
            if before is None:
                ws.title = "General"
                ws.append(list(columns))
            if headers(ws) != list(columns):
                raise TerminalIngestionError("workbook_schema", "workbook headers changed after preflight")
            if duplicate_in_workbook(workbook, row, curve) is not None:
                return False
            append_sheets = {ws.title}
            if curve is not None:
                append_sheets.add(PNL_SHEET)
            if receipt is not None:
                append_sheets.add("Canonical Audit")
            physical_row_ends = _physical_row_ends(path, append_sheets) if before else {}
            preserved = _snapshot(workbook)
            values = []
            for column in columns:
                value = row.get(column)
                if column == "end_time_utc":
                    value = normalize_end_time_utc(value, row.get("start_time_utc"), row.get("duration_hours"), workbook.epoch)
                if isinstance(value, datetime) and value.tzinfo is not None:
                    value = value.astimezone(timezone.utc).replace(tzinfo=None)
                if isinstance(value, (bool, np.bool_)):
                    value = int(value)
                values.append(value)
            _append_after_preserved_rows(ws, values, physical_row_ends.get(ws.title, 0))
            if "end_time_utc" in columns:
                cell = ws.cell(ws.max_row, list(columns).index("end_time_utc") + 1)
                cell.number_format = END_TIME_NUMBER_FORMAT
                ws.column_dimensions[cell.column_letter].number_format = END_TIME_NUMBER_FORMAT
            expand_tables(ws)
            changed = {ws.title}
            if curve is not None:
                pnl = workbook[PNL_SHEET] if PNL_SHEET in workbook.sheetnames else workbook.create_sheet(PNL_SHEET)
                if pnl.max_row == 1 and pnl.cell(1, 1).value is None:
                    pnl.append(list(curve_columns))
                    # append() after inspecting A1 can leave an empty first row.
                    if pnl.cell(1, 1).value is None:
                        pnl.delete_rows(1)
                if headers(pnl) != list(curve_columns):
                    raise TerminalIngestionError("workbook_schema", "PnL sheet header mismatch")
                _append_after_preserved_rows(pnl, [curve.get(c) for c in curve_columns],
                                             physical_row_ends.get(pnl.title, 0))
                expand_tables(pnl)
                changed.add(PNL_SHEET)
            if receipt is not None:
                audit = workbook["Canonical Audit"] if "Canonical Audit" in workbook.sheetnames else workbook.create_sheet("Canonical Audit")
                if audit.cell(1, 1).value is None:
                    for i, name in enumerate(AUDIT_COLUMNS, 1):
                        audit.cell(1, i, name)
                if headers(audit) != AUDIT_COLUMNS:
                    raise TerminalIngestionError("workbook_schema", "Canonical Audit header mismatch")
                fingerprint = hashlib.sha256(json_bytes({k: v for k, v in row.items() if k != "last_updated_utc"})).hexdigest()
                _append_after_preserved_rows(audit, [f"terminal_ingest:{strategy_key(row['strategy_id'])}", fingerprint,
                                             f"{receipt.resolve()} sha256={digest_file(receipt)}"],
                                             physical_row_ends.get(audit.title, 0))
                expand_tables(audit)
                changed.add("Canonical Audit")
            prepared_snapshot = _snapshot(workbook)
            sheet_order = list(workbook.sheetnames)
            fd, name = tempfile.mkstemp(prefix=".ingest-", suffix=".xlsx", dir=path.parent)
            os.close(fd)
            temporary = Path(name)
            workbook.save(temporary)
            if before is not None:
                if digest_file(path) != before:
                    raise TerminalIngestionError("workbook_changed", "destination changed during staging; retry")
                _preserve_unrelated_sheet_xml(path, temporary, changed)
            with temporary.open("r+b") as stream:
                os.fsync(stream.fileno())
            verified = openpyxl.load_workbook(temporary)
            try:
                after = _snapshot(verified)
                if verified.sheetnames != sheet_order:
                    raise TerminalIngestionError("preservation_failed", "worksheet identities or order changed")
                for name, intended in prepared_snapshot.items():
                    for attribute in ("merged", "tables", "widths", "heights"):
                        if after[name][attribute] != intended[attribute]:
                            raise TerminalIngestionError("preservation_failed", f"worksheet {attribute} changed: {name}")
                for name, prior in preserved.items():
                    if name not in changed and after.get(name) != prior:
                        raise TerminalIngestionError("preservation_failed", f"unrelated sheet changed: {name}")
                    # Existing cells in modified sheets must also survive.
                    for coord, cell in prior["cells"].items():
                        if after[name]["cells"].get(coord) != cell:
                            raise TerminalIngestionError("preservation_failed", f"existing cell changed: {name}!{coord}")
                if duplicate_in_workbook(verified, dict(zip(columns, values)), curve) is None:
                    raise TerminalIngestionError("write_verification", "new row absent from staged workbook")
                if receipt is not None:
                    marker = [f"terminal_ingest:{strategy_key(row['strategy_id'])}", fingerprint,
                              f"{receipt.resolve()} sha256={digest_file(receipt)}"]
                    if list(next(verified["Canonical Audit"].iter_rows(min_row=verified["Canonical Audit"].max_row, values_only=True))) != marker:
                        raise TerminalIngestionError("write_verification", "audit marker differs in staged workbook")
            finally:
                verified.close()
            current = digest_file(path) if path.exists() else None
            if current != before:
                raise TerminalIngestionError("workbook_changed", "destination changed before publication; retry")
            workbook.close()
            workbook_closed = True
            if before is None:
                os.link(temporary, path)  # No-clobber publication for a new target.
            else:
                os.replace(temporary, path)
            return True
        finally:
            if not workbook_closed:
                workbook.close()
            if temporary is not None:
                temporary.unlink(missing_ok=True)
