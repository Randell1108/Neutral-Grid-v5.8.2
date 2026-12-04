"""Raw-source regression and adversarial checks for outcome-only witnesses."""
from __future__ import annotations

import copy
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pytest

from neutralgrid.data.terminal_pnl_witness import PnlWitnessError, validate_terminal_pnl_witness

def synthetic_certificate(root: Path) -> dict[str, Any]:
    """Deterministic native-format fixture; contains no private account files."""
    from neutralgrid.data.terminal_pnl_witness import BASIS, SCHEMA
    def save(name: str, raw: bytes) -> dict[str, str]:
        path = root / "data" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return {"path": str(path.relative_to(root)), "sha256": hashlib.sha256(raw).hexdigest()}
    def js(name: str, value: Any) -> dict[str, str]:
        return save(name, json.dumps(value).encode())
    report = ("FORMUSDT\nPerp\nFutures Grid\nCanceled\nIsolated\nNeutral 10x\n"
        "Time Ended\n2026-11-02 07:36:01\nInvested Margin (USDT)\n100.00\n"
        "Initial Buy Qty\n--\nStrategy Number\n415424197\nTime Created\n2026-11-01 22:48:10\n")
    orders, trades, blocks = [], [], []
    for i, (oid, occurred, side, price, qty, amount, status) in enumerate([
        ("1001", "2026-11-01 23:10:00", "Buy", "1.000000", "100.0000", "100.0000", "Filled"),
        ("1002", "2026-11-02 00:10:00", "Sell", "1.100000", "100.0000", "100.0000", "Filled"),
        ("1760764359", "2026-11-02 01:10:00", "Buy", "1.000000", "10.0000", "20.0000", "Canceled"),
    ]):
        blocks.append(f"{occurred}\n\tFORMUSDT perpetual\tLimit\t{side}\t{price} USDT\t{price} USDT\t{qty} FORM\t{amount} FORM\t\n{status}\n\tUSDⓈ-M Futures Grid\t415424197\n\nTime Updated\n{occurred}\nOrder No.\n{oid}\nNo records found")
        orders.append({"Order No": oid, "Symbol": "FORMUSDT", "Position Side": "415424197", "Price": "BOTH", "Time": occurred, "Side": side.upper(), "Type": "LIMIT", "Executed Amount": amount, "Average Price": price})
        trades.append({"Trade ID": str(9000+i), "Order ID": oid, "Symbol": "FORMUSDT", "Position Side": "BOTH", "Time": occurred, "Side": side.upper(), "Quantity": qty, "Price": price, "Fee": "-0.00100000 USDT", "Realized Profit": "0.00000000"})
    header = "\tTime\tSymbol\tOrder Type\tSide\tPrice\tAvg. Price\tExecuted\tAmount\tStatus\tStrategy Type\tStrategy ID\n\t\n"
    text = header + "\n\n\t\n".join(blocks)
    observation = {"schema": "binance_terminal_browser_order_observation_v1", "symbol": "FORMUSDT", "strategy_id": "415424197", "timezone": "America/Lima", "all_displayed_pages_observed": True, "hide_all_canceled": False, "source_url": "https://www.binance.com/en/my/orders/trading-bots/orderhistory/um", "date_filter": ["2026-11-01", "2026-11-03"], "pages": [{"page": 1, "row_count": 3, "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}]}
    def csv_ref(name: str, rows: list[dict[str, str]]) -> dict[str, str]:
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        return save(name, stream.getvalue().encode())
    def receipt(kind: str, start: int, end: int, count: int, limit: int, payload: str) -> dict[str, Any]:
        is_last = kind == "last_kline"
        endpoint = "klines" if is_last else "fundingRate"
        return {"schema": "public_browser_"+kind+"_observation_v1", "symbol": "FORMUSDT", "observed_lima_date": "2026-11-05", "source_url": f"https://fapi.binance.com/fapi/v1/{endpoint}?symbol=FORMUSDT&"+("interval=1m&" if is_last else "")+f"startTime={start}&endTime={end}&limit={limit}", "requested_start_ms": start, "requested_end_ms": end, "requested_limit": limit, "returned_rows": count, "payload": payload, "price_basis": "last_price", "interval": "1m"}
    return {"schema_version": SCHEMA, "measurement_basis": BASIS, "display_timezone": "America/Lima", "bot": {"symbol": "FORMUSDT", "strategy_id": "415424197", "candidate_id": "FORMUSDT_20261102_015929_c409f4cd", "start_time_utc": "2026-11-02T03:48:10+00:00", "end_time_utc": "2026-11-02T12:36:01+00:00", "invested_margin_usdt": "100.00"}, "sources": {
        "terminal_report": save("source.txt", report.encode()), "order_observation": js("orders.json", observation),
        "order_exports": [csv_ref("orders.csv", orders)], "trade_exports": [csv_ref("trades.csv", trades)],
        "last_kline_payload": js("last.json", [[1793608740000, "1.100000", "1.300000", "1.100000", "1.200000", "100.0", 1793608799999, "100.0", 10, "50.0", "50.0", "0"]]),
        "last_kline_receipt": js("last_receipt.json", receipt("last_kline", 1793608740000, 1793608799999, 1, 1, "last.json")),
        "funding_payload": js("funding.json", [{"symbol": "FORMUSDT", "fundingTime": at, "fundingRate": "0.00005000", "markPrice": "1.10000000", "rateType": "Regular"} for at in (1793592000000, 1793606400001)]),
        "funding_receipt": js("funding_receipt.json", receipt("funding", 1793577600000, 1793663999999, 2, 1000, "funding.json")),
    }}


@pytest.fixture
def evidence(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    return tmp_path, synthetic_certificate(tmp_path)


def rewrite(root: Path, certificate: dict[str, Any], key: str, content: bytes) -> None:
    ref = certificate["sources"][key]
    if isinstance(ref, list):
        ref = ref[0]
    (root / ref["path"]).write_bytes(content)
    ref["sha256"] = hashlib.sha256(content).hexdigest()
    if key in {"funding_payload", "last_kline_payload"}:
        receipt_key = "funding_receipt" if key == "funding_payload" else "last_kline_receipt"
        receipt_ref = certificate["sources"][receipt_key]
        receipt = json.loads((root / receipt_ref["path"]).read_bytes())
        if "payload_sha256" in receipt:
            receipt["payload_sha256"] = ref["sha256"]
            rewrite(root, certificate, receipt_key, json.dumps(receipt).encode())


def json_source(root: Path, certificate: dict[str, Any], key: str) -> Any:
    return json.loads((root / certificate["sources"][key]["path"]).read_bytes())


def csv_source(root: Path, certificate: dict[str, Any], key: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO((root / certificate["sources"][key][0]["path"]).read_text(encoding="utf-8-sig"))))


def write_csv(root: Path, certificate: dict[str, Any], key: str, rows: list[dict[str, str]]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    rewrite(root, certificate, key, stream.getvalue().encode())


def test_native_sources_recompute_outward_positive_witness(evidence):
    root, cert = evidence
    result = validate_terminal_pnl_witness(cert, project_root=root, expected_row=cert["bot"])
    assert Decimal(result["net_pnl_lower_usdt"]) < Decimal("11.99645") < Decimal(result["net_pnl_upper_usdt"])
    assert Decimal(result["net_pnl_lower_usdt"]) > Decimal("11.99")
    assert Decimal(result["target_upper_usdt"]) == Decimal("3.0003")
    assert (result["prefix_fill_count"], result["complete_owned_fill_count"], result["native_order_count"]) == (3, 3, 3)
    assert result["label"] == 1 and not result["first_crossing_time_known"] and not result["predictor_eligible"]
    assert "time_to_target_hours" not in result
    assert result["observed_at_utc"] == "2026-11-02T08:39:59.999000+00:00"
    assert 4 < result["upper_bound_hours"] < 5


@pytest.mark.parametrize("field,value", [
    ("strategy_id", "415424198"), ("symbol", "AGTUSDT"), ("candidate_id", None),
    ("invested_margin_usdt", "101.00"), ("invested_margin_usdt", True),
    ("start_time_utc", "2026-11-02T03:48:11+00:00"),
    ("end_time_utc", "2026-11-02T12:36:00+00:00"),
])
def test_expected_row_binding(evidence, field, value):
    root, cert = evidence
    expected = dict(cert["bot"])
    expected[field] = value
    with pytest.raises(PnlWitnessError):
        validate_terminal_pnl_witness(cert, project_root=root, expected_row=expected)


def test_candidate_omission_cannot_bypass_binding(evidence):
    root, cert = evidence
    expected = dict(cert["bot"])
    cert["bot"].pop("candidate_id")
    with pytest.raises(PnlWitnessError, match="candidate"):
        validate_terminal_pnl_witness(cert, project_root=root, expected_row=expected)


def test_changed_source_hash_fails(evidence):
    root, cert = evidence
    path = root / cert["sources"]["terminal_report"]["path"]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(PnlWitnessError, match="SHA256"):
        validate_terminal_pnl_witness(cert, project_root=root)


@pytest.mark.parametrize("kind", ["traversal", "outside", "missing"])
def test_source_path_restrictions(evidence, kind):
    root, cert = evidence
    ref = cert["sources"]["terminal_report"]
    ref["path"] = {"traversal": "data/../" + ref["path"], "outside": str(Path(__file__).absolute()), "missing": "data/absent.txt"}[kind]
    with pytest.raises(PnlWitnessError):
        validate_terminal_pnl_witness(cert, project_root=root)


@pytest.mark.parametrize("field,value", [("price_basis", "mark_price"), ("interval", "5m"), ("symbol", "AGTUSDT"),
    ("source_url", "https://fapi.binance.com/fapi/v1/markPriceKlines"), ("payload", "wrong.json"),
    ("requested_limit", True), ("observed_lima_date", "2026-11-01")])
def test_invalid_last_receipt(evidence, field, value):
    root, cert = evidence
    raw = json_source(root, cert, "last_kline_receipt")
    raw[field] = value
    rewrite(root, cert, "last_kline_receipt", json.dumps(raw).encode())
    with pytest.raises(PnlWitnessError):
        validate_terminal_pnl_witness(cert, project_root=root)


@pytest.mark.parametrize("index,value", [(0, True), (6, 1793608799998), (4, "NaN"), (4, True), (4, "Infinity"), (4, "0"), (5, "-1"), (8, 1.5)])
def test_invalid_last_bar(evidence, index, value):
    root, cert = evidence
    raw = json_source(root, cert, "last_kline_payload")
    raw[0][index] = value
    rewrite(root, cert, "last_kline_payload", json.dumps(raw).encode())
    with pytest.raises(PnlWitnessError):
        validate_terminal_pnl_witness(cert, project_root=root)


@pytest.mark.parametrize("kind", ["duplicate", "wrong_symbol", "nonfinite", "missing", "incomplete_query"])
def test_funding_validation(evidence, kind):
    root, cert = evidence
    raw = json_source(root, cert, "funding_payload")
    receipt = json_source(root, cert, "funding_receipt")
    if kind == "duplicate":
        raw.insert(1, copy.deepcopy(raw[0])); receipt["returned_rows"] += 1
    elif kind == "wrong_symbol":
        raw[0]["symbol"] = "AGTUSDT"
    elif kind == "nonfinite":
        raw[0]["fundingRate"] = "NaN"
    elif kind == "missing":
        raw.pop()
    else:
        receipt["requested_start_ms"] += 24*3600*1000
    rewrite(root, cert, "funding_receipt", json.dumps(receipt).encode())
    rewrite(root, cert, "funding_payload", json.dumps(raw).encode())
    with pytest.raises(PnlWitnessError):
        validate_terminal_pnl_witness(cert, project_root=root)


@pytest.mark.parametrize("kind", ["duplicate_page", "missing_page", "wrong_sid", "unobserved", "censored", "wrong_timezone", "bad_page_hash"])
def test_native_roster_validation(evidence, kind):
    root, cert = evidence
    raw = json_source(root, cert, "order_observation")
    if kind == "duplicate_page": raw["pages"].append(copy.deepcopy(raw["pages"][-1]))
    elif kind == "missing_page": raw["pages"].pop()
    elif kind == "wrong_sid": raw["strategy_id"] = "415424198"
    elif kind == "unobserved": raw["all_displayed_pages_observed"] = False
    elif kind == "censored": raw["hide_all_canceled"] = True
    elif kind == "wrong_timezone": raw["timezone"] = "UTC"
    else: raw["pages"][0]["sha256"] = "0"*64
    rewrite(root, cert, "order_observation", json.dumps(raw).encode())
    with pytest.raises(PnlWitnessError):
        validate_terminal_pnl_witness(cert, project_root=root)


@pytest.mark.parametrize("field,value", [("Quantity", "bad"), ("Quantity", "0"), ("Price", "Infinity"),
    ("Fee", "0.1 USDT"), ("Fee", "-0.1 BNB"), ("Realized Profit", "bad"), ("Position Side", "LONG")])
def test_malformed_owned_trade(evidence, field, value):
    root, cert = evidence
    rows = csv_source(root, cert, "trade_exports")
    owned = next(row for row in rows if row["Symbol"] == "FORMUSDT" and row["Order ID"] == "1760764359")
    owned[field] = value
    write_csv(root, cert, "trade_exports", rows)
    with pytest.raises(PnlWitnessError):
        validate_terminal_pnl_witness(cert, project_root=root)


@pytest.mark.parametrize("conflict", [False, True])
def test_duplicate_trade_evidence(evidence, conflict):
    root, cert = evidence
    rows = csv_source(root, cert, "trade_exports")
    duplicate = dict(next(row for row in rows if row["Symbol"] == "FORMUSDT"))
    if conflict: duplicate["Quantity"] = "0.1"
    rows.append(duplicate)
    write_csv(root, cert, "trade_exports", rows)
    if conflict:
        with pytest.raises(PnlWitnessError, match="conflicting"):
            validate_terminal_pnl_witness(cert, project_root=root)
    else:
        assert validate_terminal_pnl_witness(cert, project_root=root)["complete_owned_fill_count"] == 3


def test_partial_canceled_execution_cannot_be_dropped(evidence):
    root, cert = evidence
    rows = csv_source(root, cert, "trade_exports")
    rows = [row for row in rows if row["Order ID"] != "1760764359"]
    write_csv(root, cert, "trade_exports", rows)
    with pytest.raises(PnlWitnessError, match="incomplete"):
        validate_terminal_pnl_witness(cert, project_root=root)


def test_forged_scalar_does_not_replace_raw_calculation(evidence):
    root, cert = evidence
    cert.update(training_eligible=True, net_pnl_lower_usdt="999999", time_to_target_hours=0)
    result = validate_terminal_pnl_witness(cert, project_root=root)
    assert Decimal(result["net_pnl_lower_usdt"]) > Decimal("11.99")
    assert "time_to_target_hours" not in result


def test_no_opening_inventory_assumption(evidence):
    root, cert = evidence
    path = root / cert["sources"]["terminal_report"]["path"]
    text = path.read_text(encoding="utf-8")
    assert "Initial Buy Qty\n--" in text
    rewrite(root, cert, "terminal_report", text.replace("Initial Buy Qty\n--", "Initial Buy Qty\n100").encode())
    with pytest.raises(PnlWitnessError, match="opening inventory"):
        validate_terminal_pnl_witness(cert, project_root=root)


@pytest.mark.parametrize("key", ["last_kline_receipt", "funding_receipt"])
def test_date_only_capture_cannot_precede_witness(evidence, key):
    root, cert = evidence
    raw = json_source(root, cert, key)
    raw["observed_lima_date"] = "2026-11-02"
    rewrite(root, cert, key, json.dumps(raw).encode())
    with pytest.raises(PnlWitnessError, match="date-only"):
        validate_terminal_pnl_witness(cert, project_root=root)


@pytest.mark.parametrize("new_time", ["2026-11-02 03:40:00", "2026-11-02 03:00:00"])
def test_second_resolution_execution_ties_fail_closed(evidence, new_time):
    root, cert = evidence
    original_time = "2026-11-02 01:10:00"
    raw = json_source(root, cert, "order_observation")
    for page in raw["pages"]:
        page["text"] = page["text"].replace(original_time, new_time)
        page["sha256"] = hashlib.sha256(page["text"].encode()).hexdigest()
    rewrite(root, cert, "order_observation", json.dumps(raw).encode())
    for key in ("order_exports", "trade_exports"):
        rows = csv_source(root, cert, key)
        for row in rows:
            if row["Time"] == original_time: row["Time"] = new_time
        write_csv(root, cert, key, rows)
    with pytest.raises(PnlWitnessError, match="timing"):
        validate_terminal_pnl_witness(cert, project_root=root)


def test_conservative_bound_below_target_is_not_promoted(evidence):
    root, cert = evidence
    path = root / cert["sources"]["terminal_report"]["path"]
    rewrite(root, cert, "terminal_report", path.read_bytes().replace(b"100.00", b"400.00"))
    cert["bot"]["invested_margin_usdt"] = "400.00"
    cert["training_eligible"] = True
    cert["net_pnl_lower_usdt"] = "99999"
    with pytest.raises(PnlWitnessError, match="does not establish"):
        validate_terminal_pnl_witness(cert, project_root=root)


def test_after_seven_hours_is_not_positive_target_evidence(evidence):
    root, cert = evidence
    raw = json_source(root, cert, "last_kline_payload")
    receipt = json_source(root, cert, "last_kline_receipt")
    shift = 3*3600*1000
    for index in (0, 6): raw[0][index] += shift
    for field in ("requested_start_ms", "requested_end_ms"):
        old = receipt[field]; receipt[field] += shift
        receipt["source_url"] = receipt["source_url"].replace(str(old), str(receipt[field]))
    rewrite(root, cert, "last_kline_receipt", json.dumps(receipt).encode())
    rewrite(root, cert, "last_kline_payload", json.dumps(raw).encode())
    with pytest.raises(PnlWitnessError, match="horizon"):
        validate_terminal_pnl_witness(cert, project_root=root)


def test_cross_bot_order_ownership_fails(evidence):
    root, cert = evidence
    rows = csv_source(root, cert, "order_exports")
    rows[0]["Position Side"] = "415424198"
    write_csv(root, cert, "order_exports", rows)
    with pytest.raises(PnlWitnessError, match="ownership"):
        validate_terminal_pnl_witness(cert, project_root=root)


def test_source_mutation_during_validation_is_detected(evidence, monkeypatch):
    from neutralgrid.data import terminal_pnl_witness as module
    root, cert = evidence
    original = module._Sources.verify_unchanged
    def mutate_then_check(self):
        path = root / cert["sources"]["terminal_report"]["path"]
        path.write_bytes(path.read_bytes()+b"\n")
        original(self)
    monkeypatch.setattr(module._Sources, "verify_unchanged", mutate_then_check)
    with pytest.raises(PnlWitnessError, match="changed during"):
        validate_terminal_pnl_witness(cert, project_root=root)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 0, True])
@pytest.mark.parametrize("field", ["ACTIVE_META_TARGET_DURATION_MAX_HOURS", "ACTIVE_META_TARGET_PNL_THRESHOLD_PCT"])
def test_invalid_active_contract_fails_closed(evidence, monkeypatch, field, value):
    from neutralgrid.models import meta_labeler
    root, cert = evidence
    monkeypatch.setattr(meta_labeler, field, value)
    with pytest.raises(PnlWitnessError, match="active target"):
        validate_terminal_pnl_witness(cert, project_root=root)


@pytest.mark.parametrize("key", ["order_observation", "last_kline_payload", "funding_payload"])
def test_deeply_nested_json_is_a_typed_evidence_error(evidence, key):
    root, cert = evidence
    depth = 20_000
    rewrite(root, cert, key, b"["*depth+b"0"+b"]"*depth)
    with pytest.raises(PnlWitnessError):
        validate_terminal_pnl_witness(cert, project_root=root)
