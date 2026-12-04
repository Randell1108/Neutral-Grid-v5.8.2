"""Source-bound positive UI-PnL witnesses; never infers first-crossing times.

The reviewed Binance Neutral Grid UI contract uses last price, starts neutral
without an opening position, and reports realized PnL minus fees plus unrealized
PnL and funding. This module supports that explicit contract only. It recomputes
an outward Decimal interval from native sources, not a producer's PnL scalar.
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal, DecimalException, localcontext
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any, Mapping
from urllib.parse import parse_qs, urlparse

from neutralgrid.data.terminal_bot_ingestion import strategy_key, symbol_key, terminal_identity

SCHEMA = "neutralgrid_terminal_pnl_witness_v1"
BASIS = "binance_neutral_grid_ui_last_price_v1"
PRECISION_RULE = "outward_one_printed_decimal_unit_v1"
LIMA = timezone(timedelta(hours=-5))
Interval = tuple[Decimal, Decimal]
_ZERO: Interval = (Decimal(0), Decimal(0))
_TOKEN = re.compile(r"[+-]?(?:\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?\Z")
_ORDER = re.compile(
    r"(?P<created>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\n\t(?P<symbol>[A-Z0-9]+USDT) perpetual\t"
    r"(?P<type>[^\t]+)\t(?P<side>[^\t]+)\t(?P<price>[^\t]+)\t(?P<avg>[^\t]+) USDT\t"
    r"(?P<executed>[^\t]+) (?P<unit>[A-Z0-9]+)\t(?P<amount>[^\t]+) (?P=unit)\t\n"
    r"(?P<status>[^\n]+)\n\tUSDⓈ-M Futures Grid\t(?P<sid>[0-9]+)\n\nTime Updated\n"
    r"(?P<updated>[^\n]+)\nOrder No\.\n(?P<oid>[0-9]+)\nNo records found"
)
_HEADER = "\tTime\tSymbol\tOrder Type\tSide\tPrice\tAvg. Price\tExecuted\tAmount\tStatus\tStrategy Type\tStrategy ID\n\t\n"


class PnlWitnessError(ValueError):
    """Witness evidence is incomplete, conflicting, invalid or below target."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PnlWitnessError(message)


def _number(value: Any) -> Decimal:
    _require(isinstance(value, str) and len(value) <= 64 and _TOKEN.fullmatch(value) is not None,
             "a bounded original decimal token is required")
    result = Decimal(value)
    _require(result.is_finite() and abs(result.adjusted()) <= 24, "nonfinite or excessive number")
    return result


def _interval(token: str) -> Interval:
    value = _number(token)
    exponent = value.as_tuple().exponent
    _require(isinstance(exponent, int), "invalid decimal exponent")
    unit = Decimal(1).scaleb(int(exponent))
    return value-unit, value+unit


def _add(left: Interval, right: Interval) -> Interval:
    return left[0]+right[0], left[1]+right[1]


def _neg(value: Interval) -> Interval:
    return -value[1], -value[0]


def _mul(left: Interval, right: Interval) -> Interval:
    values = [a*b for a in left for b in right]
    return min(values), max(values)


def _integer(value: Any) -> int:
    _require(type(value) is int and value >= 0, "nonnegative integer required")
    return value


def _utc(value: Any, *, canonical: bool = False) -> datetime:
    _require(isinstance(value, (str, datetime)), "explicit timestamp required")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    if parsed.tzinfo is None and canonical:
        parsed = parsed.replace(tzinfo=timezone.utc)
    _require(parsed.tzinfo is not None, "timestamp must include UTC offset")
    return parsed.astimezone(timezone.utc)


def _local(value: str) -> datetime:
    _require(re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", value) is not None,
             "native time must have explicit second-resolution Lima format")
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=LIMA).astimezone(timezone.utc)


def validate_local_evidence_path(path: Path) -> Path:
    """Reject links/junctions rather than following untrusted evidence paths.

    lstat works on restricted Windows readers where final-path handle resolution
    is unavailable. Every ancestor is checked; lexical normalization alone is
    never treated as proof of containment.
    """
    _require(".." not in path.parts, "parent traversal is not permitted")
    absolute = Path(os.path.abspath(path))
    for component in (absolute, *absolute.parents):
        info = component.lstat()
        _require(not stat.S_ISLNK(info.st_mode)
                 and not (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT),
                 "linked/reparse source path is not permitted")
    return absolute


class _Sources:
    def __init__(self, root: Path) -> None:
        self.root = validate_local_evidence_path(root)
        self.hashes: dict[Path, str] = {}

    def read(self, reference: Any) -> bytes:
        _require(isinstance(reference, dict) and set(reference) == {"path", "sha256"}, "invalid source reference")
        raw_path, digest = reference["path"], reference["sha256"]
        _require(isinstance(raw_path, str) and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None,
                 "invalid source path or SHA256")
        path = Path(raw_path)
        path = validate_local_evidence_path(self.root/path if not path.is_absolute() else path)
        _require(path.is_relative_to(self.root), "source escapes project root")
        relative = path.relative_to(self.root)
        _require(relative.parts[0] in {"data", "reports", "Live"}, "source is not in an evidence directory")
        _require(path.is_file() and path.stat().st_size <= 32_000_000, "source missing or exceeds bounded size")
        data = path.read_bytes()
        _require(hashlib.sha256(data).hexdigest() == digest, "source SHA256 mismatch")
        _require(path not in self.hashes or self.hashes[path] == digest, "conflicting source references")
        self.hashes[path] = digest
        return data

    def json(self, reference: Any) -> Any:
        def no_duplicates(items: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in items:
                _require(key not in result, "duplicate JSON key")
                result[key] = value
            return result
        return json.loads(self.read(reference), object_pairs_hook=no_duplicates,
                          parse_constant=lambda _: (_ for _ in ()).throw(PnlWitnessError("nonfinite JSON")))

    def verify_unchanged(self) -> None:
        for path, digest in self.hashes.items():
            _require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "source changed during validation")


def _field(text: str, label: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    positions = [i for i, line in enumerate(lines) if line == label]
    _require(len(positions) == 1 and positions[0]+1 < len(lines), f"missing/ambiguous native field {label}")
    return lines[positions[0]+1]


def _read_terminal(text: str) -> dict[str, Any]:
    symbol, sid, _ = terminal_identity(text)
    _require(len(re.findall(r"(?m)^Neutral \d+(?:\.\d+)?x\s*$", text)) == 1, "verified native Neutral mode required")
    _require(_field(text, "Initial Buy Qty") == "--", "opening inventory is not established as zero")
    start, end = _local(_field(text, "Time Created")), _local(_field(text, "Time Ended"))
    margin = _field(text, "Invested Margin (USDT)").replace(",", "")
    _require(start < end and _interval(margin)[0] > 0, "invalid terminal lifetime or margin")
    return dict(symbol=symbol, strategy_id=sid, start=start, end=end, margin=margin)


def _browser_orders(raw: Any, bot: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    _require(isinstance(raw, dict) and raw.get("schema") == "binance_terminal_browser_order_observation_v1", "unsupported order observation")
    _require(raw.get("symbol") == bot["symbol"] and strategy_key(raw.get("strategy_id")) == bot["strategy_id"], "native order identity mismatch")
    _require(raw.get("timezone") == "America/Lima" and raw.get("all_displayed_pages_observed") is True
             and raw.get("hide_all_canceled") is False, "full uncensored native order roster required")
    _require(raw.get("source_url") == "https://www.binance.com/en/my/orders/trading-bots/orderhistory/um", "wrong native order source")
    dates = raw.get("date_filter")
    _require(isinstance(dates, list) and len(dates) == 2, "native order filter dates missing")
    assert isinstance(dates, list)
    _require(datetime.fromisoformat(dates[0]).date() <= bot["start"].astimezone(LIMA).date()
             and datetime.fromisoformat(dates[1]).date() >= bot["end"].astimezone(LIMA).date(), "native roster does not cover lifetime")
    pages = raw.get("pages")
    _require(isinstance(pages, list) and 0 < len(pages) <= 1000, "missing native order pages")
    assert isinstance(pages, list)
    result: dict[str, dict[str, str]] = {}
    for index, page in enumerate(pages, 1):
        _require(isinstance(page, dict) and _integer(page.get("page")) == index, "missing/duplicate order page")
        text = page.get("text")
        _require(isinstance(text, str) and hashlib.sha256(text.encode()).hexdigest() == page.get("sha256"), "native page hash mismatch")
        assert isinstance(text, str)
        _require(text.startswith(_HEADER), "unexpected native table header")
        blocks = text[len(_HEADER):].split("\n\n\t\n")
        _require(len(blocks) == _integer(page.get("row_count")) and 0 < len(blocks) <= 10
                 and (index == len(pages) or len(blocks) == 10), "native page row coverage mismatch")
        _require(index != len(pages) or len(blocks) < 10,
                 "full final page requires separately verified pagination termination")
        for block in blocks:
            match = _ORDER.fullmatch(block)
            _require(match is not None, "unparsed native order record")
            assert match is not None
            order = match.groupdict()
            oid = strategy_key(order["oid"])
            _require(oid not in result, "duplicate native order identity")
            _require(order["symbol"] == bot["symbol"] and strategy_key(order["sid"]) == bot["strategy_id"], "wrong native order ownership")
            _require(order["unit"] == bot["symbol"][:-4] and order["side"] in {"Buy", "Sell"}
                     and order["type"] in {"Limit", "Market"}, "unsupported native order semantics")
            _require(order["status"] in {"Filled", "Canceled"}, "native order lacks final status")
            _require(bot["start"] <= _local(order["created"]) <= _local(order["updated"]) <= bot["end"], "native order timing outside bot")
            for key in ("executed", "amount"):
                order[key] = order[key].replace(",", "")
            executed, amount = _number(order["executed"]), _number(order["amount"])
            _require(0 <= executed <= amount and amount > 0 and (order["status"] != "Filled" or executed == amount), "invalid final order quantity")
            result[oid] = order
    return result


def _csv_rows(sources: _Sources, references: Any) -> list[dict[str, str]]:
    _require(isinstance(references, list) and 0 < len(references) <= 100, "CSV source list required")
    result = []
    for ref in references:
        reader = csv.DictReader(io.StringIO(sources.read(ref).decode("utf-8-sig"), newline=""))
        _require(reader.fieldnames is not None and len(reader.fieldnames) == len(set(reader.fieldnames)), "duplicate CSV headers")
        for row in reader:
            _require(None not in row and all(value is not None for value in row.values()), "malformed CSV row")
            result.append(row)
    return result


def _fills(sources: _Sources, refs: Mapping[str, Any], bot: Mapping[str, Any], orders: Mapping[str, Mapping[str, str]]) -> list[dict[str, Any]]:
    exported: dict[str, dict[str, str]] = {}
    for row in _csv_rows(sources, refs["order_exports"]):
        if row.get("Order No") in orders:
            _require(row.get("Symbol") == bot["symbol"] and strategy_key(row.get("Position Side")) == bot["strategy_id"], "cross-bot ownership conflict")
        if row.get("Position Side") != bot["strategy_id"]:
            continue
        oid = strategy_key(row.get("Order No"))
        _require(oid not in exported or exported[oid] == row, "conflicting duplicate exported order")
        exported[oid] = row
    _require(set(exported) == set(orders), "native/export order roster mismatch")
    for oid, row in exported.items():
        order = orders[oid]
        _require(row.get("Symbol") == bot["symbol"] and row.get("Price") == "BOTH"
                 and row.get("Time") == order["created"] and row.get("Side") == order["side"].upper()
                 and row.get("Type") == order["type"].upper()
                 and _number(row["Executed Amount"]) == _number(order["amount"]), "export/native order fields disagree")
        if order["type"] == "Limit":
            _require(order["price"].endswith(" USDT") and _number(order["price"][:-5]) == _number(row["Average Price"]), "limit price mismatch")
    unique: dict[str, dict[str, str]] = {}
    for row in _csv_rows(sources, refs["trade_exports"]):
        if row.get("Symbol") != bot["symbol"]:
            continue
        tid = strategy_key(row.get("Trade ID"))
        _require(tid not in unique or unique[tid] == row, "conflicting native trade ID")
        unique[tid] = row
    result = []
    totals: dict[str, Decimal] = {oid: Decimal(0) for oid in orders}
    for tid, row in unique.items():
        if row.get("Order ID") not in orders:
            continue
        order = orders[row["Order ID"]]
        _require(row.get("Position Side") == "BOTH" and row.get("Side") == order["side"].upper(), "execution side/ownership mismatch")
        occurred = _local(row["Time"])
        _require(_local(order["created"]) <= occurred <= _local(order["updated"]), "fill outside native order lifetime")
        qty, price = row["Quantity"], row["Price"]
        _require(_number(qty) > 0 and _number(price) > 0, "invalid execution quantity/price")
        fee = row["Fee"].split()
        _require(len(fee) == 2 and fee[1] == "USDT" and _number(fee[0]) <= 0, "unsupported commission currency/sign")
        _number(row["Realized Profit"])
        totals[row["Order ID"]] += _number(qty)
        result.append(dict(id=tid, order_id=row["Order ID"], time=occurred, qty=qty, price=price, fee=fee[0], side=row["Side"]))
    _require(bool(result) and all(totals[oid] == _number(orders[oid]["executed"]) for oid in orders), "incomplete native final execution quantities")
    return sorted(result, key=lambda fill: (fill["time"], int(fill["id"])))


def _rest_receipt(raw: Any, *, schema: str, endpoint: str, symbol: str, bot: Mapping[str, Any]) -> dict[str, Any]:
    _require(isinstance(raw, dict) and raw.get("schema") == schema and raw.get("symbol") == symbol, "REST source schema/symbol mismatch")
    url = urlparse(raw.get("source_url", ""))
    _require(url.scheme == "https" and url.netloc == "fapi.binance.com" and url.path == endpoint and not url.fragment, "wrong REST endpoint origin/kind")
    query = parse_qs(url.query, keep_blank_values=True)
    _require(all(len(values) == 1 for values in query.values()) and query.get("symbol") == [symbol], "ambiguous REST query")
    for key, field in (("startTime", "requested_start_ms"), ("endTime", "requested_end_ms"), ("limit", "requested_limit")):
        value = _integer(raw.get(field))
        _require(query.get(key) == [str(value)], "REST query/receipt mismatch")
    day = datetime.strptime(raw["observed_lima_date"], "%Y-%m-%d").date()
    _require(day >= bot["end"].astimezone(LIMA).date(), "source observation predates terminal outcome")
    return raw


def validate_terminal_pnl_witness(certificate: Mapping[str, Any], *, project_root: Path,
                                  expected_row: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Recompute a positive lower bound, or raise; all sources remain read-only.

    Returned numeric evidence is outcome-only. Consumers must revalidate the
    certificate, not trust transported DataFrame scalar values or flags.
    """
    try:
        with localcontext() as context:
            context.prec = 256
            return _validate(certificate, project_root, expected_row)
    except PnlWitnessError:
        raise
    except (OSError, ValueError, KeyError, TypeError, IndexError, DecimalException, OverflowError, RecursionError) as exc:
        raise PnlWitnessError(f"invalid PnL witness evidence: {exc}") from exc


def _validate(certificate: Mapping[str, Any], root: Path, expected: Mapping[str, Any] | None) -> dict[str, Any]:
    from neutralgrid.models.meta_labeler import ACTIVE_META_TARGET_DURATION_MAX_HOURS, ACTIVE_META_TARGET_PNL_THRESHOLD_PCT

    for active_value in (ACTIVE_META_TARGET_DURATION_MAX_HOURS, ACTIVE_META_TARGET_PNL_THRESHOLD_PCT):
        _require(not isinstance(active_value, bool) and isinstance(active_value, (int, float))
                 and math.isfinite(active_value) and active_value > 0, "invalid active target contract")

    _require(isinstance(certificate, Mapping) and certificate.get("schema_version") == SCHEMA
             and certificate.get("measurement_basis") == BASIS and certificate.get("display_timezone") == "America/Lima", "unsupported witness contract")
    refs = certificate.get("sources")
    required = {"terminal_report", "order_observation", "order_exports", "trade_exports", "last_kline_receipt", "last_kline_payload", "funding_receipt", "funding_payload"}
    _require(isinstance(refs, dict) and set(refs) == required, "incomplete witness sources")
    assert isinstance(refs, dict)
    sources = _Sources(root)
    bot = _read_terminal(sources.read(refs["terminal_report"]).decode("utf-8-sig"))
    declared = certificate.get("bot")
    _require(isinstance(declared, dict) and strategy_key(declared.get("strategy_id")) == bot["strategy_id"]
             and symbol_key(declared.get("symbol")) == bot["symbol"], "certificate/native identity mismatch")
    assert isinstance(declared, dict)
    _require(_utc(declared.get("start_time_utc")) == bot["start"] and _utc(declared.get("end_time_utc")) == bot["end"]
             and _number(declared.get("invested_margin_usdt")) == _number(bot["margin"]), "certificate/native lifetime or margin mismatch")
    candidate = declared.get("candidate_id")
    if candidate is not None:
        _require(isinstance(candidate, str) and re.fullmatch(re.escape(bot["symbol"])+r"_\d{8}_\d{6}_[0-9a-fA-F]{8}", candidate) is not None, "invalid candidate identity")
    if expected is not None:
        _require(strategy_key(expected.get("strategy_id")) == bot["strategy_id"] and expected.get("symbol") == bot["symbol"], "expected row identity mismatch")
        _require(_utc(expected.get("start_time_utc"), canonical=True) == bot["start"] and _utc(expected.get("end_time_utc"), canonical=True) == bot["end"], "expected row lifetime mismatch")
        raw_margin = expected.get("invested_margin_usdt")
        _require(not isinstance(raw_margin, bool) and _number(str(raw_margin)) == _number(bot["margin"]), "expected row margin mismatch")
        _require(expected.get("candidate_id") == candidate, "expected candidate mismatch")
    orders = _browser_orders(sources.json(refs["order_observation"]), bot)
    fills = _fills(sources, refs, bot, orders)
    kreceipt = _rest_receipt(sources.json(refs["last_kline_receipt"]), schema="public_browser_last_kline_observation_v1", endpoint="/fapi/v1/klines", symbol=bot["symbol"], bot=bot)
    _require(kreceipt.get("payload") == Path(refs["last_kline_payload"]["path"]).name, "kline receipt/payload binding mismatch")
    if "payload_sha256" in kreceipt:
        _require(kreceipt["payload_sha256"] == refs["last_kline_payload"]["sha256"], "kline receipt payload hash mismatch")
    _require(kreceipt.get("price_basis") == "last_price" and kreceipt.get("interval") == "1m"
             and parse_qs(urlparse(kreceipt["source_url"]).query).get("interval") == ["1m"], "wrong price basis/interval")
    payload = sources.json(refs["last_kline_payload"])
    _require(isinstance(payload, list) and len(payload) == 1 and kreceipt.get("returned_rows") == 1 and kreceipt["requested_limit"] == 1, "one complete witness bar required")
    bar = payload[0]
    _require(isinstance(bar, list) and len(bar) == 12, "invalid REST kline shape")
    opening, closing = _integer(bar[0]), _integer(bar[6])
    _require(opening % 60_000 == 0 and closing == opening+59_999 and opening == kreceipt["requested_start_ms"] and closing == kreceipt["requested_end_ms"], "invalid witness candle timestamps")
    o, h, low, close = (_number(bar[i]) for i in (1, 2, 3, 4))
    _require(0 < low <= min(o, close) <= max(o, close) <= h, "invalid witness OHLC")
    for index in (5, 7, 9, 10, 11):
        _require(_number(bar[index]) >= 0, "invalid candle volume/count")
    _integer(bar[8])
    witnessed = datetime.fromtimestamp(closing/1000, timezone.utc)
    elapsed = witnessed-bot["start"]
    _require(bot["start"] <= datetime.fromtimestamp(opening/1000, timezone.utc) <= witnessed <= bot["end"]
             and timedelta(0) < elapsed <= timedelta(hours=ACTIVE_META_TARGET_DURATION_MAX_HOURS), "witness outside recorded lifetime/target horizon")
    _require(all(abs((fill["time"]-witnessed).total_seconds()) > 1 for fill in fills), "execution timing ambiguous at witness")
    freceipt = _rest_receipt(sources.json(refs["funding_receipt"]), schema="public_browser_funding_observation_v1", endpoint="/fapi/v1/fundingRate", symbol=bot["symbol"], bot=bot)
    for receipt in (kreceipt, freceipt):
        earliest_capture = datetime.strptime(receipt["observed_lima_date"], "%Y-%m-%d").replace(tzinfo=LIMA)
        _require(earliest_capture > witnessed, "date-only observation does not prove capture after witness")
    _require(freceipt.get("payload") == Path(refs["funding_payload"]["path"]).name, "funding receipt/payload binding mismatch")
    if "payload_sha256" in freceipt:
        _require(freceipt["payload_sha256"] == refs["funding_payload"]["sha256"], "funding receipt payload hash mismatch")
    funding = sources.json(refs["funding_payload"])
    _require(isinstance(funding, list) and len(funding) == _integer(freceipt.get("returned_rows"))
             and 0 < freceipt["requested_limit"] <= 1000 and len(funding) < freceipt["requested_limit"], "funding response may be truncated")
    _require(freceipt["requested_start_ms"] <= int(bot["start"].timestamp()*1000)
             and freceipt["requested_end_ms"] >= closing, "funding query does not cover witness horizon")
    net: Interval = _ZERO
    prefix = [fill for fill in fills if fill["time"] < witnessed]
    price_iv = _interval(bar[4])
    for fill in prefix:
        signed = _interval(fill["qty"])
        if fill["side"] == "SELL":
            signed = _neg(signed)
        change = _add(price_iv, _neg(_interval(fill["price"])))
        net = _add(net, _add(_mul(signed, change), _interval(fill["fee"])))
    previous = -1
    funding_details = []
    for record in funding:
        _require(isinstance(record, dict) and record.get("symbol") == bot["symbol"] and record.get("rateType") == "Regular", "funding symbol/type mismatch")
        at_ms = _integer(record.get("fundingTime"))
        _require(previous < at_ms and freceipt["requested_start_ms"] <= at_ms <= freceipt["requested_end_ms"], "duplicate/out-of-range funding event")
        previous = at_ms
        _number(record.get("fundingRate")); _require(_number(record.get("markPrice")) > 0, "invalid settlement mark")
        at = datetime.fromtimestamp(at_ms/1000, timezone.utc)
        if not bot["start"] <= at <= witnessed:
            continue
        _require(abs((at-witnessed).total_seconds()) > 1 and all(abs((fill["time"]-at).total_seconds()) > 1 for fill in fills), "ambiguous settlement/execution timing")
        position: Interval = _ZERO
        for fill in fills:
            if fill["time"] < at:
                quantity = _interval(fill["qty"])
                position = _add(position, quantity if fill["side"] == "BUY" else _neg(quantity))
        cash = _neg(_mul(_mul(position, _interval(record["fundingRate"])), _interval(record["markPrice"])))
        net = _add(net, cash)
        funding_details.append(dict(time_utc=at.isoformat(), pnl_lower_usdt=str(cash[0]), pnl_upper_usdt=str(cash[1])))
    threshold = _interval(bot["margin"])[1]*Decimal(str(ACTIVE_META_TARGET_PNL_THRESHOLD_PCT))/100
    _require(net[0] >= threshold, "conservative witness does not establish the active positive target")
    sources.verify_unchanged()
    return dict(schema_version="validated_terminal_pnl_witness_v1", measurement_basis=BASIS,
        strategy_id=bot["strategy_id"], symbol=bot["symbol"], candidate_id=candidate,
        start_time_utc=bot["start"].isoformat(), end_time_utc=bot["end"].isoformat(), invested_margin_usdt=bot["margin"],
        observed_at_utc=witnessed.isoformat(), observed_interval_start_utc=witnessed.isoformat(), observed_interval_end_utc=witnessed.isoformat(),
        source_bar_start_utc=datetime.fromtimestamp(opening/1000, timezone.utc).isoformat(),
        upper_bound_hours=elapsed.total_seconds()/3600, net_pnl_lower_usdt=str(net[0]), net_pnl_upper_usdt=str(net[1]),
        target_upper_usdt=str(threshold), precision_rule=PRECISION_RULE, prefix_fill_count=len(prefix), native_order_count=len(orders),
        complete_owned_fill_count=len(fills), funding_details=funding_details, label=1,
        predictor_eligible=False, first_crossing_time_known=False,
        source_hashes={str(path):digest for path,digest in sources.hashes.items()})
