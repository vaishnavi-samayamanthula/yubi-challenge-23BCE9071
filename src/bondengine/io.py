"""JSON input parsing and CSV/JSON output. All parsing errors name the offending field."""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
from typing import Any

from .bond import TermSheet
from .curve import ZeroCurve
from .dates import NULL_CALENDAR, HolidayCalendar
from .engine import COLUMNS, Quote

TERM_FIELDS = {
    "bond_id", "issue_date", "maturity_date", "coupon_rate", "frequency", "day_count", "face_value",
    "redemption_pct", "eom", "calendar", "payment_convention", "maturity_convention", "settlement_days",
}


def parse_date(value: Any, field: str) -> dt.date:
    if not isinstance(value, str):
        raise ValueError(f"{field}: expected ISO date string, got {value!r}")
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{field}: invalid ISO date {value!r}") from None


def parse_calendars(raw: dict[str, Any] | None) -> dict[str, HolidayCalendar]:
    calendars = {"null": NULL_CALENDAR, "weekends": HolidayCalendar.build("weekends")}
    for name, spec in (raw or {}).items():
        holidays = [parse_date(d, f"calendars.{name}.holidays") for d in spec.get("holidays", [])]
        calendars[name] = HolidayCalendar.build(name, holidays, spec.get("weekend", [5, 6]))
    return calendars


def parse_term_sheet(raw: dict[str, Any], calendars: dict[str, HolidayCalendar]) -> TermSheet:
    unknown = set(raw) - TERM_FIELDS
    if unknown:
        raise ValueError(f"{raw.get('bond_id', '?')}: unknown fields {sorted(unknown)}")
    missing = {"bond_id", "issue_date", "maturity_date", "coupon_rate", "frequency", "day_count"} - set(raw)
    if missing:
        raise ValueError(f"{raw.get('bond_id', '?')}: missing fields {sorted(missing)}")
    kwargs = dict(raw)
    kwargs["issue_date"] = parse_date(raw["issue_date"], "issue_date")
    kwargs["maturity_date"] = parse_date(raw["maturity_date"], "maturity_date")
    cal_name = raw.get("calendar", "null")
    if cal_name not in calendars:
        raise ValueError(f"{raw['bond_id']}: unknown calendar {cal_name!r}")
    kwargs["calendar"] = calendars[cal_name]
    return TermSheet(**kwargs)


def load_bonds(path: str | Path) -> tuple[list[TermSheet], list[dict]]:
    """Returns (valid term sheets, rejected rows). Invalid sheets do not stop the load."""
    data = json.loads(Path(path).read_text())
    calendars = parse_calendars(data.get("calendars"))
    terms, rejected = [], []
    for raw in data.get("bonds", []):
        try:
            terms.append(parse_term_sheet(raw, calendars))
        except (ValueError, TypeError) as exc:
            row = dict.fromkeys(COLUMNS)
            row.update(bond_id=str(raw.get("bond_id", "?")), status="rejected", error=str(exc))
            rejected.append(row)
    return terms, rejected


def load_market(path: str | Path) -> tuple[dt.date, list[Quote], ZeroCurve | None, dict[str, str]]:
    """Returns (trade date, valid quotes, curve or None, {bond_id: error} for invalid quotes)."""
    data = json.loads(Path(path).read_text())
    trade_date = parse_date(data["valuation_date"], "valuation_date")
    curve = None
    if data.get("curve"):
        c = data["curve"]
        curve = ZeroCurve(trade_date, tuple(c["tenors"]), tuple(c["zero_rates"]), c.get("compounding_frequency", 2))
    quotes, quote_errors = [], {}
    for q in data.get("quotes", []):
        bond_id = str(q.get("bond_id", "?"))
        try:
            unknown = set(q) - {"bond_id", "clean_price", "ytm"}
            if unknown:
                raise ValueError(f"{bond_id}: unknown quote fields {sorted(unknown)}")
            quotes.append(Quote(bond_id, q.get("clean_price"), q.get("ytm")))
        except ValueError as exc:
            quote_errors[bond_id] = f"invalid quote: {exc}"
    return trade_date, quotes, curve, quote_errors


def write_csv(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if v is None else repr(v) if isinstance(v, float) else v) for k, v in row.items()})


def write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n")
