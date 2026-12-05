"""Day-count fractions.

Every convention maps a pair of dates to a year fraction. Some conventions
(ACT/ACT-ICMA, ACT/ACT-SEBI) need bond context, which is passed in an
``AccrualContext``; the others ignore it.

Conventions implemented
-----------------------
ACT/360        actual days / 360
ACT/365F       actual days / 365
30/360         30/360 Bond Basis (ISDA 2006 4.16(f))
30E/360        30E/360 Eurobond basis (ISDA 2006 4.16(g))
ACT/ACT-ISDA   days falling in leap years / 366 + days in other years / 365
ACT/ACT-ICMA   days / (frequency * days in the notional coupon period); handles
               short and long stubs by splitting into notional periods
ACT/ACT-SEBI   Indian listed corporate bonds (SEBI circulars 2007/2013/2016):
               actual days / 365, or / 366 for every sub-period of a one-year
               period (counted from the issue-date anniversary) that contains
               29 February.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from enum import Enum

from .dates import Date, add_months, add_years, is_leap


class DayCountConvention(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    ACT_ACT_SEBI = "ACT/ACT-SEBI"


_ALIASES = {
    "ACT/360": DayCountConvention.ACT_360,
    "ACTUAL/360": DayCountConvention.ACT_360,
    "ACT/365": DayCountConvention.ACT_365F,
    "ACT/365F": DayCountConvention.ACT_365F,
    "ACT/365FIXED": DayCountConvention.ACT_365F,
    "ACTUAL/365": DayCountConvention.ACT_365F,
    "30/360": DayCountConvention.THIRTY_360,
    "30/360BONDBASIS": DayCountConvention.THIRTY_360,
    "30E/360": DayCountConvention.THIRTY_E_360,
    "30/360EUROPEAN": DayCountConvention.THIRTY_E_360,
    "ACT/ACT-ISDA": DayCountConvention.ACT_ACT_ISDA,
    "ACT/ACTISDA": DayCountConvention.ACT_ACT_ISDA,
    "ACT/ACT-ICMA": DayCountConvention.ACT_ACT_ICMA,
    "ACT/ACTICMA": DayCountConvention.ACT_ACT_ICMA,
    "ACT/ACT-ISMA": DayCountConvention.ACT_ACT_ICMA,
    "ACT/ACT": DayCountConvention.ACT_ACT_ICMA,
    "ACT/ACT-SEBI": DayCountConvention.ACT_ACT_SEBI,
    "ACTUAL/ACTUAL-SEBI": DayCountConvention.ACT_ACT_SEBI,
    "SEBI": DayCountConvention.ACT_ACT_SEBI,
}


def parse_day_count(value: str | DayCountConvention) -> DayCountConvention:
    if isinstance(value, DayCountConvention):
        return value
    key = str(value).upper().replace(" ", "").replace("_", "-")
    try:
        return _ALIASES[key]
    except KeyError:
        raise ValueError(f"unknown day-count convention {value!r}; known: {sorted(c.value for c in DayCountConvention)}") from None


@dataclass(frozen=True)
class AccrualContext:
    """Bond-level information some conventions need.

    frequency  coupon periods per year (>= 1; zero-coupon bonds use 1)
    anchor     a date on the regular coupon cycle (the maturity date)
    eom        end-of-month rule for notional coupon dates
    issue_date start of the first SEBI interest year
    """

    frequency: int
    anchor: Date
    eom: bool
    issue_date: Date


def year_fraction(conv: DayCountConvention, d1: Date, d2: Date, ctx: AccrualContext | None = None) -> float:
    if d1 == d2:
        return 0.0
    if d1 > d2:
        return -year_fraction(conv, d2, d1, ctx)
    if conv is DayCountConvention.ACT_360:
        return (d2 - d1).days / 360.0
    if conv is DayCountConvention.ACT_365F:
        return (d2 - d1).days / 365.0
    if conv is DayCountConvention.THIRTY_360:
        return _thirty_360_days(d1, d2, european=False) / 360.0
    if conv is DayCountConvention.THIRTY_E_360:
        return _thirty_360_days(d1, d2, european=True) / 360.0
    if conv is DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if ctx is None:
        raise ValueError(f"{conv.value} needs an AccrualContext")
    if conv is DayCountConvention.ACT_ACT_ICMA:
        return _act_act_icma(d1, d2, ctx)
    if conv is DayCountConvention.ACT_ACT_SEBI:
        return _act_act_sebi(d1, d2, ctx)
    raise AssertionError(f"unhandled convention {conv}")  # pragma: no cover


def _thirty_360_days(d1: Date, d2: Date, european: bool) -> int:
    dd1, dd2 = d1.day, d2.day
    if dd1 == 31:
        dd1 = 30
    if dd2 == 31 and (european or dd1 >= 30):
        dd2 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _basis(year: int) -> float:
    return 366.0 if is_leap(year) else 365.0


def _act_act_isda(d1: Date, d2: Date) -> float:
    if d1.year == d2.year:
        return (d2 - d1).days / _basis(d1.year)
    total = float(d2.year - d1.year - 1)
    total += (dt.date(d1.year + 1, 1, 1) - d1).days / _basis(d1.year)
    total += (d2 - dt.date(d2.year, 1, 1)).days / _basis(d2.year)
    return total


def _act_act_icma(d1: Date, d2: Date, ctx: AccrualContext) -> float:
    months = 12 // ctx.frequency

    def notional(k: int) -> Date:  # k-th notional coupon date before the anchor
        return add_months(ctx.anchor, -k * months, ctx.eom)

    k = ((ctx.anchor.year - d1.year) * 12 + ctx.anchor.month - d1.month) // months
    while notional(k + 1) > d1:
        k += 1
    while notional(k) <= d1:
        k -= 1
    # now notional(k+1) <= d1 < notional(k)
    total, start = 0.0, d1
    while start < d2:
        p_start, p_end = notional(k + 1), notional(k)
        end = min(d2, p_end)
        total += (end - start).days / ((p_end - p_start).days * ctx.frequency)
        start, k = end, k - 1
    return total


def _contains_feb29(start: Date, end: Date) -> bool:
    """True if some 29 February lies in [start, end)."""
    for year in range(start.year, end.year + 1):
        if is_leap(year) and start <= dt.date(year, 2, 29) < end:
            return True
    return False


def _act_act_sebi(d1: Date, d2: Date, ctx: AccrualContext) -> float:
    issue = ctx.issue_date
    j = d1.year - issue.year
    while add_years(issue, j) > d1:
        j -= 1
    while add_years(issue, j + 1) <= d1:
        j += 1
    total, start = 0.0, d1
    while start < d2:
        y_start, y_end = add_years(issue, j), add_years(issue, j + 1)
        end = min(d2, y_end)
        total += (end - start).days / (366.0 if _contains_feb29(y_start, y_end) else 365.0)
        start, j = end, j + 1
    return total
