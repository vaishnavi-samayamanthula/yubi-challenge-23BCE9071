"""Calendar arithmetic: month stepping, business-day calendars and adjustment rules.

Everything here is pure and deterministic: no system clock, no locale, no I/O.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from typing import Iterable

Date = dt.date
ONE_DAY = dt.timedelta(days=1)


_DAYS_IN_MONTH = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year: int, month: int) -> int:
    # Table lookup: calendar.monthrange also computes a weekday and was the
    # single largest cost when building 100k schedules.
    if month == 2 and is_leap(year):
        return 29
    return _DAYS_IN_MONTH[month]


def is_end_of_month(d: Date) -> bool:
    return d.day == days_in_month(d.year, d.month)


@lru_cache(maxsize=1 << 18)
def add_months(d: Date, n: int, eom: bool = False) -> Date:
    """Shift ``d`` by ``n`` calendar months.

    The day is clipped to the target month's length (Aug 31 - 6M = Feb 28/29).
    With ``eom=True`` the result is forced to the last day of the target month,
    which is the end-of-month rule used when the anchor date is a month end.
    """
    y, m0 = divmod(d.month - 1 + n, 12)
    year, month = d.year + y, m0 + 1
    last = days_in_month(year, month)
    return dt.date(year, month, last if eom else min(d.day, last))


def add_years(d: Date, n: int) -> Date:
    return add_months(d, 12 * n)


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "unadjusted"
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"
    PRECEDING = "preceding"


@dataclass(frozen=True)
class HolidayCalendar:
    """A business-day calendar: weekend weekdays plus an explicit holiday set.

    Frozen and hashable so that term sheets referencing it can be cached.
    """

    name: str = "null"
    weekend: frozenset[int] = field(default_factory=frozenset)
    holidays: frozenset[Date] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not self.weekend <= frozenset(range(7)):
            raise ValueError(f"weekend days must be in 0..6, got {sorted(self.weekend)}")
        if len(self.weekend) >= 7:
            raise ValueError("a calendar needs at least one business weekday")

    @classmethod
    def build(cls, name: str, holidays: Iterable[Date] = (), weekend: Iterable[int] = (5, 6)) -> "HolidayCalendar":
        return cls(name=name, weekend=frozenset(weekend), holidays=frozenset(holidays))

    def is_business_day(self, d: Date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def adjust(self, d: Date, convention: BusinessDayConvention) -> Date:
        if not isinstance(convention, BusinessDayConvention):
            convention = BusinessDayConvention(convention)
        if convention is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if convention is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        rolled = self._roll(d, +1)
        if convention is BusinessDayConvention.MODIFIED_FOLLOWING and rolled.month != d.month:
            return self._roll(d, -1)
        return rolled

    def advance_business_days(self, d: Date, n: int) -> Date:
        """Move ``n`` business days forward (n >= 0). n == 0 rolls to a business day."""
        if n < 0:
            raise ValueError("settlement lag must be non-negative")
        out = d if self.is_business_day(d) else self._roll(d, +1)
        for _ in range(n):
            out = self._roll(out + ONE_DAY, +1)
        return out

    def _roll(self, d: Date, step: int) -> Date:
        # Bounded loop: a year of consecutive holidays means corrupt calendar data.
        for _ in range(366):
            if self.is_business_day(d):
                return d
            d += step * ONE_DAY
        raise ValueError(f"calendar {self.name!r}: no business day within a year of {d}")


NULL_CALENDAR = HolidayCalendar()
WEEKENDS_ONLY = HolidayCalendar.build("weekends")
