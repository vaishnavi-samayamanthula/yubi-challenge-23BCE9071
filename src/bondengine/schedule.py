"""Coupon schedule generation.

Dates are generated backwards from maturity, so any irregular period is a
short front stub (the market default, and what QuantLib's
DateGeneration.Backward produces). Accrual dates stay unadjusted; only
payment dates are rolled to business days. Under SEBI rules a coupon that
falls on a holiday is paid on the next working day but interest is still
computed to the original date, which is exactly this split.
"""
from __future__ import annotations

from dataclasses import dataclass

from .dates import BusinessDayConvention, Date, HolidayCalendar, add_months, is_end_of_month

VALID_FREQUENCIES = (0, 1, 2, 4, 12)


@dataclass(frozen=True)
class Schedule:
    accrual_start: tuple[Date, ...]
    accrual_end: tuple[Date, ...]
    payment_date: tuple[Date, ...]
    is_regular: tuple[bool, ...]

    def __len__(self) -> int:
        return len(self.accrual_end)


def generate_schedule(
    issue: Date,
    maturity: Date,
    frequency: int,
    *,
    eom: bool = False,
    calendar: HolidayCalendar,
    payment_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING,
    maturity_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING,
) -> Schedule:
    if maturity <= issue:
        raise ValueError(f"maturity {maturity} must be after issue {issue}")
    if frequency not in VALID_FREQUENCIES:
        raise ValueError(f"frequency must be one of {VALID_FREQUENCIES}, got {frequency}")

    if frequency == 0:  # zero-coupon: one period, one payment
        dates = [issue, maturity]
        regular = (False,)
    else:
        months = 12 // frequency
        use_eom = eom and is_end_of_month(maturity)
        backwards = [maturity]
        k = 1
        while True:
            d = add_months(maturity, -k * months, use_eom)
            if d <= issue:
                break
            backwards.append(d)
            k += 1
        backwards.append(issue)
        dates = backwards[::-1]
        n = len(dates) - 1
        # Every period after the first sits on the maturity-anchored grid; the
        # first is regular only if the issue date is itself a grid date.
        first_regular = issue == add_months(maturity, -n * months, use_eom)
        regular = (first_regular,) + (True,) * (n - 1)

    starts, ends = tuple(dates[:-1]), tuple(dates[1:])
    payments = tuple(calendar.adjust(d, payment_convention) for d in ends[:-1]) + (
        calendar.adjust(maturity, maturity_convention),
    )
    # Payment rolling must never reorder cash flows (guards pathological calendars).
    for a, b in zip(payments[:-1], payments[1:]):
        if b < a:
            raise ValueError("business-day adjustment reordered payment dates; check calendar/conventions")
    return Schedule(starts, ends, payments, regular)
