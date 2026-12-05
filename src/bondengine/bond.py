"""Term sheets and their cash flows.

A ``TermSheet`` is an immutable, validated description of a fixed-coupon
bond. ``build_flows`` turns a term sheet plus a settlement date into the
arrays the pricing kernel needs. Both steps are cached because the schedule
of a bond never changes, and pricing the same bond many times a day is the
common workload.

Units: all prices and amounts are per 100 of face value; ``accrued_amount``
converts to currency.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .dates import NULL_CALENDAR, BusinessDayConvention, Date, HolidayCalendar, is_end_of_month
from .daycount import AccrualContext, DayCountConvention, parse_day_count, year_fraction
from .schedule import VALID_FREQUENCIES, Schedule, generate_schedule


@dataclass(frozen=True)
class TermSheet:
    bond_id: str
    issue_date: Date
    maturity_date: Date
    coupon_rate: float  # annual, decimal (0.0895 = 8.95%)
    frequency: int  # coupons per year; 0 = zero-coupon
    day_count: DayCountConvention
    face_value: float = 100.0
    redemption_pct: float = 100.0  # redemption as % of face
    eom: bool = False
    calendar: HolidayCalendar = NULL_CALENDAR
    payment_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    maturity_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    settlement_days: int = 1

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "day_count", parse_day_count(self.day_count))
        set_(self, "payment_convention", BusinessDayConvention(self.payment_convention))
        set_(self, "maturity_convention", BusinessDayConvention(self.maturity_convention))
        set_(self, "coupon_rate", float(self.coupon_rate))
        set_(self, "face_value", float(self.face_value))
        set_(self, "redemption_pct", float(self.redemption_pct))
        self._validate()

    def _validate(self) -> None:
        if not isinstance(self.bond_id, str) or not self.bond_id.strip():
            raise ValueError("bond_id must be a non-empty string")
        for name in ("issue_date", "maturity_date"):
            value = getattr(self, name)
            if not isinstance(value, dt.date) or isinstance(value, dt.datetime):
                raise ValueError(f"{self.bond_id}: {name} must be a date, got {value!r}")
        if self.maturity_date <= self.issue_date:
            raise ValueError(f"{self.bond_id}: maturity must be after issue")
        if isinstance(self.frequency, bool) or not isinstance(self.frequency, int) or self.frequency not in VALID_FREQUENCIES:
            raise ValueError(f"{self.bond_id}: frequency must be one of {VALID_FREQUENCIES}")
        if not math.isfinite(self.coupon_rate) or not 0.0 <= self.coupon_rate <= 1.0:
            raise ValueError(f"{self.bond_id}: coupon_rate must be a decimal in [0, 1], got {self.coupon_rate}")
        if self.frequency == 0 and self.coupon_rate != 0.0:
            raise ValueError(f"{self.bond_id}: a zero-coupon bond (frequency 0) must have coupon_rate 0")
        if not math.isfinite(self.face_value) or self.face_value <= 0:
            raise ValueError(f"{self.bond_id}: face_value must be positive")
        if not math.isfinite(self.redemption_pct) or self.redemption_pct <= 0:
            raise ValueError(f"{self.bond_id}: redemption_pct must be positive")
        if not isinstance(self.settlement_days, int) or not 0 <= self.settlement_days <= 10:
            raise ValueError(f"{self.bond_id}: settlement_days must be an int in [0, 10]")

    @property
    def compounding_frequency(self) -> int:
        """Yield compounding frequency: the coupon frequency, annual for zero-coupons."""
        return self.frequency or 1

    @property
    def context(self) -> AccrualContext:
        # The end-of-month rule only applies when the anchor (maturity) is itself a
        # month end - exactly the rule the schedule generator uses. Passing the raw
        # flag here once shifted ICMA notional periods to month ends and produced
        # unequal coupons (see SUBMISSION.md, AI audit log).
        eom = self.eom and is_end_of_month(self.maturity_date)
        return AccrualContext(self.compounding_frequency, self.maturity_date, eom, self.issue_date)

    def settlement_date(self, trade_date: Date) -> Date:
        return self.calendar.advance_business_days(trade_date, self.settlement_days)


@lru_cache(maxsize=65_536)
def schedule_for(term: TermSheet) -> Schedule:
    return generate_schedule(
        term.issue_date,
        term.maturity_date,
        term.frequency,
        eom=term.eom,
        calendar=term.calendar,
        payment_convention=term.payment_convention,
        maturity_convention=term.maturity_convention,
    )


@lru_cache(maxsize=65_536)
def coupon_amounts(term: TermSheet) -> tuple[float, ...]:
    """Coupon per 100 face for every period: 100 * rate * accrual fraction."""
    sched, ctx = schedule_for(term), term.context
    return tuple(
        100.0 * term.coupon_rate * year_fraction(term.day_count, s, e, ctx)
        for s, e in zip(sched.accrual_start, sched.accrual_end)
    )


@dataclass(frozen=True)
class BondFlows:
    """Future cash flows of one bond seen from one settlement date."""

    term: TermSheet
    settlement: Date
    payment_dates: tuple[Date, ...]
    amounts: np.ndarray  # per 100 face; redemption merged into the last flow
    exponents: np.ndarray  # compounding periods from settlement (f * cumulative year fraction)
    times: np.ndarray  # ACT/365F years from settlement, used for curve discounting
    accrued: float  # per 100 face

    @property
    def frequency(self) -> int:
        return self.term.compounding_frequency

    @property
    def accrued_amount(self) -> float:
        return self.accrued * self.term.face_value / 100.0


@lru_cache(maxsize=262_144)
def build_flows(term: TermSheet, settlement: Date) -> BondFlows:
    sched = schedule_for(term)
    if not isinstance(settlement, dt.date) or isinstance(settlement, dt.datetime):
        raise ValueError(f"{term.bond_id}: settlement must be a date")
    if settlement < term.issue_date:
        raise ValueError(f"{term.bond_id}: settlement {settlement} is before issue {term.issue_date}")
    if settlement >= sched.payment_date[-1]:
        raise ValueError(f"{term.bond_id}: bond has matured (final payment {sched.payment_date[-1]}, settlement {settlement})")

    coupons, ctx, f, dc = coupon_amounts(term), term.context, term.compounding_frequency, term.day_count
    last_index = len(sched) - 1
    pay_dates, amounts, exponents, times = [], [], [], []
    accrued, cumulative, last_date = 0.0, 0.0, settlement
    for i in range(len(sched)):
        pay = sched.payment_date[i]
        if pay <= settlement:  # paid on or before settlement belongs to the seller
            continue
        start, end = sched.accrual_start[i], sched.accrual_end[i]
        if start < settlement:
            accrued += 100.0 * term.coupon_rate * year_fraction(dc, start, min(settlement, end), ctx)
        # Discount time to this payment. When the segment does not start on the
        # accrual start (first coupon after settlement, or a holiday-shifted
        # previous payment), use "coupon period minus elapsed part" rather than a
        # direct count: 30/360 counts are not additive, and this keeps discounting
        # consistent with accrued interest (SIFMA DSC = E - A; same as QuantLib).
        if last_date != start:
            segment = year_fraction(dc, start, pay, ctx) - year_fraction(dc, start, last_date, ctx)
        else:
            segment = year_fraction(dc, last_date, pay, ctx)
        cumulative += f * segment
        last_date = pay
        amount = coupons[i] + (term.redemption_pct if i == last_index else 0.0)
        if amount == 0.0:  # zero-coupon periods carry no cash; keep the clock running only
            continue
        if pay_dates and pay == pay_dates[-1]:  # two flows rolled onto one day: merge
            amounts[-1] += amount
        else:
            pay_dates.append(pay)
            amounts.append(amount)
            exponents.append(cumulative)
            times.append((pay - settlement).days / 365.0)

    def frozen(values: list[float]) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        arr.setflags(write=False)
        return arr

    return BondFlows(term, settlement, tuple(pay_dates), frozen(amounts), frozen(exponents), frozen(times), accrued)


def clear_caches() -> None:
    schedule_for.cache_clear()
    coupon_amounts.cache_clear()
    build_flows.cache_clear()
