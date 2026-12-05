import datetime as dt

import pytest

from bondengine.dates import BusinessDayConvention as BDC
from bondengine.dates import NULL_CALENDAR, HolidayCalendar
from bondengine.schedule import generate_schedule

D = dt.date
WEEKENDS = HolidayCalendar.build("w")


def test_regular_semi_annual():
    s = generate_schedule(D(2025, 3, 15), D(2030, 3, 15), 2, calendar=NULL_CALENDAR)
    assert len(s) == 10
    assert all(s.is_regular)
    assert s.accrual_start[0] == D(2025, 3, 15)
    assert s.accrual_end[0] == D(2025, 9, 15)
    assert s.accrual_end[-1] == D(2030, 3, 15)
    assert all(a == b for a, b in zip(s.accrual_end[:-1], s.accrual_start[1:]))  # contiguous, no gaps


def test_short_front_stub_with_eom():
    s = generate_schedule(D(2026, 10, 20), D(2029, 12, 31), 2, eom=True, calendar=NULL_CALENDAR)
    assert (s.accrual_start[0], s.accrual_end[0]) == (D(2026, 10, 20), D(2026, 12, 31))
    assert s.is_regular[0] is False and all(s.is_regular[1:])
    assert s.accrual_end[1] == D(2027, 6, 30)


def test_eom_rule_only_when_flagged():
    with_eom = generate_schedule(D(2024, 2, 29), D(2026, 2, 28), 2, eom=True, calendar=NULL_CALENDAR)
    without = generate_schedule(D(2024, 2, 29), D(2026, 2, 28), 2, eom=False, calendar=NULL_CALENDAR)
    assert D(2025, 8, 31) in with_eom.accrual_end
    assert D(2025, 8, 28) in without.accrual_end


def test_sebi_holiday_coupon_paid_next_day_but_schedule_unchanged():
    # SEBI 2016 example: issued 2016-07-01, Jan 1 2017 is a Sunday.
    s = generate_schedule(D(2016, 7, 1), D(2018, 7, 1), 2, calendar=WEEKENDS,
                          payment_convention=BDC.FOLLOWING, maturity_convention=BDC.PRECEDING)
    i = s.accrual_end.index(D(2017, 1, 1))
    assert s.payment_date[i] == D(2017, 1, 2)
    assert s.accrual_end[i + 1] == D(2017, 7, 1)  # later coupons keep their dates
    assert s.payment_date[-1] == D(2018, 6, 29)  # Sun 1 Jul maturity -> previous working day


def test_zero_coupon_single_period():
    s = generate_schedule(D(2021, 6, 30), D(2031, 6, 30), 0, calendar=NULL_CALENDAR)
    assert len(s) == 1 and s.accrual_start[0] == D(2021, 6, 30)


@pytest.mark.parametrize("freq", [3, 6, -1])
def test_invalid_frequency(freq):
    with pytest.raises(ValueError):
        generate_schedule(D(2025, 1, 1), D(2030, 1, 1), freq, calendar=NULL_CALENDAR)


def test_maturity_not_after_issue():
    with pytest.raises(ValueError):
        generate_schedule(D(2025, 1, 1), D(2025, 1, 1), 2, calendar=NULL_CALENDAR)
