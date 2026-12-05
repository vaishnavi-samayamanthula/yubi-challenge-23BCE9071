import datetime as dt

import pytest

from bondengine.dates import BusinessDayConvention as BDC
from bondengine.dates import HolidayCalendar, add_months
from bondengine.daycount import AccrualContext, DayCountConvention as DC, parse_day_count, year_fraction

D = dt.date


# ---------------------------------------------------------------- month arithmetic
@pytest.mark.parametrize(
    "start,n,eom,expected",
    [
        (D(2023, 8, 31), -6, False, D(2023, 2, 28)),
        (D(2024, 8, 31), -6, False, D(2024, 2, 29)),
        (D(2023, 2, 28), 6, True, D(2023, 8, 31)),
        (D(2023, 1, 31), 1, False, D(2023, 2, 28)),
        (D(2023, 12, 15), 1, False, D(2024, 1, 15)),
        (D(2024, 1, 15), -13, False, D(2022, 12, 15)),
    ],
)
def test_add_months(start, n, eom, expected):
    assert add_months(start, n, eom) == expected


# ---------------------------------------------------------------- calendars
CAL = HolidayCalendar.build("T", holidays=[D(2026, 12, 25), D(2027, 1, 1)])


def test_business_day_conventions():
    sat = D(2026, 10, 31)  # Saturday, last day of month
    assert CAL.adjust(sat, BDC.UNADJUSTED) == sat
    assert CAL.adjust(sat, BDC.FOLLOWING) == D(2026, 11, 2)
    assert CAL.adjust(sat, BDC.MODIFIED_FOLLOWING) == D(2026, 10, 30)  # would cross month end
    assert CAL.adjust(sat, BDC.PRECEDING) == D(2026, 10, 30)
    assert CAL.adjust(D(2026, 12, 25), BDC.FOLLOWING) == D(2026, 12, 28)


def test_settlement_lag_skips_weekends_and_holidays():
    assert CAL.advance_business_days(D(2026, 12, 24), 1) == D(2026, 12, 28)  # Thu -> skip Fri holiday + weekend
    assert CAL.advance_business_days(D(2026, 12, 31), 1) == D(2027, 1, 4)
    assert CAL.advance_business_days(D(2026, 12, 26), 0) == D(2026, 12, 28)


def test_invalid_calendars_rejected():
    with pytest.raises(ValueError):
        HolidayCalendar.build("all-weekend", weekend=range(7))
    every_day = [D(2026, 1, 1) + dt.timedelta(days=i) for i in range(800)]
    with pytest.raises(ValueError, match="no business day"):
        HolidayCalendar.build("corrupt", holidays=every_day).adjust(D(2026, 6, 1), BDC.FOLLOWING)


# ---------------------------------------------------------------- day counts
def ctx(anchor, freq=2, eom=False, issue=None):
    return AccrualContext(freq, anchor, eom, issue or anchor)


def test_isda_paper_example():
    # ISDA "EMU and market conventions": 1 Nov 2003 - 1 May 2004, semi-annual.
    d1, d2 = D(2003, 11, 1), D(2004, 5, 1)
    assert year_fraction(DC.ACT_ACT_ISDA, d1, d2) == pytest.approx(61 / 365 + 121 / 366, abs=1e-15)
    assert year_fraction(DC.ACT_ACT_ICMA, d1, d2, ctx(D(2004, 5, 1))) == 0.5


@pytest.mark.parametrize(
    "d1,d2,bond_basis,eurobond",
    [
        (D(2023, 1, 31), D(2023, 2, 28), 28, 28),
        (D(2023, 1, 30), D(2023, 3, 31), 60, 60),
        (D(2023, 1, 15), D(2023, 3, 31), 76, 75),  # only 30E/360 caps D2 when D1 < 30
        (D(2023, 1, 31), D(2023, 7, 31), 180, 180),
    ],
)
def test_thirty_360_variants(d1, d2, bond_basis, eurobond):
    assert year_fraction(DC.THIRTY_360, d1, d2) * 360 == pytest.approx(bond_basis)
    assert year_fraction(DC.THIRTY_E_360, d1, d2) * 360 == pytest.approx(eurobond)


def test_actual_fixed_bases():
    assert year_fraction(DC.ACT_360, D(2024, 1, 1), D(2024, 7, 1)) == 182 / 360
    assert year_fraction(DC.ACT_365F, D(2024, 1, 1), D(2025, 1, 1)) == 366 / 365


def test_icma_regular_period_is_exactly_one_over_frequency():
    for f, anchor in [(1, D(2030, 3, 15)), (2, D(2030, 3, 15)), (4, D(2030, 3, 15)), (12, D(2030, 3, 15))]:
        c = ctx(anchor, f)
        start = add_months(anchor, -12 // f)
        assert year_fraction(DC.ACT_ACT_ICMA, start, anchor, c) == 1.0 / f


def test_icma_short_stub_uses_notional_period():
    c = ctx(D(2030, 6, 30), 2, eom=True)
    # stub 2026-10-20 -> 2026-12-31 inside notional 2026-06-30 -> 2026-12-31 (184 days)
    assert year_fraction(DC.ACT_ACT_ICMA, D(2026, 10, 20), D(2026, 12, 31), c) == pytest.approx(72 / (184 * 2), abs=1e-15)


class TestSebi:
    """SEBI circular CIR/IMD/DF-1/122/2016 examples."""

    def test_leap_interest_year_uses_366_for_every_sub_period(self):
        c = ctx(D(2021, 1, 1), 2, issue=D(2016, 1, 1))
        assert year_fraction(DC.ACT_ACT_SEBI, D(2016, 1, 1), D(2016, 7, 1), c) == 182 / 366
        assert year_fraction(DC.ACT_ACT_SEBI, D(2016, 7, 1), D(2017, 1, 1), c) == 184 / 366

    def test_interest_year_follows_issue_anniversary(self):
        c = ctx(D(2018, 6, 30), 2, issue=D(2016, 7, 1))
        # Jul 2016 - Jul 2017 has no 29 Feb, even though calendar year 2016 is leap
        assert year_fraction(DC.ACT_ACT_SEBI, D(2016, 7, 1), D(2017, 1, 1), c) == 184 / 365
        c2 = ctx(D(2022, 7, 1), 2, issue=D(2016, 7, 1))
        assert year_fraction(DC.ACT_ACT_SEBI, D(2020, 1, 1), D(2020, 7, 1), c2) == 182 / 366

    def test_full_interest_year_pays_exactly_one_year_of_coupon(self):
        c = ctx(D(2030, 1, 1), 2, issue=D(2016, 1, 1))
        total = year_fraction(DC.ACT_ACT_SEBI, D(2016, 1, 1), D(2016, 7, 1), c) + year_fraction(
            DC.ACT_ACT_SEBI, D(2016, 7, 1), D(2017, 1, 1), c
        )
        assert total == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize("conv", list(DC))
def test_antisymmetry_and_zero_length(conv):
    c = ctx(D(2030, 5, 15), 2, issue=D(2020, 5, 15))
    a, b = D(2024, 2, 10), D(2027, 9, 3)
    assert year_fraction(conv, a, a, c) == 0.0
    assert year_fraction(conv, b, a, c) == -year_fraction(conv, a, b, c)


def test_parse_aliases_and_unknown():
    assert parse_day_count("act/365") is DC.ACT_365F
    assert parse_day_count("Actual/Actual SEBI".replace(" ", "-")) is DC.ACT_ACT_SEBI
    assert parse_day_count("30/360") is DC.THIRTY_360
    with pytest.raises(ValueError, match="unknown day-count"):
        parse_day_count("ACT/999")
