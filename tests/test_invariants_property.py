"""Property-based invariants over randomly generated term sheets (Hypothesis).

These are the system guarantees: they must hold for *any* valid bond, which
is what rules out hard-coded or over-fitted logic.
"""
import datetime as dt

import numpy as np
from hypothesis import assume, given
from hypothesis import strategies as st

from bondengine import TermSheet, build_flows, dirty_price, pack, price_from_yield, risk_measures, yield_from_price
from bondengine.daycount import DayCountConvention
from bondengine.dates import BusinessDayConvention, HolidayCalendar

D = dt.date
CALENDAR = HolidayCalendar.build("prop", holidays=[D(y, m, d) for y in range(2015, 2080) for m, d in ((1, 26), (8, 15), (12, 25))])


@st.composite
def bonds_with_settlement(draw):
    freq = draw(st.sampled_from([0, 1, 2, 4, 12]))
    issue = draw(st.dates(D(2015, 1, 1), D(2030, 12, 31)))
    tenor_days = draw(st.integers(40, 40 * 365))
    maturity = issue + dt.timedelta(days=tenor_days)
    term = TermSheet(
        bond_id="P",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=0.0 if freq == 0 else draw(st.floats(0.0, 0.25, allow_nan=False)),
        frequency=freq,
        day_count=draw(st.sampled_from(list(DayCountConvention))),
        eom=draw(st.booleans()),
        calendar=draw(st.sampled_from([HolidayCalendar(), CALENDAR])),
        payment_convention=draw(st.sampled_from(list(BusinessDayConvention))),
        maturity_convention=draw(st.sampled_from(list(BusinessDayConvention))),
    )
    settle = issue + dt.timedelta(days=draw(st.integers(0, tenor_days - 1)))
    try:
        flows = build_flows(term, settle)
    except ValueError:
        assume(False)
    y = draw(st.floats(-0.03, 0.40, allow_nan=False))
    return term, flows, y


@given(bonds_with_settlement())
def test_price_yield_round_trip(case):
    _, fl, y = case
    p = pack([fl])
    clean = price_from_yield(p, y).clean
    res = yield_from_price(p, clean)
    assert res.converged.all()
    assert abs(res.x[0] - y) < 1e-9
    assert abs(dirty_price(p, res.x)[0] - (clean[0] + fl.accrued)) < 1e-9


@given(bonds_with_settlement())
def test_monotone_and_convex(case):
    _, fl, y = case
    p = pack([fl])
    h = 1e-4
    lo, mid, hi = (dirty_price(p, y - h)[0], dirty_price(p, y)[0], dirty_price(p, y + h)[0])
    assert lo > mid > hi
    r = risk_measures(p, y)
    assert r.convexity[0] > 0
    assert r.modified[0] > 0


@given(bonds_with_settlement())
def test_cash_is_conserved(case):
    """At zero yield the dirty price is exactly the sum of remaining flows, and
    the redemption is paid exactly once, on the final payment date."""
    term, fl, _ = case
    p = pack([fl])
    assert abs(dirty_price(p, 0.0)[0] - fl.amounts.sum()) < 1e-10
    assert fl.amounts[-1] >= term.redemption_pct
    assert np.all(fl.amounts[:-1] < term.redemption_pct)


@given(bonds_with_settlement())
def test_accrued_bounds_and_identity(case):
    term, fl, y = case
    r = price_from_yield(pack([fl]), y)
    assert abs(r.dirty[0] - (r.clean[0] + r.accrued[0])) <= 1e-12  # identity up to one rounding
    assert fl.accrued >= 0.0
    if term.coupon_rate == 0.0:
        assert fl.accrued == 0.0
    else:
        # at most one coupon period (+ a few holiday days) of interest; ACT/360 periods run long
        assert fl.accrued <= 100 * term.coupon_rate * (1.0 / term.compounding_frequency) * 1.1 + 1e-12


@given(bonds_with_settlement())
def test_time_structure(case):
    _, fl, _ = case
    assert all(a < b for a, b in zip(fl.payment_dates[:-1], fl.payment_dates[1:]))  # strictly ordered
    assert fl.payment_dates[0] > fl.settlement  # nothing already paid is priced
    assert np.all(fl.exponents > 0) and np.all(np.diff(fl.exponents) >= 0)


@given(bonds_with_settlement())
def test_duration_bounded_by_life(case):
    _, fl, y = case
    p = pack([fl])
    r = risk_measures(p, y)
    life = fl.exponents[-1] / fl.frequency
    assert 0 < r.macaulay[0] <= life * (1 + 1e-12)


@given(st.lists(bonds_with_settlement(), min_size=2, max_size=12), st.randoms(use_true_random=False))
def test_batch_result_independent_of_batch_composition(cases, rnd):
    flows = [c[1] for c in cases]
    ys = np.array([c[2] for c in cases])
    together = price_from_yield(pack(flows), ys).dirty
    alone = np.array([price_from_yield(pack([f]), [y]).dirty[0] for f, y in zip(flows, ys)])
    order = list(range(len(flows)))
    rnd.shuffle(order)
    shuffled = price_from_yield(pack([flows[i] for i in order]), ys[order]).dirty
    np.testing.assert_array_max_ulp(together, alone, maxulp=4)
    np.testing.assert_array_max_ulp(together[order], shuffled, maxulp=4)
    assert np.array_equal(together, price_from_yield(pack(flows), ys).dirty)  # bit-identical rerun
