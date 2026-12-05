"""Exact numerical parity against QuantLib, an independent industry library.

QuantLib is a test-only dependency: it is the oracle, never the engine.
Random term sheets are generated from a fixed seed across every convention
both libraries share. Tolerances are ~1e-9 per 100 face.

Two documented divergences are excluded by construction (see SUBMISSION.md §7):
* end-of-month rule with a holiday calendar (QuantLib keys EOM on the last
  *business* day; this engine on the last calendar day, Treasury-style);
* ACT/ACT-ICMA when a payment rolls past a clipped (29-31) schedule date.
"""
import datetime as dt
import random

import pytest

ql = pytest.importorskip("QuantLib")

from bondengine import TermSheet, build_flows, pack, price_from_yield, risk_measures, yield_from_price  # noqa: E402
from bondengine.dates import NULL_CALENDAR, WEEKENDS_ONLY  # noqa: E402

QL_DC = {
    "30/360": ql.Thirty360(ql.Thirty360.BondBasis),
    "30E/360": ql.Thirty360(ql.Thirty360.European),
    "ACT/360": ql.Actual360(),
    "ACT/365F": ql.Actual365Fixed(),
    "ACT/ACT-ISDA": ql.ActualActual(ql.ActualActual.ISDA),
    "ACT/ACT-ICMA": ql.ActualActual(ql.ActualActual.ISMA),
}
QL_FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}


def qd(d: dt.date):
    return ql.Date(d.day, d.month, d.year)


def make_cases(seed: int, n: int, with_calendar: bool):
    rng = random.Random(seed)
    cases = []
    while len(cases) < n:
        dc = rng.choice(list(QL_DC))
        f = rng.choice([1, 2, 4, 12])
        issue = dt.date(2015, 1, 1) + dt.timedelta(days=rng.randint(0, 3000))
        mat = issue + dt.timedelta(days=rng.randint(60, 12000))
        if with_calendar and dc == "ACT/ACT-ICMA" and mat.day > 28:
            mat = mat.replace(day=28)
        eom = (rng.random() < 0.3) and not with_calendar
        cal = WEEKENDS_ONLY if with_calendar else NULL_CALENDAR
        term = TermSheet("Q", issue, mat, round(rng.uniform(0, 0.15), 4), f, dc, eom=eom, calendar=cal)
        settle = cal.adjust(issue + dt.timedelta(days=rng.randint(0, (mat - issue).days - 1)), "following")
        y = rng.uniform(-0.01, 0.20)
        try:
            build_flows(term, settle)
        except ValueError:
            continue
        cases.append((term, settle, y))
    return cases


def quantlib_bond(term: TermSheet, with_calendar: bool):
    cal = ql.WeekendsOnly() if with_calendar else ql.NullCalendar()
    sched = ql.Schedule(qd(term.issue_date), qd(term.maturity_date), ql.Period(QL_FREQ[term.frequency]), cal,
                        ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, term.eom)
    pay_conv = ql.Following if with_calendar else ql.Unadjusted
    return ql.FixedRateBond(0, 100.0, sched, [term.coupon_rate], QL_DC[term.day_count.value], pay_conv, 100.0)


@pytest.mark.parametrize("with_calendar", [False, True], ids=["no-holidays", "weekend-adjusted"])
def test_price_accrued_duration_convexity_parity(with_calendar):
    cases = make_cases(seed=20261205 + with_calendar, n=400, with_calendar=with_calendar)
    flows = [build_flows(t, s) for t, s, _ in cases]
    ys = [y for *_, y in cases]
    p = pack(flows)
    mine = price_from_yield(p, ys)
    risk = risk_measures(p, ys)
    for i, (term, settle, y) in enumerate(cases):
        ql.Settings.instance().evaluationDate = qd(settle)
        b = quantlib_bond(term, with_calendar)
        rate = ql.InterestRate(y, QL_DC[term.day_count.value], ql.Compounded, QL_FREQ[term.frequency])
        ctx = f"{term} settle={settle} y={y}"
        assert mine.clean[i] == pytest.approx(ql.BondFunctions.cleanPrice(b, rate, qd(settle)), abs=1e-9), ctx
        assert mine.accrued[i] == pytest.approx(ql.BondFunctions.accruedAmount(b, qd(settle)), abs=1e-10), ctx
        assert risk.modified[i] == pytest.approx(
            ql.BondFunctions.duration(b, rate, ql.Duration.Modified, qd(settle)), rel=1e-9, abs=1e-9), ctx
        assert risk.macaulay[i] == pytest.approx(
            ql.BondFunctions.duration(b, rate, ql.Duration.Macaulay, qd(settle)), rel=1e-9, abs=1e-9), ctx
        assert risk.convexity[i] == pytest.approx(ql.BondFunctions.convexity(b, rate, qd(settle)), rel=1e-8, abs=1e-8), ctx


def test_yield_parity():
    cases = make_cases(seed=77, n=200, with_calendar=False)
    for term, settle, y in cases:
        ql.Settings.instance().evaluationDate = qd(settle)
        b = quantlib_bond(term, False)
        dc, freq = QL_DC[term.day_count.value], QL_FREQ[term.frequency]
        clean = ql.BondFunctions.cleanPrice(b, ql.InterestRate(y, dc, ql.Compounded, freq), qd(settle))
        ql_yield = ql.BondFunctions.bondYield(b, ql.BondPrice(clean, ql.BondPrice.Clean), dc, ql.Compounded, freq,
                                             qd(settle), 1e-14, 200, y + 0.01)
        mine = yield_from_price(pack([build_flows(term, settle)]), [clean]).x[0]
        assert mine == pytest.approx(ql_yield, abs=1e-9)
