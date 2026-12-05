import datetime as dt
import math

import numpy as np
import pytest

from bondengine import TermSheet, build_flows, dirty_price, pack, price_from_yield, risk_measures, yield_from_price
from conftest import bond, packed

D = dt.date


def annuity_price(coupon_per_period, y_per_period, n, face=100.0):
    return coupon_per_period * (1 - (1 + y_per_period) ** -n) / y_per_period + face * (1 + y_per_period) ** -n


# ------------------------------------------------------------------- closed forms
def test_textbook_20y_9pct_at_12pct():
    # Fabozzi: 20-year 9% semi-annual bond yielding 12% -> 77.4306 per 100.
    t = bond(issue_date=D(2020, 1, 15), maturity_date=D(2040, 1, 15), coupon_rate=0.09)
    p = packed(t, D(2020, 1, 15))
    clean = price_from_yield(p, 0.12).clean[0]
    assert clean == pytest.approx(annuity_price(4.5, 0.06, 40), abs=1e-10)
    assert round(clean, 4) == 77.4306


@pytest.mark.parametrize("dc", ["ACT/ACT-ICMA", "30/360", "30E/360"])
def test_par_bond_prices_at_par_on_coupon_dates(dc):
    t = bond(coupon_rate=0.0725, day_count=dc)
    for settle in (D(2020, 1, 15), D(2024, 7, 15), D(2029, 7, 15)):
        assert price_from_yield(packed(t, settle), 0.0725).clean[0] == pytest.approx(100.0, abs=1e-11)


def test_zero_coupon_closed_form():
    t = TermSheet("Z", D(2021, 6, 30), D(2031, 6, 30), 0.0, 0, "ACT/365F")
    settle = D(2026, 12, 7)
    y = 0.0625
    expected = 100.0 / (1 + y) ** ((D(2031, 6, 30) - settle).days / 365)
    assert price_from_yield(packed(t, settle), y).dirty[0] == pytest.approx(expected, rel=1e-14)
    r = risk_measures(packed(t, settle), y)
    assert r.macaulay[0] == pytest.approx((D(2031, 6, 30) - settle).days / 365, rel=1e-14)


# ------------------------------------------------------------------- accrued interest
def test_accrued_zero_on_coupon_date_and_linear_inside_period(plain_bond):
    assert build_flows(plain_bond, D(2025, 7, 15)).accrued == 0.0
    a1 = build_flows(plain_bond, D(2025, 8, 15)).accrued
    a2 = build_flows(plain_bond, D(2025, 9, 15)).accrued
    days_in_period = (D(2026, 1, 15) - D(2025, 7, 15)).days
    assert a1 == pytest.approx(4.0 * 31 / days_in_period, abs=1e-13)
    assert a2 == pytest.approx(4.0 * 62 / days_in_period, abs=1e-13)


def test_coupon_paid_on_settlement_date_belongs_to_seller(plain_bond):
    fl = build_flows(plain_bond, D(2025, 7, 15))
    assert fl.payment_dates[0] == D(2026, 1, 15)


def test_sebi_accrued_in_currency():
    t = TermSheet("S", D(2024, 3, 15), D(2029, 3, 15), 0.0895, 1, "ACT/ACT-SEBI", face_value=100_000)
    fl = build_flows(t, D(2026, 12, 7))
    assert fl.accrued_amount == pytest.approx(100_000 * 0.0895 * 267 / 365, abs=1e-8)


def test_dirty_equals_clean_plus_accrued(plain_bond):
    r = price_from_yield(packed(plain_bond, D(2026, 3, 3)), 0.071)
    assert r.dirty[0] == pytest.approx(r.clean[0] + r.accrued[0], abs=1e-12)


# ------------------------------------------------------------------- price / yield shape
def test_price_strictly_decreasing_and_convex_in_yield(plain_bond):
    p = packed(plain_bond, D(2026, 3, 3))
    ys = np.linspace(-0.05, 0.40, 400)
    prices = np.array([dirty_price(p, y)[0] for y in ys])
    assert np.all(np.diff(prices) < 0)
    assert np.all(np.diff(prices, 2) > 0)


def test_negative_yield_prices_above_undiscounted_flows(plain_bond):
    p = packed(plain_bond, D(2026, 3, 3))
    assert dirty_price(p, -0.005)[0] > p.amounts.sum()
    assert dirty_price(p, 0.0)[0] == pytest.approx(p.amounts.sum(), abs=1e-12)


@pytest.mark.parametrize("y", [-0.02, 0.0, 0.0001, 0.07, 0.35, 2.5])
def test_round_trip(plain_bond, y):
    p = packed(plain_bond, D(2026, 3, 3))
    clean = price_from_yield(p, y).clean
    res = yield_from_price(p, clean)
    assert res.converged.all()
    assert res.x[0] == pytest.approx(y, abs=1e-11)


def test_solver_extreme_but_valid_prices(plain_bond):
    p = packed(plain_bond, D(2026, 3, 3))
    for clean in (0.5, 1.0, 250.0, 180.0):
        res = yield_from_price(p, [clean])
        assert res.converged[0]
        assert dirty_price(p, res.x)[0] == pytest.approx(clean + p.accrued[0], rel=1e-11)


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf"), 1e30])
def test_solver_rejects_impossible_prices(plain_bond, bad):
    with pytest.raises(ValueError):
        yield_from_price(packed(plain_bond, D(2026, 3, 3)), [bad])


def test_yield_must_exceed_minus_frequency(plain_bond):
    with pytest.raises(ValueError):
        dirty_price(packed(plain_bond, D(2026, 3, 3)), -2.0)


# ------------------------------------------------------------------- lifecycle edges
def test_settlement_limits(plain_bond):
    with pytest.raises(ValueError, match="before issue"):
        build_flows(plain_bond, D(2019, 12, 31))
    with pytest.raises(ValueError, match="matured"):
        build_flows(plain_bond, D(2030, 1, 15))
    assert len(build_flows(plain_bond, D(2030, 1, 14)).amounts) == 1  # last day: only final flow


def test_settlement_on_feb_29():
    t = bond(issue_date=D(2023, 8, 29), maturity_date=D(2033, 2, 28), day_count="ACT/ACT-ISDA", eom=False)
    r = price_from_yield(packed(t, D(2024, 2, 29)), 0.06)
    assert math.isfinite(r.clean[0]) and r.accrued[0] > 0


def test_century_bond_and_monthly_fifty_year():
    long_bond = bond(issue_date=D(2025, 6, 15), maturity_date=D(2125, 6, 15), coupon_rate=0.05)
    monthly = bond(issue_date=D(2025, 6, 30), maturity_date=D(2075, 6, 30), coupon_rate=0.06, frequency=12, eom=True)
    for t in (long_bond, monthly):
        p = packed(t, D(2026, 12, 7))
        clean = price_from_yield(p, 0.065).clean
        assert yield_from_price(p, clean).x[0] == pytest.approx(0.065, abs=1e-11)


@pytest.mark.parametrize(
    "overrides,match",
    [
        (dict(coupon_rate=-0.01), "coupon_rate"),
        (dict(coupon_rate=float("nan")), "coupon_rate"),
        (dict(frequency=3), "frequency"),
        (dict(frequency=2.0), "frequency"),
        (dict(frequency=0), "zero-coupon"),
        (dict(face_value=0), "face_value"),
        (dict(maturity_date=D(2019, 1, 1)), "maturity"),
        (dict(issue_date=dt.datetime(2020, 1, 15, 9, 30)), "date"),
        (dict(settlement_days=-1), "settlement_days"),
        (dict(bond_id=""), "bond_id"),
    ],
)
def test_term_sheet_validation(overrides, match):
    with pytest.raises(ValueError, match=match):
        bond(**overrides)


# ------------------------------------------------------------------- risk measures
@pytest.mark.parametrize("dc,freq", [("ACT/ACT-ICMA", 2), ("30/360", 4), ("ACT/365F", 12), ("ACT/ACT-SEBI", 1)])
def test_analytic_risk_matches_finite_differences(dc, freq):
    t = bond(day_count=dc, frequency=freq, coupon_rate=0.0675)
    p = packed(t, D(2026, 3, 3))
    y, h = 0.071, 1e-5
    up, mid, down = (dirty_price(p, y + h)[0], dirty_price(p, y)[0], dirty_price(p, y - h)[0])
    r = risk_measures(p, y)
    assert r.modified[0] == pytest.approx(-(up - down) / (2 * h * mid), rel=1e-8)
    assert r.convexity[0] == pytest.approx((up - 2 * mid + down) / (h * h * mid), rel=1e-4)
    assert r.dv01[0] == pytest.approx(dirty_price(p, y - 5e-5)[0] - dirty_price(p, y + 5e-5)[0], rel=1e-6)
    assert r.elasticity[0] == pytest.approx(-r.modified[0] * y, rel=1e-15)


def test_duration_bounds(plain_bond):
    p = packed(plain_bond, D(2026, 3, 3))
    r = risk_measures(p, 0.07)
    life = p.exponents.max() / p.freq[0]
    assert 0 < r.macaulay[0] < life
    assert r.convexity[0] > 0
