import datetime as dt

import numpy as np
import pytest

from bondengine import TermSheet, ZeroCurve, dirty_from_curve, dirty_price, z_spread
from conftest import packed

D = dt.date
SETTLE = D(2026, 12, 7)


def act365_bond(freq=2):
    return TermSheet("C", D(2024, 6, 15), D(2034, 6, 15), 0.0725, freq, "ACT/365F")


def test_flat_curve_reproduces_yield_pricing():
    """A flat curve compounded like the bond, timed ACT/365F, is the yield itself."""
    p = packed(act365_bond(), SETTLE)
    curve = ZeroCurve(SETTLE, (1.0, 30.0), (0.068, 0.068), compounding_frequency=2)
    assert dirty_from_curve(p, curve)[0] == pytest.approx(dirty_price(p, 0.068)[0], abs=1e-11)


def test_z_spread_round_trip_and_zero_at_curve_price():
    p = packed(act365_bond(4), SETTLE)
    curve = ZeroCurve(SETTLE, (0.5, 1, 2, 5, 10, 30), (0.055, 0.056, 0.058, 0.062, 0.065, 0.07))
    for s in (-0.01, 0.0, 0.0125, 0.08):
        clean = dirty_from_curve(p, curve, s) - p.accrued
        res = z_spread(p, curve, clean)
        assert res.converged.all()
        assert res.x[0] == pytest.approx(s, abs=1e-11)


def test_continuous_compounding_curve():
    p = packed(act365_bond(), SETTLE)
    curve = ZeroCurve(SETTLE, (1.0, 2.0), (0.05, 0.06), compounding_frequency=0)
    t = p.times
    r = np.interp(t, (1.0, 2.0), (0.05, 0.06))
    assert dirty_from_curve(p, curve)[0] == pytest.approx(float(np.sum(p.amounts * np.exp(-r * t))), rel=1e-14)


def test_flat_extrapolation():
    curve = ZeroCurve(SETTLE, (1.0, 10.0), (0.05, 0.07))
    assert np.array_equal(curve.rate(np.array([0.1, 50.0])), np.array([0.05, 0.07]))


@pytest.mark.parametrize(
    "tenors,rates,freq",
    [((), (), 2), ((1.0, 1.0), (0.05, 0.05), 2), ((2.0, 1.0), (0.05, 0.05), 2), ((1.0,), (float("nan"),), 2),
     ((1.0,), (0.05,), 3), ((-1.0,), (0.05,), 2), ((1.0,), (-3.0,), 2)],
)
def test_curve_validation(tenors, rates, freq):
    with pytest.raises(ValueError):
        ZeroCurve(SETTLE, tenors, rates, freq)
