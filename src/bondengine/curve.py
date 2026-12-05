"""Market-data driven pricing: zero curve discounting and Z-spread.

The curve is a set of (tenor in years, zero rate) pillars. Rates are linearly
interpolated and held flat beyond the first and last pillar. Time to each
payment is ACT/365F from settlement. A Z-spread s is the constant added to
every zero rate so that the discounted flows reproduce the market dirty
price.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .dates import Date
from .pricing import Packed, SolveResult, solve_decreasing


@dataclass(frozen=True)
class ZeroCurve:
    reference_date: Date
    tenors: tuple[float, ...]
    zero_rates: tuple[float, ...]
    compounding_frequency: int = 2  # 0 = continuous

    def __post_init__(self) -> None:
        object.__setattr__(self, "tenors", tuple(float(t) for t in self.tenors))
        object.__setattr__(self, "zero_rates", tuple(float(r) for r in self.zero_rates))
        if len(self.tenors) == 0 or len(self.tenors) != len(self.zero_rates):
            raise ValueError("curve needs matching, non-empty tenors and zero_rates")
        if any(not math.isfinite(v) for v in self.tenors + self.zero_rates):
            raise ValueError("curve values must be finite")
        if any(t <= 0 for t in self.tenors) or any(b <= a for a, b in zip(self.tenors, self.tenors[1:])):
            raise ValueError("curve tenors must be positive and strictly increasing")
        if self.compounding_frequency not in (0, 1, 2, 4, 12):
            raise ValueError("compounding_frequency must be 0 (continuous), 1, 2, 4 or 12")
        if self.compounding_frequency and min(self.zero_rates) <= -self.compounding_frequency:
            raise ValueError("zero rates must exceed -compounding_frequency")

    def rate(self, t: np.ndarray) -> np.ndarray:
        return np.interp(t, self.tenors, self.zero_rates)

    def discount(self, t: np.ndarray, spread=0.0) -> np.ndarray:
        r = self.rate(t) + spread
        f = self.compounding_frequency
        if f == 0:
            return np.exp(-r * t)
        return np.power(1.0 + r / f, -f * t)


def _value_and_slope(p: Packed, curve: ZeroCurve, spread: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = curve.compounding_frequency
    t = p.times
    r = curve.rate(t) + spread[p.owner]
    if f == 0:
        df = np.exp(-r * t)
        ddf = -t * df
    else:
        df = np.power(1.0 + r / f, -f * t)
        ddf = -t * df / (1.0 + r / f)
    return p.per_bond_sum(p.amounts * df), p.per_bond_sum(p.amounts * ddf)


def dirty_from_curve(p: Packed, curve: ZeroCurve, spread=0.0) -> np.ndarray:
    spread = np.broadcast_to(np.asarray(spread, dtype=np.float64), (len(p),))
    return _value_and_slope(p, curve, spread)[0]


def z_spread(p: Packed, curve: ZeroCurve, clean, *, tol: float = 1e-12, max_iter: int = 100) -> SolveResult:
    clean = np.broadcast_to(np.asarray(clean, dtype=np.float64), (len(p),))
    target = clean + p.accrued
    if not np.all(np.isfinite(target)) or np.any(target <= 0):
        raise ValueError("dirty price must be positive and finite")
    f = curve.compounding_frequency
    floor = -0.99 * f - min(curve.zero_rates) if f else -1.0
    lo = np.full(len(p), floor)
    hi = np.full(len(p), 1.0)
    for _ in range(12):
        too_low = dirty_from_curve(p, curve, hi) > target
        if not np.any(too_low):
            break
        hi = np.where(too_low, hi * 4.0, hi)
    else:
        raise ValueError("price too low for any Z-spread in range")
    with np.errstate(over="ignore"):
        if np.any(dirty_from_curve(p, curve, lo) < target):
            raise ValueError("price too high for any Z-spread in range")

    def value_and_slope(idx: np.ndarray, s: np.ndarray):
        return _value_and_slope(p.take(idx), curve, s)

    return solve_decreasing(value_and_slope, target, lo, hi, np.zeros(len(p)), tol=tol, max_iter=max_iter)
