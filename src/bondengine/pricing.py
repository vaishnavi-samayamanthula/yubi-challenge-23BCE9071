"""Vectorised pricing kernel: price <-> yield and price sensitivities.

Model
-----
For a bond with compounding frequency f and future flows CF_k paid at
compounding-period exponent E_k (E_k = f * sum of day-count year fractions
of the segments settlement -> pay_1 -> ... -> pay_k), the dirty price at
yield y is

    P(y) = sum_k CF_k * (1 + y/f) ** (-E_k)

For regular ACT/ACT-ICMA periods E_k = w + k - 1 (the street convention,
w = fraction of the current period still to run). The same construction is
what QuantLib's BondFunctions use, which the parity tests rely on.

All bonds in a batch are stored as one flat ("ragged") array of flows plus an
owner index, so work is proportional to the number of real cash flows, not
N x (longest bond). Per-bond sums use ``np.bincount``, which accumulates
sequentially in flow order: a bond's result is bit-for-bit independent of
which other bonds share its batch.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .bond import BondFlows

BP = 1e-4


@dataclass(frozen=True)
class Packed:
    amounts: np.ndarray  # (M,) cash flow per 100 face
    exponents: np.ndarray  # (M,) compounding periods from settlement
    times: np.ndarray  # (M,) ACT/365F years from settlement
    owner: np.ndarray  # (M,) index of the bond each flow belongs to
    freq: np.ndarray  # (N,) compounding frequency
    accrued: np.ndarray  # (N,) accrued interest per 100 face
    total: np.ndarray  # (N,) undiscounted sum of remaining flows
    life: np.ndarray  # (N,) periods to the final flow

    def __len__(self) -> int:
        return self.freq.shape[0]

    def take(self, idx: np.ndarray) -> "Packed":
        """Sub-batch of bonds ``idx`` (unique), renumbered 0..len(idx)-1."""
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == len(self) and np.array_equal(idx, np.arange(len(self))):
            return self
        new_pos = np.full(len(self), -1, dtype=np.int64)
        new_pos[idx] = np.arange(idx.size)
        mapped = new_pos[self.owner]
        keep = mapped >= 0
        return Packed(
            self.amounts[keep], self.exponents[keep], self.times[keep], mapped[keep],
            self.freq[idx], self.accrued[idx], self.total[idx], self.life[idx],
        )

    def per_bond_sum(self, values: np.ndarray) -> np.ndarray:
        return np.bincount(self.owner, weights=values, minlength=len(self))


def pack(flows: Sequence[BondFlows]) -> Packed:
    n = len(flows)
    counts = np.fromiter((len(fl.amounts) for fl in flows), dtype=np.int64, count=n)
    if n:
        amounts = np.concatenate([fl.amounts for fl in flows])
        exponents = np.concatenate([fl.exponents for fl in flows])
        times = np.concatenate([fl.times for fl in flows])
    else:
        amounts = exponents = times = np.zeros(0)
    owner = np.repeat(np.arange(n, dtype=np.int64), counts)
    freq = np.fromiter((fl.frequency for fl in flows), dtype=np.float64, count=n)
    accrued = np.fromiter((fl.accrued for fl in flows), dtype=np.float64, count=n)
    total = np.bincount(owner, weights=amounts, minlength=n)
    life = np.fromiter((fl.exponents[-1] for fl in flows), dtype=np.float64, count=n)
    return Packed(amounts, exponents, times, owner, freq, accrued, total, life)


def _base(p: Packed, y) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (len(p),):
        y = np.broadcast_to(y, (len(p),))
    if not np.all(np.isfinite(y)):
        raise ValueError("yields must be finite")
    base = 1.0 + y / p.freq
    if np.any(base <= 0.0):
        raise ValueError("yield must be greater than -frequency (1 + y/f must be positive)")
    return base


def dirty_price(p: Packed, y) -> np.ndarray:
    base = _base(p, y)
    return p.per_bond_sum(p.amounts * np.power(base[p.owner], -p.exponents))


def _price_and_slope(p: Packed, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P(y) and dP/dy, sharing the discount factors."""
    base = 1.0 + y / p.freq
    pv = p.amounts * np.power(base[p.owner], -p.exponents)
    price = p.per_bond_sum(pv)
    weighted = p.per_bond_sum(pv * p.exponents)
    return price, -weighted / (p.freq * base)


@dataclass(frozen=True)
class PriceResult:
    clean: np.ndarray
    dirty: np.ndarray
    accrued: np.ndarray


def price_from_yield(p: Packed, y) -> PriceResult:
    dirty = dirty_price(p, y)
    return PriceResult(dirty - p.accrued, dirty, p.accrued.copy())


@dataclass(frozen=True)
class Risk:
    macaulay: np.ndarray  # years
    modified: np.ndarray  # -1/P dP/dy
    convexity: np.ndarray  # 1/P d2P/dy2
    dv01: np.ndarray  # price change per 1bp fall in yield, per 100 face
    elasticity: np.ndarray  # (dP/P) / (dy/y) = -modified * y


def risk_measures(p: Packed, y) -> Risk:
    base = _base(p, y)
    y = np.broadcast_to(np.asarray(y, dtype=np.float64), (len(p),))
    f = p.freq
    e = p.exponents
    pv = p.amounts * np.power(base[p.owner], -e)
    price = p.per_bond_sum(pv)
    s1 = p.per_bond_sum(pv * e)
    s2 = p.per_bond_sum(pv * e * (e + 1.0))
    macaulay = s1 / (f * price)
    modified = macaulay / base
    convexity = s2 / (f * f * base * base * price)
    return Risk(macaulay, modified, convexity, modified * price * BP, -modified * y)


# --------------------------------------------------------------------------- solver

ValueAndSlope = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class SolveResult:
    x: np.ndarray
    iterations: np.ndarray
    converged: np.ndarray


def solve_decreasing(
    value_and_slope: ValueAndSlope,
    target: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    x0: np.ndarray,
    *,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> SolveResult:
    """Safeguarded Newton (in log space) for a strictly decreasing positive function, vectorised.

    Each element keeps a bracket [lo, hi] with value(lo) > target > value(hi).
    A Newton step that is non-finite or leaves the bracket is replaced by
    bisection, so the method converges whenever a root is bracketed.
    ``value_and_slope(idx, x)`` evaluates only the still-active elements.
    """
    n = len(target)
    x = np.clip(np.asarray(x0, dtype=np.float64).copy(), lo, hi)
    lo, hi = lo.astype(np.float64).copy(), hi.astype(np.float64).copy()
    iterations = np.zeros(n, dtype=np.int64)
    converged = np.zeros(n, dtype=bool)
    active = np.arange(n)
    for _ in range(max_iter):
        if active.size == 0:
            break
        xa = x[active]
        with np.errstate(over="ignore", invalid="ignore"):
            val, slope = value_and_slope(active, xa)
        g = val - target[active]
        lo[active] = np.where(g > 0, xa, lo[active])
        hi[active] = np.where(g < 0, xa, hi[active])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            # Newton on log(value): bond prices are close to exponential in the
            # rate, so log-price is nearly linear and Newton converges from far
            # away. Plain Newton on price crawled for 100+ iterations on long
            # monthly zero-coupon bonds started at a high guess.
            step = (np.log(val) - np.log(target[active])) / (slope / val)
        newton = xa - step
        la, ha = lo[active], hi[active]
        scale = tol * (1.0 + np.abs(xa))
        # Converged when the Newton correction itself is negligible. Testing this
        # before the bracket rule matters: a sub-ulp step can land exactly on a
        # bracket edge, and treating that as "outside" bounced the iterate to the
        # bisection midpoint forever (found by the Hypothesis suite).
        small = np.isfinite(step) & (np.abs(step) <= scale)
        bad = ~np.isfinite(newton) | (newton < la) | (newton > ha)
        x_new = np.where(bad, 0.5 * (la + ha), newton)
        x_new = np.where(small, np.clip(newton, la, ha), x_new)
        done = (g == 0) | small | (ha - la <= scale)
        x[active] = np.where(g == 0, xa, x_new)
        iterations[active] += 1
        converged[active[done]] = True
        active = active[~done]
    return SolveResult(x, iterations, converged)


def yield_from_price(p: Packed, clean, *, tol: float = 1e-12, max_iter: int = 100) -> SolveResult:
    """Yield to maturity from clean price (per 100 face).

    Raises ValueError for prices no real yield can produce. The bracket is
    (-0.99 f, hi] where hi is widened until P(hi) is below the target.
    """
    clean = np.broadcast_to(np.asarray(clean, dtype=np.float64), (len(p),))
    if not np.all(np.isfinite(clean)):
        raise ValueError("prices must be finite")
    if np.any(clean <= 0.0):
        raise ValueError("clean price must be positive")
    target = clean + p.accrued
    lo = -0.99 * p.freq
    hi = np.ones(len(p))
    for _ in range(12):  # widen to at most 4**12 = 1.7e7 (i.e. 1.7 billion %)
        too_low = dirty_price(p, hi) > target
        if not np.any(too_low):
            break
        hi = np.where(too_low, hi * 4.0, hi)
    else:
        raise ValueError("price too low: implied yield exceeds the solver range")
    with np.errstate(over="ignore"):
        if np.any(dirty_price(p, lo) < target):
            raise ValueError("price too high: implied yield is below -99% of the compounding frequency")

    def value_and_slope(idx: np.ndarray, x: np.ndarray):
        return _price_and_slope(p.take(idx), x)

    # Initial guess: current-yield approximation, clipped into the bracket.
    life_years = np.maximum(p.life / p.freq, 1e-6)
    x0 = np.clip((p.total / target - 1.0) / life_years, lo + 1e-9, hi - 1e-9)
    return solve_decreasing(value_and_slope, target, lo, hi, x0, tol=tol, max_iter=max_iter)
