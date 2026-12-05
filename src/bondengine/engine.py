"""Portfolio valuation: term sheets + market data -> one result row per bond.

Each bond is quoted by clean price or by yield (or by nothing, in which case
it is priced off the curve). Bad inputs never abort the batch: the bond is
returned with status ``rejected`` and the reason, and every other bond is
priced normally.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .bond import BondFlows, TermSheet, build_flows
from .curve import ZeroCurve, dirty_from_curve, z_spread
from .dates import Date
from .pricing import pack, price_from_yield, risk_measures, yield_from_price


@dataclass(frozen=True)
class Quote:
    bond_id: str
    clean_price: float | None = None
    ytm: float | None = None

    def __post_init__(self) -> None:
        if self.clean_price is not None and self.ytm is not None:
            raise ValueError(f"{self.bond_id}: quote either clean_price or ytm, not both")
        for name in ("clean_price", "ytm"):
            v = getattr(self, name)
            if v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)):
                raise ValueError(f"{self.bond_id}: {name} must be a finite number")
        if self.clean_price is not None and self.clean_price <= 0:
            raise ValueError(f"{self.bond_id}: clean_price must be positive")


COLUMNS = (
    "bond_id", "status", "error", "settlement", "quote_source", "clean", "dirty", "accrued",
    "accrued_amount", "ytm", "macaulay", "modified", "convexity", "dv01", "elasticity",
    "curve_clean", "z_spread_bp", "next_payment", "flows",
)


def _row(bond_id: str, **values) -> dict:
    row = dict.fromkeys(COLUMNS)
    row.update(bond_id=bond_id, **values)
    return row


def rejected_row(bond_id: str, error: str) -> dict:
    return _row(bond_id, status="rejected", error=error)


def value_portfolio(
    terms: Sequence[TermSheet],
    trade_date: Date,
    quotes: Iterable[Quote] = (),
    curve: ZeroCurve | None = None,
) -> list[dict]:
    quote_map: dict[str, Quote] = {}
    for q in quotes:
        quote_map[q.bond_id] = q

    rows: list[dict | None] = [None] * len(terms)
    ok_idx: list[int] = []
    flows: list[BondFlows] = []
    seen: set[str] = set()
    for i, term in enumerate(terms):
        try:
            if term.bond_id in seen:
                raise ValueError(f"duplicate bond_id {term.bond_id!r}")
            seen.add(term.bond_id)
            q = quote_map.get(term.bond_id)
            if q is None and curve is None:
                raise ValueError("no quote and no curve: nothing to price from")
            fl = build_flows(term, term.settlement_date(trade_date))
        except ValueError as exc:
            rows[i] = _row(term.bond_id, status="rejected", error=str(exc))
            continue
        ok_idx.append(i)
        flows.append(fl)

    if flows:
        _value_batch(terms, ok_idx, flows, quote_map, curve, rows)
    return [r for r in rows if r is not None]


def _value_batch(terms, ok_idx, flows, quote_map, curve, rows) -> None:
    p = pack(flows)
    n = len(flows)
    clean = np.full(n, np.nan)
    ytm = np.full(n, np.nan)
    source = np.empty(n, dtype=object)
    for j, i in enumerate(ok_idx):
        q = quote_map.get(terms[i].bond_id)
        if q is not None and q.ytm is not None:
            ytm[j], source[j] = q.ytm, "ytm"
        elif q is not None and q.clean_price is not None:
            clean[j], source[j] = q.clean_price, "clean_price"
        else:
            source[j] = "curve"

    curve_clean = np.full(n, np.nan)
    if curve is not None:
        curve_clean = dirty_from_curve(p, curve) - p.accrued
        from_curve = source == "curve"
        clean[from_curve] = curve_clean[from_curve]

    errors = np.empty(n, dtype=object)

    # Yield-quoted bonds -> prices. Validate per bond so one bad yield cannot sink the batch.
    by_yield = np.flatnonzero(source == "ytm")
    for j in by_yield:
        if 1.0 + ytm[j] / p.freq[j] <= 0:
            errors[j] = "yield must be greater than -frequency"
    good = by_yield[[errors[j] is None for j in by_yield]] if by_yield.size else by_yield
    if good.size:
        clean[good] = price_from_yield(p.take(good), ytm[good]).clean

    # Price-quoted (and curve-priced) bonds -> yields.
    need_yield = np.flatnonzero(source != "ytm")
    if need_yield.size:
        _solve_yields(p, need_yield, clean, ytm, errors)

    valid = np.flatnonzero(np.array([e is None for e in errors], dtype=bool))
    risk = risk_measures(p.take(valid), ytm[valid]) if valid.size else None
    zs = np.full(n, np.nan)
    if curve is not None and valid.size:
        try:
            zs[valid] = z_spread(p.take(valid), curve, clean[valid]).x
        except ValueError:
            for j in valid:  # fall back to per-bond to isolate the offender
                try:
                    zs[j] = z_spread(p.take(np.array([j])), curve, clean[j : j + 1]).x[0]
                except ValueError:
                    zs[j] = np.nan

    pos = {j: k for k, j in enumerate(valid)}
    for j, i in enumerate(ok_idx):
        fl = flows[j]
        if errors[j] is not None:
            rows[i] = _row(fl.term.bond_id, status="rejected", error=errors[j], settlement=fl.settlement.isoformat())
            continue
        k = pos[j]
        rows[i] = _row(
            fl.term.bond_id,
            status="ok",
            error="",
            settlement=fl.settlement.isoformat(),
            quote_source=source[j],
            clean=float(clean[j]),
            dirty=float(clean[j] + p.accrued[j]),
            accrued=float(p.accrued[j]),
            accrued_amount=float(fl.accrued_amount),
            ytm=float(ytm[j]),
            macaulay=float(risk.macaulay[k]),
            modified=float(risk.modified[k]),
            convexity=float(risk.convexity[k]),
            dv01=float(risk.dv01[k]),
            elasticity=float(risk.elasticity[k]),
            curve_clean=float(curve_clean[j]) if curve is not None else None,
            z_spread_bp=float(zs[j] * 1e4) if curve is not None and np.isfinite(zs[j]) else None,
            next_payment=fl.payment_dates[0].isoformat(),
            flows=len(fl.amounts),
        )


def _solve_yields(p, idx, clean, ytm, errors) -> None:
    try:
        res = yield_from_price(p.take(idx), clean[idx])
        ytm[idx] = res.x
        for j, ok in zip(idx, res.converged):
            if not ok:
                errors[j] = "yield solver did not converge"
        return
    except ValueError:
        pass
    for j in idx:  # isolate the bond(s) whose price has no yield
        try:
            res = yield_from_price(p.take(np.array([j])), clean[j : j + 1])
            ytm[j] = res.x[0]
            if not res.converged[0]:
                errors[j] = "yield solver did not converge"
        except ValueError as exc:
            errors[j] = str(exc)
