"""Synthetic workload generator and benchmarks.

Bonds are drawn from a seeded RNG across every convention, frequency, stub
shape and maturity bucket, so the benchmark exercises the general code path
rather than a tuned sample.
"""
from __future__ import annotations

import datetime as dt
import os
import platform
import statistics
import time

import numpy as np

from .bond import TermSheet, build_flows, clear_caches
from .dates import WEEKENDS_ONLY, BusinessDayConvention
from .daycount import DayCountConvention
from .pricing import dirty_price, pack, price_from_yield, risk_measures, yield_from_price

DAY_COUNTS = list(DayCountConvention)
FREQUENCIES = [1, 2, 4, 12, 0]


def random_bonds(n: int, trade_date: dt.date, seed: int = 7) -> list[TermSheet]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        freq = int(rng.choice(FREQUENCIES, p=[0.25, 0.45, 0.15, 0.05, 0.10]))
        issue = trade_date - dt.timedelta(days=int(rng.integers(0, 3650)))
        maturity = trade_date + dt.timedelta(days=int(rng.integers(30, 30 * 365)))
        out.append(
            TermSheet(
                bond_id=f"SYN{i:07d}",
                issue_date=issue,
                maturity_date=maturity,
                coupon_rate=0.0 if freq == 0 else round(float(rng.uniform(0.0, 0.15)), 4),
                frequency=freq,
                day_count=DAY_COUNTS[int(rng.integers(len(DAY_COUNTS)))],
                face_value=float(rng.choice([100.0, 1000.0, 100000.0])),
                eom=bool(rng.random() < 0.3),
                calendar=WEEKENDS_ONLY,
                payment_convention=BusinessDayConvention.FOLLOWING,
                maturity_convention=BusinessDayConvention.FOLLOWING,
                settlement_days=1,
            )
        )
    return out


def _timed(fn, repeats: int) -> tuple[float, object]:
    times, result = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), result


def run_benchmark(n: int = 100_000, seed: int = 7, repeats: int = 3, latency_samples: int = 2000) -> dict:
    trade = dt.date(2026, 12, 4)
    terms = random_bonds(n, trade, seed)
    settlements = [t.settlement_date(trade) for t in terms]

    clear_caches()
    t0 = time.perf_counter()
    flows = [build_flows(t, s) for t, s in zip(terms, settlements)]
    build_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    packed = pack(flows)
    pack_s = time.perf_counter() - t0
    total_flows = int(sum(len(f.amounts) for f in flows))

    rng = np.random.default_rng(seed + 1)
    yields = rng.uniform(-0.01, 0.20, size=n)
    price_s, priced = _timed(lambda: price_from_yield(packed, yields), repeats)
    solve_s, solved = _timed(lambda: yield_from_price(packed, priced.clean), repeats)
    risk_s, _ = _timed(lambda: risk_measures(packed, yields), repeats)

    roundtrip_yield_err = float(np.max(np.abs(solved.x - yields)))
    roundtrip_price_err = float(np.max(np.abs(dirty_price(packed, solved.x) - priced.dirty)))

    # Single-bond end-to-end latency (warm cache): flows lookup + pack + price + risk.
    lat = []
    idx = np.random.default_rng(seed + 2).integers(0, n, size=latency_samples)
    for j in idx:
        t = time.perf_counter_ns()
        p1 = pack([build_flows(terms[j], settlements[j])])
        price_from_yield(p1, yields[j : j + 1])
        risk_measures(p1, yields[j : j + 1])
        lat.append((time.perf_counter_ns() - t) / 1e3)
    lat_arr = np.array(lat)

    return {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
            "system": platform.system(),
            "cpu_count": os.cpu_count(),
            "threads_used": 1,
        },
        "workload": {
            "bonds": n,
            "seed": seed,
            "cash_flows": total_flows,
            "max_flows_per_bond": int(max(len(f.amounts) for f in flows)),
            "yield_range": [-0.01, 0.20],
            "repeats_median_of": repeats,
        },
        "throughput": {
            "schedule_and_flows_build_s": round(build_s, 4),
            "pack_s": round(pack_s, 4),
            "price_from_yield_s": round(price_s, 4),
            "price_from_yield_bonds_per_s": round(n / price_s),
            "yield_from_price_s": round(solve_s, 4),
            "yield_from_price_bonds_per_s": round(n / solve_s),
            "risk_measures_s": round(risk_s, 4),
            "risk_bonds_per_s": round(n / risk_s),
        },
        "solver": {
            "converged_fraction": float(np.mean(solved.converged)),
            "iterations_mean": round(float(np.mean(solved.iterations)), 2),
            "iterations_max": int(np.max(solved.iterations)),
            "max_abs_yield_roundtrip_error": roundtrip_yield_err,
            "max_abs_price_roundtrip_error": roundtrip_price_err,
        },
        "single_bond_latency_us_warm": {
            "samples": latency_samples,
            "p50": round(float(np.percentile(lat_arr, 50)), 1),
            "p95": round(float(np.percentile(lat_arr, 95)), 1),
            "p99": round(float(np.percentile(lat_arr, 99)), 1),
        },
    }
