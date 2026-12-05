"""Command line entry point.

    python -m bondengine demo   # price the sample portfolio, then benchmark (default)
    python -m bondengine price --bonds data/bonds.json --market data/market.json --out out
    python -m bondengine bench --n 100000
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .bench import run_benchmark
from .engine import rejected_row, value_portfolio
from .io import load_bonds, load_market, write_csv, write_json

ROOT = Path(__file__).resolve().parents[2]


def _fmt(v, nd: int) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def print_table(rows: list[dict]) -> None:
    head = f"{'bond_id':<22}{'src':<7}{'clean':>11}{'accrued':>10}{'ytm %':>9}{'mod dur':>9}{'convex':>9}{'dv01':>8}{'z bp':>8}  status"
    print(head)
    print("-" * len(head))
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['bond_id']:<22}{'':<7}{'':>11}{'':>10}{'':>9}{'':>9}{'':>9}{'':>8}{'':>8}  REJECTED: {r['error']}")
            continue
        src = {"clean_price": "px", "ytm": "yld", "curve": "crv"}[r["quote_source"]]
        print(
            f"{r['bond_id']:<22}{src:<7}{_fmt(r['clean'], 4):>11}{_fmt(r['accrued'], 4):>10}"
            f"{_fmt(r['ytm'] * 100, 4):>9}{_fmt(r['modified'], 3):>9}{_fmt(r['convexity'], 2):>9}"
            f"{_fmt(r['dv01'], 4):>8}{_fmt(r['z_spread_bp'], 1):>8}  ok"
        )


def cmd_price(bonds: Path, market: Path, out: Path) -> list[dict]:
    terms, rejected = load_bonds(bonds)
    trade_date, quotes, curve, quote_errors = load_market(market)
    priceable = [t for t in terms if t.bond_id not in quote_errors]
    rows = value_portfolio(priceable, trade_date, quotes, curve)
    rows += [rejected_row(t.bond_id, quote_errors[t.bond_id]) for t in terms if t.bond_id in quote_errors]
    all_rows = rows + rejected
    write_csv(all_rows, out / "valuations.csv")
    write_json({"valuation_date": trade_date.isoformat(), "results": all_rows}, out / "valuations.json")
    print(f"Valuation date {trade_date}  |  {sum(r['status'] == 'ok' for r in all_rows)} priced, "
          f"{sum(r['status'] != 'ok' for r in all_rows)} rejected\n")
    print_table(all_rows)
    return all_rows


def cmd_bench(n: int, out: Path) -> dict:
    print(f"\nBenchmark: {n:,} randomly generated bonds (all conventions, seeded)...")
    result = run_benchmark(n=n)
    write_json(result, out / "benchmark.json")
    t, s, lat = result["throughput"], result["solver"], result["single_bond_latency_us_warm"]
    print(f"  schedule + cash-flow build : {t['schedule_and_flows_build_s']:.2f} s ({result['workload']['cash_flows']:,} flows)")
    print(f"  price from yield           : {t['price_from_yield_s'] * 1e3:.1f} ms  -> {t['price_from_yield_bonds_per_s']:,} bonds/s")
    print(f"  yield from price (solver)  : {t['yield_from_price_s'] * 1e3:.1f} ms  -> {t['yield_from_price_bonds_per_s']:,} bonds/s "
          f"(mean {s['iterations_mean']} iters, max {s['iterations_max']}, converged {s['converged_fraction']:.2%})")
    print(f"  duration/convexity/DV01    : {t['risk_measures_s'] * 1e3:.1f} ms  -> {t['risk_bonds_per_s']:,} bonds/s")
    print(f"  round-trip error           : yield {s['max_abs_yield_roundtrip_error']:.2e}, price {s['max_abs_price_roundtrip_error']:.2e}")
    print(f"  single-bond latency (warm) : p50 {lat['p50']} us, p95 {lat['p95']} us, p99 {lat['p99']} us")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bondengine", description="Deterministic bond pricing engine")
    sub = parser.add_subparsers(dest="cmd")
    for name in ("demo", "price"):
        sp = sub.add_parser(name)
        sp.add_argument("--bonds", type=Path, default=ROOT / "data" / "bonds.json")
        sp.add_argument("--market", type=Path, default=ROOT / "data" / "market.json")
        sp.add_argument("--out", type=Path, default=ROOT / "out")
        if name == "demo":
            sp.add_argument("--n", type=int, default=100_000, help="bonds in the benchmark")
    bp = sub.add_parser("bench")
    bp.add_argument("--n", type=int, default=100_000)
    bp.add_argument("--out", type=Path, default=ROOT / "out")
    args = parser.parse_args(argv)
    cmd = args.cmd or "demo"
    if args.cmd is None:
        args = parser.parse_args(["demo"])

    started = time.perf_counter()
    if cmd in ("demo", "price"):
        cmd_price(args.bonds, args.market, args.out)
    if cmd == "demo":
        cmd_bench(args.n, args.out)
    if cmd == "bench":
        cmd_bench(args.n, args.out)
    print(f"\nDone in {time.perf_counter() - started:.1f} s. Outputs written to {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
