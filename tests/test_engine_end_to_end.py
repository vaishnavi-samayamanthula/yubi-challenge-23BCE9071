"""End-to-end: sample data through the CLI, batch isolation, adversarial and stress workloads."""
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest

from bondengine import Quote, TermSheet, ZeroCurve, pack, price_from_yield, value_portfolio, yield_from_price
from bondengine.bench import random_bonds, run_benchmark
from bondengine.bond import build_flows
from bondengine.cli import main
from bondengine.io import load_bonds, load_market

ROOT = Path(__file__).resolve().parents[1]
D = dt.date


def test_sample_portfolio_via_cli(tmp_path):
    assert main(["price", "--out", str(tmp_path)]) == 0
    rows = json.loads((tmp_path / "valuations.json").read_text())["results"]
    ok = {r["bond_id"]: r for r in rows if r["status"] == "ok"}
    rejected = {r["bond_id"]: r["error"] for r in rows if r["status"] == "rejected"}
    assert len(ok) == 11
    assert set(rejected) == {"REJECT-MATURED", "REJECT-BAD-DATES", "REJECT-BAD-DAYCOUNT"}
    assert "matured" in rejected["REJECT-MATURED"]
    # quoted prices are reproduced, quoted yields are reproduced
    assert ok["INCORP-895-2029"]["clean"] == 101.25
    assert ok["INCORP-785-2030"]["ytm"] == 0.0812
    # SEBI accrued: 267 days of an 8.95% coupon on 1,00,000 face, 365-day interest year
    assert ok["INCORP-895-2029"]["accrued_amount"] == pytest.approx(100_000 * 0.0895 * 267 / 365, abs=1e-8)
    # curve-priced bonds have a zero Z-spread by construction
    assert ok["ZERO-2031"]["z_spread_bp"] == pytest.approx(0.0, abs=1e-6)
    assert (tmp_path / "valuations.csv").read_text().count("\n") == len(rows) + 1


def test_bad_inputs_are_isolated_not_fatal():
    good = TermSheet("GOOD", D(2025, 1, 1), D(2030, 1, 1), 0.07, 2, "30/360")
    impossible = TermSheet("HUGE-PRICE", D(2025, 1, 1), D(2030, 1, 1), 0.07, 2, "30/360")
    no_quote = TermSheet("NO-QUOTE", D(2025, 1, 1), D(2030, 1, 1), 0.07, 2, "30/360")
    dup = TermSheet("GOOD", D(2025, 1, 1), D(2031, 1, 1), 0.07, 2, "30/360")
    quotes = [Quote("GOOD", clean_price=99.0), Quote("HUGE-PRICE", clean_price=1e30)]
    rows = {r["bond_id"] + r["status"]: r for r in value_portfolio([good, impossible, no_quote, dup], D(2026, 12, 4), quotes)}
    assert rows["GOODok"]["ytm"] == pytest.approx(yield_from_price(pack([build_flows(good, good.settlement_date(D(2026, 12, 4)))]), [99.0]).x[0], abs=1e-14)
    assert "too high" in rows["HUGE-PRICErejected"]["error"]
    assert "nothing to price from" in rows["NO-QUOTErejected"]["error"]
    assert "duplicate" in rows["GOODrejected"]["error"]


@pytest.mark.parametrize("kwargs", [dict(clean_price=100.0, ytm=0.05), dict(clean_price=-1.0), dict(ytm=float("nan"))])
def test_invalid_quotes(kwargs):
    with pytest.raises(ValueError):
        Quote("X", **kwargs)


def test_loader_rejects_unknown_and_missing_fields(tmp_path):
    path = tmp_path / "b.json"
    path.write_text(json.dumps({"bonds": [
        {"bond_id": "A", "issue_date": "2025-01-01", "maturity_date": "2030-01-01", "coupon_rate": 0.07, "frequency": 2,
         "day_count": "30/360", "cupon": 1},
        {"bond_id": "B", "issue_date": "2025-01-01", "coupon_rate": 0.07, "frequency": 2, "day_count": "30/360"},
        {"bond_id": "C", "issue_date": "01/02/2025", "maturity_date": "2030-01-01", "coupon_rate": 0.07, "frequency": 2,
         "day_count": "30/360"},
    ]}))
    terms, rejected = load_bonds(path)
    assert terms == []
    errors = {r["bond_id"]: r["error"] for r in rejected}
    assert "unknown fields" in errors["A"] and "missing fields" in errors["B"] and "invalid ISO date" in errors["C"]


def test_market_loader_flags_bad_quotes(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"valuation_date": "2026-12-04",
                                "quotes": [{"bond_id": "A", "clean_price": 100, "ytm": 0.05}, {"bond_id": "B", "ytm": 0.05}]}))
    _, quotes, curve, errors = load_market(path)
    assert [q.bond_id for q in quotes] == ["B"] and "A" in errors and curve is None


def test_stress_random_universe_all_converge():
    """20k out-of-sample bonds across every convention: every yield solves and round-trips."""
    trade = D(2027, 3, 31)
    terms = random_bonds(20_000, trade, seed=99)
    p = pack([build_flows(t, t.settlement_date(trade)) for t in terms])
    ys = np.random.default_rng(5).uniform(-0.02, 0.60, len(terms))
    clean = price_from_yield(p, ys).clean
    res = yield_from_price(p, clean)
    assert res.converged.all()
    assert np.max(np.abs(res.x - ys)) < 1e-9
    assert res.iterations.max() <= 20


def test_portfolio_valuation_is_deterministic():
    trade = D(2026, 12, 4)
    terms = random_bonds(500, trade, seed=3)
    curve = ZeroCurve(trade, (0.5, 5, 30), (0.055, 0.062, 0.07))
    a = value_portfolio(terms, trade, [], curve)
    b = value_portfolio(terms, trade, [], curve)
    assert a == b


def test_benchmark_smoke():
    result = run_benchmark(n=2_000, repeats=1, latency_samples=50)
    assert result["solver"]["converged_fraction"] == 1.0
    assert result["solver"]["max_abs_yield_roundtrip_error"] < 1e-9
