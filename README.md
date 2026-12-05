# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, vectorised pricing engine for fixed-coupon bonds. It takes term sheets and market data and returns clean and dirty price, accrued interest, yield to maturity, Macaulay and modified duration, convexity, DV01, price–yield elasticity and Z-spread. It supports seven day-count conventions, including the Indian SEBI Actual/Actual rule, plus holiday calendars and business-day rules. Results match QuantLib to about 1e-12 per 100 face.

## One-command run

```bash
make run
```

This builds the Docker image, prices the sample portfolio in `data/`, and benchmarks 100,000 randomly generated bonds. It takes about 25 s after the image is built. Without `make` (e.g. on Windows):

```bash
docker build -t yubi-bond-engine:1.0.0 . && docker run --rm yubi-bond-engine:1.0.0
```

| Command | What it does |
|---|---|
| `make run` | build image, price sample data, run 100k-bond benchmark |
| `make test` | full suite: unit, edge-case, property-based invariants, QuantLib parity |
| `make bench` | benchmark only |
| `make local-install && make local-test && make local-run` | same thing without Docker (Python 3.11) |

### Run it on your own data

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/mydata:/data" yubi-bond-engine:1.0.0 \
  price --bonds /data/bonds.json --market /data/market.json --out /data/out
```

## Execution flow

```
 bonds.json ─┐                                              ┌─> out/valuations.csv / .json
             ├─> io (validate) ─> TermSheet (frozen) ──┐    │
 market.json ┘        │                                 v    │
                      │      schedule (backward from maturity; unadjusted accrual,
                      │                adjusted payment dates; LRU-cached)
                      │                                 │
                      │      BondFlows per (bond, settlement): amounts, discount
                      │      exponents, ACT/365F times, accrued   (LRU-cached)
                      │                                 │
                      └─ quotes / curve ─>  Packed: one flat array of all flows +
                                            owner index (ragged, no padding)
                                                        │
                       ┌────────────────────────────────┼──────────────────────────┐
                 price_from_yield              yield_from_price             z_spread / curve price
                 risk_measures                 (log-Newton + bisection,     (same solver)
                 (np.bincount sums)             vectorised, bracketed)
                       └────────────────────────────────┴──────────────────────────┘
                                                        │
                                       engine.value_portfolio ─> rows (ok | rejected + reason)
```

## Repository layout

```
src/bondengine/
  dates.py      month arithmetic, holiday calendars, business-day conventions
  daycount.py   ACT/360, ACT/365F, 30/360, 30E/360, ACT/ACT-ISDA, ACT/ACT-ICMA, ACT/ACT-SEBI
  schedule.py   coupon schedule generation (stubs, end-of-month rule, payment adjustment)
  bond.py       TermSheet validation, cash flows, accrued interest, discount exponents
  pricing.py    vectorised kernel: price <-> yield, duration, convexity, DV01, elasticity
  curve.py      zero curve, curve pricing, Z-spread
  engine.py     portfolio valuation with per-bond error isolation
  io.py         JSON input / CSV + JSON output
  bench.py      seeded synthetic workload + benchmark
  cli.py        `python -m bondengine [demo|price|bench]`
tests/          110 tests: unit, edge cases, Hypothesis invariants, QuantLib parity, stress
data/           sample term sheets (incl. SEBI-convention bonds) and market data
```

## Model

Dirty price at yield `y` with compounding frequency `f`:

```
P(y) = Σ CF_k · (1 + y/f)^(−E_k)        clean = P − accrued
```

`E_k` is the number of compounding periods from settlement to payment `k`, built segment by segment with the bond's own day count. The first segment is *coupon period − elapsed part* (SIFMA's DSC = E − A), which keeps 30/360 discounting consistent with accrued interest.

| Convention | Rule |
|---|---|
| ACT/360, ACT/365F | actual days / 360 or 365 |
| 30/360 | Bond Basis (ISDA 4.16(f)) |
| 30E/360 | Eurobond (ISDA 4.16(g)) |
| ACT/ACT-ISDA | days in leap years / 366 + other days / 365 |
| ACT/ACT-ICMA | days / (frequency × days in notional period); stubs split across notional periods |
| ACT/ACT-SEBI | actual / 365, or / 366 for every period of an issue-anniversary year that contains 29 Feb (SEBI circulars 2007, 2013, 2016) |

Under SEBI rules a coupon that falls on a holiday is paid on the next working day while interest is still computed to the original date. A holiday redemption is paid on the previous working day (`maturity_convention: "preceding"`).

## Input format

`bonds.json`:

```json
{
  "calendars": {"IN": {"weekend": [5, 6], "holidays": ["2027-01-26"]}},
  "bonds": [{
    "bond_id": "INCORP-895-2029", "issue_date": "2024-03-15", "maturity_date": "2029-03-15",
    "coupon_rate": 0.0895, "frequency": 1, "day_count": "ACT/ACT-SEBI", "face_value": 100000,
    "calendar": "IN", "payment_convention": "following", "maturity_convention": "preceding",
    "settlement_days": 1, "eom": false, "redemption_pct": 100
  }]
}
```

`frequency` is one of 0 (zero-coupon), 1, 2, 4 or 12. Business-day conventions are `unadjusted`, `following`, `modified_following` and `preceding`. Unknown fields are rejected.

`market.json`: `valuation_date` (the trade date; settlement = trade date + `settlement_days` business days), an optional `curve` (`tenors` in years, `zero_rates`, `compounding_frequency`), and `quotes`. Each quote gives either `clean_price` (per 100) or `ytm` (decimal). A bond with no quote is priced off the curve.

## Output columns

`clean`, `dirty`, `accrued` are per 100 face; `accrued_amount` is in currency. `ytm` is a decimal compounded at the coupon frequency (annual for zero-coupons). `macaulay` is in years; `modified` = −(1/P)·dP/dy; `convexity` = (1/P)·d²P/dy²; `dv01` is the price change for a 1 bp fall in yield per 100 face; `elasticity` = (dP/P)/(dy/y). `curve_clean` is the clean price off the curve; `z_spread_bp` is the spread over that curve that reproduces the price. Rejected bonds carry `status=rejected` and an `error` message.

## Reproducibility

- Base image pinned to `python:3.11.9-slim-bookworm`. Every dependency, transitive ones included, is pinned with SHA-256 hashes in `requirements.lock` and installed with `pip --require-hashes`.
- There's no randomness in the engine. Benchmarks and Hypothesis tests are seeded or derandomised.
- CI (`.github/workflows/ci.yml`) runs the tests, the demo and the Docker build on every push.
