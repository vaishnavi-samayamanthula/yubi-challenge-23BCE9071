**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Vaishnavi Samayamanthula

**Institution & Roll Identifier:** VIT-AP University | 23BCE9071

**GitHub Repository Link:** https://github.com/vaishnavi-samayamanthula/yubi-challenge-23BCE9071

**Target Commit Hash:** 4a664d7337dd47ef02b03e2a38cb092df03984d5

## 1. Problem Definition
Turn term sheets plus market data into deterministic price, accrued interest, yield and risk for any fixed-coupon bond, under real market conventions: day counts, schedules, stubs, holidays, settlement lag. I read "price elasticity" as sensitivity to yield, reported as modified duration, convexity, DV01 and elasticity (dP/P)/(dy/y).

## 2. Solution Approach with usecase
1. The user supplies `bonds.json` (term sheets, calendars) and `market.json` (trade date, quotes, zero curve).
2. The engine computes T+n settlement, then builds the schedule and cash flows.
3. Price quotes give yields, yield quotes give prices, unquoted bonds are priced off the curve; all get risk measures and Z-spread.
4. Invalid bonds are rejected with a reason without aborting the batch.

**Decision trade-offs & rationale:** Python + NumPy is auditable, with hot paths vectorised. Float64 over Decimal, because a vectorised solver needs it; error is about 1e-12 per 100. QuantLib is a test oracle only.

## 3. User Interface Design wherever applicable
Not applicable: a service component with CLI table and CSV/JSON output.

## 4. System Architecture & Technical Approach
- **Model:** P(y) = Σ CF_k(1+y/f)^(−E_k), where E_k accumulates day-count fractions from settlement to payment k. The first segment is *period − elapsed* (SIFMA DSC = E − A), because 30/360 counts aren't additive.
- **Conventions:** ACT/360, ACT/365F, 30/360, 30E/360, ACT/ACT-ISDA, ACT/ACT-ICMA (stubs via notional periods) and ACT/ACT-SEBI (366 for any issue-anniversary year containing 29 Feb). Accrual dates stay unadjusted while payments roll, which is the SEBI holiday rule.
- **Solver:** vectorised, bracketed Newton on log-price with a bisection fallback, averaging 4.3 iterations.
- **Data structures:** frozen term sheets with LRU-cached flows. All flows sit in one flat array with an owner index, summed by `np.bincount`. Work is O(real flows), and results are bit-identical regardless of batch.

## 5. Invariants, Concurrency & Edge Conditions
Tested by 110 tests (94% coverage):
- **QuantLib 1.44 parity** on 1,000 random bonds: price ≤1e-9, accrued ≤1e-10, duration ≤1e-9, convexity ≤1e-8, yield ≤1e-9.
- **For any valid bond (Hypothesis):** price↔yield round-trips within 1e-9; price is strictly decreasing and convex; 0 < Macaulay ≤ life; P(0) equals the remaining flows; dirty = clean + accrued.
- **Determinism:** bit-identical reruns, batch-independent results.
- **Isolation:** bad input rejects only that bond.

**Edge cases:** Feb 29 settlement, SEBI holiday coupons and maturities, stubs, end-of-month rule, zero-coupons, 100-year bonds, negative yields, prices 0.5–250, impossible prices, matured bonds, malformed JSON, 20k out-of-sample stress bonds. No shared mutable state: batches shard safely.

## 6. Empirical Benchmarks & Performance Metrics
Setup: 100k seeded random bonds (all conventions, 3.61M flows, yields −1%…20%), median of 3, single thread, Python 3.11.18, NumPy 2.4.6, 2-vCPU Xeon, Linux.

| Operation | Time | Throughput |
|---|---|---|
| Price from yield | 33 ms | 3.0M bonds/s |
| Yield from price | 513 ms | 195k bonds/s, 100% converged |
| Duration/convexity/DV01 | 77 ms | 1.3M bonds/s |
| Schedule build (cold, once per bond) | 18.5 s | 5.4k bonds/s |
| Single bond, warm | p50 40 µs, p99 72 µs | |

Round-trip yield error ≤1.1e-14. Replacing a padded N×K matrix with the flat layout made pricing 12.9× faster and the solver 8.1× faster; p99 fell from 1830 µs to 72 µs.

## 7. Trade-Off Analysis & Scalability Limits
- The flat layout needs a gather per solver iteration. Caching costs memory: measured 0.8 GB per 100k bonds, mostly Python date objects.
- **Divergences from QuantLib:** with a holiday calendar, the end-of-month rule keys on the calendar month-end (Treasury style) rather than the last business day. ICMA payments rolled past schedule days 29–31 differ by ≤0.005.
- **At 10× (1M bonds):** schedule generation would take about 3 minutes and the cache about 8 GB. **Fix:** persist schedules at onboarding keyed by term-sheet hash, store dates as datetime64 (or move to Rust), shard across processes, stream 100k chunks.
- **Out of scope:** FRNs, callables, amortisation, ex-interest, curve bootstrapping.

## 8. AI Assistance Audit Log (Mandatory)
**Tools:** Claude Opus 5.5 (Anthropic, claude.ai) generated code, tests and docs; I reviewed them. Flaws it introduced:
1. **Uneven ICMA coupons (4.95/5.02 instead of 4.985).** The raw end-of-month flag reached the day-count context and snapped notional periods to month-ends. QuantLib parity caught it; fix: apply the rule only for month-end maturities.
2. **30/360 assumed additive.** Discounting counted settlement→coupon directly, giving a 0.04 price error versus QuantLib. The fix is E − A.
3. **Stalled solver.** Newton on price took 100+ iterations on long monthly zero-coupons, and a sub-ulp step on the bracket edge was bounced to bisection. Hypothesis found it; fix: log-price Newton, convergence checked before the bracket rule.
