# US extension: evaluation log and results (2026-11-26)

All runs are in `registry.jsonl`, the append-only trial log. Every round below was pre-registered as a spec file in `experiments/us/` before any of its results were computed.

## Setup

| Item | Setting |
|---|---|
| Universe | DJIA, point-in-time membership since 2016-01-04 (`data/universe/djia_membership.csv`) |
| Data | Alpaca SIP daily bars, `adjustment=all`, snapshot to 2026-11-25 in `data/daily_us/` |
| Data corrections | 5 corporate actions the vendor series misses, corrected with economic ex-date returns from raw prices (`data/universe/spinoffs.csv` → `adjustments.csv`) |
| Execution | Next-open: decide at close t, fill at the open of t+1 (the bot's market-on-open orders) |
| Costs | 0 bps commission, 5 bps slippage |
| Benchmark | DIA |
| Development window | 2016-01-04 .. 2024-06-28, anchored walk-forward with 4 folds (tests from 2019-01-02) |
| One-shot test | 2024-07-01 .. 2026-11-25 (604 sessions) |

Each variant runs its own walk-forward grid. Agent hyperparameters and family weights are the paper's.

## Development rounds

Stage A tests at the signal level; stage B tests the full system against a go-rule.

**Go-rule** (identical in every round): mean fold ΔSharpe > 0, Sharpe improved in at least 3 of 4 folds, and in no fold a max drawdown deeper by more than 3 pp.

| Round | System definition | Candidate | Stage | Result |
|---|---|---|---|---|
| 1 | mode chosen from {passive, balanced, aggressive} | C1 regime filter (SPY < SMA200 blocks buys) | A | STOP: Sharpe gap on/off −0.06 (needed ≥ 0.5) |
| 1 | same | C2 PEAD (EAR, SEC 8-K 2.02, 995 member events) | A | STOP: CAR spread +0.32 %, t = 0.46 (needed \|t\| ≥ 2) |
| 1 | same | C3a 10 % of equity | B | STOP: 2/4 folds, worst-fold MDD −22.6 pp |
| 1 | same | C3b inverse-volatility sizing | B | STOP: 2/4 folds |
| 2 | same | C4 volatility-normalised confidence | B | STOP: 2/4 folds (pooled ΔSharpe +0.16, p ≈ 0.06) |
| 2 | same | C4 + C3a | B | STOP: 2/4 folds |
| 3 | mode fixed to aggressive (owner's decision) | C1 | A | STOP: Sharpe gap +0.08 |
| 3 | same | C3a / C3b | B | STOP: 1/4 and 2/4 folds |
| 3 | same | C4 | B | STOP: 2/4 folds (pooled ΔSharpe +0.10, MDD unchanged) |
| 3 | same | C4 + C3a | B | STOP: 2/4 folds, MDD −10.8 pp |

No candidate met the pre-registered rule, so the bot trades the baseline.

### Diagnostics

From `results/us_diagnostics/`. The price-relative confidences (MA trend, ROC, Bollinger) are about half as large on DJIA as on WIG20, because median annualised volatility is 27.6 % against 36.4 %. MA trend alone crosses the aggressive threshold on 2.9 % of symbol-days in the US, against 13 % on WIG20. MACD and RSI are scale-free and behave the same on both markets.

Same-close and next-open execution give practically the same development result (ΔSharpe +0.0006).

## One-shot test (stage C)

| Variant | Sharpe | Total return | Max DD | Exposure | Closed trades |
|---|---|---|---|---|---|
| Baseline (aggressive, min_conf 0.15) | 0.52 | +10.9 % | −9.4 % | 51 % | 95 |
| C4, exploratory: failed stage B, cannot be adopted on this result | 0.68 | +16.4 % | −12.7 % | 67 % | 89 |
| DIA buy and hold | 0.86 | +32.7 % | −16.0 % | 100 % | — |

- **C4 against baseline:** ΔSharpe +0.15, CI [−0.39, +0.73], p ≈ 0.30 (stationary block bootstrap, block 10).
- **Deflated Sharpe Ratio** with N = 11 development trials: baseline 0.66, C4 0.74.
- **Sensitivity of the baseline** (`us_test_sensitivity/`):
  - slippage 0 → 20 bps moves Sharpe from 0.55 to 0.44;
  - same-close execution gives Sharpe 0.57.

## Bot

`live/selection.json` fixes the bot at mode aggressive, min_confidence 0.25. This was selected on 2016-01-04 .. 2026-11-25 and stays frozen during the forward test.

A forward validation of C4 is pre-registered in `experiments/us/forward_c4.yaml`. It must not run before 2027-05-27, and switches the bot to C4 only if:

- ΔSharpe > 0, and
- the max drawdown is not deeper than the baseline's by more than 3 pp.
