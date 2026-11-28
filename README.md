# Stock Prediction System

Multi-agent stock trading system for the Polish market (GPW), focused on WIG20. Signal agents (MACD, RSI, ROC, Bollinger, MA trend) produce buy/sell/hold signals with confidence; a decision agent aggregates them into final trades. Built for daily backtesting and for use in a master's thesis (computer science).

> **Publication:** The article describing this system has been accepted for publication in *IEEE Access*. It is available here: [DOI](https://doi.org/10.1109/ACCESS.2026.3735585)

## Requirements

- Python 3.x
- Dependencies: `pip install -r requirements.txt`  
  (pandas, numpy, matplotlib, PyYAML)

## Project layout

- **Root:** `main.py` (entry point), `config.py` (loads `config.yaml`), `config.yaml`, `requirements.txt`
- **src/utils:** backtesting, portfolio simulator, metrics, plotting
- **src/agents:** signal agents (MACD, RSI, ROC, Bollinger, MATrend) and the decision agent
- **src/agents/base:** `BaseAgent`, `AgentSignal`, `Decision`
- **data/daily:** CSV price data (one file per symbol, e.g. `ale.csv`)

## Run

From the project root:

```bash
python main.py
```

This loads `config.yaml`, runs a daily backtest on the configured symbols and agents, prints metrics (return, CAGR, max drawdown, Sharpe, Calmar, trades, win rate) and shows an equity + drawdown plot.

## Configuration

Edit **config.yaml** at the project root:

- **data:** `daily_dir` — path to CSV folder (relative to project root)
- **symbols:** list of WIG20 tickers
- **backtest:** `initial_cash`, `data_frequency` (`daily`)
- **portfolio:** `position_size` — fraction of cash per new position
- **decision:** `mode` (`passive` / `balanced` / `aggressive`), `min_confidence`, `max_positions` (or `null` for no limit)
- **agents:** which agents to run and their parameters (e.g. `rsi: { period: 14 }`). Comment out or remove an agent to disable it.

## Data

Price data is **not stored in this repository**. The vendors' terms do not allow redistribution: Stooq forbids it without consent, and Alpaca licenses market data for personal use only. Download the files yourself. `data/MANIFEST.csv` lists every file the published results were computed from, with its SHA-256, row count and date range.

- **WIG20** (`data/daily/`): daily CSVs from [stooq.pl](https://stooq.pl) for ale, alr, bdx, cdr, dnp, kgh, kru, kty, lpp, mbk, mdv, opl, pco, peo, pge, pkn, pko, pzu and spl, plus the `wig20` index. The range is 2021-05-26 .. 2026-03-31.
- **FTSE 100** (`data/daily_ftse100/`): daily CSVs from [stooq.com](https://stooq.com) for aal, azn, ba, barc, bats, bp, dge, glen, gsk, hsba, lloy, lseg, ng, pru, rel, rio, shel, tsco, ulvr and vod, plus the `ftse100` index. The range is 2021-05-26 .. 2026-03-31, and `glen` starts on 2022-01-31.
- **US**: downloaded from the Alpaca API, see [Data (downloaded automatically from the APIs)](#data-downloaded-automatically-from-the-apis).

Each file is named after the lowercase symbol (e.g. `ale.csv`). It has the header `Date,Open,High,Low,Close,Volume` and is cut to the range above. Symbols listed in a config but without a file are skipped. Check the local copy with:

```bash
python scripts/verify_data_manifest.py            # ok / missing / mismatch per group
```

Tests that need price data are skipped when it is missing, and fail when it differs from the manifest.

## Reproducing the paper

`pytest -m slow` reruns the published pipeline (WIG20 and FTSE 100) into a temporary folder and checks it against `results/` and `results/ftse/`. Engine outputs (walk-forward, ablation, cost sweep, equity curves) must match bit-for-bit. Post-processing statistics must match within `rtol=1e-12`, because NumPy 2.x reorders some reductions. All extensions below are off by default, so they cannot change these numbers.

## US extension and Alpaca paper bot

The same system can run on US large caps and trade an **Alpaca paper** account. The research setup is in `config_us.yaml`:

- **Universe:** DJIA, point-in-time membership since 2016, in `data/universe/djia_membership.csv`. Membership is keyed by company, not ticker.
- **Benchmark:** DIA, total return. SPY serves as the regime index.
- **Costs:** 0 bps commission, 5 bps slippage.
- **Execution:** `next_open`. Decisions are made at the close of day t and filled with market-on-open orders at t+1, exactly what the bot does.

Agent hyperparameters and family weights are the paper's. The walk-forward re-selects only `mode` and `min_confidence`.

Setup (Python 3.12):

```bash
py install 3.12 && py -3.12 -m venv .venv && .venv\Scripts\pip install -r requirements.txt
copy .env.example .env        # fill in ALPACA_API_KEY / ALPACA_SECRET_KEY (paper) and SEC_USER_AGENT
```

### Data (downloaded automatically from the APIs)

```bash
python scripts/derive_spinoff_adjustments.py --config config_us.yaml  # corrections for missed corporate actions -> data/universe/adjustments.csv
python scripts/fetch_alpaca_bars.py --config config_us.yaml     # adjusted daily bars + NYSE calendar -> data/daily_us/
python scripts/audit_us_data.py --config config_us.yaml         # coverage, OHLC sanity, suspicious jumps
python scripts/fetch_edgar_events.py --config config_us.yaml    # SEC 8-K Item 2.02 earnings releases -> data/events/
```

Corporate actions that the vendor's adjusted series misses (listed in `data/universe/spinoffs.csv`) are corrected through `data/universe/adjustments.csv`, and the audit lists them. That file is derived from raw prices, so it stays local like the bars. The fetch writes the bars up to the current date. The research snapshot in `data/MANIFEST.csv` ends on 2026-11-25. Vendor revisions can change individual bars, so a fresh download may not match the manifest hashes exactly.

### Evaluating candidate modifications

Each candidate is a YAML overlay in `experiments/us/overlays/`. All are pre-registered with fixed parameters:

- **C1:** SPY < SMA200 blocks new buys.
- **C2:** EAR-based post-earnings-drift agent.
- **C3a:** 10 % of equity per position.
- **C3b:** inverse-volatility sizing.

The protocol and its go/no-go rules are fixed in `experiments/us/dev_round1.yaml` *before* any result is computed. It has three stages:

1. **Stage A, signal level (dev window).**
   ```bash
   python scripts/run_ab_compare.py experiments/us/dev_round1.yaml --variants baseline
   python scripts/run_stage_a.py --spec experiments/us/dev_round1.yaml --baseline-returns <run>/returns/baseline.csv
   ```
2. **Stage B, system level.** Every variant re-selects its own decision parameters on 4 anchored folds of the dev window:
   ```bash
   python scripts/run_ab_compare.py experiments/us/dev_round1.yaml
   ```
3. **Stage C, one-shot test.** A config that has been tested once cannot be tested again:
   ```bash
   python scripts/run_ab_compare.py experiments/us/test_round.yaml --confirm-one-shot
   ```

Every run is appended to `results/experiments/registry.jsonl`, which supplies the trial count for the Deflated Sharpe Ratio. Comparisons use a paired stationary block bootstrap with Holm correction.

The outcome of the first evaluation (2026-11-26: three development rounds, the one-shot test and the bot's frozen selection) is summarised in [results/experiments/SUMMARY.md](results/experiments/SUMMARY.md).

### Paper-trading bot

```bash
python scripts/select_live_params.py --config config_live_us.yaml    # freeze (mode, min_confidence) -> live/selection.json
python scripts/run_live_bot.py --config config_live_us.yaml --dry-run # plan only
python scripts/run_live_bot.py --config config_live_us.yaml           # submit market-on-open paper orders
python scripts/report_live_vs_shadow.py --config config_live_us.yaml  # live record vs shadow backtest
```

Safety features:

- Paper keys only: key ids start with `PK`, and the client is always `paper=True`.
- Orders are submitted only between 19:00 ET on the decision date and 09:20 ET on the fill date.
- Client order ids are deterministic, so a rerun of the same session is a no-op.
- Order-count and order-size limits apply.
- Creating `live/STOP` halts trading.

`scripts/install_task_scheduler.ps1` registers a weekday Windows Task Scheduler job (default 09:00 local time; add `-Live` to submit orders).

`scripts/publish_site_data.ps1` publishes the bot's state to the website (add `-Publish` to the scheduler install so that it runs after each session):

1. It writes `live.json` with `export_web_data.py --live`. The file holds derived output only: normalised equity, signals, decisions, rounded weights, and orders without quantities or prices.
2. It checks the file.
3. It pushes the file to the `site-data` branch, which rebuilds the site.

The bot and the backtester share signal generation, `DecisionAgent` and the order planner (`src/utils/sizing.py`). `tests/live/test_bot.py::test_bot_replay_parity` checks that a day-by-day bot replay equals the `next_open` backtest trade for trade.

## Web frontend

`web/` holds the public site, <https://stock-prediction-system.pages.dev>: React, TypeScript and Vite, hosted on Cloudflare Pages. Production is built from `main`. It presents the published results, the US evaluation and the paper bot. It shows only derived output, never prices. See [web/README.md](web/README.md) for development, checks and deployment.

## License

Copyright © 2026 Rafał Jankowski. All rights reserved.

This software is for **academic and research use only**. Commercial use, distribution, sublicensing, or modification for commercial purposes is prohibited without explicit written permission from the author.

See [LICENSE](LICENSE) for full terms.
