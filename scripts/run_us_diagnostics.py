"""
Step S9 diagnostics: do the paper's agent and decision settings fit US large caps?

Development-window data only (US: up to evaluation.dev_end; WIG20: the paper's
training window). Reports, per agent:
  * activity rate (share of symbol-days with a non-zero signal),
  * confidence quantiles of active signals,
  * share of active signals passing each min_confidence of the grid,
  * share of symbol-days on which the agent ALONE crosses the aggressive /
    balanced thresholds (|w * conf| >= 0.3 / 0.7),
and the full training-window grid (mode x min_confidence) for both markets.

Usage:
    python scripts/run_us_diagnostics.py
Writes results/us_diagnostics/<UTC timestamp>/.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from config import build_agents, get_engine_options, get_signal_cache, load_config, load_data
from src.agents.DecisionAgent import DEFAULT_KIND_WEIGHTS
from src.utils.ab_compare import _simulator_kwargs
from src.utils.backtesting import precompute_signals
from src.utils.walk_forward import DEFAULT_MIN_CONFIDENCES, MODES, WalkForwardEvaluator

REPO = Path(__file__).resolve().parent.parent


def signal_table(signals, start, end):
    rows = []
    for date, by_symbol in signals.items():
        if date < start or date > end:
            continue
        for symbol, sigs in by_symbol.items():
            for s in sigs:
                rows.append((date, symbol, s["agent"], s["kind"], int(s["signal"]), float(s["confidence"])))
    return pd.DataFrame(rows, columns=["date", "symbol", "agent", "kind", "signal", "confidence"])


def agent_stats(tab: pd.DataFrame, market: str) -> pd.DataFrame:
    out = []
    for agent, g in tab.groupby("agent"):
        active = g[g["signal"] != 0]
        w = DEFAULT_KIND_WEIGHTS.get(g["kind"].iloc[0], 1.0)
        row = {
            "market": market, "agent": agent, "symbol_days": len(g),
            "activity_rate": len(active) / len(g) if len(g) else np.nan,
            "buy_share_of_active": float((active["signal"] > 0).mean()) if len(active) else np.nan,
        }
        for q in (0.25, 0.5, 0.75, 0.95):
            row[f"conf_q{int(q * 100)}"] = float(active["confidence"].quantile(q)) if len(active) else np.nan
        for mc in DEFAULT_MIN_CONFIDENCES:
            row[f"pass_c{mc:.2f}"] = float((active["confidence"] >= mc).mean()) if len(active) else np.nan
        row["alone_crosses_aggressive"] = float((w * active["confidence"] >= 0.3).sum() / len(g))
        row["alone_crosses_balanced"] = float((w * active["confidence"] >= 0.7).sum() / len(g))
        out.append(row)
    return pd.DataFrame(out)


def train_grid(cfg, data, start, end, market):
    ev = WalkForwardEvaluator(build_agents(cfg), data, simulator_kwargs=_simulator_kwargs(cfg),
                              modes=MODES, min_confidences=DEFAULT_MIN_CONFIDENCES,
                              engine=get_engine_options(cfg, data), signal_cache=get_signal_cache(cfg))
    grid = ev.run_grid_search(start, end)
    rows = [{"market": market, "mode": r.mode, "min_confidence": r.min_confidence, **r.train_metrics} for r in grid]
    return pd.DataFrame(rows), ev


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = REPO / "results" / "us_diagnostics" / stamp
    out.mkdir(parents=True, exist_ok=True)

    # US, development window
    us_cfg = load_config(REPO / "config_us.yaml")
    dev_end = pd.Timestamp(us_cfg["evaluation"]["dev_end"])
    us_data = {s: df[df.index <= dev_end] for s, df in load_data(us_cfg).items()}
    us_grid, us_ev = train_grid(us_cfg, us_data, pd.Timestamp("2016-01-04"), dev_end, "US_dev")
    us_tab = signal_table(us_ev.signals, pd.Timestamp("2016-10-24"), dev_end)   # after the 200-day warm-up

    # WIG20, the paper's training window
    pl_cfg = load_config(REPO / "config.yaml")
    pl_cfg["signals"] = {"cache": True}
    pl_data = load_data(pl_cfg)
    pl_train_end = pd.Timestamp(pl_cfg["evaluation"]["train_end"])
    pl_signals = precompute_signals(build_agents(pl_cfg), pl_data, cache=get_signal_cache(pl_cfg))
    pl_tab = signal_table(pl_signals, pd.Timestamp("2022-03-09"), pl_train_end)

    stats = pd.concat([agent_stats(pl_tab, "WIG20_train"), agent_stats(us_tab, "US_dev")], ignore_index=True)
    stats.to_csv(out / "agent_stats.csv", index=False)
    us_grid.to_csv(out / "us_dev_grid.csv", index=False)

    # daily volatility of the universes (scale of price-relative confidences)
    def vol(data):
        r = pd.concat([df["Close"].pct_change() for df in data.values()], axis=1)
        return float(r.std().median() * np.sqrt(252))
    summary = {"median_ann_vol_wig20": vol(pl_data), "median_ann_vol_us": vol(us_data)}
    pd.Series(summary).to_csv(out / "volatility.csv")

    with pd.option_context("display.width", 220, "display.max_columns", 40):
        cols = ["market", "agent", "activity_rate", "conf_q50", "conf_q95", "pass_c0.05", "pass_c0.10", "pass_c0.20",
                "alone_crosses_aggressive", "alone_crosses_balanced"]
        print(stats[cols].round(4).to_string(index=False))
        print("\nUS dev-window training grid (2016-01-04 .. dev_end):")
        print(us_grid[["mode", "min_confidence", "total_return", "sharpe", "max_drawdown", "num_trades"]].round(4).to_string(index=False))
        print("\n", summary)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
