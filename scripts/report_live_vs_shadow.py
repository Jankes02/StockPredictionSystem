"""
Compare the bot's paper-trading record with a "shadow" backtest of the same
system over the same sessions (next_open execution, same costs, frozen
selection, fresh live data).

Reports:
  * orders: journaled orders vs the shadow backtest's fills (by fill date, entity, side, quantity);
  * fills:  realised fill price vs the session's opening price, in basis points (side-adjusted);
  * equity: broker equity snapshots vs shadow equity on the same dates.

Usage:
    python scripts/report_live_vs_shadow.py --config config_live_us.yaml
Writes results/live_reports/<UTC timestamp>/.
"""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.live.report import compare_live_vs_shadow
from src.live.setup import REPO_ROOT, build_context


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config_live_us.yaml")
    args = parser.parse_args()

    res = compare_live_vs_shadow(build_context(REPO_ROOT / args.config))
    if res is None:
        print("No submitted runs in the journal yet.")
        return
    orders_cmp, fills, eq_cmp, bt = res.orders_cmp, res.fills, res.eq_cmp, res.backtest
    first_decision, last_fill = res.first_decision, res.last_fill

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = REPO_ROOT / "results" / "live_reports" / stamp
    out.mkdir(parents=True, exist_ok=True)
    orders_cmp.to_csv(out / "orders_compare.csv", index=False)
    fills.to_csv(out / "fills.csv", index=False)
    eq_cmp.to_csv(out / "equity_compare.csv", index=False)

    print(f"Period {first_decision.date()} .. {last_fill.date()}, {res.submitted_runs} submitted runs")
    if not orders_cmp.empty:
        print(f"Orders matching the shadow backtest: {int(orders_cmp['match'].sum())}/{len(orders_cmp)}")
    if not fills.empty:
        print(f"Fill slippage vs open (bps): mean {fills['slippage_bps'].mean():.2f}, "
              f"median {fills['slippage_bps'].median():.2f}, model {bt['slippage_bps']}")
    if not eq_cmp.empty:
        rets = eq_cmp.set_index("date")[["live_equity", "shadow_equity"]].pct_change().dropna()
        te = float((rets["live_equity"] - rets["shadow_equity"]).std() * np.sqrt(252)) if len(rets) > 1 else float("nan")
        print(f"Last equity gap: {eq_cmp['diff_pct'].iloc[-1]:+.3%}; annualised tracking error: {te:.3%}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
