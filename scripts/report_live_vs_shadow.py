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
import pandas as pd

from config import build_agents, get_backtest_options, get_engine_options
from main import load_price_data
from src.live.journal import Journal
from src.live.setup import REPO_ROOT, build_context, decision_agent_from_selection
from src.utils.backtesting import backtest_portfolio_daily


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config_live_us.yaml")
    args = parser.parse_args()

    ctx = build_context(REPO_ROOT / args.config)
    journal = Journal(ctx.journal_path)
    runs = [r for r in journal.runs() if r["status"] == "submitted"]
    orders = pd.DataFrame(journal.orders())
    equity = pd.DataFrame(journal.conn.execute("SELECT * FROM equity").fetchall(),
                          columns=["recorded_utc", "as_of_date", "equity", "cash", "buying_power"])
    journal.close()
    if not runs or orders.empty:
        print("No submitted runs in the journal yet.")
        return

    first_decision = pd.Timestamp(min(r["decision_date"] for r in runs))
    filled = orders[orders["status"] == "filled"]
    last_fill = pd.Timestamp(filled["fill_date"].max()) if not filled.empty else pd.Timestamp(max(r["fill_date"] for r in runs))

    entities = ctx.universe.entities()
    frames = load_price_data(ctx.data_dir, [e for e in entities if (ctx.data_dir / f"{e.lower()}.csv").exists()])
    engine = get_engine_options(ctx.cfg, frames)
    bt = get_backtest_options(ctx.cfg)
    start_equity = float(equity.sort_values("recorded_utc")["equity"].iloc[0]) if not equity.empty else bt["initial_cash"]
    shadow = backtest_portfolio_daily(
        agents=build_agents(ctx.cfg), data_by_symbol=frames,
        decision_agent=decision_agent_from_selection(ctx.selection),
        initial_cash=start_equity, position_size=bt["position_size"],
        commission_bps=bt["commission_bps"], slippage_bps=bt["slippage_bps"], stamp_duty_bps=bt["stamp_duty_bps"],
        start_date=first_decision, end_date=last_fill, engine=engine,
    )

    # orders vs shadow fills
    sh = pd.DataFrame(shadow.trades)
    sh_key = set()
    if not sh.empty:
        sh["fill_date"] = pd.to_datetime(sh["date"]).dt.strftime("%Y-%m-%d")
        sh["side"] = sh["action"].str.lower()
        sh_key = {(r.fill_date, r.symbol, r.side): int(r.quantity) for r in sh.itertuples()}
    live_key = {(r.fill_date, r.entity, r.side): int(r.qty) for r in orders.itertuples()}
    rows = []
    for key in sorted(set(sh_key) | set(live_key)):
        rows.append({"fill_date": key[0], "entity": key[1], "side": key[2],
                     "live_qty": live_key.get(key), "shadow_qty": sh_key.get(key),
                     "match": live_key.get(key) == sh_key.get(key)})
    orders_cmp = pd.DataFrame(rows)

    # fill quality vs the opening price of the fill session
    fill_rows = []
    for r in filled.itertuples():
        df = frames.get(r.entity)
        day = pd.Timestamp(r.fill_date)
        if df is None or day not in df.index or not r.filled_avg_price:
            continue
        open_px = float(df.loc[day, "Open"])
        sign = 1.0 if r.side == "buy" else -1.0
        fill_rows.append({"fill_date": r.fill_date, "entity": r.entity, "side": r.side, "qty": r.filled_qty,
                          "fill_price": r.filled_avg_price, "open": open_px,
                          "slippage_bps": sign * (r.filled_avg_price / open_px - 1.0) * 1e4})
    fills = pd.DataFrame(fill_rows)

    # equity
    sh_eq = pd.DataFrame(shadow.equity_curve)
    eq_rows = []
    if not equity.empty and not sh_eq.empty:
        sh_eq = sh_eq.set_index(pd.to_datetime(sh_eq["date"]))["equity"]
        for r in equity.itertuples():
            d = pd.Timestamp(r.as_of_date)
            if d in sh_eq.index:
                eq_rows.append({"date": r.as_of_date, "live_equity": r.equity, "shadow_equity": float(sh_eq.loc[d]),
                                "diff_pct": r.equity / float(sh_eq.loc[d]) - 1.0})
    eq_cmp = pd.DataFrame(eq_rows).drop_duplicates("date", keep="last") if eq_rows else pd.DataFrame()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = REPO_ROOT / "results" / "live_reports" / stamp
    out.mkdir(parents=True, exist_ok=True)
    orders_cmp.to_csv(out / "orders_compare.csv", index=False)
    fills.to_csv(out / "fills.csv", index=False)
    eq_cmp.to_csv(out / "equity_compare.csv", index=False)

    print(f"Period {first_decision.date()} .. {last_fill.date()}, {len(runs)} submitted runs")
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
