"""
Live record vs. a "shadow" backtest of the same system over the same sessions
(next_open execution, same costs, frozen selection, fresh live data).

Shared by scripts/report_live_vs_shadow.py (CSV report) and the web export
(src/live/web_export.py).
"""
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from config import build_agents, get_backtest_options, get_engine_options
from main import load_price_data
from src.live.journal import Journal
from src.live.setup import LiveContext, decision_agent_from_selection
from src.utils.backtesting import backtest_portfolio_daily

EQUITY_COLUMNS = ["recorded_utc", "as_of_date", "equity", "cash", "buying_power"]


@dataclass
class JournalSnapshot:
    runs: List[dict]
    orders: pd.DataFrame
    equity: pd.DataFrame
    signals: pd.DataFrame
    decisions: pd.DataFrame


@dataclass
class LiveVsShadow:
    first_decision: pd.Timestamp
    last_fill: pd.Timestamp
    submitted_runs: int
    frames: Dict[str, pd.DataFrame]
    backtest: dict
    shadow_equity: pd.Series      # shadow equity by date
    orders_cmp: pd.DataFrame      # fill_date, entity, side, live_qty, shadow_qty, match
    fills: pd.DataFrame           # fill_date, entity, side, qty, fill_price, open, slippage_bps
    eq_cmp: pd.DataFrame          # date, live_equity, shadow_equity, diff_pct


def read_journal(ctx: LiveContext) -> JournalSnapshot:
    journal = Journal(ctx.journal_path)
    try:
        conn = journal.conn
        return JournalSnapshot(
            runs=journal.runs(),
            orders=pd.DataFrame(journal.orders()),
            equity=pd.DataFrame(conn.execute("SELECT * FROM equity").fetchall(), columns=EQUITY_COLUMNS),
            signals=pd.read_sql_query("SELECT * FROM signals", conn),
            decisions=pd.read_sql_query("SELECT * FROM decisions", conn),
        )
    finally:
        journal.close()


def load_frames(ctx: LiveContext) -> Dict[str, pd.DataFrame]:
    entities = ctx.universe.entities()
    return load_price_data(ctx.data_dir, [e for e in entities if (ctx.data_dir / f"{e.lower()}.csv").exists()])


def compare_live_vs_shadow(ctx: LiveContext, snap: Optional[JournalSnapshot] = None) -> Optional[LiveVsShadow]:
    """None while the journal has no submitted run with orders."""
    snap = snap or read_journal(ctx)
    runs = [r for r in snap.runs if r["status"] == "submitted"]
    orders, equity = snap.orders, snap.equity
    if not runs or orders.empty:
        return None

    first_decision = pd.Timestamp(min(r["decision_date"] for r in runs))
    filled = orders[orders["status"] == "filled"]
    last_fill = (pd.Timestamp(filled["fill_date"].max()) if not filled.empty
                 else pd.Timestamp(max(r["fill_date"] for r in runs)))

    frames = load_frames(ctx)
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
    sh_key = {}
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
    sh_eq_df = pd.DataFrame(shadow.equity_curve)
    shadow_equity = (sh_eq_df.set_index(pd.to_datetime(sh_eq_df["date"]))["equity"] if not sh_eq_df.empty
                     else pd.Series(dtype=float))
    eq_rows = []
    if not equity.empty and not shadow_equity.empty:
        for r in equity.itertuples():
            d = pd.Timestamp(r.as_of_date)
            if d in shadow_equity.index:
                eq_rows.append({"date": r.as_of_date, "live_equity": r.equity, "shadow_equity": float(shadow_equity.loc[d]),
                                "diff_pct": r.equity / float(shadow_equity.loc[d]) - 1.0})
    eq_cmp = pd.DataFrame(eq_rows).drop_duplicates("date", keep="last") if eq_rows else pd.DataFrame()

    return LiveVsShadow(
        first_decision=first_decision, last_fill=last_fill, submitted_runs=len(runs), frames=frames, backtest=bt,
        shadow_equity=shadow_equity, orders_cmp=orders_cmp, fills=fills, eq_cmp=eq_cmp,
    )
