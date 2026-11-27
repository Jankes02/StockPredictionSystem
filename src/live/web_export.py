"""
Build live.json for the public site from the bot's journal.

Runs on the bot's machine (it needs the local Alpaca data). Like the research
export, it publishes derived output only:

* equity of the paper account and of the shadow backtest, normalised to 1.0;
* summary metrics in percent, never in dollars;
* the latest signals (discrete vote and confidence) and decisions;
* holdings as tickers with weights rounded to whole percent;
* orders as date, ticker, side and status (no quantities, no prices);
* run dates and statuses (no free-text messages).
"""
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from src.live.report import JournalSnapshot, compare_live_vs_shadow, load_frames, read_journal
from src.live.setup import LiveContext

MAX_RUNS = 60
MAX_ORDERS = 200
CURVE_DECIMALS = 5


def _curve(series: pd.Series) -> List[Dict[str, Any]]:
    series = series.dropna()
    if series.empty or not series.iloc[0]:
        return []
    base = float(series.iloc[0])
    return [{"date": pd.Timestamp(d).strftime("%Y-%m-%d"), "value": round(float(v) / base, CURVE_DECIMALS)}
            for d, v in series.items()]


def _max_drawdown(curve: List[Dict[str, Any]]) -> Optional[float]:
    if len(curve) < 2:
        return None
    peak, worst = -math.inf, 0.0
    for p in curve:
        peak = max(peak, p["value"])
        worst = min(worst, p["value"] / peak - 1.0)
    return round(worst, 6)


def _live_equity(snap: JournalSnapshot) -> pd.Series:
    """Broker equity by as-of date (last snapshot of each date)."""
    if snap.equity.empty:
        return pd.Series(dtype=float)
    eq = snap.equity.sort_values("recorded_utc").drop_duplicates("as_of_date", keep="last")
    return eq.set_index(pd.to_datetime(eq["as_of_date"]))["equity"].astype(float)


def _holdings(snap: JournalSnapshot, frames: Dict[str, pd.DataFrame], equity: Optional[float]) -> List[Dict[str, Any]]:
    """Net filled quantity per entity, valued at the latest local close, as rounded weights."""
    if snap.orders.empty or not equity:
        return []
    filled = snap.orders[snap.orders["filled_qty"].fillna(0) > 0]
    qty: Dict[str, float] = {}
    symbol: Dict[str, str] = {}
    for r in filled.itertuples():
        sign = 1.0 if r.side == "buy" else -1.0
        qty[r.entity] = qty.get(r.entity, 0.0) + sign * float(r.filled_qty)
        symbol[r.entity] = r.symbol
    out = []
    for entity, q in qty.items():
        df = frames.get(entity)
        if q <= 0 or df is None or df.empty:
            continue
        weight = round(q * float(df["Close"].iloc[-1]) / equity, 2)
        if weight > 0:
            out.append({"symbol": symbol[entity], "weight": weight})
    return sorted(out, key=lambda h: -h["weight"])


def _latest_run(snap: JournalSnapshot) -> Optional[dict]:
    with_signals = set(snap.signals["run_id"]) if not snap.signals.empty else set()
    candidates = [r for r in snap.runs if r["run_id"] in with_signals]
    # prefer the latest real (non-dry-run) cycle, fall back to the latest dry run
    real = [r for r in candidates if not r["dry_run"]]
    pool = real or candidates
    return max(pool, key=lambda r: r["run_id"]) if pool else None


def build_live_document(ctx: LiveContext, forward_test_not_before: Optional[str]) -> Dict[str, Any]:
    snap = read_journal(ctx)
    res = compare_live_vs_shadow(ctx, snap)
    frames = res.frames if res else load_frames(ctx)

    live_eq = _live_equity(snap)
    live_curve = _curve(live_eq)
    shadow_curve: List[Dict[str, Any]] = []
    if res is not None and not res.shadow_equity.empty and not live_eq.empty:
        shadow_curve = _curve(res.shadow_equity[res.shadow_equity.index >= live_eq.index[0]])

    latest = _latest_run(snap)
    signals: List[Dict[str, Any]] = []
    decisions: List[Dict[str, Any]] = []
    if latest:
        sig = snap.signals[snap.signals["run_id"] == latest["run_id"]]
        signals = [{"symbol": r.symbol, "agent": r.agent, "signal": int(r.signal),
                    "confidence": round(float(r.confidence), 2)} for r in sig.itertuples()]
        dec = snap.decisions[snap.decisions["run_id"] == latest["run_id"]]
        decisions = [{"symbol": r.symbol, "action": r.action, "score": round(float(r.score), 2),
                      "filtered": bool(r.filtered)} for r in dec.itertuples()]

    runs = sorted(snap.runs, key=lambda r: r["run_id"], reverse=True)[:MAX_RUNS]
    orders = snap.orders.sort_values("submitted_utc", ascending=False).head(MAX_ORDERS) if not snap.orders.empty else snap.orders

    live_total = live_curve[-1]["value"] - 1.0 if live_curve else None
    shadow_total = shadow_curve[-1]["value"] - 1.0 if shadow_curve else None
    # Only sessions the shadow backtest already covers can be compared (an order
    # for tomorrow's open has no shadow counterpart yet).
    matched = compared = 0
    if res is not None and not res.orders_cmp.empty and not res.shadow_equity.empty:
        last_shadow = res.shadow_equity.index.max()
        cmp = res.orders_cmp[pd.to_datetime(res.orders_cmp["fill_date"]) <= last_shadow]
        matched, compared = int(cmp["match"].sum()), len(cmp)
    selection = ctx.selection

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selection": {"mode": selection.get("mode"), "min_confidence": selection.get("min_confidence"),
                      "selected_utc": selection.get("selected_utc")},
        "forward_test_not_before": forward_test_not_before,
        "metrics": {
            "sessions": len(live_curve),
            "live_total_return": None if live_total is None else round(live_total, 6),
            "shadow_total_return": None if shadow_total is None else round(shadow_total, 6),
            "live_max_drawdown": _max_drawdown(live_curve),
            "orders_matching_shadow": matched,
            "orders_compared": compared,
        },
        "curves": {k: v for k, v in (("live", live_curve), ("shadow", shadow_curve)) if v},
        "latest": None if not latest else {
            "decision_date": latest["decision_date"], "fill_date": latest["fill_date"],
            "status": latest["status"], "dry_run": bool(latest["dry_run"]),
            "signals": signals, "decisions": decisions,
        },
        "holdings": _holdings(snap, frames, float(live_eq.iloc[-1]) if not live_eq.empty else None),
        "orders": [{"decision_date": r.decision_date, "fill_date": r.fill_date, "symbol": r.symbol,
                    "side": r.side, "status": r.status} for r in orders.itertuples()],
        "runs": [{"decision_date": r["decision_date"], "fill_date": r["fill_date"], "status": r["status"],
                  "dry_run": bool(r["dry_run"]), "started_utc": r["started_utc"]} for r in runs],
    }
