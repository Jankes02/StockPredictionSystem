"""
One daily cycle of the paper-trading bot.

The cycle reproduces the backtester's next_open path for a single session:
signals at the close of the decision date (same agents, same
`df.loc[:date]` call), DecisionAgent with the frozen (mode, min_confidence)
selection, decision filters, point-in-time universe eligibility and forced
exits, and the shared `plan_orders` sizing. The planned orders are sent as
market-on-open orders for the next session.

Safety: paper accounts only, kill-switch file, submission-window check,
idempotent client order ids (`<strategy>-<yyyymmdd>-<symbol>-<side>`),
order-count and order-size limits, never sells more than is held.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import pandas as pd

from src.agents.DecisionAgent import DecisionAgent
from src.live.broker import FINAL_ORDER_STATUSES, Broker, LiveTradingRefused
from src.live.clock import CycleDates, cycle_dates, in_submission_window
from src.live.journal import Journal
from src.utils.sizing import CostModel, PlannedOrder, SizingConfig, plan_orders
from src.utils.universe import Universe

FramesProvider = Callable[[pd.Timestamp], Dict[str, pd.DataFrame]]


@dataclass(frozen=True)
class LiveSettings:
    strategy_id: str = "sps"
    max_orders_per_run: int = 40
    max_order_notional_pct: float = 0.25     # of account equity
    open_after: str = "19:00"
    close_before: str = "09:20"
    kill_switch: Optional[Path] = None


@dataclass
class CycleReport:
    status: str
    decision_date: Optional[str] = None
    fill_date: Optional[str] = None
    orders: List[dict] = field(default_factory=list)
    message: str = ""


def client_order_id(strategy_id: str, decision_date: pd.Timestamp, symbol: str, side: str) -> str:
    return f"{strategy_id}-{pd.Timestamp(decision_date):%Y%m%d}-{symbol}-{side.lower()}"


def entity_for_symbol(universe: Universe, symbol: str, date: pd.Timestamp) -> Optional[str]:
    """Map a broker symbol back to a universe entity (prefer a current member)."""
    candidates = [e for e in universe.entities() if universe.alpaca_symbol(e) == symbol]
    if not candidates:
        return None
    current = [e for e in candidates if universe.is_member(e, date)]
    if current:
        return current[0]
    return max(candidates, key=lambda e: max(r.end or pd.Timestamp.max for r in universe.rows_for(e)))


def run_daily_cycle(
    *,
    broker: Broker,
    frames_provider: FramesProvider,
    universe: Universe,
    agents: Optional[Sequence] = None,
    agents_factory: Optional[Callable[[], Sequence]] = None,
    decision_agent: DecisionAgent,
    decision_filters_factory: Callable[[Dict[str, pd.DataFrame]], Sequence[Callable]],
    vols_factory: Callable[[Dict[str, pd.DataFrame]], Optional[pd.DataFrame]],
    sizing: SizingConfig,
    costs: CostModel,
    position_size: float,
    settings: LiveSettings,
    journal: Journal,
    now: pd.Timestamp,
    dry_run: bool = True,
    selection: Optional[Mapping] = None,
    ignore_window: bool = False,
) -> CycleReport:
    if settings.kill_switch is not None and Path(settings.kill_switch).exists():
        return CycleReport("killed", message=f"kill switch present: {settings.kill_switch}")
    if not getattr(broker, "is_paper", False):
        raise LiveTradingRefused("the bot only trades paper accounts")

    now = pd.Timestamp(now)
    sessions = broker.sessions(now.tz_convert("America/New_York").normalize().tz_localize(None) - pd.Timedelta(days=14),
                               now.tz_convert("America/New_York").normalize().tz_localize(None) + pd.Timedelta(days=14))
    dates: CycleDates = cycle_dates(now, sessions, open_after=settings.open_after, close_before=settings.close_before)
    d_str, f_str = str(dates.decision_date.date()), str(dates.fill_date.date())
    if not ignore_window and not in_submission_window(now, dates):
        return CycleReport("skipped_window", d_str, f_str,
                           message=f"outside submission window {dates.window_start} .. {dates.window_end}")
    if not dry_run and journal.submitted_run_exists(d_str):
        return CycleReport("skipped_done", d_str, f_str, message="orders for this session were already submitted")

    run_id = journal.start_run(d_str, f_str, dry_run, dict(selection or {}))
    try:
        # 1) reconcile earlier orders and record the account
        for cid in journal.pending_order_ids(FINAL_ORDER_STATUSES):
            o = broker.order_by_client_id(cid)
            if o is not None:
                journal.update_order(cid, status=o.status, broker_order_id=o.broker_order_id,
                                     filled_qty=o.filled_qty, filled_avg_price=o.filled_avg_price,
                                     filled_at=o.filled_at)
        account = broker.account()
        journal.log_equity(d_str, account.equity, account.cash, account.buying_power)

        # 2) positions, then data up to the decision date (held names included)
        decision_date = dates.decision_date
        broker_positions = broker.positions()
        if hasattr(frames_provider, "held_symbols"):
            frames_provider.held_symbols = set(broker_positions)
        frames = frames_provider(dates.decision_date)
        if agents_factory is not None:      # agents that load data files are built after the refresh
            agents = agents_factory()
        if agents is None:
            raise ValueError("pass agents or agents_factory")
        held: Dict[str, int] = {}
        unknown = []
        for symbol, pos in broker_positions.items():
            entity = entity_for_symbol(universe, symbol, decision_date)
            if entity is None:
                unknown.append(symbol)
            else:
                held[entity] = int(pos.qty)

        members_now = set(universe.members(decision_date))
        members_next = set(universe.members(dates.fill_date))
        considered = sorted((members_now | set(held)) & set(frames))
        fresh = {e for e in considered if len(frames[e]) and frames[e].index[-1] == decision_date}

        # 3) signals (same call as the backtester's precompute) and decisions
        signals = []
        for entity in considered:
            if entity not in fresh:
                continue
            data = frames[entity].loc[:decision_date]
            if len(data) < 2:
                continue
            signals.extend(agent.generate_signal(data, entity) for agent in agents)
        journal.log_signals(run_id, signals)
        raw_decisions = decision_agent.decide(signals)
        decisions = raw_decisions
        for flt in decision_filters_factory(frames):
            decisions = flt(decision_date, decisions)
        journal.log_decisions(run_id, raw_decisions, decisions)

        # 4) eligibility, forced exits, corporate actions on the fill date
        symbols_of = {e: universe.alpaca_symbol(e) for e in set(considered) | set(held)}
        blocked = broker.corporate_action_symbols(dates.fill_date, symbols_of.values())
        blocked_entities = {e for e, s in symbols_of.items() if s in blocked}
        eligible = (members_now & members_next & fresh) - blocked_entities
        forced = {e: "universe_exit" for e in held if e not in members_next and e not in blocked_entities}

        marks = {e: float(frames[e]["Close"].iloc[-1]) for e in fresh}
        vols_t = None
        vols = vols_factory(frames)
        if vols is not None and decision_date in vols.index:
            vols_t = {s: float(v) for s, v in vols.loc[decision_date].items() if pd.notna(v)}

        positions = {e: q for e, q in held.items() if e not in blocked_entities}
        plan = plan_orders(
            [d for d in decisions if d["symbol"] not in blocked_entities],
            positions, account.cash, marks,
            sizing=replace(sizing, position_size=position_size), costs=costs,
            vols=vols_t, buy_eligible=eligible, forced_sells=forced,
        )

        # 5) safety limits
        if len(plan) > settings.max_orders_per_run:
            raise RuntimeError(f"{len(plan)} orders exceed max_orders_per_run={settings.max_orders_per_run}")
        for o in plan:
            if o.side == "SELL" and o.qty > positions.get(o.symbol, 0):
                raise RuntimeError(f"sell of {o.qty} {o.symbol} exceeds the held quantity")
            if o.side == "BUY" and o.qty * o.est_price > settings.max_order_notional_pct * account.equity:
                raise RuntimeError(f"buy of {o.symbol} exceeds max_order_notional_pct")

        # 6) submit: sells first, then buys
        report_orders = []
        for o in sorted(plan, key=lambda x: 0 if x.side == "SELL" else 1):
            symbol = symbols_of.get(o.symbol, o.symbol)
            side = o.side.lower()
            cid = client_order_id(settings.strategy_id, decision_date, symbol, side)
            journal.log_order(run_id, client_order_id=cid, decision_date=d_str, fill_date=f_str,
                              entity=o.symbol, symbol=symbol, side=side, qty=o.qty,
                              est_price=o.est_price, reason=o.reason)
            status = "planned"
            if not dry_run:
                placed = broker.submit_market_on_open(symbol, o.qty, side, cid)
                status = placed.status
                journal.update_order(cid, status=placed.status, broker_order_id=placed.broker_order_id)
            report_orders.append({"client_order_id": cid, "entity": o.symbol, "symbol": symbol, "side": side,
                                  "qty": o.qty, "est_price": o.est_price, "reason": o.reason, "status": status})

        message = []
        if unknown:
            message.append(f"ignored positions not in the universe: {sorted(unknown)}")
        if blocked_entities:
            message.append(f"skipped (corporate action on fill date): {sorted(blocked_entities)}")
        stale = sorted(set(considered) - fresh)
        if stale:
            message.append(f"no bar on the decision date: {stale}")
        status = "dry_run" if dry_run else "submitted"
        journal.finish_run(run_id, status, "; ".join(message))
        return CycleReport(status, d_str, f_str, report_orders, "; ".join(message))
    except Exception as exc:
        journal.finish_run(run_id, "error", repr(exc))
        raise
