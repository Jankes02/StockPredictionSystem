from dataclasses import replace
from typing import Dict, List, Optional, Sequence

import pandas as pd

from src.agents.base.AgentSignal import AgentSignal
from src.agents.base.BaseAgent import BaseAgent
from src.agents.DecisionAgent import DecisionAgent
from src.utils.engine import EngineOptions, trading_calendar
from src.utils.PortfolioSimulator import PortfolioSimulator
from src.utils.sizing import CostModel, PlannedOrder, plan_orders


SignalsBySymbolByDate = Dict[pd.Timestamp, Dict[str, List[AgentSignal]]]


def _common_dates(data_by_symbol: Dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    symbols = list(data_by_symbol.keys())
    common = data_by_symbol[symbols[0]].index
    for sym in symbols[1:]:
        common = common.intersection(data_by_symbol[sym].index)
    return common.sort_values()


def precompute_signals(
    agents: Sequence[BaseAgent],
    data_by_symbol: Dict[str, pd.DataFrame],
    *,
    calendar: Optional[pd.DatetimeIndex] = None,
    cache=None,
) -> SignalsBySymbolByDate:
    """
    Precompute per-date signals for every (agent, symbol) pair using the full
    price history. Because each agent's signal at date t depends only on
    data up to t, this introduces no lookahead leakage when the resulting
    table is later queried over a sub-window.

    With the defaults (`calendar=None`, `cache=None`) this is the published
    loop, verbatim. A `calendar` (master trading calendar) and/or a
    `SignalCache` switch to the per-series path, which produces an identical
    table on the intersection calendar and, on a master calendar, emits
    signals for a symbol only on dates where it has a bar.
    """
    if calendar is None and cache is None:
        signals: SignalsBySymbolByDate = {}
        if not data_by_symbol:
            return signals

        common = _common_dates(data_by_symbol)
        for date in common:
            by_symbol: Dict[str, List[AgentSignal]] = {}
            for symbol, df in data_by_symbol.items():
                data = df.loc[:date]
                if len(data) < 2:
                    continue
                by_symbol[symbol] = [agent.generate_signal(data, symbol) for agent in agents]
            signals[date] = by_symbol
        return signals

    return _precompute_from_series(agents, data_by_symbol, calendar=calendar, cache=cache)


def _precompute_from_series(
    agents: Sequence[BaseAgent],
    data_by_symbol: Dict[str, pd.DataFrame],
    *,
    calendar: Optional[pd.DatetimeIndex],
    cache,
) -> SignalsBySymbolByDate:
    from src.utils.signal_cache import compute_signal_series

    signals: SignalsBySymbolByDate = {}
    if not data_by_symbol:
        return signals

    agents = list(agents)
    if cache is not None:
        series = cache.get_many(agents, data_by_symbol)
    else:
        series = {
            (ai, symbol): compute_signal_series(agent, symbol, df)
            for symbol, df in data_by_symbol.items()
            for ai, agent in enumerate(agents)
        }

    dates = _common_dates(data_by_symbol) if calendar is None else trading_calendar(data_by_symbol, calendar)
    positions = {
        symbol: {d: i for i, d in enumerate(df.index)} for symbol, df in data_by_symbol.items()
    }
    for date in dates:
        by_symbol: Dict[str, List[AgentSignal]] = {}
        for symbol, df in data_by_symbol.items():
            pos = positions[symbol].get(date)
            if pos is None:
                continue  # no bar for this symbol on this session
            if agents:
                if not series[(0, symbol)].valid[pos]:
                    continue  # legacy: len(df.loc[:date]) < 2
            elif len(df.loc[:date]) < 2:
                continue
            row: List[AgentSignal] = []
            for ai, agent in enumerate(agents):
                s = series[(ai, symbol)]
                value = int(s.signal[pos])
                conf = float(s.confidence[pos])
                row.append({
                    "symbol": symbol,
                    "agent": agent.name,
                    "signal": value,
                    # BaseAgent._neutral_signal emits an int 0 confidence
                    "confidence": 0 if (value == 0 and conf == 0.0) else conf,
                    "kind": agent.kind,
                })
            by_symbol[symbol] = row
        signals[date] = by_symbol
    return signals


def backtest_portfolio_daily(
    agents: Sequence[BaseAgent],
    data_by_symbol: Dict[str, pd.DataFrame],
    initial_cash: float = 100_000,
    position_size: float = 0.1,
    decision_agent: Optional[DecisionAgent] = None,
    commission_bps: float = 0.0,
    slippage_bps: float = 0.0,
    stamp_duty_bps: float = 0.0,
    precomputed_signals: Optional[SignalsBySymbolByDate] = None,
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None,
    agent_filter: Optional[Sequence[str]] = None,
    *,
    engine: Optional[EngineOptions] = None,
) -> PortfolioSimulator:
    """
    Run a daily multi-agent backtest.

    If `precomputed_signals` is provided, per-day signals are reused from that
    table instead of re-calling each agent. `start_date` and `end_date` bound
    the trading window (inclusive). `agent_filter`, when given, keeps only
    signals whose `agent` field matches one of the listed names (useful for
    ablation and single-agent baselines).

    `engine` (EngineOptions) enables the extended path: next-open execution,
    a master calendar with point-in-time universe membership, alternative
    sizing rules and decision filters. Without it (or with all defaults) the
    published loop below runs unchanged.
    """
    simulator_kwargs = {
        "initial_cash": initial_cash,
        "position_size": position_size,
        "commission_bps": commission_bps,
        "slippage_bps": slippage_bps,
        "stamp_duty_bps": stamp_duty_bps,
    }

    if engine is not None and not engine.is_legacy():
        return _run_engine(
            agents=agents,
            data_by_symbol=data_by_symbol,
            decision_agent=decision_agent or DecisionAgent(mode="aggressive"),
            simulator_kwargs=simulator_kwargs,
            precomputed_signals=precomputed_signals,
            start_date=start_date,
            end_date=end_date,
            agent_filter=agent_filter,
            engine=engine,
        )

    if not data_by_symbol:
        return PortfolioSimulator(**simulator_kwargs)

    decision_agent = decision_agent or DecisionAgent(mode="aggressive")
    portfolio = PortfolioSimulator(**simulator_kwargs)

    symbols = list(data_by_symbol.keys())
    dates = _common_dates(data_by_symbol)
    if start_date is not None:
        dates = dates[dates >= pd.Timestamp(start_date)]
    if end_date is not None:
        dates = dates[dates <= pd.Timestamp(end_date)]

    allowed_agents = set(agent_filter) if agent_filter is not None else None

    for date in dates:
        daily_signals: List[AgentSignal] = []

        if precomputed_signals is not None:
            by_symbol = precomputed_signals.get(date, {})
            for symbol in symbols:
                for sig in by_symbol.get(symbol, []):
                    if allowed_agents is None or sig["agent"] in allowed_agents:
                        daily_signals.append(sig)
        else:
            for symbol in symbols:
                data = data_by_symbol[symbol].loc[:date]
                if len(data) < 2:
                    continue
                for agent in agents:
                    if allowed_agents is not None and agent.name not in allowed_agents:
                        continue
                    daily_signals.append(agent.generate_signal(data, symbol))

        decisions = decision_agent.decide(daily_signals)

        prices = {
            symbol: float(data_by_symbol[symbol].loc[date]["Close"])
            for symbol in symbols
            if date in data_by_symbol[symbol].index
        }

        portfolio.process_day(date, prices, decisions)

    return portfolio


# ---------------------------------------------------------------------------
# Extended path: plan orders with the shared planner, execute them at the
# close of t (close) or at the open of t+1 (next_open).
# ---------------------------------------------------------------------------

def _price_table(data_by_symbol: Dict[str, pd.DataFrame], column: str) -> Dict[str, Dict[pd.Timestamp, float]]:
    table: Dict[str, Dict[pd.Timestamp, float]] = {}
    for symbol, df in data_by_symbol.items():
        if column not in df.columns:
            table[symbol] = {}
            continue
        col = df[column]
        table[symbol] = {d: float(v) for d, v in zip(df.index, col) if pd.notna(v)}
    return table


def _run_engine(
    *,
    agents: Sequence[BaseAgent],
    data_by_symbol: Dict[str, pd.DataFrame],
    decision_agent: DecisionAgent,
    simulator_kwargs: Dict,
    precomputed_signals: Optional[SignalsBySymbolByDate],
    start_date: Optional[pd.Timestamp],
    end_date: Optional[pd.Timestamp],
    agent_filter: Optional[Sequence[str]],
    engine: EngineOptions,
) -> PortfolioSimulator:
    portfolio = PortfolioSimulator(**simulator_kwargs)
    if not data_by_symbol:
        return portfolio

    costs = CostModel(
        commission_bps=simulator_kwargs["commission_bps"],
        slippage_bps=simulator_kwargs["slippage_bps"],
        stamp_duty_bps=simulator_kwargs["stamp_duty_bps"],
    )
    sizing = replace(engine.sizing, position_size=simulator_kwargs["position_size"])
    if engine.execution == "close":
        sizing = replace(sizing, price_buffer_bps=0.0)  # orders fill at the marks themselves

    symbols = list(data_by_symbol.keys())
    all_dates = trading_calendar(data_by_symbol, engine.calendar)
    dates = all_dates
    if start_date is not None:
        dates = dates[dates >= pd.Timestamp(start_date)]
    if end_date is not None:
        dates = dates[dates <= pd.Timestamp(end_date)]

    signals = precomputed_signals
    if signals is None:
        signals = precompute_signals(agents, data_by_symbol, calendar=engine.calendar)

    closes = _price_table(data_by_symbol, "Close")
    opens = _price_table(data_by_symbol, "Open") if engine.execution == "next_open" else {}
    last_bar = {s: df.index.max() for s, df in data_by_symbol.items()}
    allowed_agents = set(agent_filter) if agent_filter is not None else None
    universe = engine.universe
    missing_sessions: Dict[str, int] = {}

    pending: List[PlannedOrder] = []
    for i, date in enumerate(dates):
        # 1) next_open: fill yesterday's plan at today's open
        if engine.execution == "next_open" and pending:
            fills = {s: opens[s][date] for s in {o.symbol for o in pending} if date in opens.get(s, {})}
            portfolio.execute_orders(
                date, pending, fills,
                fallback_prices=portfolio.last_prices,
                buy_shortfall=engine.buy_shortfall,
            )
            pending = []

        # 2) decisions from the precomputed signal table
        by_symbol = signals.get(date, {})
        daily_signals: List[AgentSignal] = []
        for symbol in symbols:
            for sig in by_symbol.get(symbol, []):
                if allowed_agents is None or sig["agent"] in allowed_agents:
                    daily_signals.append(sig)
        decisions = decision_agent.decide(daily_signals)
        for flt in engine.decision_filters:
            decisions = flt(date, decisions)

        marks = {s: closes[s][date] for s in symbols if date in closes[s]}

        # 3) eligibility and forced exits
        next_date = dates[i + 1] if i + 1 < len(dates) else None
        if universe is not None:
            members_now = set(universe.members(date))
            members_next = set(universe.members(next_date)) if next_date is not None else members_now
            eligible = members_now & members_next if engine.execution == "next_open" else members_now
        else:
            members_next = None
            eligible = None
        forced: Dict[str, str] = {}
        for symbol in portfolio.positions:
            if symbol not in marks:
                missing_sessions[symbol] = missing_sessions.get(symbol, 0) + 1
            else:
                missing_sessions[symbol] = 0
            if members_next is not None and next_date is not None and symbol not in members_next:
                forced[symbol] = "universe_exit"
            elif symbol in last_bar and date > last_bar[symbol]:
                forced[symbol] = "delisted"
            elif missing_sessions[symbol] > engine.stale_exit_sessions:
                forced[symbol] = "stale_exit"

        vols_t = None
        if engine.vols is not None and date in engine.vols.index:
            row = engine.vols.loc[date]
            vols_t = {s: float(v) for s, v in row.items() if pd.notna(v)}

        positions = {s: p["quantity"] for s, p in portfolio.positions.items()}
        plan = plan_orders(
            decisions, positions, portfolio.cash, marks,
            sizing=sizing, costs=costs, vols=vols_t,
            buy_eligible=eligible, forced_sells=forced,
        )

        # 4) execute (close) or queue for the next open
        if engine.execution == "close":
            portfolio.execute_orders(
                date, plan, marks,
                fallback_prices=portfolio.last_prices,
                buy_shortfall="skip",
            )
        elif next_date is not None:
            pending = plan
        else:
            portfolio.dropped_orders.extend((date, o, "window_end") for o in plan)

        portfolio.mark(date, marks)

    return portfolio
