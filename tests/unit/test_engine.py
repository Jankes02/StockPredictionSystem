"""Tests for the extended backtest path (planner + executor)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import build_agents, get_data_dir, load_config
from main import load_price_data
from src.agents.base.BaseAgent import BaseAgent
from src.agents.DecisionAgent import DecisionAgent
from src.utils.backtesting import backtest_portfolio_daily, precompute_signals
from src.utils.engine import EngineOptions
from src.utils.sizing import SizingConfig
from src.utils.universe import MembershipRow, Universe
from tests.helpers import require_data

REPO = Path(__file__).resolve().parents[2]


class ScriptedAgent(BaseAgent):
    """Emits +1/-1 with confidence 1 on scripted (symbol, date) pairs."""
    name = "scripted"
    kind = "momentum"

    def __init__(self, script):
        self.script = dict(script)

    def generate_signal(self, data, symbol):
        s = self.script.get((symbol, data.index[-1]), 0)
        return self._pack(symbol, s, 1.0) if s else self._neutral_signal(symbol)


DATES = pd.bdate_range("2024-01-01", periods=10)


def _frame(open_, close, dates=DATES):
    return pd.DataFrame({"Open": open_, "High": close, "Low": open_, "Close": close, "Volume": 1.0}, index=dates)


def _panel():
    a = _frame(np.arange(10, 20, dtype=float), np.arange(10.5, 20.5, dtype=float))
    b = _frame(np.full(10, 50.0), np.full(10, 51.0))
    return {"A": a, "B": b}


def _run(data, script, engine, **kw):
    agent = ScriptedAgent(script)
    return backtest_portfolio_daily(
        agents=[agent], data_by_symbol=data,
        decision_agent=DecisionAgent(mode="aggressive", min_confidence=0.0),
        initial_cash=kw.pop("initial_cash", 10_000.0), position_size=kw.pop("position_size", 0.5),
        engine=engine, **kw,
    )


# ---------- equivalence with the published path ----------

@pytest.fixture(scope="module")
def wig_subset():
    require_data("wig20")
    cfg = load_config(REPO / "config.yaml")
    data = load_price_data(get_data_dir(cfg), ["PKO", "PZU", "KGH", "CDR", "PKN"])
    data = {s: df.iloc[:420] for s, df in data.items()}
    agents = build_agents(cfg)
    return agents, data, precompute_signals(agents, data)


@pytest.mark.parametrize("mode,mc", [("aggressive", 0.0), ("aggressive", 0.05), ("aggressive", 0.2)])
def test_planner_close_path_reproduces_legacy(wig_subset, mode, mc):
    agents, data, signals = wig_subset
    common = dict(
        agents=agents, data_by_symbol=data, initial_cash=100_000, position_size=0.1,
        commission_bps=39, slippage_bps=5, precomputed_signals=signals,
    )
    legacy = backtest_portfolio_daily(decision_agent=DecisionAgent(mode=mode, min_confidence=mc), **common)
    engine = backtest_portfolio_daily(
        decision_agent=DecisionAgent(mode=mode, min_confidence=mc),
        engine=EngineOptions(force_engine=True), **common,
    )
    assert len(legacy.trades) > 0
    assert engine.trades == legacy.trades
    assert engine.equity_curve == legacy.equity_curve


def test_default_engine_options_are_legacy():
    assert EngineOptions().is_legacy()
    assert EngineOptions(sizing=SizingConfig(position_size=0.2)).is_legacy()
    assert not EngineOptions(execution="next_open").is_legacy()
    assert not EngineOptions(force_engine=True).is_legacy()


# ---------- next_open semantics ----------

def test_fill_at_next_open_with_slippage():
    data = _panel()
    p = _run(data, {("A", DATES[2]): 1}, EngineOptions(execution="next_open"), slippage_bps=10)
    (trade,) = p.trades
    assert trade["date"] == DATES[3]
    assert trade["price"] == pytest.approx(data["A"]["Open"].iloc[3] * 1.001)


def test_quantity_fixed_at_decision_close_with_buffer():
    data = _panel()
    engine = EngineOptions(execution="next_open", sizing=SizingConfig(price_buffer_bps=100))
    p = _run(data, {("A", DATES[2]): 1}, engine, initial_cash=10_000.0, position_size=0.5)
    planned_price = data["A"]["Close"].iloc[2] * 1.01
    assert p.trades[0]["quantity"] == int(5_000.0 // planned_price)


def test_first_day_has_no_fills_and_last_day_decisions_are_dropped():
    data = _panel()
    # A's signal on DATES[2] lies before the window: a fresh run carries nothing in.
    script = {("A", DATES[2]): 1, ("A", DATES[3]): 1, ("B", DATES[-1]): 1}
    p = _run(data, script, EngineOptions(execution="next_open"), start_date=DATES[3])
    assert p.equity_curve[0]["date"] == DATES[3]
    assert p.equity_curve[0]["equity"] == 10_000.0
    assert [t["date"] for t in p.trades] == [DATES[4]]
    assert any(reason == "window_end" for _, _, reason in p.dropped_orders)


def test_no_signal_on_a_symbols_first_bar():
    """Published rule: an agent needs at least two bars (len(data) >= 2)."""
    data = _panel()
    p = _run(data, {("A", DATES[0]): 1}, EngineOptions(execution="next_open"))
    assert p.trades == []


def test_missing_open_drops_the_order():
    data = _panel()
    data["A"].loc[DATES[3], "Open"] = np.nan
    p = _run(data, {("A", DATES[2]): 1}, EngineOptions(execution="next_open"))
    assert p.trades == []
    assert any(reason == "no_price" for _, _, reason in p.dropped_orders)


def test_gap_up_shortfall_policy():
    a = _frame(np.array([10.0, 10, 10, 30, 30, 30, 30, 30, 30, 30]), np.full(10, 10.0))
    data = {"A": a}
    allow = _run(data, {("A", DATES[2]): 1}, EngineOptions(execution="next_open"), initial_cash=1_000.0, position_size=1.0)
    skip = _run(data, {("A", DATES[2]): 1}, EngineOptions(execution="next_open", buy_shortfall="skip"),
                initial_cash=1_000.0, position_size=1.0)
    assert allow.trades and allow.cash_min < 0
    assert skip.trades == []


def test_sell_then_buy_at_next_open():
    data = _panel()
    script = {("A", DATES[1]): 1, ("A", DATES[4]): -1, ("B", DATES[4]): 1}
    p = _run(data, script, EngineOptions(execution="next_open"))
    assert [(t["symbol"], t["action"], t["date"]) for t in p.trades] == [
        ("A", "BUY", DATES[2]), ("A", "SELL", DATES[5]), ("B", "BUY", DATES[5]),
    ]


def test_each_run_starts_flat():
    data = _panel()
    p1 = _run(data, {("A", DATES[1]): 1}, EngineOptions(execution="next_open"), end_date=DATES[4])
    p2 = _run(data, {("A", DATES[1]): 1}, EngineOptions(execution="next_open"), start_date=DATES[5])
    assert p1.positions and not p2.positions and p2.trades == []


# ---------- calendar, universe, forced exits ----------

def _universe(rows):
    return Universe([MembershipRow(e, e, e, (), pd.Timestamp(s), pd.Timestamp(t) if t else None) for e, s, t in rows])


def test_buy_needs_membership_today_and_next_session():
    data = _panel()
    uni = _universe([("A", DATES[0], DATES[3]), ("B", DATES[0], None)])
    engine = EngineOptions(execution="next_open", universe=uni, calendar=DATES)
    p = _run(data, {("A", DATES[3]): 1, ("B", DATES[3]): 1}, engine)
    assert [t["symbol"] for t in p.trades] == ["B"]  # A leaves the index after DATES[3]


def test_universe_exit_forces_sale_at_next_open():
    data = _panel()
    uni = _universe([("A", DATES[0], DATES[5]), ("B", DATES[0], None)])
    engine = EngineOptions(execution="next_open", universe=uni, calendar=DATES)
    p = _run(data, {("A", DATES[1]): 1}, engine)
    sells = [t for t in p.trades if t["action"] == "SELL"]
    assert [(t["symbol"], t["date"]) for t in sells] == [("A", DATES[6])]


def test_delisted_holding_is_sold_at_last_close_and_marked_meanwhile():
    a = _frame(np.arange(10, 16, dtype=float), np.arange(10.5, 16.5, dtype=float), DATES[:6])
    b = _frame(np.full(10, 50.0), np.full(10, 51.0))
    data = {"A": a, "B": b}
    engine = EngineOptions(execution="next_open", calendar=DATES)
    p = _run(data, {("A", DATES[1]): 1}, engine)
    qty = p.trades[0]["quantity"]
    # last bar of A is DATES[5]; equity on DATES[5] marks A at its close
    eq = {e["date"]: e for e in p.equity_curve}
    assert eq[DATES[5]]["equity"] == pytest.approx(eq[DATES[5]]["cash"] + qty * 15.5)
    sell = [t for t in p.trades if t["action"] == "SELL"][0]
    assert sell["date"] == DATES[7]                        # decided DATES[6], filled next session
    assert sell["price"] == pytest.approx(15.5)            # fallback: last known close (no slippage set)


def test_master_calendar_signals_only_on_bar_dates():
    a = _frame(np.arange(10, 15, dtype=float), np.arange(10.5, 15.5, dtype=float), DATES[[0, 1, 2, 4, 5]])
    data = {"A": a, "B": _panel()["B"]}
    agent = ScriptedAgent({})
    sig = precompute_signals([agent], data, calendar=DATES)
    assert "A" not in sig[DATES[3]] and "A" in sig[DATES[4]]
    assert "B" in sig[DATES[3]]


def test_close_execution_with_universe_exits_at_close():
    data = _panel()
    uni = _universe([("A", DATES[0], DATES[5]), ("B", DATES[0], None)])
    engine = EngineOptions(execution="close", universe=uni, calendar=DATES)
    p = _run(data, {("A", DATES[1]): 1}, engine)
    sells = [t for t in p.trades if t["action"] == "SELL"]
    assert [(t["symbol"], t["date"]) for t in sells] == [("A", DATES[5])]
