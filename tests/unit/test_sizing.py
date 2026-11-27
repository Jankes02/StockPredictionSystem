"""Tests for the shared order planner (src/utils/sizing.py)."""
import math

import numpy as np
import pandas as pd
import pytest

from src.utils.PortfolioSimulator import PortfolioSimulator
from src.utils.sizing import (
    CostModel,
    SizingConfig,
    cash_fraction_qty,
    inverse_vol_weight,
    plan_orders,
    realized_vol_series,
)

D = pd.Timestamp("2024-01-02")


def dec(symbol, action, score=1.0):
    return {"symbol": symbol, "action": action, "score": score,
            "confidence": min(abs(score), 1.0), "contributing_agents": []}


def test_cash_fraction_qty_matches_legacy_simulator_exactly():
    rng = np.random.default_rng(0)
    for _ in range(10_000):
        cash = float(rng.uniform(1, 2e6))
        price = float(rng.uniform(0.5, 5000))
        size = float(rng.choice([0.05, 0.1, 0.25, 1.0]))
        comm = float(rng.choice([0, 5, 39]))
        slip = float(rng.choice([0, 5, 20]))
        duty = float(rng.choice([0, 50]))
        sim = PortfolioSimulator(initial_cash=cash, position_size=size, commission_bps=comm,
                                 slippage_bps=slip, stamp_duty_bps=duty)
        sim._buy("X", price, D)
        legacy_qty = sim.positions["X"]["quantity"] if "X" in sim.positions else 0
        plan = plan_orders([dec("X", "BUY")], {}, cash, {"X": price},
                           sizing=SizingConfig(position_size=size), costs=CostModel(comm, slip, duty))
        planned_qty = plan[0].qty if plan else 0
        assert planned_qty == legacy_qty
        costs = CostModel(comm, slip, duty)
        raw = cash_fraction_qty(cash, size, costs.buy_fill(price), costs.buy_rate)
        assert raw >= planned_qty


def test_close_path_plan_reproduces_process_day():
    """Sequential sells then buys from projected cash == PortfolioSimulator.process_day."""
    costs = CostModel(39, 5, 0)
    sim = PortfolioSimulator(initial_cash=100_000, position_size=0.1, commission_bps=39, slippage_bps=5)
    sim.process_day(D, {"A": 50.0, "B": 20.0}, [dec("A", "BUY"), dec("B", "BUY")])
    positions = {s: p["quantity"] for s, p in sim.positions.items()}
    prices = {"A": 55.0, "B": 18.0, "C": 7.0, "E": 101.0}
    decisions = [dec("C", "BUY"), dec("A", "SELL", -1), dec("E", "BUY")]
    plan = plan_orders(decisions, positions, sim.cash, prices, sizing=SizingConfig(), costs=costs)
    sim.process_day(pd.Timestamp("2024-01-03"), prices, decisions)
    planned_buys = {o.symbol: o.qty for o in plan if o.side == "BUY"}
    assert planned_buys == {s: p["quantity"] for s, p in sim.positions.items() if s in ("C", "E")}
    assert [o.side for o in plan] == ["SELL", "BUY", "BUY"]


def test_equity_fraction_is_capped_by_cash():
    sizing = SizingConfig(mode="equity_fraction", position_size=0.1)
    # equity = 1_000 cash + 100 * 90 = 10_000 -> 10% = 1_000 = all the cash
    plan = plan_orders([dec("B", "BUY"), dec("C", "BUY")], {"A": 100}, 1_000.0,
                       {"A": 90.0, "B": 10.0, "C": 10.0}, sizing=sizing, costs=CostModel())
    assert [(o.symbol, o.qty) for o in plan] == [("B", 100)]  # C starved: no cash left


def test_inverse_vol_weight_clip():
    s = SizingConfig(mode="inverse_vol", position_size=0.1, vol_target=0.25, w_min=0.02, w_max=0.15)
    assert inverse_vol_weight(0.25, s) == pytest.approx(0.10)
    assert inverse_vol_weight(0.50, s) == pytest.approx(0.05)
    assert inverse_vol_weight(0.10, s) == pytest.approx(0.15)   # capped
    assert inverse_vol_weight(5.00, s) == pytest.approx(0.02)   # floored
    assert inverse_vol_weight(float("nan"), s) is None
    assert inverse_vol_weight(None, s) is None


def test_inverse_vol_sizing_and_missing_vol_skips_buy():
    sizing = SizingConfig(mode="inverse_vol", position_size=0.1, vol_target=0.25)
    plan = plan_orders([dec("A", "BUY"), dec("B", "BUY")], {}, 100_000.0, {"A": 100.0, "B": 100.0},
                       sizing=sizing, costs=CostModel(), vols={"A": 0.5})
    assert [(o.symbol, o.qty) for o in plan] == [("A", 50)]


def test_rank_by_score_and_max_positions():
    sizing = SizingConfig(mode="equity_fraction", position_size=0.1, rank_by_score=True, max_positions=2)
    decisions = [dec("A", "BUY", 0.4), dec("C", "BUY", 0.9), dec("B", "BUY", 0.9), dec("D", "BUY", 0.5)]
    marks = {"A": 10.0, "B": 10.0, "C": 10.0, "D": 10.0, "Z": 10.0}
    plan = plan_orders(decisions, {"Z": 10}, 50_000.0, marks, sizing=sizing, costs=CostModel())
    # one slot left after holding Z; best score wins, ties broken by symbol
    assert [o.symbol for o in plan] == ["B"]


def test_forced_sell_without_price_is_planned():
    plan = plan_orders([], {"A": 5}, 0.0, {}, sizing=SizingConfig(), costs=CostModel(),
                       forced_sells={"A": "universe_exit"})
    assert len(plan) == 1 and plan[0].side == "SELL" and plan[0].reason == "universe_exit"
    assert math.isnan(plan[0].est_price)


def test_buy_eligibility_and_held_symbols():
    plan = plan_orders([dec("A", "BUY"), dec("B", "BUY"), dec("C", "SELL", -1)], {"A": 1}, 10_000.0,
                       {"A": 1.0, "B": 1.0, "C": 1.0}, sizing=SizingConfig(), costs=CostModel(),
                       buy_eligible={"A"})
    assert plan == []


def test_price_buffer_reduces_planned_quantity():
    base = plan_orders([dec("A", "BUY")], {}, 100_000.0, {"A": 100.0}, sizing=SizingConfig(), costs=CostModel())
    buffered = plan_orders([dec("A", "BUY")], {}, 100_000.0, {"A": 100.0},
                           sizing=SizingConfig(price_buffer_bps=100), costs=CostModel())
    assert buffered[0].qty < base[0].qty


def test_realized_vol_series_is_annualised_and_causal():
    rng = np.random.default_rng(1)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))),
                      index=pd.bdate_range("2020-01-01", periods=300))
    vol = realized_vol_series(close, 60)
    assert vol.iloc[:60].isna().all()
    assert 0.12 < vol.iloc[-1] < 0.20
    altered = close.copy()
    altered.iloc[-1] *= 1.5
    assert realized_vol_series(altered, 60).iloc[-2] == vol.iloc[-2]


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        SizingConfig(mode="kelly")
