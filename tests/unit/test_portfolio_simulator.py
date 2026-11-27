"""Characterisation tests for PortfolioSimulator (published behaviour)."""
import math

import pandas as pd
import pytest

from src.utils.PortfolioSimulator import BPS, PortfolioSimulator

D1 = pd.Timestamp("2024-01-02")
D2 = pd.Timestamp("2024-01-03")


def buy(symbol):
    return {"symbol": symbol, "action": "BUY", "score": 1.0, "confidence": 1.0, "contributing_agents": []}


def sell(symbol):
    return {"symbol": symbol, "action": "SELL", "score": -1.0, "confidence": 1.0, "contributing_agents": []}


def test_buy_sizes_against_a_fraction_of_current_cash():
    sim = PortfolioSimulator(initial_cash=100_000, position_size=0.1, commission_bps=39, slippage_bps=5)
    sim.process_day(D1, {"AAA": 100.0}, [buy("AAA")])
    fill = 100.0 * (1.0 + 5 * BPS)
    rate = 39 * BPS
    qty = int((100_000 * 0.1 / (1.0 + rate)) // fill)
    assert sim.positions["AAA"]["quantity"] == qty == 99
    assert sim.cash == pytest.approx(100_000 - qty * fill * (1.0 + rate))
    assert sim.trades[0]["price"] == pytest.approx(fill)


def test_allocations_shrink_geometrically_with_remaining_cash():
    sim = PortfolioSimulator(initial_cash=100_000, position_size=0.1)
    sim.process_day(D1, {"AAA": 1.0, "BBB": 1.0}, [buy("AAA"), buy("BBB")])
    assert sim.positions["AAA"]["quantity"] == 10_000
    assert sim.positions["BBB"]["quantity"] == 9_000


def test_no_pyramiding_and_sell_when_flat_is_ignored():
    sim = PortfolioSimulator(initial_cash=100_000, position_size=0.1)
    sim.process_day(D1, {"AAA": 10.0}, [buy("AAA"), sell("BBB")])
    sim.process_day(D2, {"AAA": 10.0}, [buy("AAA")])
    assert sim.positions["AAA"]["quantity"] == 1_000
    assert [t["action"] for t in sim.trades] == ["BUY"]


def test_sells_are_processed_before_buys_on_the_same_day():
    sim = PortfolioSimulator(initial_cash=1_000, position_size=1.0)
    sim.process_day(D1, {"AAA": 10.0}, [buy("AAA")])
    assert sim.cash == pytest.approx(0.0)
    # Decision order lists the BUY first; the SELL must still free the cash first.
    sim.process_day(D2, {"AAA": 10.0, "BBB": 5.0}, [buy("BBB"), sell("AAA")])
    assert "AAA" not in sim.positions
    assert sim.positions["BBB"]["quantity"] == 200


def test_stamp_duty_is_charged_on_buys_only_and_pnl_is_net():
    sim = PortfolioSimulator(initial_cash=100_000, position_size=0.1, commission_bps=5, stamp_duty_bps=50)
    sim.process_day(D1, {"AAA": 100.0}, [buy("AAA")])
    pos = sim.positions["AAA"]
    qty = pos["quantity"]
    assert pos["entry_commission"] == pytest.approx(qty * 100.0 * 55 * BPS)
    sim.process_day(D2, {"AAA": 110.0}, [sell("AAA")])
    sell_trade = sim.trades[-1]
    expected_pnl = (110.0 - 100.0) * qty - qty * 110.0 * 5 * BPS - qty * 100.0 * 55 * BPS
    assert sell_trade["pnl"] == pytest.approx(expected_pnl)


def test_equity_is_marked_at_unslipped_close():
    sim = PortfolioSimulator(initial_cash=100_000, position_size=0.1, slippage_bps=10)
    sim.process_day(D1, {"AAA": 100.0}, [buy("AAA")])
    qty = sim.positions["AAA"]["quantity"]
    assert sim.equity_curve[-1]["equity"] == pytest.approx(sim.cash + qty * 100.0)
    assert sim.equity_curve[-1]["positions"] == 1


def test_missing_price_values_a_held_position_at_zero():
    """Published behaviour; unreachable under the intersection calendar."""
    sim = PortfolioSimulator(initial_cash=100_000, position_size=0.1)
    sim.process_day(D1, {"AAA": 100.0}, [buy("AAA")])
    sim.process_day(D2, {}, [])
    assert sim.equity_curve[-1]["equity"] == pytest.approx(sim.cash)


def test_buy_is_skipped_when_price_missing_or_quantity_zero():
    sim = PortfolioSimulator(initial_cash=100, position_size=0.1)
    sim.process_day(D1, {"AAA": 50.0}, [buy("AAA"), buy("BBB")])
    assert sim.positions == {}
    assert math.isclose(sim.cash, 100.0)
