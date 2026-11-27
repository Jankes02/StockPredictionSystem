"""Characterisation tests for MetricsCalculator."""
import numpy as np
import pandas as pd
import pytest

from src.utils.MetricsCalculator import MetricsCalculator


def curve(values, start="2024-01-02"):
    dates = pd.bdate_range(start, periods=len(values))
    return [{"date": d, "equity": v, "cash": 0.0, "positions": 0} for d, v in zip(dates, values)]


def test_total_return_base_is_first_recorded_equity():
    m = MetricsCalculator(curve([99_000.0, 101_000.0]), [])
    assert m.total_return() == pytest.approx(2_000.0 / 99_000.0)


def test_sharpe_uses_sqrt_252_and_sample_std():
    values = [100.0, 101.0, 100.5, 102.0, 101.0]
    m = MetricsCalculator(curve(values), [])
    r = pd.Series(values).pct_change().dropna()
    assert m.sharpe() == pytest.approx(np.sqrt(252) * r.mean() / r.std(ddof=1))


def test_max_drawdown_and_calmar():
    m = MetricsCalculator(curve([100.0, 120.0, 90.0, 110.0]), [])
    assert m.max_drawdown() == pytest.approx(-0.25)
    assert m.calmar_ratio() == pytest.approx(m.cagr() / 0.25)


def test_only_closed_trades_are_counted():
    trades = [
        {"symbol": "A", "action": "BUY", "price": 1.0, "quantity": 1, "date": pd.Timestamp("2024-01-02"), "pnl": None},
        {"symbol": "A", "action": "SELL", "price": 2.0, "quantity": 1, "date": pd.Timestamp("2024-01-03"), "pnl": 1.0},
        {"symbol": "B", "action": "BUY", "price": 1.0, "quantity": 1, "date": pd.Timestamp("2024-01-03"), "pnl": None},
    ]
    m = MetricsCalculator(curve([100.0, 101.0]), trades)
    assert m.num_trades() == 1
    assert m.win_rate() == 1.0


def test_empty_inputs_give_zero_metrics():
    m = MetricsCalculator([], [])
    assert m.summary() == {
        "total_return": 0.0, "cagr": 0.0, "max_drawdown": 0.0, "sharpe": 0.0,
        "calmar_ratio": 0.0, "num_trades": 0, "win_rate": 0.0,
    }
