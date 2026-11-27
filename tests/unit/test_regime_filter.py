"""Tests for candidate C1 (SMA regime filter)."""
import numpy as np
import pandas as pd

from src.utils.regime_filter import SmaRegimeFilter


def dec(symbol, action):
    return {"symbol": symbol, "action": action, "score": 0.0, "confidence": 0.0, "contributing_agents": []}


def _series(values):
    return pd.Series(values, index=pd.bdate_range("2020-01-01", periods=len(values)), dtype=float)


def test_inactive_until_window_is_full():
    f = SmaRegimeFilter(_series(np.linspace(100, 50, 10)), window=5)
    dates = f.close.index
    assert not f.risk_off(dates[3])
    assert f.risk_off(dates[4])  # falling prices -> close below its SMA


def test_blocks_buys_only_when_risk_off():
    up = SmaRegimeFilter(_series(np.linspace(50, 100, 10)), window=5)
    down = SmaRegimeFilter(_series(np.linspace(100, 50, 10)), window=5)
    decisions = [dec("A", "BUY"), dec("B", "SELL")]
    t = up.close.index[-1]
    assert up(t, decisions) == decisions
    assert down(t, decisions) == [dec("B", "SELL")]


def test_uses_close_of_t_and_as_of_lookup():
    values = [10.0] * 5 + [9.0]
    f = SmaRegimeFilter(_series(values), window=5)
    idx = f.close.index
    assert not f.risk_off(idx[4])
    assert f.risk_off(idx[5])                           # close(t)=9 < SMA5=9.8
    assert f.risk_off(idx[5] + pd.Timedelta(days=3))    # as-of: last known bar
    assert not f.risk_off(idx[0] - pd.Timedelta(days=1))


def test_future_prices_do_not_change_past_states():
    rng = np.random.default_rng(0)
    base = _series(100 + np.cumsum(rng.normal(0, 1, 300)))
    f1 = SmaRegimeFilter(base, 50)
    poisoned = base.copy()
    poisoned.iloc[250:] = 1e6
    f2 = SmaRegimeFilter(poisoned, 50)
    dates = base.index[:250]
    assert (f1.states(dates) == f2.states(dates)).all()
