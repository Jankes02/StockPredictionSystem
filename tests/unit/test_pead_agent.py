"""Tests for candidate C2 (EAR-based PEAD agent)."""
import math

import numpy as np
import pandas as pd
import pytest

from src.agents.PEADAgent import PEADAgent
from src.utils.signal_cache import agent_key

N = 260
DATES = pd.bdate_range("2023-01-02", periods=N)
R = 150  # reaction session index


def _prices(ear_shock=0.0, seed=0):
    rng = np.random.default_rng(seed)
    mkt_ret = rng.normal(0.0003, 0.01, N)
    idio = rng.normal(0.0, 0.01, N)
    idio[R] += ear_shock
    idio[R + 1] += ear_shock
    market = pd.Series(100 * np.cumprod(1 + mkt_ret), index=DATES)
    stock_close = 50 * np.cumprod(1 + mkt_ret + idio)
    stock = pd.DataFrame({"Open": stock_close, "Close": stock_close}, index=DATES)
    return stock, market


def _agent(market, reaction_dates, **kw):
    events = pd.DataFrame({"entity": "ACME", "reaction_date": pd.to_datetime(reaction_dates)})
    return PEADAgent.from_frames(events, market, **kw)


def _sig(agent, stock, t_index):
    return agent.generate_signal(stock.iloc[: t_index + 1], "ACME")


def test_signal_starts_at_close_of_r_plus_1_and_decays():
    stock, market = _prices(ear_shock=0.04)
    agent = _agent(market, [DATES[R]])
    assert _sig(agent, stock, R)["signal"] == 0          # window [r, r+1] incomplete
    s1 = _sig(agent, stock, R + 1)
    assert s1["signal"] == 1 and s1["kind"] == "event" and s1["agent"] == "pead"
    s31 = _sig(agent, stock, R + 31)
    assert s31["signal"] == 1
    assert s31["confidence"] == pytest.approx(s1["confidence"] * (1 - 30 / 60))
    assert _sig(agent, stock, R + 61)["signal"] == 0     # 60-session window over


def test_confidence_formula():
    stock, market = _prices(ear_shock=0.04)
    agent = _agent(market, [DATES[R]])
    window = stock["Close"].iloc[R - 61: R + 2].to_numpy()
    mkt = market.iloc[R - 61: R + 2].to_numpy()
    ar = (window[1:] / window[:-1] - 1) - (mkt[1:] / mkt[:-1] - 1)
    z = (ar[-2] + ar[-1]) / (np.std(ar[:-2], ddof=1) * math.sqrt(2))
    s = _sig(agent, stock, R + 1)
    assert s["confidence"] == pytest.approx(math.tanh(abs(z) / 2))


def test_negative_surprise_and_threshold():
    stock, market = _prices(ear_shock=-0.04)
    agent = _agent(market, [DATES[R]])
    assert _sig(agent, stock, R + 1)["signal"] == -1
    quiet_stock, quiet_market = _prices(ear_shock=0.0, seed=3)
    strict = _agent(quiet_market, [DATES[R]], z_threshold=50.0)
    assert _sig(strict, quiet_stock, R + 1)["signal"] == 0


def test_future_data_cannot_change_signals():
    stock, market = _prices(ear_shock=0.04)
    poisoned_market = market.copy()
    poisoned_market.iloc[R + 6:] = 1e9
    clean = _agent(market, [DATES[R]])
    future_event = _agent(poisoned_market, [DATES[R], DATES[R + 20]])  # also a future event
    for t in range(R - 5, R + 6):
        assert _sig(clean, stock, t) == _sig(future_event, stock, t)


def test_reaction_date_without_a_bar_uses_next_bar():
    stock, market = _prices(ear_shock=0.04)
    agent = _agent(market, [DATES[R] - pd.Timedelta(hours=1)])  # not a bar date
    assert _sig(agent, stock, R + 1)["signal"] == 1


def test_insufficient_history_is_neutral():
    stock, market = _prices(ear_shock=0.04)
    agent = _agent(market, [DATES[30]])
    assert _sig(agent, stock, 31)["signal"] == 0


def test_newer_event_supersedes_older():
    stock, market = _prices(ear_shock=0.04)
    agent = _agent(market, [DATES[R], DATES[R + 10]])
    s = _sig(agent, stock, R + 12)
    # the newer (quiet) event's window is complete at R+11 and replaces the old signal
    window = stock["Close"].iloc[R + 10 - 61: R + 12].to_numpy()
    mkt = market.iloc[R + 10 - 61: R + 12].to_numpy()
    ar = (window[1:] / window[:-1] - 1) - (mkt[1:] / mkt[:-1] - 1)
    z = (ar[-2] + ar[-1]) / (np.std(ar[:-2], ddof=1) * math.sqrt(2))
    expected = 0 if abs(z) <= 1.0 else int(np.sign(z))
    assert s["signal"] == expected


def test_unknown_symbol_and_no_nan_confidence():
    stock, market = _prices(ear_shock=0.04)
    agent = _agent(market, [DATES[R]])
    assert agent.generate_signal(stock, "OTHER")["signal"] == 0
    for t in range(2, N):
        c = _sig(agent, stock, t)["confidence"]
        assert not (isinstance(c, float) and math.isnan(c))


def test_cache_key_tracks_event_data():
    _, market = _prices()
    a = _agent(market, [DATES[R]])
    b = _agent(market, [DATES[R + 1]])
    assert agent_key(a) != agent_key(b)
    assert agent_key(a) == agent_key(_agent(market, [DATES[R]]))
