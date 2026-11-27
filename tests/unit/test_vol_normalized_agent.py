"""Tests for candidate C4 (volatility-normalised confidence wrapper)."""
import math

import numpy as np
import pandas as pd
import pytest

from config import build_agents, load_config
from src.agents.MATrendAgent import MATrendAgent
from src.agents.RSIAgent import RSIAgent
from src.agents.VolNormalizedAgent import VolNormalizedAgent
from src.utils.signal_cache import agent_key

REPO = __import__("pathlib").Path(__file__).resolve().parents[2]


def _frame(vol, n=320, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.001, vol / np.sqrt(252), n)))
    return pd.DataFrame({"Open": close, "Close": close}, index=pd.bdate_range("2020-01-01", periods=n))


def test_scales_confidence_by_reference_over_realised_vol():
    df = _frame(0.20)
    inner = MATrendAgent()
    wrapped = VolNormalizedAgent(inner, sigma_ref=0.364, lookback=60)
    raw = inner.generate_signal(df, "X")
    out = wrapped.generate_signal(df, "X")
    log_ret = np.diff(np.log(df["Close"].to_numpy()[-61:]))
    sigma = np.std(log_ret, ddof=1) * math.sqrt(252)
    assert raw["signal"] != 0
    assert out["signal"] == raw["signal"]
    assert out["confidence"] == pytest.approx(min(1.0, raw["confidence"] * 0.364 / sigma))
    assert (out["agent"], out["kind"]) == ("ma_trend", "trend")


def test_neutral_and_short_history_pass_through():
    df = _frame(0.20)
    wrapped = VolNormalizedAgent(RSIAgent(), sigma_ref=0.364, lookback=60)
    sig = wrapped.generate_signal(df.iloc[:40], "X")
    raw = RSIAgent().generate_signal(df.iloc[:40], "X")
    assert sig == raw                       # < lookback + 1 bars: unscaled
    quiet = VolNormalizedAgent(MATrendAgent(), 0.364).generate_signal(df.iloc[:100], "X")
    assert quiet["signal"] == 0             # inner neutral stays neutral


def test_confidence_is_clipped_to_one():
    df = _frame(0.01)                       # extremely quiet stock -> huge multiplier
    out = VolNormalizedAgent(MATrendAgent(), sigma_ref=0.364).generate_signal(df, "X")
    assert out["confidence"] <= 1.0


def test_future_data_does_not_leak():
    df = _frame(0.25)
    w = VolNormalizedAgent(MATrendAgent(), 0.364)
    t = 250
    poisoned = df.copy()
    poisoned.iloc[t + 1:] = 1e6
    assert w.generate_signal(df.iloc[: t + 1], "X") == w.generate_signal(poisoned.iloc[: t + 1], "X")


def test_cache_key_depends_on_wrapper_and_inner_parameters():
    a = VolNormalizedAgent(MATrendAgent(), 0.364)
    assert agent_key(a) == agent_key(VolNormalizedAgent(MATrendAgent(), 0.364))
    assert agent_key(a) != agent_key(VolNormalizedAgent(MATrendAgent(), 0.30))
    assert agent_key(a) != agent_key(VolNormalizedAgent(MATrendAgent(fast=20), 0.364))
    assert agent_key(a) != agent_key(MATrendAgent())


def test_config_hook_wraps_only_listed_agents():
    cfg = load_config(REPO / "config_us.yaml")
    cfg["signals"] = {"vol_normalization": {"agents": ["ma_trend", "roc", "bollinger"], "sigma_ref": 0.364}}
    agents = build_agents(cfg)
    wrapped = {a.name for a in agents if isinstance(a, VolNormalizedAgent)}
    assert wrapped == {"ma_trend", "roc", "bollinger"}
    assert [a.name for a in agents] == ["macd", "rsi", "roc", "bollinger", "ma_trend"]
    cfg["signals"]["vol_normalization"]["agents"] = ["nope"]
    with pytest.raises(ValueError):
        build_agents(cfg)
