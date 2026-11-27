"""
Candidate C4: volatility-normalised confidence for price-relative agents.

MA trend (|SMA50 - SMA200| / close), ROC (|ROC|) and Bollinger (band
overshoot / close) express confidence in units of price returns, so their
scale shrinks on less volatile markets: on DJIA stocks their confidences are
roughly half of those on WIG20, and the trend agent loses most of its
influence on the ensemble. The wrapper rescales a wrapped agent's confidence
to a reference volatility:

    confidence' = min(1, confidence * sigma_ref / sigma_t)

sigma_t   = annualised std of the symbol's last `lookback` daily log returns
            (known at the close of t);
sigma_ref = 0.364, the median 60-day volatility of the WIG20 stocks over the
            paper's training window, i.e. the market the paper's settings
            were designed on.

Signal direction, indicator parameters and family are unchanged; when
sigma_t is not yet available the wrapped signal passes through unscaled.
"""
from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.agents.base.AgentSignal import AgentSignal
from src.agents.base.BaseAgent import BaseAgent


class VolNormalizedAgent(BaseAgent):
    def __init__(self, inner: BaseAgent, sigma_ref: float = 0.364, lookback: int = 60):
        if sigma_ref <= 0 or lookback < 2:
            raise ValueError("sigma_ref must be > 0 and lookback >= 2")
        self._inner = inner
        self.name = inner.name
        self.kind = inner.kind
        self.sigma_ref = float(sigma_ref)
        self.lookback = int(lookback)

    @property
    def inner(self) -> BaseAgent:
        return self._inner

    def fingerprint_extra(self) -> Dict[str, Any]:
        from src.utils.signal_cache import agent_fingerprint

        return {"inner": agent_fingerprint(self._inner)}

    def _sigma(self, data: pd.DataFrame) -> float:
        if len(data) < self.lookback + 1:
            return float("nan")
        close = data["Close"].iloc[-(self.lookback + 1):].astype(float).to_numpy()
        log_ret = np.diff(np.log(close))
        return float(np.std(log_ret, ddof=1) * math.sqrt(252.0))

    def generate_signal(self, data: pd.DataFrame, symbol: str) -> AgentSignal:
        sig = self._inner.generate_signal(data, symbol)
        if sig["signal"] == 0:
            return sig
        sigma = self._sigma(data)
        if not (sigma > 0 and math.isfinite(sigma)):
            return sig
        return self._pack(symbol, int(sig["signal"]), float(sig["confidence"]) * self.sigma_ref / sigma)
