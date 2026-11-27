"""
Candidate C1: market-regime filter.

risk_off(t) = index close(t) < SMA_window(index)(t), evaluated with data up
to and including the close of t (the same information set the agents use).
While risk-off, BUY decisions are dropped; SELL decisions and held
positions are unaffected. Before the SMA has `window` observations the
filter is inactive.
"""
from __future__ import annotations

from typing import List, Mapping, Sequence

import numpy as np
import pandas as pd


class SmaRegimeFilter:
    name = "sma_regime"

    def __init__(self, close: pd.Series, window: int = 200):
        if window < 2:
            raise ValueError("window must be >= 2")
        self.window = int(window)
        self.close = close.astype(float).sort_index()
        self.sma = self.close.rolling(self.window, min_periods=self.window).mean()
        self._index = self.close.index

    def risk_off(self, date: pd.Timestamp) -> bool:
        pos = int(self._index.searchsorted(pd.Timestamp(date), side="right")) - 1
        if pos < 0:
            return False
        sma = self.sma.iloc[pos]
        if np.isnan(sma):
            return False
        return bool(self.close.iloc[pos] < sma)

    def states(self, dates: Sequence[pd.Timestamp]) -> pd.Series:
        """Boolean risk-off flag for each date (for diagnostics)."""
        return pd.Series([self.risk_off(d) for d in dates], index=pd.DatetimeIndex(dates), name="risk_off")

    def __call__(self, date: pd.Timestamp, decisions: List[Mapping]) -> List[Mapping]:
        if not self.risk_off(date):
            return decisions
        return [d for d in decisions if d["action"] != "BUY"]
