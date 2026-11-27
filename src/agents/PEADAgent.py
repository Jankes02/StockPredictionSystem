"""
Candidate C2: post-earnings-announcement drift from the earnings
announcement return (EAR).

For the most recent earnings release of a stock whose reaction window is
complete at date t:

    r        reaction session (first session whose close follows the release;
             precomputed in the events file from the SEC acceptance time)
    EAR      = AR(r) + AR(r+1),  AR = stock return - market (SPY) return
    sigma    = std of the 60 abnormal returns before r (>= 40 observations)
    z        = EAR / (sigma * sqrt(2))
    signal   = sign(z) if |z| > z_threshold, else neutral
    conf     = tanh(|z| / 2) * (1 - age / decay_sessions),
               age = sessions since r+1 (signal active for `decay_sessions`)

Everything used at t is dated <= t: the signal first appears at the close of
r+1, when both EAR returns are known. Literature: Ball & Brown (1968),
Bernard & Thomas (1989), Brandt et al. (2008, EAR-based drift); see
Martineau (2022) for evidence that drift has faded in US large caps.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.agents.base.AgentSignal import AgentSignal
from src.agents.base.BaseAgent import BaseAgent


def _hash_frame(obj) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(obj, index=True).to_numpy().tobytes()).hexdigest()[:16]


class PEADAgent(BaseAgent):
    name = "pead"
    kind = "event"
    PATH_PARAMS = ("events_path", "market_path")

    def __init__(
        self,
        events_path: Optional[Path] = None,
        market_path: Optional[Path] = None,
        z_threshold: float = 1.0,
        vol_lookback: int = 60,
        min_vol_obs: int = 40,
        decay_sessions: int = 60,
        key_column: str = "entity",
        events: Optional[pd.DataFrame] = None,
        market_close: Optional[pd.Series] = None,
    ):
        self.z_threshold = float(z_threshold)
        self.vol_lookback = int(vol_lookback)
        self.min_vol_obs = int(min_vol_obs)
        self.decay_sessions = int(decay_sessions)
        self.key_column = key_column

        if events is None:
            if events_path is None:
                raise ValueError("PEADAgent needs events_path or events")
            events = pd.read_csv(events_path, parse_dates=["reaction_date"])
        if market_close is None:
            if market_path is None:
                raise ValueError("PEADAgent needs market_path or market_close")
            mkt = pd.read_csv(market_path, parse_dates=["Date"]).set_index("Date").sort_index()
            market_close = mkt["Close"].astype(float)

        events = events.dropna(subset=["reaction_date"])
        self._reaction_dates: Dict[str, pd.DatetimeIndex] = {
            str(key): pd.DatetimeIndex(sorted(group["reaction_date"].unique()))
            for key, group in events.groupby(key_column)
        }
        self._market = market_close.astype(float).sort_index()
        # Data fingerprints for the signal cache (the frames themselves are
        # kept out of vars() so they are not hashed twice).
        self._fp = {
            "events": _hash_frame(events[[key_column, "reaction_date"]].sort_values([key_column, "reaction_date"]).reset_index(drop=True)),
            "market": _hash_frame(self._market),
        }

    def fingerprint_extra(self) -> Dict[str, str]:
        """Content hashes of the injected data (used by the signal cache)."""
        return dict(self._fp)

    @classmethod
    def from_frames(cls, events: pd.DataFrame, market_close: pd.Series, **params) -> "PEADAgent":
        return cls(events=events, market_close=market_close, **params)

    def generate_signal(self, data: pd.DataFrame, symbol: str) -> AgentSignal:
        r_dates = self._reaction_dates.get(symbol)
        if r_dates is None or len(r_dates) == 0 or len(data) < 3:
            return self._neutral_signal(symbol)

        idx = data.index
        pos_t = len(idx) - 1
        t = idx[-1]

        # Latest event whose two-session reaction window [r, r+1] is complete.
        k = int(r_dates.searchsorted(t, side="right")) - 1
        pos_r = None
        while k >= 0:
            candidate = int(idx.searchsorted(r_dates[k], side="left"))
            if candidate + 1 <= pos_t:
                pos_r = candidate
                break
            k -= 1
        if pos_r is None:
            return self._neutral_signal(symbol)

        age = pos_t - (pos_r + 1)
        if age >= self.decay_sessions:
            return self._neutral_signal(symbol)

        lo = pos_r - self.vol_lookback - 1
        if lo < 0:
            return self._neutral_signal(symbol)
        window = idx[lo: pos_r + 2]
        stock = data["Close"].iloc[lo: pos_r + 2].astype(float).to_numpy()
        market = self._market.reindex(window).to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            abnormal = (stock[1:] / stock[:-1] - 1.0) - (market[1:] / market[:-1] - 1.0)
        pre = abnormal[:-2]
        pre = pre[np.isfinite(pre)]
        ear = abnormal[-2] + abnormal[-1]
        if pre.size < self.min_vol_obs or not np.isfinite(ear):
            return self._neutral_signal(symbol)
        sigma = float(np.std(pre, ddof=1))
        if not sigma > 0:
            return self._neutral_signal(symbol)

        z = float(ear) / (sigma * math.sqrt(2.0))
        if abs(z) <= self.z_threshold:
            return self._neutral_signal(symbol)
        confidence = math.tanh(abs(z) / 2.0) * (1.0 - age / self.decay_sessions)
        return self._pack(symbol, 1 if z > 0 else -1, confidence)
