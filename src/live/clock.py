"""
Session arithmetic for the daily cycle.

decision date  = the last session whose close is <= now
fill date      = the next session (market-on-open orders execute at its open)

Alpaca rejects market-on-open (TIF `opg`) orders between 09:28 and 19:00 New
York time; the bot therefore only submits between 19:00 ET on the decision
date and 09:20 ET on the fill date (a small safety margin).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import pandas as pd

from src.live.broker import Session

NY_TZ = "America/New_York"


@dataclass(frozen=True)
class CycleDates:
    decision_date: pd.Timestamp
    fill_date: pd.Timestamp
    window_start: pd.Timestamp   # tz-aware NY
    window_end: pd.Timestamp     # tz-aware NY


def _at(date: pd.Timestamp, hhmm: str) -> pd.Timestamp:
    return pd.Timestamp(f"{pd.Timestamp(date).date()} {hhmm}").tz_localize(NY_TZ)


def cycle_dates(
    now: pd.Timestamp,
    sessions: Sequence[Session],
    *,
    open_after: str = "19:00",
    close_before: str = "09:20",
) -> CycleDates:
    now = pd.Timestamp(now)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    ordered = sorted(sessions, key=lambda s: s.date)
    completed = [s for s in ordered if s.close <= now]
    if not completed:
        raise ValueError("no completed session in the supplied calendar")
    decision = completed[-1]
    later = [s for s in ordered if s.date > decision.date]
    if not later:
        raise ValueError("calendar does not contain the next session")
    fill = later[0]
    return CycleDates(
        decision_date=pd.Timestamp(decision.date),
        fill_date=pd.Timestamp(fill.date),
        window_start=_at(decision.date, open_after),
        window_end=_at(fill.date, close_before),
    )


def in_submission_window(now: pd.Timestamp, dates: CycleDates) -> bool:
    now = pd.Timestamp(now).tz_convert(NY_TZ)
    return dates.window_start <= now <= dates.window_end
