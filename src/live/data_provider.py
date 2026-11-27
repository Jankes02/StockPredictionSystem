"""
Fresh daily bars for the bot: the full adjusted history of every symbol the
cycle needs, written to the live data folder (never the research snapshot)
in the same CSV layout, so config paths such as `{daily_dir}/spy.csv`
resolve to the fresh files.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional

import pandas as pd

from src.data.adjustments import apply_adjustments
from src.data.alpaca_bars import fetch_daily_bars, write_snapshot
from src.utils.universe import Universe


class AlpacaFramesProvider:
    def __init__(self, universe: Universe, out_dir: Path, extra_symbols: Iterable[str] = (),
                 start: str = "2016-01-01", client=None, held_symbols: Optional[Iterable[str]] = None,
                 adjustments: Optional[pd.DataFrame] = None):
        self.universe = universe
        self.out_dir = Path(out_dir)
        self.extra = [str(s) for s in extra_symbols]
        self.start = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
        self.client = client
        self.held_symbols = set(held_symbols or [])
        self.adjustments = adjustments

    def entities_needed(self, decision_date: pd.Timestamp) -> Dict[str, str]:
        """entity -> alpaca symbol for current members, next-day members and held names."""
        horizon = pd.Timestamp(decision_date) + pd.Timedelta(days=7)
        needed = set(self.universe.members(decision_date)) | set(self.universe.members(horizon))
        for e in self.universe.entities():
            if self.universe.alpaca_symbol(e) in self.held_symbols:
                needed.add(e)
        return {e: self.universe.alpaca_symbol(e) for e in sorted(needed)}

    def __call__(self, decision_date: pd.Timestamp) -> Dict[str, pd.DataFrame]:
        mapping = self.entities_needed(decision_date)
        symbols = sorted(set(mapping.values()) | set(self.extra))
        end = pd.Timestamp(decision_date) + pd.Timedelta(days=1)
        end_dt = min(end.to_pydatetime().replace(tzinfo=timezone.utc),
                     datetime.now(timezone.utc) - timedelta(minutes=20))
        bars = fetch_daily_bars(symbols, self.start, end_dt, client=self.client)
        frames: Dict[str, pd.DataFrame] = {}
        for entity, symbol in mapping.items():
            df = bars.get(symbol)
            if df is not None and len(df):
                frames[entity] = df[df.index <= pd.Timestamp(decision_date)]
        for symbol in self.extra:
            if symbol in bars:
                frames[symbol] = bars[symbol][bars[symbol].index <= pd.Timestamp(decision_date)]
        if self.adjustments is not None and len(self.adjustments):
            market = frames["SPY"]["Close"] if "SPY" in frames else None
            frames = apply_adjustments(frames, self.adjustments, market)
        write_snapshot(self.out_dir, frames, calendar=None, meta={
            "source": "Alpaca market data API (live refresh)",
            "decision_date": str(pd.Timestamp(decision_date).date()),
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        return frames
