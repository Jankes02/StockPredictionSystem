"""
Manual corrections for corporate actions the vendor's adjusted series misses.

`data/universe/adjustments.csv` columns:
    entity, ex_date, method, value, note

Methods (prices strictly before `ex_date` are multiplied by a factor f,
volumes divided by f, so returns from ex_date onwards are untouched):
    factor          f = value (e.g. a known spin-off ratio)
    target_return   f chosen so that the ex-date close-to-close return equals
                    `value`, the economic return of a holder computed from
                    unadjusted prices (parent + distributed shares), see
                    scripts/derive_spinoff_adjustments.py
    gap_to_market   f chosen so that the ex-date close-to-close return equals
                    the market's (SPY) return that day; used when the true
                    distribution value cannot be reconstructed. An
                    approximation, listed in the audit report.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "VWAP"]


def load_adjustments(path: Optional[Path]) -> pd.DataFrame:
    if path is None or not Path(path).exists():
        return pd.DataFrame(columns=["entity", "ex_date", "method", "value", "note"])
    df = pd.read_csv(path, dtype={"entity": str, "method": str, "note": str}, keep_default_na=False)
    df["ex_date"] = pd.to_datetime(df["ex_date"])
    return df


def adjustment_factor(df: pd.DataFrame, ex_date: pd.Timestamp, method: str, value, market: Optional[pd.Series]) -> float:
    if method == "factor":
        return float(value)
    if method == "target_return":
        pos = int(df.index.searchsorted(ex_date, side="left"))
        if pos <= 0 or pos >= len(df.index) or df.index[pos] != ex_date:
            raise ValueError(f"ex_date {ex_date.date()} is not a bar of the series")
        prev_close = float(df["Close"].iloc[pos - 1])
        ex_close = float(df["Close"].iloc[pos])
        return ex_close / (prev_close * (1.0 + float(value)))
    if method == "gap_to_market":
        if market is None:
            raise ValueError("gap_to_market needs the market close series")
        pos = int(df.index.searchsorted(ex_date, side="left"))
        if pos <= 0 or pos >= len(df.index) or df.index[pos] != ex_date:
            raise ValueError(f"ex_date {ex_date.date()} is not a bar of the series")
        prev_close = float(df["Close"].iloc[pos - 1])
        ex_close = float(df["Close"].iloc[pos])
        m = market.astype(float)
        r_mkt = float(m.loc[ex_date] / m.loc[df.index[pos - 1]] - 1.0)
        return ex_close / (prev_close * (1.0 + r_mkt))
    raise ValueError(f"unknown adjustment method {method!r}")


def apply_adjustments(
    frames: Dict[str, pd.DataFrame],
    adjustments: pd.DataFrame,
    market: Optional[pd.Series] = None,
) -> Dict[str, pd.DataFrame]:
    """Return copies of the affected frames with pre-ex-date prices rescaled."""
    out = dict(frames)
    for rec in adjustments.sort_values("ex_date").itertuples(index=False):
        df = out.get(rec.entity)
        if df is None:
            continue
        ex = pd.Timestamp(rec.ex_date)
        f = adjustment_factor(df, ex, rec.method, rec.value, market)
        adj = df.copy()
        before = adj.index < ex
        for col in PRICE_COLUMNS:
            if col in adj.columns:
                adj.loc[before, col] = adj.loc[before, col] * f
        if "Volume" in adj.columns:
            adj.loc[before, "Volume"] = adj.loc[before, "Volume"] / f
        out[rec.entity] = adj
    return out
