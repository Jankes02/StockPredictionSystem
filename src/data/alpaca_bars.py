"""
Daily bars and the trading calendar from the Alpaca market-data API.

Used both for the research snapshot (`scripts/fetch_alpaca_bars.py`) and by
the paper-trading bot. Bars are requested split-, dividend- and
spin-off-adjusted (`adjustment=all`) from the consolidated SIP feed, which
the free plan serves for anything older than 15 minutes. Because dividend
adjustments rewrite past prices, the full history is re-downloaded every
time instead of appending.

Credentials come from the environment (`ALPACA_API_KEY`,
`ALPACA_SECRET_KEY`), optionally loaded from the repo's `.env` file.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
NY_TZ = "America/New_York"
BAR_COLUMNS = ["Open", "High", "Low", "Close", "Volume", "VWAP", "TradeCount"]


class MissingCredentials(RuntimeError):
    pass


def load_alpaca_keys(env_file: Optional[Path] = None) -> Tuple[str, str]:
    """Return (key id, secret) from the environment / `.env`."""
    try:
        from dotenv import load_dotenv

        load_dotenv(env_file or (REPO_ROOT / ".env"), override=False)
    except ImportError:  # pragma: no cover - python-dotenv is a dependency
        pass
    key = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")
    secret = os.environ.get("ALPACA_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")
    if not key or not secret:
        raise MissingCredentials(
            "Alpaca API keys not found. Copy .env.example to .env and set "
            "ALPACA_API_KEY / ALPACA_SECRET_KEY (paper keys)."
        )
    return key, secret


def make_data_client(key: Optional[str] = None, secret: Optional[str] = None):
    from alpaca.data.historical import StockHistoricalDataClient

    if key is None or secret is None:
        key, secret = load_alpaca_keys()
    return StockHistoricalDataClient(api_key=key, secret_key=secret)


def _session_dates(timestamps: pd.Index) -> pd.DatetimeIndex:
    """Alpaca stamps daily bars at midnight New York time (in UTC)."""
    ts = pd.DatetimeIndex(timestamps)
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    return pd.DatetimeIndex(ts.tz_convert(NY_TZ).tz_localize(None).normalize())


def bars_frame_to_symbol_frames(bars: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Split the SDK's MultiIndex (symbol, timestamp) bars frame into one
    date-indexed OHLCV frame per symbol with the repo's column names.
    """
    if bars is None or len(bars) == 0:
        return {}
    df = bars.copy()
    if not isinstance(df.index, pd.MultiIndex):
        raise ValueError("expected a (symbol, timestamp) MultiIndex")
    rename = {
        "open": "Open", "high": "High", "low": "Low", "close": "Close",
        "volume": "Volume", "vwap": "VWAP", "trade_count": "TradeCount",
    }
    df = df.rename(columns=rename)
    out: Dict[str, pd.DataFrame] = {}
    for symbol, group in df.groupby(level=0, sort=False):
        g = group.droplevel(0)
        g.index = _session_dates(g.index)
        g.index.name = "Date"
        g = g[[c for c in BAR_COLUMNS if c in g.columns]].sort_index()
        g = g[~g.index.duplicated(keep="last")]
        out[str(symbol)] = g
    return out


def fetch_daily_bars(
    symbols: Sequence[str],
    start: datetime,
    end: Optional[datetime] = None,
    *,
    client=None,
    feed: str = "sip",
    adjustment: str = "all",
    chunk_size: int = 50,
) -> Dict[str, pd.DataFrame]:
    """Download adjusted daily bars for `symbols` (pagination handled by the SDK)."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    client = client or make_data_client()
    if end is None:
        # The free plan refuses SIP data from the last 15 minutes.
        end = datetime.now(timezone.utc) - timedelta(minutes=20)
    frames: Dict[str, pd.DataFrame] = {}
    unique = list(dict.fromkeys(symbols))

    def _request(chunk):
        request = StockBarsRequest(
            symbol_or_symbols=chunk,
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            adjustment=Adjustment(adjustment),
            feed=DataFeed(feed),
        )
        return bars_frame_to_symbol_frames(client.get_stock_bars(request).df)

    for i in range(0, len(unique), chunk_size):
        frames.update(_request(unique[i: i + chunk_size]))
    # The multi-symbol endpoint has been seen to silently drop a symbol (e.g.
    # DOW, whose ticker was reused) that the single-symbol request returns.
    for symbol in [s for s in unique if s not in frames]:
        frames.update(_request([symbol]))
    return frames


def fetch_calendar(start: datetime, end: datetime, *, trading_client=None) -> pd.DataFrame:
    """NYSE sessions (date, open, close in New York time) from Alpaca's calendar."""
    from alpaca.trading.requests import GetCalendarRequest

    if trading_client is None:
        from alpaca.trading.client import TradingClient

        key, secret = load_alpaca_keys()
        trading_client = TradingClient(key, secret, paper=True)
    days = trading_client.get_calendar(GetCalendarRequest(start=start.date(), end=end.date()))
    rows = []
    for d in days:
        rows.append({
            "date": pd.Timestamp(d.date),
            "open": pd.Timestamp(d.open).strftime("%H:%M"),
            "close": pd.Timestamp(d.close).strftime("%H:%M"),
        })
    return pd.DataFrame(rows, columns=["date", "open", "close"])


@dataclass
class SnapshotEntity:
    entity: str
    alpaca_symbol: str
    bars_start: Optional[pd.Timestamp] = None
    bars_end: Optional[pd.Timestamp] = None


def write_snapshot(
    out_dir: Path,
    entity_frames: Dict[str, pd.DataFrame],
    *,
    calendar: Optional[pd.DataFrame],
    meta: Dict,
) -> None:
    """Write `<entity lower>.csv` files, `calendar.csv` and `_meta.json`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for entity, df in entity_frames.items():
        path = out_dir / f"{entity.lower()}.csv"
        df.to_csv(path, index_label="Date", date_format="%Y-%m-%d")
        summary[entity] = {
            "rows": int(len(df)),
            "first": str(df.index.min().date()) if len(df) else None,
            "last": str(df.index.max().date()) if len(df) else None,
        }
    if calendar is not None:
        calendar.to_csv(out_dir / "calendar.csv", index=False, date_format="%Y-%m-%d")
    meta = dict(meta)
    meta["files"] = summary
    (out_dir / "_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True, default=str), encoding="utf-8")


def slice_entity(df: pd.DataFrame, entity: SnapshotEntity) -> pd.DataFrame:
    out = df
    if entity.bars_start is not None:
        out = out[out.index >= entity.bars_start]
    if entity.bars_end is not None:
        out = out[out.index <= entity.bars_end]
    return out
