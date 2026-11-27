"""Tests for the Alpaca bar download helpers (mocked client, no network)."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from main import load_price_data
from src.data.alpaca_bars import (
    SnapshotEntity,
    bars_frame_to_symbol_frames,
    fetch_daily_bars,
    slice_entity,
    write_snapshot,
)


def _sdk_frame(symbols_dates):
    rows, index = [], []
    for symbol, stamps in symbols_dates.items():
        for i, ts in enumerate(stamps):
            index.append((symbol, pd.Timestamp(ts, tz="UTC")))
            rows.append({"open": 10.0 + i, "high": 11.0 + i, "low": 9.0 + i, "close": 10.5 + i,
                         "volume": 1000.0, "trade_count": 10.0, "vwap": 10.2 + i})
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index, names=["symbol", "timestamp"]))


def test_timestamps_become_new_york_session_dates():
    frames = bars_frame_to_symbol_frames(_sdk_frame({
        "AAA": ["2026-03-06 05:00", "2026-03-09 04:00"],   # EST then EDT midnight
    }))
    df = frames["AAA"]
    assert list(df.index) == [pd.Timestamp("2026-03-06"), pd.Timestamp("2026-03-09")]
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume", "VWAP", "TradeCount"]
    assert df.index.name == "Date"


class FakeClient:
    def __init__(self, frame):
        self.frame = frame
        self.requests = []

    def get_stock_bars(self, request):
        self.requests.append(request)
        syms = request.symbol_or_symbols
        sub = self.frame[self.frame.index.get_level_values(0).isin(syms)]
        return SimpleNamespace(df=sub)


def test_fetch_chunks_symbols_and_requests_adjusted_sip_daily_bars():
    frame = _sdk_frame({s: ["2026-01-05 05:00", "2026-01-06 05:00"] for s in ["A", "B", "C"]})
    client = FakeClient(frame)
    out = fetch_daily_bars(["A", "B", "C", "A"], pd.Timestamp("2026-01-01", tz="UTC").to_pydatetime(),
                           pd.Timestamp("2026-01-07", tz="UTC").to_pydatetime(), client=client, chunk_size=2)
    assert sorted(out) == ["A", "B", "C"]
    assert len(client.requests) == 2
    req = client.requests[0]
    assert str(req.adjustment.value) == "all" and str(req.feed.value) == "sip"
    assert str(req.timeframe) in ("1Day", "1D") or "Day" in str(req.timeframe)


def test_snapshot_round_trip_through_strict_loader(tmp_path):
    frames = bars_frame_to_symbol_frames(_sdk_frame({"AAA": ["2026-01-05 05:00", "2026-01-06 05:00"]}))
    cal = pd.DataFrame({"date": pd.to_datetime(["2026-01-05", "2026-01-06"]), "open": "09:30", "close": "16:00"})
    write_snapshot(tmp_path, {"AAA": frames["AAA"]}, calendar=cal, meta={"source": "test"})
    loaded = load_price_data(tmp_path, ["AAA"], strict=True)
    pd.testing.assert_series_equal(loaded["AAA"]["Close"], frames["AAA"]["Close"], check_freq=False)
    meta = json.loads((tmp_path / "_meta.json").read_text())
    assert meta["files"]["AAA"] == {"rows": 2, "first": "2026-01-05", "last": "2026-01-06"}
    assert (tmp_path / "calendar.csv").exists()


def test_strict_loader_rejects_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_price_data(tmp_path, ["NOPE"], strict=True)
    assert load_price_data(tmp_path, ["NOPE"]) == {}


def test_slice_entity_bounds():
    frames = bars_frame_to_symbol_frames(_sdk_frame({"DD": ["2017-08-30 04:00", "2017-08-31 04:00", "2017-09-01 04:00"]}))
    old = slice_entity(frames["DD"], SnapshotEntity("DD_OLD", "DD", bars_end=pd.Timestamp("2017-08-31")))
    new = slice_entity(frames["DD"], SnapshotEntity("DWDP", "DD", bars_start=pd.Timestamp("2017-09-01")))
    assert list(old.index.strftime("%Y-%m-%d")) == ["2017-08-30", "2017-08-31"]
    assert list(new.index.strftime("%Y-%m-%d")) == ["2017-09-01"]
