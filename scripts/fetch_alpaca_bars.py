"""
Download the US research snapshot from the Alpaca market-data API.

For every entity in the universe membership file (plus `data.extra_symbols`,
e.g. SPY for the regime filter and DIA for the benchmark) this writes
`<daily_dir>/<entity lower>.csv` with adjusted daily bars, the NYSE trading
calendar (`calendar.csv`) and a `_meta.json` describing the download.

Usage:
    python scripts/fetch_alpaca_bars.py --config config_us.yaml [--out DIR] [--start 2016-01-01]

Requires ALPACA_API_KEY / ALPACA_SECRET_KEY (see .env.example).
"""
import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import get_data_dir, load_config_from_args, resolve_path
from src.data.adjustments import apply_adjustments, load_adjustments
from src.data.alpaca_bars import (
    SnapshotEntity,
    fetch_calendar,
    fetch_daily_bars,
    slice_entity,
    write_snapshot,
)


def _entities_from_membership(path: Path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    entities = []
    for rec in df.to_dict("records"):
        entities.append(SnapshotEntity(
            entity=rec["entity"],
            alpaca_symbol=(rec.get("alpaca_symbol") or rec["symbol"]),
            bars_start=pd.Timestamp(rec["bars_start"]) if rec.get("bars_start") else None,
            bars_end=pd.Timestamp(rec["bars_end"]) if rec.get("bars_end") else None,
        ))
    # one entity may have several membership rows; keep the first description
    seen, unique = set(), []
    for e in entities:
        if e.entity not in seen:
            seen.add(e.entity)
            unique.append(e)
    return unique


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=str, default=None, help="output folder (default: data.daily_dir)")
    parser.add_argument("--start", type=str, default="2016-01-01")
    parser.add_argument("--end", type=str, default=None, help="last date (default: now - 20 min)")
    args, _ = parser.parse_known_args()

    cfg = load_config_from_args()
    out_dir = Path(args.out).resolve() if args.out else get_data_dir(cfg)
    membership = resolve_path(cfg, (cfg.get("universe") or {})["membership_file"])
    entities = _entities_from_membership(membership)
    extra = [str(s) for s in (cfg.get("data") or {}).get("extra_symbols", [])]

    start = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
    end = (
        datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc) + timedelta(days=1)
        if args.end else datetime.now(timezone.utc) - timedelta(minutes=20)
    )
    symbols = sorted({e.alpaca_symbol for e in entities} | set(extra))
    print(f"Fetching {len(symbols)} symbols from Alpaca (SIP, adjustment=all) {start.date()} .. {end.date()}")
    frames = fetch_daily_bars(symbols, start, end)

    entity_frames = {}
    missing = []
    for e in entities:
        df = frames.get(e.alpaca_symbol)
        if df is None or df.empty:
            missing.append(e.entity)
            continue
        entity_frames[e.entity] = slice_entity(df, e)
    for s in extra:
        if s in frames:
            entity_frames[s] = frames[s]
        else:
            missing.append(s)

    adj_file = (cfg.get("universe") or {}).get("adjustments_file")
    adjustments = load_adjustments(resolve_path(cfg, adj_file) if adj_file else None)
    if len(adjustments):
        market = entity_frames["SPY"]["Close"] if "SPY" in entity_frames else None
        entity_frames = apply_adjustments(entity_frames, adjustments, market)
        print(f"Applied {len(adjustments)} manual corporate-action adjustment(s) from {adj_file}")

    calendar = fetch_calendar(start, end)
    try:
        from importlib.metadata import version

        sdk_version = version("alpaca-py")
    except Exception:  # pragma: no cover
        sdk_version = "unknown"
    write_snapshot(out_dir, entity_frames, calendar=calendar, meta={
        "source": "Alpaca market data API v2 /stocks/bars",
        "feed": "sip",
        "adjustment": "all",
        "timeframe": "1Day",
        "start": str(start.date()),
        "end": str(end),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "alpaca_py": sdk_version,
        "membership_file": str(membership),
        "missing": missing,
        "manual_adjustments": adjustments.astype(str).to_dict("records"),
    })
    print(f"Wrote {len(entity_frames)} files + calendar.csv to {out_dir}")
    for entity, df in sorted(entity_frames.items()):
        print(f"  {entity:8s} {len(df):5d} rows  {df.index.min().date()} .. {df.index.max().date()}")
    if missing:
        print(f"WARNING: no bars for {missing}")


if __name__ == "__main__":
    main()
