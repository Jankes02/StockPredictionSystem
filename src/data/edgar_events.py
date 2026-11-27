"""
Earnings-announcement events from SEC EDGAR (8-K, Item 2.02 "Results of
Operations and Financial Condition").

The submissions API (`https://data.sec.gov/submissions/CIK##########.json`)
lists every filing with its form type, item numbers and
`acceptanceDateTime` (UTC). The acceptance time is converted to New York
time and mapped to the *reaction session*: the first session whose close
(taken from the trading calendar, so early closes are respected) is later
than the acceptance time. A release accepted at 16:05 ET therefore reacts on
the next session; one accepted at 07:00 ET reacts the same day.

SEC fair-access rules: a declared User-Agent ("name e-mail", from the
SEC_USER_AGENT environment variable) and at most 10 requests per second.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import pandas as pd

SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
NY_TZ = "America/New_York"
EVENT_COLUMNS = [
    "entity", "symbol", "cik", "accession", "form", "items",
    "accepted_utc", "accepted_et", "reaction_date",
]


class MissingUserAgent(RuntimeError):
    pass


def sec_user_agent() -> str:
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env", override=False)
    except ImportError:  # pragma: no cover
        pass
    ua = (os.environ.get("SEC_USER_AGENT") or "").strip()
    if not ua:
        raise MissingUserAgent(
            "SEC_USER_AGENT is not set. SEC requires a declared User-Agent of the form "
            "'<name or organisation> <contact e-mail>'; set it in .env."
        )
    return ua


def make_fetcher(user_agent: str, min_interval: float = 0.15) -> Callable[[str], dict]:
    """Return a polite JSON fetcher (one request per `min_interval` seconds)."""
    import requests

    session = requests.Session()
    session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
    last = [0.0]

    def fetch(name: str) -> dict:
        wait = min_interval - (time.monotonic() - last[0])
        if wait > 0:
            time.sleep(wait)
        last[0] = time.monotonic()
        resp = session.get(SUBMISSIONS_URL.format(name=name), timeout=30)
        resp.raise_for_status()
        return resp.json()

    return fetch


def _filings_table(block: dict) -> pd.DataFrame:
    keys = ["accessionNumber", "form", "items", "acceptanceDateTime", "filingDate"]
    return pd.DataFrame({k: block.get(k, []) for k in keys})


def submissions_filings(cik: str, fetch: Callable[[str], dict]) -> pd.DataFrame:
    """All filings of a CIK (recent block plus older continuation pages)."""
    name = f"CIK{int(cik):010d}.json"
    root = fetch(name)
    frames = [_filings_table(root.get("filings", {}).get("recent", {}))]
    for extra in root.get("filings", {}).get("files", []):
        frames.append(_filings_table(fetch(extra["name"])))
    out = pd.concat(frames, ignore_index=True)
    out["cik"] = str(int(cik))
    return out


def earnings_releases(filings: pd.DataFrame) -> pd.DataFrame:
    """Keep original 8-K filings carrying Item 2.02 (amendments excluded)."""
    f = filings[filings["form"] == "8-K"].copy()
    items = f["items"].fillna("").astype(str)
    f = f[items.apply(lambda s: "2.02" in [i.strip() for i in s.split(",")])]
    f["accepted_utc"] = pd.to_datetime(f["acceptanceDateTime"], utc=True)
    return f


def session_closes(calendar: pd.DataFrame) -> pd.Series:
    """Session close timestamps (New York time, tz-aware) indexed by date."""
    dates = pd.to_datetime(calendar["date"])
    closes = [
        pd.Timestamp(f"{d.date()} {c}").tz_localize(NY_TZ)
        for d, c in zip(dates, calendar["close"].astype(str))
    ]
    return pd.Series(closes, index=pd.DatetimeIndex(dates)).sort_index()


def reaction_sessions(accepted_utc: pd.Series, closes: pd.Series) -> pd.Series:
    """First session whose close is strictly later than the acceptance time."""
    close_index = pd.DatetimeIndex(closes.to_numpy()).tz_convert("UTC")
    out = []
    for ts in accepted_utc:
        pos = int(close_index.searchsorted(pd.Timestamp(ts).tz_convert("UTC"), side="right"))
        out.append(closes.index[pos] if pos < len(closes) else pd.NaT)
    return pd.Series(out, index=accepted_utc.index)


def build_events(
    entities: Sequence[dict],
    calendar: pd.DataFrame,
    fetch: Callable[[str], dict],
) -> pd.DataFrame:
    """
    entities: dicts with keys entity, symbol, ciks (tuple of CIK strings).
    Returns one row per (entity, reaction session) with EVENT_COLUMNS.
    """
    closes = session_closes(calendar)
    rows: List[pd.DataFrame] = []
    cache: Dict[str, pd.DataFrame] = {}
    for ent in entities:
        for cik in ent["ciks"]:
            if cik not in cache:
                cache[cik] = earnings_releases(submissions_filings(cik, fetch))
            rel = cache[cik].copy()
            if rel.empty:
                continue
            rel["entity"] = ent["entity"]
            rel["symbol"] = ent["symbol"]
            rows.append(rel)
    if not rows:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    ev = pd.concat(rows, ignore_index=True)
    # Releases before the calendar starts cannot be mapped to a session.
    calendar_start = pd.Timestamp(closes.index[0]).tz_localize(NY_TZ)
    ev = ev[ev["accepted_utc"] >= calendar_start]
    if ev.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    ev["reaction_date"] = reaction_sessions(ev["accepted_utc"], closes)
    ev = ev.dropna(subset=["reaction_date"])
    ev["accepted_et"] = ev["accepted_utc"].dt.tz_convert(NY_TZ)
    ev = ev.rename(columns={"accessionNumber": "accession"})
    ev = ev.sort_values(["entity", "accepted_utc"])
    ev = ev.drop_duplicates(subset=["entity", "reaction_date"], keep="first")
    out = ev[EVENT_COLUMNS].reset_index(drop=True)
    out["accepted_utc"] = out["accepted_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out["accepted_et"] = out["accepted_et"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out["reaction_date"] = pd.to_datetime(out["reaction_date"]).dt.strftime("%Y-%m-%d")
    return out
