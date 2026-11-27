"""Tests for the SEC EDGAR earnings-event builder (no network)."""
import pandas as pd
import pytest

from src.data.edgar_events import (
    build_events,
    earnings_releases,
    reaction_sessions,
    session_closes,
)

CALENDAR = pd.DataFrame({
    "date": pd.to_datetime([
        "2026-07-29", "2026-07-30", "2026-07-31", "2026-08-03",       # Wed Thu Fri Mon
        "2026-11-02", "2026-11-03",
        "2026-11-25", "2026-11-27", "2026-11-30",                     # Wed, Fri (early close), Mon
    ]),
    "open": ["09:30"] * 9,
    "close": ["16:00"] * 7 + ["13:00", "16:00"],
})


def _accepted(*stamps):
    return pd.Series(pd.to_datetime(list(stamps), utc=True))


@pytest.mark.parametrize("stamp,expected", [
    ("2026-07-30T11:00:00Z", "2026-07-30"),   # 07:00 EDT, pre-market -> same day
    ("2026-07-30T19:59:00Z", "2026-07-30"),   # 15:59 EDT -> same day
    ("2026-07-30T20:00:00Z", "2026-07-31"),   # exactly 16:00 -> next session
    ("2026-07-30T20:01:00Z", "2026-07-31"),   # 16:01 EDT -> next session
    ("2026-07-30T20:30:28Z", "2026-07-31"),   # Apple-style 16:30 EDT release
    ("2026-08-01T14:00:00Z", "2026-08-03"),   # Saturday -> Monday
    ("2026-11-02T21:30:23Z", "2026-11-03"),   # 16:30 EST (after the DST switch)
    ("2026-11-27T18:30:00Z", "2026-11-30"),   # 13:30 EST on an early-close day -> next session
    ("2026-11-27T17:30:00Z", "2026-11-27"),   # 12:30 EST on an early-close day -> same day
])
def test_reaction_session_mapping(stamp, expected):
    closes = session_closes(CALENDAR)
    (got,) = reaction_sessions(_accepted(stamp), closes)
    assert got == pd.Timestamp(expected)


def test_after_last_calendar_session_is_nat():
    closes = session_closes(CALENDAR)
    (got,) = reaction_sessions(_accepted("2026-12-30T12:00:00Z"), closes)
    assert pd.isna(got)


def _filings(rows):
    keys = ["accessionNumber", "form", "items", "acceptanceDateTime", "filingDate"]
    return {k: [r[i] for r in rows] for i, k in enumerate(keys)}


def test_only_original_8k_with_item_202_are_kept():
    filings = pd.DataFrame({
        "accessionNumber": ["a", "b", "c", "d", "e"],
        "form": ["8-K", "8-K/A", "8-K", "10-Q", "8-K"],
        "items": ["2.02,9.01", "2.02", "5.02", "", "7.01,2.02"],
        "acceptanceDateTime": ["2026-07-30T20:30:28.000Z"] * 5,
        "filingDate": ["2026-07-30"] * 5,
    })
    kept = earnings_releases(filings)
    assert list(kept["accessionNumber"]) == ["a", "e"]


def test_build_events_merges_ciks_pages_and_dedupes_sessions():
    pages = {
        "CIK0000000001.json": {"filings": {
            "recent": _filings([
                ("x1", "8-K", "2.02,9.01", "2026-07-30T20:30:00.000Z", "2026-07-30"),
                ("x2", "8-K", "2.02", "2026-07-30T21:00:00.000Z", "2026-07-30"),   # same reaction session
            ]),
            "files": [{"name": "CIK0000000001-submissions-001.json"}],
        }},
        "CIK0000000001-submissions-001.json": _filings([
            ("x0", "8-K", "2.02", "2026-07-29T11:00:00.000Z", "2026-07-29"),
        ]),
        "CIK0000000002.json": {"filings": {"recent": _filings([
            ("y1", "8-K", "2.02", "2026-11-02T21:30:23.000Z", "2026-11-02"),
        ]), "files": []}},
    }
    fetched = []

    def fetch(name):
        fetched.append(name)
        return pages[name]

    entities = [{"entity": "ACME", "symbol": "ACM", "ciks": ("1", "2")}]
    ev = build_events(entities, CALENDAR, fetch)
    assert list(ev["accession"]) == ["x0", "x1", "y1"]
    assert list(ev["reaction_date"]) == ["2026-07-29", "2026-07-31", "2026-11-03"]
    assert set(ev["entity"]) == {"ACME"}
    assert ev.loc[1, "accepted_et"] == "2026-07-30 16:30:00"
    assert fetched.count("CIK0000000001.json") == 1


def test_releases_before_the_calendar_are_dropped():
    pages = {"CIK0000000003.json": {"filings": {"recent": _filings([
        ("old", "8-K", "2.02", "2025-10-20T20:30:00.000Z", "2025-10-20"),
        ("new", "8-K", "2.02", "2026-07-30T20:30:00.000Z", "2026-07-30"),
    ]), "files": []}}}
    ev = build_events([{"entity": "X", "symbol": "X", "ciks": ("3",)}], CALENDAR, lambda n: pages[n])
    assert list(ev["accession"]) == ["new"]
