"""Tests for point-in-time universe membership."""
from pathlib import Path

import pandas as pd
import pytest

from src.utils.universe import Universe

REPO = Path(__file__).resolve().parents[2]
DJIA = REPO / "data" / "universe" / "djia_membership.csv"


def _write(tmp_path, text):
    p = tmp_path / "m.csv"
    p.write_text(text, encoding="utf-8")
    return p


def test_inclusive_intervals(tmp_path):
    u = Universe.from_csv(_write(tmp_path, "entity,symbol,start,end\nA,A,2020-01-02,2020-01-03\nB,B,2020-01-06,\n"))
    assert u.is_member("A", pd.Timestamp("2020-01-02"))
    assert u.is_member("A", pd.Timestamp("2020-01-03"))
    assert not u.is_member("A", pd.Timestamp("2020-01-06"))
    assert u.members(pd.Timestamp("2020-01-06")) == ["B"]
    assert u.members(pd.Timestamp("2030-01-01")) == ["B"]


def test_multiple_intervals_for_one_entity(tmp_path):
    u = Universe.from_csv(_write(tmp_path, "entity,symbol,start,end\nA,A,2020-01-01,2020-02-01\nA,A,2021-01-01,\n"))
    assert u.is_member("A", pd.Timestamp("2020-01-15"))
    assert not u.is_member("A", pd.Timestamp("2020-06-01"))
    assert u.is_member("A", pd.Timestamp("2022-01-01"))


def test_djia_has_exactly_30_members_every_session():
    u = Universe.from_csv(DJIA)
    cal = pd.bdate_range("2016-01-04", "2026-11-25")
    assert u.validate(cal, expected=30) == []


@pytest.mark.parametrize("date,joined,left", [
    ("2017-09-01", "DWDP", "DD_OLD"),
    ("2018-06-26", "WBA", "GE"),
    ("2019-04-02", "DOW", "DWDP"),
    ("2020-08-31", "AMGN", "XOM"),
    ("2024-02-26", "AMZN", "WBA"),
    ("2024-11-08", "NVDA", "INTC"),
    ("2026-06-29", "GOOGL", "VZ"),
])
def test_djia_changes(date, joined, left):
    u = Universe.from_csv(DJIA)
    d = pd.Timestamp(date)
    prev = pd.bdate_range(end=d - pd.Timedelta(days=1), periods=1)[0]
    assert joined in u.members(d) and joined not in u.members(prev)
    assert left in u.members(prev) and left not in u.members(d)


def test_utx_rename_is_one_entity_and_disney_has_two_ciks():
    u = Universe.from_csv(DJIA)
    assert u.is_member("UTX_RTX", pd.Timestamp("2020-04-03"))
    assert u.is_member("UTX_RTX", pd.Timestamp("2020-04-06"))
    assert u.alpaca_symbol("UTX_RTX") == "RTX"
    assert u.rows_for("DIS")[0].ciks == ("1001039", "1744489")


def test_membership_matrix_shape():
    u = Universe.from_csv(DJIA)
    cal = pd.bdate_range("2024-01-01", periods=10)
    m = u.membership_matrix(cal)
    assert m.shape == (10, len(u.entities()))
    assert (m.sum(axis=1) == 30).all()
