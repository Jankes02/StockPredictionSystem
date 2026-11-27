"""Tests for manual corporate-action adjustments."""
import numpy as np
import pandas as pd
import pytest

from src.data.adjustments import adjustment_factor, apply_adjustments, load_adjustments

DATES = pd.bdate_range("2020-03-30", periods=6)


def _frames():
    close = np.array([160.0, 158.0, 150.0, 45.0, 47.0, 48.0])   # fake -70% on DATES[3]
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1000.0}, index=DATES)
    spy = pd.Series([250.0, 245.0, 240.0, 236.4, 250.0, 251.0], index=DATES)
    return {"RTX": df}, spy


def test_gap_to_market_sets_ex_date_return_to_market_return():
    frames, spy = _frames()
    adj = pd.DataFrame({"entity": ["RTX"], "ex_date": [DATES[3]], "method": ["gap_to_market"], "value": [""], "note": [""]})
    out = apply_adjustments(frames, adj, spy)["RTX"]
    r = out["Close"].pct_change()
    assert r.loc[DATES[3]] == pytest.approx(spy.loc[DATES[3]] / spy.loc[DATES[2]] - 1)
    # returns away from the ex-date and prices from the ex-date onwards are unchanged
    orig = frames["RTX"]["Close"]
    assert r.loc[DATES[1]] == pytest.approx(orig.pct_change().loc[DATES[1]])
    assert (out.loc[DATES[3]:, "Close"] == orig.loc[DATES[3]:]).all()
    assert out.loc[DATES[0], "Volume"] > 1000.0


def test_explicit_factor_and_missing_entity_is_ignored():
    frames, spy = _frames()
    adj = pd.DataFrame({"entity": ["RTX", "NOPE"], "ex_date": [DATES[3]] * 2, "method": ["factor"] * 2,
                        "value": [0.5, 2.0], "note": ["", ""]})
    out = apply_adjustments(frames, adj, spy)
    assert out["RTX"].loc[DATES[0], "Close"] == pytest.approx(80.0)
    assert "NOPE" not in out


def test_bad_inputs():
    frames, spy = _frames()
    with pytest.raises(ValueError):
        adjustment_factor(frames["RTX"], pd.Timestamp("2020-03-28"), "gap_to_market", "", spy)
    with pytest.raises(ValueError):
        adjustment_factor(frames["RTX"], DATES[3], "magic", "", spy)
    assert load_adjustments(None).empty


def test_target_return_sets_exact_ex_date_return():
    frames, spy = _frames()
    adj = pd.DataFrame({"entity": ["RTX"], "ex_date": [DATES[3]], "method": ["target_return"],
                        "value": [0.0523], "note": [""]})
    out = apply_adjustments(frames, adj, spy)["RTX"]
    assert out["Close"].pct_change().loc[DATES[3]] == pytest.approx(0.0523)
    assert out["Close"].pct_change().loc[DATES[4]] == pytest.approx(frames["RTX"]["Close"].pct_change().loc[DATES[4]])
