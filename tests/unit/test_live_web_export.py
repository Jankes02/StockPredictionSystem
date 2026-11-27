"""live.json for the site: built from the journal, derived output only."""
import json
import sys
from types import SimpleNamespace

import pandas as pd

from src.live import web_export
from src.live.journal import Journal
from tests.helpers import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import export_web_data as ewd  # noqa: E402

sys.path.pop(0)


def _journal(path):
    j = Journal(path)
    for i, (day, equity) in enumerate([("2026-12-01", 100_000.0), ("2026-12-02", 101_000.0),
                                       ("2026-12-03", 99_990.0), ("2026-12-03", 100_500.0)]):
        j.log_equity(day, equity, equity * 0.5, equity * 2)
    run = j.start_run("2026-12-03", "2026-12-04", False, {"mode": "aggressive"})
    j.log_signals(run, [
        {"symbol": "AAPL", "agent": "macd", "signal": 1, "confidence": 0.123456, "kind": "momentum"},
        {"symbol": "AAPL", "agent": "ma_trend", "signal": -1, "confidence": 0.031, "kind": "trend"},
    ])
    dec = [{"symbol": "AAPL", "action": "BUY", "score": 0.4567}]
    j.log_decisions(run, dec, dec)
    j.log_order(run, client_order_id="a", decision_date="2026-12-03", fill_date="2026-12-04", entity="AAPL",
                symbol="AAPL", side="buy", qty=50, est_price=200.0, reason="signal")
    j.update_order("a", status="filled", filled_qty=50, filled_avg_price=201.37, filled_at="2026-12-04T14:30:00Z")
    j.finish_run(run, "submitted")
    j.close()


def test_live_document_holds_derived_output_only(tmp_path, monkeypatch):
    _journal(tmp_path / "journal.sqlite")
    frames = {"AAPL": pd.DataFrame({"Close": [199.0, 210.0]}, index=pd.to_datetime(["2026-12-03", "2026-12-04"]))}
    monkeypatch.setattr(web_export, "compare_live_vs_shadow", lambda ctx, snap: None)
    monkeypatch.setattr(web_export, "load_frames", lambda ctx: frames)
    ctx = SimpleNamespace(journal_path=tmp_path / "journal.sqlite",
                          selection={"mode": "aggressive", "min_confidence": 0.25, "selected_utc": "x"})

    doc = web_export.build_live_document(ctx, "2027-05-27")
    ewd.assert_derived_only(doc, "live.json")
    text = json.dumps(doc)
    for leaked in ("201.37", "100500", "210.0", '"qty"', "est_price"):
        assert leaked not in text

    assert doc["curves"]["live"][0] == {"date": "2026-12-01", "value": 1.0}
    assert [p["date"] for p in doc["curves"]["live"]] == ["2026-12-01", "2026-12-02", "2026-12-03"]
    assert doc["curves"]["live"][-1]["value"] == 1.005            # last snapshot of the day wins
    assert doc["metrics"]["live_max_drawdown"] == round(1.005 / 1.01 - 1, 6)
    assert doc["holdings"] == [{"symbol": "AAPL", "weight": 0.1}]  # 50 * 210 / 100500, whole percent
    assert doc["latest"]["signals"][0]["confidence"] == 0.12
    assert doc["latest"]["decisions"] == [{"symbol": "AAPL", "action": "BUY", "score": 0.46, "filtered": False}]
    assert doc["orders"] == [{"decision_date": "2026-12-03", "fill_date": "2026-12-04", "symbol": "AAPL",
                              "side": "buy", "status": "filled"}]
    assert "message" not in doc["runs"][0]


def test_guard_allows_dates_but_not_fill_prices():
    ewd.assert_derived_only({"orders": [{"fill_date": "2026-12-04"}]})
    try:
        ewd.assert_derived_only({"orders": [{"filled_avg_price": 201.37}]})
    except ValueError:
        return
    raise AssertionError("fill price was not rejected")
