"""Smoke test of the A/B runner on a small synthetic market (no network)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils import experiment_registry as registry
from src.utils.ab_compare import (
    PROTECTED_RESULTS,
    ProtectedResultsDir,
    check_output_dir,
    compare,
    run_variant,
    summarize,
    write_outputs,
)

SYMBOLS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


def _write_market(root: Path) -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2018-01-01", "2021-06-30")
    data_dir = root / "data"
    data_dir.mkdir(parents=True)
    for sym in SYMBOLS + ["SPY", "DIA"]:
        drift = 0.0004 if sym not in ("SPY", "DIA") else 0.0003
        close = 50 * np.exp(np.cumsum(rng.normal(drift, 0.015, len(dates))))
        open_ = close * (1 + rng.normal(0, 0.003, len(dates)))
        pd.DataFrame({
            "Date": dates.strftime("%Y-%m-%d"), "Open": open_, "High": np.maximum(open_, close) * 1.002,
            "Low": np.minimum(open_, close) * 0.998, "Close": close, "Volume": 1e6,
        }).to_csv(data_dir / f"{sym.lower()}.csv", index=False)
    pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "open": "09:30", "close": "16:00"}).to_csv(
        data_dir / "calendar.csv", index=False)
    rows = ["entity,symbol,alpaca_symbol,cik,start,end"]
    for sym in SYMBOLS[:5]:
        rows.append(f"{sym},{sym},{sym},,2018-01-01,")
    rows.append("FFF,FFF,FFF,,2018-01-01,2020-03-31")   # leaves the universe mid-sample
    (root / "membership.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (root / "config.yaml").write_text("""
data:
  daily_dir: "data"
  index_filename: "dia.csv"
  calendar_file: "{daily_dir}/calendar.csv"
  strict: true
universe:
  membership_file: "membership.csv"
backtest:
  initial_cash: 100000
  execution: next_open
portfolio:
  position_size: 0.1
costs:
  commission_bps: 0
  slippage_bps: 5
evaluation:
  train_end: "2020-12-31"
  dev_end: "2020-12-31"
  dev_first_test_start: "2019-07-01"
  dev_folds: 2
agents:
  macd: { fast_period: 8, slow_period: 17, signal_period: 9, confidence_scale: 5 }
  rsi: { period: 14 }
signals:
  cache: false
""", encoding="utf-8")
    (root / "regime.yaml").write_text("""
filters:
  regime: { enabled: true, index_file: "{daily_dir}/spy.csv", window: 100 }
""", encoding="utf-8")


@pytest.fixture(scope="module")
def market(tmp_path_factory):
    root = tmp_path_factory.mktemp("market")
    _write_market(root)
    return root


def test_dev_round_outputs_and_registry(market, tmp_path):
    reg_path = tmp_path / "registry.jsonl"
    results = {
        "baseline": run_variant("baseline", market / "config.yaml", [], "dev", experiment="smoke", registry_path=reg_path),
        "c1": run_variant("c1", market / "config.yaml", [market / "regime.yaml"], "dev",
                          experiment="smoke", registry_path=reg_path),
    }
    base = results["baseline"]
    assert len(base.folds) == 2
    assert base.returns.index.max() <= pd.Timestamp("2020-12-31")      # dev data truncated
    assert results["c1"].config_hash != base.config_hash
    assert len(registry.load(reg_path)) == 2

    summary = summarize(results, registry.trial_stats(reg_path, protocol="dev"))
    comparisons = compare(results, "baseline", bootstrap={"n_boot": 200, "blocks": [5, 10]},
                          go_rule={"mean_delta_sharpe_gt": 0.0, "min_folds_improved": 1,
                                   "worst_fold_mdd_worse_max": 0.03}, protocol="dev")
    assert set(summary["variant"]) == {"baseline", "c1"}
    assert comparisons.loc[0, "variant"] == "c1" and "go" in comparisons.columns
    assert comparisons.loc[0, "folds"] == 2

    run_dir = write_outputs(tmp_path / "out", {"experiment": "smoke", "protocol": "dev"}, results, summary, comparisons)
    for name in ("folds.csv", "summary.csv", "comparisons.csv", "manifest.json", "returns/baseline.csv", "configs/c1.yaml"):
        assert (run_dir / name).exists(), name


def test_test_protocol_is_one_shot(market, tmp_path):
    reg_path = tmp_path / "registry.jsonl"
    with pytest.raises(RuntimeError):
        run_variant("baseline", market / "config.yaml", [], "test", experiment="smoke", registry_path=reg_path)
    first = run_variant("baseline", market / "config.yaml", [], "test", experiment="smoke",
                        registry_path=reg_path, confirm_one_shot=True)
    assert first.returns.index.min() > pd.Timestamp("2020-12-31")
    with pytest.raises(registry.OneShotViolation):
        run_variant("baseline", market / "config.yaml", [], "test", experiment="smoke",
                    registry_path=reg_path, confirm_one_shot=True)


def test_refuses_to_write_into_published_results():
    for protected in PROTECTED_RESULTS:
        with pytest.raises(ProtectedResultsDir):
            check_output_dir(protected)
