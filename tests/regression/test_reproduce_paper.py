"""
Golden regression: with default settings the pipeline must reproduce the
published result CSVs (results/ for WIG20, results/ftse/ for FTSE 100)
bit-for-bit. Every engine change has to keep these tests green.

The scripts are rerun into a temporary folder via `--results-dir`, so the
published files are only read, never written.
"""
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import pytest

from tests.helpers import REPO_ROOT, require_data, run_script

pytestmark = pytest.mark.slow

DATA_GROUP = {"wig20": "wig20", "ftse": "ftse100"}

MARKETS: Dict[str, Tuple[str, Path]] = {
    "wig20": ("config.yaml", REPO_ROOT / "results"),
    "ftse": ("config_ftse.yaml", REPO_ROOT / "results" / "ftse"),
}

# Scripts in dependency order (run_stats needs ablation outputs). The ML
# baselines are excluded (torch/LightGBM nondeterminism, optional deps) and so
# is the 277-backtest weight-sensitivity sweep (runtime).
PIPELINE: List[str] = [
    "run_walk_forward",
    "run_ablation",
    "run_stats",
    "run_risk_metrics",
    "run_regime_analysis",
    "run_cost_sensitivity",
    "run_objective_comparison",
    "run_confidence_validation",
]

# Files produced directly by the backtest engine: must match bit-for-bit.
EXACT_FILES: List[str] = [
    "walk_forward_headline.csv",
    "walk_forward_headline_equity.csv",
    "walk_forward_grid_train.csv",
    "walk_forward_kfolds.csv",
    "ablation.csv",
    "cost_sensitivity.csv",
    "objective_comparison.csv",
    "confidence_validation_bins.csv",
]

# Post-processing statistics (bootstrap quantiles, Sortino/Ulcer, Spearman,
# regime aggregates). Their inputs are bit-identical, but NumPy 2.x changed
# the summation order of some reductions, so the last few ulps can differ
# from the files written for the paper (observed max relative diff ~4e-13).
NUMERIC_FILES: List[str] = [
    "stats.csv",
    "risk_metrics.csv",
    "risk_metrics_vol_scaled_equity.csv",
    "regime_analysis.csv",
    "confidence_validation_summary.csv",
]
NUMERIC_RTOL = 1e-12
NUMERIC_ATOL = 1e-14


@pytest.fixture(scope="module", params=sorted(MARKETS))
def pipeline_run(request, tmp_path_factory):
    market = request.param
    require_data(DATA_GROUP[market])
    config, reference_dir = MARKETS[market]
    out_dir = tmp_path_factory.mktemp(f"reproduce_{market}")
    for script in PIPELINE:
        run_script(script, ["--config", str(REPO_ROOT / config), "--results-dir", str(out_dir)])
    return market, out_dir, reference_dir


def _assert_same_csv(new_path: Path, ref_path: Path, exact: bool = True) -> None:
    assert ref_path.exists(), f"reference file missing: {ref_path}"
    assert new_path.exists(), f"pipeline did not write {new_path.name}"
    new = pd.read_csv(new_path)
    ref = pd.read_csv(ref_path)
    if exact:
        pd.testing.assert_frame_equal(new, ref, check_exact=True)
    else:
        pd.testing.assert_frame_equal(new, ref, check_exact=False, rtol=NUMERIC_RTOL, atol=NUMERIC_ATOL)


@pytest.mark.parametrize("filename", EXACT_FILES)
def test_engine_output_reproduced_exactly(pipeline_run, filename):
    _, out_dir, reference_dir = pipeline_run
    _assert_same_csv(out_dir / filename, reference_dir / filename, exact=True)


@pytest.mark.parametrize("filename", NUMERIC_FILES)
def test_statistics_reproduced(pipeline_run, filename):
    _, out_dir, reference_dir = pipeline_run
    _assert_same_csv(out_dir / filename, reference_dir / filename, exact=False)


def test_ablation_equity_curves_reproduced(pipeline_run):
    _, out_dir, reference_dir = pipeline_run
    ref_files = sorted((reference_dir / "ablation_equity").glob("*.csv"))
    assert ref_files, "no reference ablation equity curves"
    for ref in ref_files:
        _assert_same_csv(out_dir / "ablation_equity" / ref.name, ref)


WALK_FORWARD_FILES = [
    "walk_forward_headline.csv",
    "walk_forward_headline_equity.csv",
    "walk_forward_grid_train.csv",
    "walk_forward_kfolds.csv",
]


@pytest.mark.parametrize("market", sorted(MARKETS))
def test_planner_path_reproduces_walk_forward(market, tmp_path):
    """The extended engine path (planner + executor) forced on with legacy
    settings must reproduce the published walk-forward exactly."""
    require_data(DATA_GROUP[market])
    config, reference_dir = MARKETS[market]
    override = tmp_path / "force_engine.yaml"
    override.write_text("backtest:\n  force_engine: true\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    run_script("run_walk_forward", [
        "--config", str(REPO_ROOT / config), "--override", str(override), "--results-dir", str(out_dir),
    ])
    for name in WALK_FORWARD_FILES:
        _assert_same_csv(out_dir / name, reference_dir / name, exact=True)
