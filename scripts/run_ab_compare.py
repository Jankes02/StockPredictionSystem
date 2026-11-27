"""
Run a pre-registered A/B comparison of system variants.

Usage:
    python scripts/run_ab_compare.py experiments/us/dev_round1.yaml
    python scripts/run_ab_compare.py experiments/us/test_round.yaml --confirm-one-shot
    python scripts/run_ab_compare.py SPEC --variants baseline,c1_regime

Writes results/experiments/<experiment>/<UTC timestamp>/ (folds, summary,
comparisons, daily returns, merged configs, manifest) and appends every
variant run to results/experiments/registry.jsonl.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.utils import experiment_registry as registry
from src.utils.ab_compare import (
    REPO_ROOT,
    compare,
    load_spec,
    run_variant,
    summarize,
    write_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("spec", type=str)
    parser.add_argument("--variants", type=str, default=None, help="comma-separated subset (baseline is always run)")
    parser.add_argument("--confirm-one-shot", action="store_true", help="required for protocol: test")
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "results" / "experiments"))
    parser.add_argument("--registry", type=str, default=str(registry.DEFAULT_REGISTRY))
    args = parser.parse_args()

    spec = load_spec(Path(args.spec))
    names = list(spec["variants"])
    if args.variants:
        wanted = set(args.variants.split(",")) | {spec["compare_to"]}
        names = [n for n in names if n in wanted]

    base_config = (REPO_ROOT / spec["base_config"]).resolve()
    results = {}
    for name in names:
        overlays = [(REPO_ROOT / o).resolve() for o in (spec["variants"][name] or [])]
        print(f"[{spec['protocol']}] running variant {name} ({len(overlays)} overlay(s)) ...", flush=True)
        results[name] = run_variant(
            name, base_config, overlays, spec["protocol"],
            experiment=spec["experiment"], registry_path=Path(args.registry),
            confirm_one_shot=args.confirm_one_shot,
        )

    # DSR: N = distinct configurations evaluated during development (the selection
    # trials), V = cross-trial variance of their daily Sharpe ratios (same window).
    trials = registry.trial_stats(Path(args.registry), protocol="dev")
    summary = summarize(results, trials)
    comparisons = compare(
        results, spec["compare_to"],
        bootstrap=spec.get("bootstrap") or {}, go_rule=spec.get("go_rule"), protocol=spec["protocol"],
    )
    run_dir = write_outputs(Path(args.out), spec, results, summary, comparisons)

    with pd.option_context("display.max_columns", 50, "display.width", 200):
        print("\nSummary (out-of-sample):")
        print(summary.to_string(index=False))
        print("\nComparisons vs", spec["compare_to"])
        print(comparisons.to_string(index=False))
    print(f"\nWrote {run_dir}")


if __name__ == "__main__":
    main()
