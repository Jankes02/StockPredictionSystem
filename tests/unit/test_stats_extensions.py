"""Tests for the block bootstrap, PSR/DSR and Holm additions in src/utils/stats.py."""
import numpy as np
import pytest

from src.utils.stats import (
    circular_block_indices,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    holm_adjust,
    paired_block_bootstrap,
    probabilistic_sharpe_ratio,
    return_moments,
    sharpe_from_daily,
    stationary_block_indices,
    total_return_from_daily,
)


def test_holm_reference_example():
    adj = holm_adjust([0.01, 0.04, 0.03, 0.005])
    assert [adj[i] for i in range(4)] == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_accepts_mapping_and_caps_at_one():
    adj = holm_adjust({"c1": 0.6, "c2": 0.5})
    assert adj == {"c1": 1.0, "c2": 1.0}


def test_block_indices_have_right_length_and_range():
    rng = np.random.default_rng(0)
    for fn, arg in ((circular_block_indices, 10), (stationary_block_indices, 10.0)):
        idx = fn(437, arg, rng)
        assert idx.shape == (437,)
        assert idx.min() >= 0 and idx.max() < 437


def test_circular_blocks_are_contiguous_modulo_n():
    rng = np.random.default_rng(1)
    idx = circular_block_indices(100, 20, rng)
    for start in range(0, 100, 20):
        block = idx[start:start + 20]
        assert np.all(np.diff(block) % 100 == 1)


@pytest.mark.parametrize("method", ["stationary", "circular"])
def test_identical_series_give_zero_delta_and_p_one(method):
    rng = np.random.default_rng(2)
    a = rng.normal(0.0005, 0.01, 300)
    res = paired_block_bootstrap(a, a.copy(), n_boot=300, method=method)
    assert res.observed == 0.0
    assert res.p_value == 1.0


def test_clearly_better_series_gets_small_p_value():
    rng = np.random.default_rng(3)
    b = rng.normal(0.0, 0.01, 750)
    a = b + 0.002  # +50% annualised edge, same noise
    res = paired_block_bootstrap(a, b, statistic=total_return_from_daily, n_boot=500)
    assert res.observed > 0
    assert res.p_value < 0.01
    assert res.ci_low > 0


def test_bootstrap_is_deterministic_for_fixed_seed():
    rng = np.random.default_rng(4)
    a, b = rng.normal(0, 0.01, 200), rng.normal(0, 0.01, 200)
    r1 = paired_block_bootstrap(a, b, n_boot=200, seed=7)
    r2 = paired_block_bootstrap(a, b, n_boot=200, seed=7)
    assert r1 == r2


def test_psr_is_one_half_at_the_benchmark():
    assert probabilistic_sharpe_ratio(0.05, 0.05, 500, 0.0, 3.0) == pytest.approx(0.5)


def test_dsr_with_one_trial_equals_psr_against_zero():
    rng = np.random.default_rng(5)
    r = rng.normal(0.0008, 0.01, 600)
    sr, skew, kurt, n = return_moments(r)
    assert deflated_sharpe_ratio(r, 1, 0.0) == pytest.approx(probabilistic_sharpe_ratio(sr, 0.0, n, skew, kurt))


def test_dsr_decreases_with_more_trials():
    rng = np.random.default_rng(6)
    r = rng.normal(0.0008, 0.01, 600)
    values = [deflated_sharpe_ratio(r, n, 0.002) for n in (1, 2, 5, 20, 100)]
    assert all(x > y for x, y in zip(values, values[1:]))


def test_expected_max_sharpe_grows_with_trials():
    assert expected_max_sharpe(1, 0.01) == 0.0
    assert 0 < expected_max_sharpe(10, 0.01) < expected_max_sharpe(100, 0.01)


def test_return_moments_match_daily_sharpe():
    rng = np.random.default_rng(8)
    r = rng.normal(0.001, 0.02, 400)
    sr, _, kurt, n = return_moments(r)
    assert n == 400
    assert sr * np.sqrt(252) == pytest.approx(sharpe_from_daily(r))
    assert 2.0 < kurt < 4.5


def test_stationary_blocks_continue_until_a_new_block_starts():
    rng = np.random.default_rng(9)
    idx = stationary_block_indices(1000, 10.0, rng)
    steps = np.diff(idx) % 1000
    # Within a block the index advances by exactly one; mean block length ~ 10.
    continuing = np.mean(steps == 1)
    assert 0.85 < continuing < 0.95
