"""Tests for the append-only experiment registry."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils import experiment_registry as reg


def _returns(seed, n=250, mu=0.0005):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mu, 0.01, n), index=pd.bdate_range("2020-01-01", periods=n))


def _entry(cfg_hash, seed, protocol="dev"):
    return reg.entry_from_returns(
        experiment="exp", variant=cfg_hash, protocol=protocol, returns=_returns(seed),
        cfg_hash=cfg_hash, dat_hash="d",
    )


def test_config_hash_ignores_private_keys_and_is_order_independent(tmp_path):
    a = {"b": 1, "a": {"y": 2, "x": [1, 2]}, "_base_dir": tmp_path}
    b = {"a": {"x": [1, 2], "y": 2}, "b": 1, "_base_dir": Path("elsewhere")}
    assert reg.config_hash(a) == reg.config_hash(b)
    assert reg.config_hash(a) != reg.config_hash({**a, "b": 2})


def test_paths_are_hashed_relative_to_base_dir(tmp_path):
    a = {"data": {"daily_dir": tmp_path / "data" / "daily"}, "_base_dir": tmp_path}
    other = tmp_path / "copy"
    b = {"data": {"daily_dir": other / "data" / "daily"}, "_base_dir": other}
    assert reg.config_hash(a) == reg.config_hash(b)


def test_append_only_and_trial_stats(tmp_path):
    path = tmp_path / "registry.jsonl"
    reg.append(_entry("h1", 1), path)
    reg.append(_entry("h2", 2), path)
    reg.append(_entry("h1", 3), path)  # rerun of h1: counted once, latest kept
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    n, var = reg.trial_stats(path, protocol="dev")
    assert n == 2
    assert var > 0


def test_one_shot_guard(tmp_path):
    path = tmp_path / "registry.jsonl"
    reg.assert_one_shot("h1", path)  # empty registry: fine
    reg.append(_entry("h1", 1, protocol="dev"), path)
    reg.assert_one_shot("h1", path)  # dev runs do not count
    reg.append(_entry("h1", 1, protocol="test"), path)
    with pytest.raises(reg.OneShotViolation):
        reg.assert_one_shot("h1", path)


def test_entry_metrics(tmp_path):
    r = pd.Series([0.1, -0.5, 0.2], index=pd.bdate_range("2021-01-04", periods=3))
    e = reg.entry_from_returns(experiment="e", variant="v", protocol="dev", returns=r, cfg_hash="h", dat_hash="d")
    assert e.n_obs == 3
    assert e.total_return == pytest.approx(1.1 * 0.5 * 1.2 - 1)
    assert e.max_drawdown == pytest.approx(-0.5)
    assert e.window_start == "2021-01-04" and e.window_end == "2021-01-06"


def test_data_hash_changes_with_a_single_price(tmp_path):
    idx = pd.bdate_range("2021-01-04", periods=3)
    df = pd.DataFrame({"Close": [1.0, 2.0, 3.0]}, index=idx)
    h1 = reg.data_hash({"A": df, "B": df})
    df2 = df.copy(); df2.iloc[1, 0] = 2.0000001
    assert reg.data_hash({"B": df, "A": df}) == h1
    assert reg.data_hash({"A": df2, "B": df}) != h1
