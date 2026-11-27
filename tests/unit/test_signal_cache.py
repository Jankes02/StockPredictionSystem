"""The on-disk signal cache must reproduce the legacy signal table exactly."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import build_agents, get_data_dir, load_config
from main import load_price_data
from src.agents.MACDAgent import MACDAgent
from src.agents.RSIAgent import RSIAgent
from src.utils.backtesting import precompute_signals
from src.utils.signal_cache import SignalCache, agent_key, frame_key
from tests.helpers import require_data

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def small_panel():
    """Four WIG20 symbols, first 320 sessions (enough for the 200-day MA agent)."""
    require_data("wig20")
    cfg = load_config(REPO / "config.yaml")
    data = load_price_data(get_data_dir(cfg), ["PKO", "PZU", "KGH", "CDR"])
    return cfg, {s: df.iloc[:320] for s, df in data.items()}


def _assert_tables_identical(a, b):
    assert list(a.keys()) == list(b.keys())
    for date in a:
        assert list(a[date].keys()) == list(b[date].keys()), date
        for symbol in a[date]:
            sa, sb = a[date][symbol], b[date][symbol]
            assert len(sa) == len(sb)
            for x, y in zip(sa, sb):
                assert x.keys() == y.keys()
                for k in x:
                    vx, vy = x[k], y[k]
                    if isinstance(vx, float) or isinstance(vy, float):
                        # Python float and numpy.float64 are the same IEEE double
                        # (np.float64 subclasses float); an int 0 must stay an int.
                        assert isinstance(vx, float) and isinstance(vy, float), (date, symbol, k, vx, vy)
                        assert (math.isnan(vx) and math.isnan(vy)) or vx == vy, (date, symbol, k, vx, vy)
                    else:
                        assert vx == vy and type(vx) is type(vy), (date, symbol, k, vx, vy)


def test_cold_and_warm_cache_equal_legacy(tmp_path, small_panel):
    cfg, data = small_panel
    agents = build_agents(cfg)
    legacy = precompute_signals(agents, data)
    cache = SignalCache(tmp_path)
    cold = precompute_signals(agents, data, cache=cache)
    files = sorted(tmp_path.rglob("*.npz"))
    assert len(files) == len(agents) * len(data)
    warm = precompute_signals(agents, data, cache=SignalCache(tmp_path))
    _assert_tables_identical(legacy, cold)
    _assert_tables_identical(legacy, warm)


def test_parallel_compute_matches_serial(tmp_path, small_panel):
    cfg, data = small_panel
    agents = build_agents(cfg)
    serial = precompute_signals(agents, data, cache=SignalCache(tmp_path / "a"))
    parallel = precompute_signals(agents, data, cache=SignalCache(tmp_path / "b", n_jobs=2))
    _assert_tables_identical(serial, parallel)


def test_agent_key_changes_with_parameters():
    assert agent_key(RSIAgent(period=14)) == agent_key(RSIAgent(period=14))
    assert agent_key(RSIAgent(period=14)) != agent_key(RSIAgent(period=10))
    assert agent_key(MACDAgent()) != agent_key(RSIAgent())


def test_frame_key_changes_with_a_single_price(small_panel):
    _, data = small_panel
    df = data["PKO"]
    edited = df.copy()
    edited.iloc[100, edited.columns.get_loc("Close")] += 1e-6
    assert frame_key(df) == frame_key(df.copy())
    assert frame_key(df) != frame_key(edited)


def test_corrupted_file_is_recomputed(tmp_path, small_panel):
    cfg, data = small_panel
    agents = build_agents(cfg)[:1]
    one = {"PKO": data["PKO"]}
    reference = precompute_signals(agents, one)
    precompute_signals(agents, one, cache=SignalCache(tmp_path))
    (path,) = list(tmp_path.rglob("*.npz"))
    path.write_bytes(b"not an npz file")
    again = precompute_signals(agents, one, cache=SignalCache(tmp_path))
    _assert_tables_identical(reference, again)


def test_tampered_values_fail_checksum(tmp_path, small_panel):
    cfg, data = small_panel
    agents = build_agents(cfg)[:1]
    one = {"PKO": data["PKO"]}
    reference = precompute_signals(agents, one)
    precompute_signals(agents, one, cache=SignalCache(tmp_path))
    (path,) = list(tmp_path.rglob("*.npz"))
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["confidence"] = arrays["confidence"] + 0.5
    np.savez(path, **arrays)
    again = precompute_signals(agents, one, cache=SignalCache(tmp_path))
    _assert_tables_identical(reference, again)
