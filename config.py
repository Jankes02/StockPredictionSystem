"""
Load config.yaml and provide helpers to build agents, decision agent, and paths.
"""
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from src.agents.base.BaseAgent import BaseAgent
from src.agents.DecisionAgent import DecisionAgent
from src.agents.MACDAgent import MACDAgent
from src.agents.RSIAgent import RSIAgent
from src.agents.ROCAgent import ROCAgent
from src.agents.BollingerAgent import BollingerAgent
from src.agents.MATrendAgent import MATrendAgent
from src.agents.PEADAgent import PEADAgent


AGENT_REGISTRY: Dict[str, type] = {
    "macd": MACDAgent,
    "rsi": RSIAgent,
    "roc": ROCAgent,
    "bollinger": BollingerAgent,
    "matrend": MATrendAgent,
    "pead": PEADAgent,
}

DELETE = "__delete__"


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `override` into `base`: dicts merge, other values
    (including lists) replace, and the string "__delete__" removes a key."""
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, str) and value == DELETE:
            out.pop(key, None)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not data:
        raise ValueError(f"Config file is empty: {path}")
    return data


def load_config(
    config_path: Optional[Path] = None,
    overrides: Sequence[Path] = (),
) -> dict:
    """
    Load YAML config and resolve paths. Paths are relative to config file
    directory (project root).

    `overrides` are further YAML files deep-merged on top, in order (dicts
    merge, lists replace, "__delete__" removes a key). Relative paths inside
    overrides are still resolved against the *base* config's directory.
    """
    if config_path is None:
        config_path = Path(__file__).resolve().parent / "config.yaml"
    config_path = Path(config_path)
    cfg = _read_yaml(config_path)
    for extra in overrides:
        cfg = _deep_merge(cfg, _read_yaml(Path(extra)))

    base_dir = Path(config_path).resolve().parent
    data = cfg.get("data", {}) or {}
    cfg["data"] = {
        **{k: v for k, v in data.items() if k not in ("daily_dir", "index_filename")},
        "daily_dir": (base_dir / data.get("daily_dir", "data/daily")).resolve(),
        "index_filename": data.get("index_filename", "wig20.csv"),
    }
    cfg["_base_dir"] = base_dir
    cfg["_config_files"] = [str(config_path.resolve())] + [str(Path(o).resolve()) for o in overrides]
    return cfg


def load_config_from_args(argv: Optional[List[str]] = None) -> dict:
    """
    Load the config, honouring optional `--config <path>`, repeated
    `--override <path>` and `--results-dir <path>` command-line flags.

    Runner scripts call this so the same pipeline can target a different
    market (e.g. `--config config_ftse.yaml`) without code changes. Unknown
    arguments are ignored, so scripts may add their own flags on top.

    `--override` deep-merges experiment overlays (e.g. a candidate
    modification) on top of the base config. `--results-dir` redirects every
    CSV a script writes (and reads from upstream scripts) to another folder,
    e.g. so regression tests can rerun the pipeline without touching the
    published `results/` files.
    """
    import argparse

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--override", type=str, action="append", default=[])
    parser.add_argument("--results-dir", type=str, default=None)
    args, _ = parser.parse_known_args(argv)
    cfg = load_config(
        Path(args.config) if args.config else None,
        overrides=[Path(o) for o in args.override],
    )
    if args.results_dir:
        output = dict(cfg.get("output") or {})
        output["results_dir"] = str(Path(args.results_dir).resolve())
        cfg["output"] = output
    return cfg


def resolve_path(cfg: dict, value: Optional[Any]) -> Optional[Path]:
    """
    Resolve a path from the config: `{daily_dir}` expands to the data
    directory; relative paths are taken from the base config's directory.
    """
    if value is None:
        return None
    text = str(value)
    if "{daily_dir}" in text:
        text = text.replace("{daily_dir}", str(cfg["data"]["daily_dir"]))
    path = Path(text)
    if not path.is_absolute():
        path = Path(cfg.get("_base_dir") or Path(__file__).resolve().parent) / path
    return path.resolve()


def get_index_filename(cfg: dict) -> str:
    """Return the filename of the market index used for the buy-and-hold benchmark."""
    return (cfg.get("data") or {}).get("index_filename", "wig20.csv")


def get_results_dir(cfg: dict) -> Path:
    """
    Return the directory where result CSVs are written for this config.

    Defaults to `<project>/results`; a config may redirect it (e.g. to
    `results/ftse`) via the `output.results_dir` key. Relative paths are
    resolved against the project root (the config file's directory).
    """
    base_dir = cfg.get("_base_dir") or Path(__file__).resolve().parent
    rel = (cfg.get("output") or {}).get("results_dir", "results")
    return (Path(base_dir) / rel).resolve()


def get_data_dir(cfg: dict) -> Path:
    """Return the data directory Path for the configured backtest frequency."""
    freq = (cfg.get("backtest") or {}).get("data_frequency", "daily")
    return cfg["data"]["daily_dir"]


def build_agents(cfg: dict) -> List[BaseAgent]:
    """Build list of signal agents from config 'agents' section.

    Parameters an agent class lists in `PATH_PARAMS` are resolved with
    `resolve_path` (relative to the base config, `{daily_dir}` expanded).
    """
    agents_cfg = cfg.get("agents") or {}
    agents: List[BaseAgent] = []
    for key, params in agents_cfg.items():
        if key not in AGENT_REGISTRY:
            raise ValueError(f"Unknown agent in config: {key}. Known: {list(AGENT_REGISTRY.keys())}")
        cls = AGENT_REGISTRY[key]
        if not isinstance(params, dict):
            params = {}
        params = dict(params)
        for name in getattr(cls, "PATH_PARAMS", ()):
            if params.get(name) is not None:
                params[name] = resolve_path(cfg, params[name])
        agents.append(cls(**params))

    # Optional (candidate C4): rescale price-relative confidences to a
    # reference volatility, e.g. signals.vol_normalization:
    #   {agents: [ma_trend, roc, bollinger], sigma_ref: 0.364, lookback: 60}
    norm = (cfg.get("signals") or {}).get("vol_normalization")
    if norm:
        from src.agents.VolNormalizedAgent import VolNormalizedAgent

        targets = set(norm.get("agents") or [])
        unknown = targets - {a.name for a in agents}
        if unknown:
            raise ValueError(f"vol_normalization lists unknown agents: {sorted(unknown)}")
        agents = [
            VolNormalizedAgent(a, sigma_ref=float(norm["sigma_ref"]), lookback=int(norm.get("lookback", 60)))
            if a.name in targets else a
            for a in agents
        ]
    return agents


def build_decision_agent(cfg: dict) -> DecisionAgent:
    """Build DecisionAgent from config 'decision' section."""
    dec = cfg.get("decision") or {}
    mode = dec.get("mode", "balanced")
    min_confidence = dec.get("min_confidence", 0.1)
    max_positions = dec.get("max_positions")
    return DecisionAgent(
        mode=mode,
        min_confidence=min_confidence,
        max_positions=max_positions,
    )


def get_backtest_options(cfg: dict) -> dict:
    """Return backtest options: initial_cash, position_size, commission_bps, slippage_bps, stamp_duty_bps."""
    backtest = cfg.get("backtest") or {}
    portfolio = cfg.get("portfolio") or {}
    costs = cfg.get("costs") or {}
    return {
        "initial_cash": backtest.get("initial_cash", 100_000),
        "position_size": portfolio.get("position_size", 0.1),
        "commission_bps": costs.get("commission_bps", 0.0),
        "slippage_bps": costs.get("slippage_bps", 0.0),
        "stamp_duty_bps": costs.get("stamp_duty_bps", 0.0),
    }


def get_evaluation_options(cfg: dict) -> dict:
    """Return evaluation options: mode, train_end, folds, modes (decision-mode grid)."""
    from src.utils.walk_forward import MODES

    ev = cfg.get("evaluation") or {}
    return {
        "mode": ev.get("mode", "in_sample"),
        "train_end": ev.get("train_end", None),
        "folds": int(ev.get("folds", 3)),
        # decision modes searched by the walk-forward grid (paper: all three)
        "modes": tuple(ev.get("modes") or MODES),
    }


def get_gbm_options(cfg: dict) -> Dict[str, Any]:
    """
    Return GBM baseline hyperparameters from the optional ``gbm`` config section.

    All keys have defaults matching ``GBMDirectionalModel`` so the block can be
    omitted entirely. List-valued grids (``horizons``, ``hold_bands``, ``lags``)
    are returned as tuples for direct unpacking into the model constructor.
    """
    gbm = cfg.get("gbm") or {}
    lags = gbm.get("lags", [1, 2, 3, 5, 10, 20])
    horizons = gbm.get("horizons", [1, 3, 5])
    hold_bands = gbm.get("hold_bands", [0.03, 0.05, 0.08])
    return {
        "lags": tuple(int(lag) for lag in lags),
        "n_estimators": int(gbm.get("n_estimators", 300)),
        "learning_rate": float(gbm.get("learning_rate", 0.05)),
        "num_leaves": int(gbm.get("num_leaves", 31)),
        "min_child_samples": int(gbm.get("min_child_samples", 50)),
        "feature_fraction": float(gbm.get("feature_fraction", 0.8)),
        "bagging_fraction": float(gbm.get("bagging_fraction", 0.8)),
        "early_stopping_rounds": int(gbm.get("early_stopping_rounds", 30)),
        "val_frac": float(gbm.get("val_frac", 0.20)),
        "n_seeds": int(gbm.get("n_seeds", 3)),
        "horizons": tuple(int(h) for h in horizons),
        "hold_bands": tuple(float(b) for b in hold_bands),
        "seed": int(gbm.get("seed", 42)),
    }


def get_lstm_options(cfg: dict) -> Dict[str, Any]:
    """
    Return LSTM baseline hyperparameters from the optional ``lstm`` config section.

    All keys have defaults matching ``LSTMDirectionalModel`` so the block can be
    omitted entirely.  List-valued grids (``horizons``, ``hold_bands``) are
    returned as tuples for direct unpacking into the model constructor.
    """
    lstm = cfg.get("lstm") or {}
    horizons = lstm.get("horizons", [1, 3, 5])
    hold_bands = lstm.get("hold_bands", [0.03, 0.05, 0.08])
    return {
        "lookback": int(lstm.get("lookback", 40)),
        "hidden_size": int(lstm.get("hidden_size", 48)),
        "num_layers": int(lstm.get("num_layers", 1)),
        "dropout": float(lstm.get("dropout", 0.3)),
        "max_epochs": int(lstm.get("max_epochs", 60)),
        "patience": int(lstm.get("patience", 8)),
        "batch_size": int(lstm.get("batch_size", 128)),
        "learning_rate": float(lstm.get("learning_rate", 1e-3)),
        "val_frac": float(lstm.get("val_frac", 0.20)),
        "n_seeds": int(lstm.get("n_seeds", 3)),
        "horizons": tuple(int(h) for h in horizons),
        "hold_bands": tuple(float(b) for b in hold_bands),
        "seed": int(lstm.get("seed", 42)),
        "device": str(lstm.get("device", "cpu")),
    }


# ---------------------------------------------------------------------------
# Extended engine (US experiments). With none of these keys present the
# factories return the legacy defaults, so the paper configs are unaffected.
# ---------------------------------------------------------------------------

def get_symbols(cfg: dict) -> List[str]:
    """Configured symbols, or every entity of the configured universe."""
    symbols = list(cfg.get("symbols") or [])
    if symbols:
        return symbols
    membership = (cfg.get("universe") or {}).get("membership_file")
    if membership:
        from src.utils.universe import Universe

        return Universe.from_csv(resolve_path(cfg, membership)).entities()
    return []


def load_data(cfg: dict):
    """Load the price panel for a config (strict loading if `data.strict`)."""
    from main import load_price_data

    strict = bool((cfg.get("data") or {}).get("strict", False))
    return load_price_data(get_data_dir(cfg), get_symbols(cfg), strict=strict)


def _read_index_close(path: Path):
    import pandas as pd

    df = pd.read_csv(path, parse_dates=["Date"]).set_index("Date").sort_index()
    return df["Close"].astype(float)


def get_engine_options(cfg: dict, data_by_symbol: Optional[Dict[str, Any]] = None):
    """Build `EngineOptions` from the config (legacy defaults when absent)."""
    import pandas as pd

    from src.utils.engine import EngineOptions
    from src.utils.regime_filter import SmaRegimeFilter
    from src.utils.sizing import SizingConfig, realized_vol_series
    from src.utils.universe import Universe

    backtest = cfg.get("backtest") or {}
    portfolio = cfg.get("portfolio") or {}
    data_cfg = cfg.get("data") or {}
    filters_cfg = cfg.get("filters") or {}
    universe_cfg = cfg.get("universe") or {}

    calendar = None
    if data_cfg.get("calendar_file"):
        cal = pd.read_csv(resolve_path(cfg, data_cfg["calendar_file"]), parse_dates=["date"])
        calendar = pd.DatetimeIndex(cal["date"])

    universe = None
    if universe_cfg.get("membership_file"):
        universe = Universe.from_csv(resolve_path(cfg, universe_cfg["membership_file"]))
        if calendar is None and data_by_symbol:
            union = None
            for df in data_by_symbol.values():
                union = df.index if union is None else union.union(df.index)
            calendar = pd.DatetimeIndex(union)

    sizing_cfg = dict(portfolio.get("sizing") or {})
    sizing = SizingConfig(**sizing_cfg) if sizing_cfg else SizingConfig()

    decision_filters = []
    regime_cfg = filters_cfg.get("regime") or {}
    if regime_cfg.get("enabled", False):
        index_close = _read_index_close(resolve_path(cfg, regime_cfg["index_file"]))
        decision_filters.append(SmaRegimeFilter(index_close, window=int(regime_cfg.get("window", 200))))

    vols = None
    if sizing.mode == "inverse_vol" and data_by_symbol:
        vols = pd.DataFrame({
            s: realized_vol_series(df["Close"], sizing.vol_lookback) for s, df in data_by_symbol.items()
        })

    return EngineOptions(
        execution=backtest.get("execution", "close"),
        calendar=calendar,
        universe=universe,
        sizing=sizing,
        decision_filters=tuple(decision_filters),
        vols=vols,
        buy_shortfall=backtest.get("buy_shortfall", "allow"),
        stale_exit_sessions=int(backtest.get("stale_exit_sessions", 5)),
        force_engine=bool(backtest.get("force_engine", False)),
    )


def get_signal_cache(cfg: dict):
    """
    On-disk signal cache if enabled by `signals.cache: true` in the config.
    The environment variable SPS_SIGNAL_CACHE=1/0 forces it on/off, and
    SPS_SIGNAL_JOBS sets the number of worker processes for cache misses.
    """
    signals_cfg = cfg.get("signals") or {}
    env = os.environ.get("SPS_SIGNAL_CACHE")
    enabled = (env == "1") if env in ("0", "1") else bool(signals_cfg.get("cache", False))
    if not enabled:
        return None
    from src.utils.signal_cache import DEFAULT_CACHE_DIR, SignalCache

    root = signals_cfg.get("cache_dir")
    n_jobs = int(os.environ.get("SPS_SIGNAL_JOBS", signals_cfg.get("n_jobs", 1)))
    return SignalCache(resolve_path(cfg, root) if root else DEFAULT_CACHE_DIR, n_jobs=n_jobs)
