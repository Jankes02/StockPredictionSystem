"""
Append-only registry of every evaluated configuration ("trial").

Each line of `results/experiments/registry.jsonl` records one run: which
config (by content hash), on which data (by hash), over which window, under
which protocol, and its return moments. The registry serves two purposes:

* honest multiple-testing accounting: the Deflated Sharpe Ratio needs the
  number of distinct trials N and the cross-trial variance of their Sharpe
  ratios, so *every* run is logged, failures included;
* a one-shot guard: a config may be evaluated on the held-out test window
  only once (`assert_one_shot`).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.stats import TRADING_DAYS_PER_YEAR, return_moments

SCHEMA_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_REGISTRY = REPO_ROOT / "results" / "experiments" / "registry.jsonl"


class OneShotViolation(RuntimeError):
    """Raised when a config would be evaluated twice on the test window."""


@dataclass
class RegistryEntry:
    experiment: str
    variant: str
    protocol: str                 # "dev" | "test" | "diagnostic" | "live_select" | ...
    window_start: str
    window_end: str
    config_hash: str
    data_hash: str
    n_obs: int
    sr_daily: float
    sr_ann: float
    skew: float
    kurt: float
    total_return: float
    max_drawdown: float
    git_sha: str = ""
    git_dirty: bool = False
    returns_path: str = ""
    notes: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)
    ts: str = ""
    schema: int = SCHEMA_VERSION


# ---------- hashing helpers ----------

def _canonical(obj: Any, base_dir: Optional[Path] = None) -> Any:
    if isinstance(obj, Mapping):
        return {
            str(k): _canonical(v, base_dir)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
            if not str(k).startswith("_")
        }
    if isinstance(obj, (list, tuple)):
        return [_canonical(v, base_dir) for v in obj]
    if isinstance(obj, Path):
        p = obj.resolve()
        if base_dir is not None:
            try:
                return p.relative_to(base_dir.resolve()).as_posix()
            except ValueError:
                pass
        return p.as_posix()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def config_hash(cfg: Mapping[str, Any]) -> str:
    """Stable content hash of a (merged) config; private `_keys` are ignored."""
    base_dir = cfg.get("_base_dir") if isinstance(cfg, Mapping) else None
    payload = json.dumps(_canonical(cfg, Path(base_dir) if base_dir else None), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def data_hash(data_by_symbol: Mapping[str, pd.DataFrame]) -> str:
    """Content hash of a price panel (symbol order independent)."""
    h = hashlib.sha256()
    for symbol in sorted(data_by_symbol):
        h.update(symbol.encode("utf-8"))
        values = pd.util.hash_pandas_object(data_by_symbol[symbol], index=True).to_numpy()
        h.update(values.tobytes())
    return h.hexdigest()[:16]


def git_info(repo: Path = REPO_ROOT) -> Tuple[str, bool]:
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True, check=True
            ).stdout.strip()
        )
        return sha, dirty
    except (OSError, subprocess.CalledProcessError):
        return "", False


# ---------- entry construction ----------

def entry_from_returns(
    *,
    experiment: str,
    variant: str,
    protocol: str,
    returns: pd.Series,
    cfg_hash: str,
    dat_hash: str,
    returns_path: str = "",
    notes: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> RegistryEntry:
    """Build an entry from a daily return series indexed by date."""
    r = returns.dropna()
    values = r.to_numpy(dtype=float)
    sr, skew, kurt, n = return_moments(values)
    equity = np.cumprod(1.0 + values) if n else np.array([1.0])
    running_max = np.maximum.accumulate(equity)
    max_dd = float(np.min(equity / running_max - 1.0)) if n else 0.0
    sha, dirty = git_info()
    return RegistryEntry(
        experiment=experiment,
        variant=variant,
        protocol=protocol,
        window_start=str(r.index[0].date()) if n else "",
        window_end=str(r.index[-1].date()) if n else "",
        config_hash=cfg_hash,
        data_hash=dat_hash,
        n_obs=int(n),
        sr_daily=float(sr),
        sr_ann=float(sr * np.sqrt(TRADING_DAYS_PER_YEAR)),
        skew=float(skew),
        kurt=float(kurt),
        total_return=float(equity[-1] - 1.0) if n else 0.0,
        max_drawdown=max_dd,
        git_sha=sha,
        git_dirty=dirty,
        returns_path=returns_path,
        notes=notes,
        extra=dict(extra or {}),
    )


# ---------- registry I/O ----------

def append(entry: RegistryEntry, path: Path = DEFAULT_REGISTRY) -> RegistryEntry:
    """Append one entry (UTC timestamped) and fsync; the file is never rewritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not entry.ts:
        entry.ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    line = json.dumps(asdict(entry), sort_keys=True, default=str)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
    return entry


def load(path: Path = DEFAULT_REGISTRY) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=list(RegistryEntry.__dataclass_fields__))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)


def trial_stats(
    path: Path = DEFAULT_REGISTRY,
    *,
    protocol: Optional[str] = None,
    window: Optional[Tuple[str, str]] = None,
) -> Tuple[int, float]:
    """
    Number of distinct trials N (by config hash) and the variance of their
    daily Sharpe ratios, optionally restricted to one protocol / window.
    For a repeated config hash the latest entry is used.
    """
    df = load(path)
    if df.empty:
        return 0, 0.0
    if protocol is not None:
        df = df[df["protocol"] == protocol]
    if window is not None:
        df = df[(df["window_start"] == window[0]) & (df["window_end"] == window[1])]
    if df.empty:
        return 0, 0.0
    latest = df.sort_values("ts").groupby("config_hash").tail(1)
    n = int(latest["config_hash"].nunique())
    var = float(latest["sr_daily"].var(ddof=1)) if n > 1 else 0.0
    return n, var


def assert_one_shot(cfg_hash: str, path: Path = DEFAULT_REGISTRY, protocol: str = "test") -> None:
    """Refuse to evaluate the same config twice on the held-out test window."""
    df = load(path)
    if df.empty:
        return
    hit = df[(df["protocol"] == protocol) & (df["config_hash"] == cfg_hash)]
    if not hit.empty:
        raise OneShotViolation(
            f"config {cfg_hash} was already evaluated under protocol '{protocol}' "
            f"(first at {hit['ts'].min()}); the test window is one-shot"
        )
