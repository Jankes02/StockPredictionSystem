"""
Exact on-disk cache of per-(agent, symbol) signal series.

Every agent is a pure function of the price history up to date t, so the
signal an agent emits at t for a symbol depends only on (agent class,
agent parameters, agent source code, that symbol's DataFrame). The cache
stores, for each such pair, the signal emitted at every bar of the symbol's
own history, computed exactly like the legacy `precompute_signals` loop does
(`agent.generate_signal(df.loc[:date], symbol)`), so reassembled tables are
bit-identical to uncached ones.

Keys:
  * agent key  = hash of class path, name, kind, constructor state and the
    source files of the agent class hierarchy (code edits invalidate);
    agents may add data fingerprints via `fingerprint_extra()`;
  * frame key  = hash of the symbol's DataFrame (index, columns, values).

Files are `.npz` (no pickle) written atomically.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CACHE_DIR = REPO_ROOT / ".cache" / "signals"
CACHE_FORMAT = 1


@dataclass
class SignalSeries:
    """Signals of one agent for one symbol at each bar of the symbol's history."""
    dates: pd.DatetimeIndex
    signal: np.ndarray      # int8, -1/0/1
    confidence: np.ndarray  # float64 (NaN preserved)
    valid: np.ndarray       # bool: False where the legacy loop emits nothing (len(data) < 2)


# ---------- fingerprints ----------

def _hash_bytes(*chunks: bytes) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()[:24]


def frame_key(df: pd.DataFrame) -> str:
    cols = json.dumps([str(c) for c in df.columns]).encode("utf-8")
    values = pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
    return _hash_bytes(cols, values)


def _canonical_param(value: Any) -> Any:
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_canonical_param(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _canonical_param(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return {"__frame__": _hash_bytes(pd.util.hash_pandas_object(value, index=True).to_numpy().tobytes())}
    if isinstance(value, Path):
        return {"__path__": value.as_posix()}
    return {"__repr__": repr(value)}


def _source_hashes(cls: type) -> List[str]:
    hashes = []
    for klass in cls.__mro__:
        if klass is object:
            continue
        try:
            path = inspect.getsourcefile(klass)
        except TypeError:
            continue
        if not path:
            continue
        with open(path, "rb") as f:
            hashes.append(f"{klass.__qualname__}:{_hash_bytes(f.read())}")
    return hashes


def agent_fingerprint(agent: Any) -> Dict[str, Any]:
    cls = type(agent)
    fp: Dict[str, Any] = {
        "format": CACHE_FORMAT,
        "class": f"{cls.__module__}.{cls.__qualname__}",
        "name": getattr(agent, "name", None),
        "kind": getattr(agent, "kind", None),
        # Public attributes are the agent's parameters; private ones hold
        # injected data, which agents describe via fingerprint_extra().
        "params": _canonical_param({k: v for k, v in vars(agent).items() if not k.startswith("_")}),
        "source": _source_hashes(cls),
    }
    extra = getattr(agent, "fingerprint_extra", None)
    if callable(extra):
        fp["extra"] = _canonical_param(extra())
    return fp


def agent_key(agent: Any) -> str:
    return _hash_bytes(json.dumps(agent_fingerprint(agent), sort_keys=True).encode("utf-8"))


# ---------- computation ----------

def compute_signal_series(agent: Any, symbol: str, df: pd.DataFrame) -> SignalSeries:
    """Exactly the legacy per-date call, for every bar of this symbol."""
    n = len(df.index)
    signal = np.zeros(n, dtype=np.int8)
    confidence = np.zeros(n, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    for i, date in enumerate(df.index):
        data = df.loc[:date]
        if len(data) < 2:
            continue
        sig = agent.generate_signal(data, symbol)
        if sig["agent"] != agent.name or sig["kind"] != agent.kind or sig["symbol"] != symbol:
            raise ValueError(
                f"agent {type(agent).__name__} returned fields that differ from its class "
                f"attributes; the signal cache cannot reconstruct them exactly"
            )
        signal[i] = int(sig["signal"])
        confidence[i] = float(sig["confidence"])
        valid[i] = True
    return SignalSeries(pd.DatetimeIndex(df.index), signal, confidence, valid)


def _compute_task(args: Tuple[Any, str, pd.DataFrame]) -> SignalSeries:
    agent, symbol, df = args
    return compute_signal_series(agent, symbol, df)


# ---------- cache ----------

class SignalCache:
    def __init__(self, root: Path = DEFAULT_CACHE_DIR, n_jobs: int = 1):
        self.root = Path(root)
        self.n_jobs = max(1, int(n_jobs))

    def _path(self, akey: str, symbol: str, fkey: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in symbol)
        return self.root / akey / f"{safe}_{fkey}.npz"

    def _load(self, path: Path, df: pd.DataFrame) -> Optional[SignalSeries]:
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as z:
                if int(z["format"]) != CACHE_FORMAT:
                    return None
                dates = z["dates"]
                expected = df.index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
                if dates.shape != expected.shape or not np.array_equal(dates, expected):
                    return None
                signal = z["signal"].astype(np.int8)
                confidence = z["confidence"].astype(np.float64)
                valid = z["valid"].astype(bool)
                checksum = str(z["checksum"])
            if checksum != _hash_bytes(signal.tobytes(), confidence.tobytes(), valid.tobytes()):
                return None
            if not (signal.shape == confidence.shape == valid.shape == expected.shape):
                return None
            return SignalSeries(pd.DatetimeIndex(df.index), signal, confidence, valid)
        except (OSError, ValueError, KeyError):
            return None

    def _store(self, path: Path, series: SignalSeries, fingerprint: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fp_file = path.parent / "fingerprint.json"
        if not fp_file.exists():
            fp_file.write_text(json.dumps(fingerprint, indent=2, sort_keys=True), encoding="utf-8")
        tmp = path.with_suffix(f".tmp{os.getpid()}.npz")
        np.savez(
            tmp,
            format=np.int64(CACHE_FORMAT),
            dates=series.dates.to_numpy(dtype="datetime64[ns]").astype(np.int64),
            signal=series.signal,
            confidence=series.confidence,
            valid=series.valid,
            checksum=np.str_(_hash_bytes(series.signal.tobytes(), series.confidence.tobytes(), series.valid.tobytes())),
        )
        os.replace(tmp, path)

    def get_many(
        self, agents: Sequence[Any], data_by_symbol: Dict[str, pd.DataFrame]
    ) -> Dict[Tuple[int, str], SignalSeries]:
        """Series for every (agent index, symbol); computes and stores misses."""
        out: Dict[Tuple[int, str], SignalSeries] = {}
        misses: List[Tuple[Tuple[int, str], Path, Dict[str, Any]]] = []
        fps = [agent_fingerprint(a) for a in agents]
        akeys = [_hash_bytes(json.dumps(fp, sort_keys=True).encode("utf-8")) for fp in fps]
        for symbol, df in data_by_symbol.items():
            fkey = frame_key(df)
            for ai in range(len(agents)):
                path = self._path(akeys[ai], symbol, fkey)
                hit = self._load(path, df)
                if hit is not None:
                    out[(ai, symbol)] = hit
                else:
                    misses.append(((ai, symbol), path, fps[ai]))

        if misses:
            tasks = [(agents[ai], symbol, data_by_symbol[symbol]) for (ai, symbol), _, _ in misses]
            results = None
            if self.n_jobs > 1 and len(tasks) > 1:
                try:
                    with ProcessPoolExecutor(max_workers=self.n_jobs) as pool:
                        results = list(pool.map(_compute_task, tasks))
                except (BrokenProcessPool, OSError) as exc:
                    # Worker pools occasionally fail on Windows (e.g. WinError 6);
                    # the computation is deterministic, so fall back to serial.
                    print(f"signal cache: process pool failed ({exc!r}); computing serially")
                    results = None
            if results is None:
                results = [_compute_task(t) for t in tasks]
            for ((key, path, fp), series) in zip(misses, results):
                self._store(path, series, fp)
                out[key] = series
        return out


def series_lookup(series: SignalSeries) -> Dict[pd.Timestamp, int]:
    """Map date -> row position for a series (dates are unique in clean data)."""
    return {d: i for i, d in enumerate(series.dates)}
