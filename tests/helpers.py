"""Helpers shared by the test-suite (kept out of conftest.py so they can be imported)."""
import runpy
import sys
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_script(name: str, args: Iterable[str]) -> None:
    """Run `scripts/<name>.py` as `__main__` with the given CLI arguments."""
    script = REPO_ROOT / "scripts" / f"{name}.py"
    old_argv = sys.argv
    sys.argv = [str(script), *args]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = old_argv


def require_data(group: str) -> None:
    """Skip the calling test when the local price data of `group` is absent,
    fail it when the data differs from data/MANIFEST.csv.

    The price files are not in the repository (third-party licences), see
    README, section "Data".
    """
    import pytest

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        from verify_data_manifest import HOW_TO_GET, verify
    finally:
        sys.path.pop(0)
    status, problems = verify(group)
    if status == "missing":
        pytest.skip(f"{group} price data not present locally: {HOW_TO_GET[group]}")
    if status == "mismatch":
        pytest.fail(f"{group} price data differs from data/MANIFEST.csv:\n  " + "\n  ".join(problems))
