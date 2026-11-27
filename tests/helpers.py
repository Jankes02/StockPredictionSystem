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
