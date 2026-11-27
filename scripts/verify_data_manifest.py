"""
Verify (or regenerate) data/MANIFEST.csv: checksums of the third-party price
files that are NOT stored in the repository.

The repository is public, but the price data may not be redistributed:
Stooq (WIG20, FTSE 100) forbids redistribution without consent, and Alpaca
market data is licensed for personal use only. Each user downloads the data
locally (see README, "Data"), and this manifest proves the local copy is the
one the published results were computed from.

Hashes are SHA-256 over the file bytes with CRLF normalised to LF, so a
checkout on Windows and on Linux gives the same digest.

Usage:
    python scripts/verify_data_manifest.py                 # verify every group
    python scripts/verify_data_manifest.py --group wig20   # verify one group
    python scripts/verify_data_manifest.py --write         # regenerate from local files
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "data" / "MANIFEST.csv"
FIELDS = ["group", "path", "sha256", "rows", "first_date", "last_date", "source"]

# group -> (glob patterns relative to the repo root, source description)
GROUPS: Dict[str, Tuple[List[str], str]] = {
    "wig20": (["data/daily/*.csv"], "stooq.pl daily, manual download"),
    "ftse100": (["data/daily_ftse100/*.csv"], "stooq.com daily, manual download"),
    "us": (
        ["data/daily_us/*.csv", "data/universe/adjustments.csv"],
        "Alpaca SIP daily bars (scripts/fetch_alpaca_bars.py); adjustments via scripts/derive_spinoff_adjustments.py",
    ),
}
# Tracked in git (session times only, no prices), so not part of the manifest.
EXCLUDED = {"data/daily_us/calendar.csv"}

HOW_TO_GET = {
    "wig20": "download the Stooq daily CSVs into data/daily/ (README, section 'Data')",
    "ftse100": "download the Stooq daily CSVs into data/daily_ftse100/ (README, section 'Data')",
    "us": "run scripts/fetch_alpaca_bars.py and scripts/derive_spinoff_adjustments.py with config_us.yaml",
}


def file_digest(path: Path) -> Tuple[str, int, str, str]:
    """(sha256 of LF-normalised bytes, data rows, first date, last date)."""
    data = path.read_bytes().replace(b"\r\n", b"\n")
    lines = [ln for ln in data.split(b"\n") if ln.strip()]
    rows = max(len(lines) - 1, 0)
    header = lines[0].decode("utf-8").split(",") if lines else []
    first = last = ""
    if rows and header and header[0].strip().lower() in ("date", "timestamp"):
        first = lines[1].decode("utf-8").split(",")[0]
        last = lines[-1].decode("utf-8").split(",")[0]
    return hashlib.sha256(data).hexdigest(), rows, first, last


def local_files(group: str) -> List[Path]:
    patterns, _ = GROUPS[group]
    found = set()
    for pattern in patterns:
        for p in REPO_ROOT.glob(pattern):
            rel = p.relative_to(REPO_ROOT).as_posix()
            if p.is_file() and rel not in EXCLUDED:
                found.add(p)
    return sorted(found)


def read_manifest() -> List[Dict[str, str]]:
    with MANIFEST.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_manifest() -> int:
    entries = []
    for group, (_, source) in GROUPS.items():
        for path in local_files(group):
            sha, rows, first, last = file_digest(path)
            entries.append({
                "group": group, "path": path.relative_to(REPO_ROOT).as_posix(), "sha256": sha,
                "rows": rows, "first_date": first, "last_date": last, "source": source,
            })
    with MANIFEST.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
    return len(entries)


def verify(group: str) -> Tuple[str, List[str]]:
    """Return ("ok" | "missing" | "mismatch", problems) for one group.

    "missing": at least one listed file is absent (data not downloaded).
    "mismatch": every file is present but some differ from the manifest.
    """
    expected = [e for e in read_manifest() if e["group"] == group]
    if not expected:
        return "mismatch", [f"group '{group}' is not in {MANIFEST.name}"]
    missing, wrong = [], []
    for e in expected:
        path = REPO_ROOT / e["path"]
        if not path.exists():
            missing.append(e["path"])
            continue
        sha, rows, first, last = file_digest(path)
        if sha != e["sha256"]:
            wrong.append(
                f"{e['path']}: rows {rows} ({first}..{last}), expected {e['rows']} "
                f"({e['first_date']}..{e['last_date']})"
            )
    if missing:
        return "missing", [f"{len(missing)} file(s) missing, e.g. {missing[0]}"]
    if wrong:
        return "mismatch", wrong
    return "ok", []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", choices=sorted(GROUPS), action="append")
    parser.add_argument("--write", action="store_true", help="regenerate the manifest from local files")
    args = parser.parse_args()

    if args.write:
        print(f"Wrote {write_manifest()} entries to {MANIFEST.relative_to(REPO_ROOT)}")
        return

    failed = False
    for group in args.group or list(GROUPS):
        status, problems = verify(group)
        print(f"{group:8s} {status}")
        if status == "missing":
            print(f"         {problems[0]}; to fix: {HOW_TO_GET[group]}")
        for p in problems if status == "mismatch" else []:
            print(f"         {p}")
        failed |= status != "ok"
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
