"""Tests for scripts/verify_data_manifest.py (checksums of untracked price data)."""
import sys

import pytest

from tests.helpers import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import verify_data_manifest as vdm  # noqa: E402

sys.path.pop(0)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(vdm, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(vdm, "MANIFEST", tmp_path / "data" / "MANIFEST.csv")
    monkeypatch.setattr(vdm, "GROUPS", {"wig20": (["data/daily/*.csv"], "test")})
    (tmp_path / "data" / "daily").mkdir(parents=True)
    (tmp_path / "data" / "daily" / "abc.csv").write_bytes(b"Date,Close\n2024-01-02,1.0\n2024-01-03,1.1\n")
    vdm.write_manifest()
    return tmp_path


def test_digest_ignores_line_endings(tmp_path):
    lf, crlf = tmp_path / "lf.csv", tmp_path / "crlf.csv"
    lf.write_bytes(b"Date,Close\n2024-01-02,1.0\n")
    crlf.write_bytes(b"Date,Close\r\n2024-01-02,1.0\r\n")
    assert vdm.file_digest(lf) == vdm.file_digest(crlf)
    assert vdm.file_digest(lf)[1:] == (1, "2024-01-02", "2024-01-02")


def test_verify_ok_missing_and_mismatch(repo):
    assert vdm.verify("wig20") == ("ok", [])
    path = repo / "data" / "daily" / "abc.csv"
    path.write_bytes(b"Date,Close\n2024-01-02,1.0\n")
    status, problems = vdm.verify("wig20")
    assert status == "mismatch" and "abc.csv" in problems[0]
    path.unlink()
    assert vdm.verify("wig20")[0] == "missing"


def test_manifest_holds_no_prices():
    """The committed manifest must only carry checksums and metadata."""
    header = (REPO_ROOT / "data" / "MANIFEST.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == vdm.FIELDS
