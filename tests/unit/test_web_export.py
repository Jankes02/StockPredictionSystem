"""The web export must contain derived output only (no prices, no money, no
single-instrument series) and keep Alpaca-based results out unless asked."""
import json
import re
import sys

import pytest

from tests.helpers import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import export_web_data as ewd  # noqa: E402

sys.path.pop(0)


# The Alpaca-based results are git-ignored (Alpaca terms), so the US part of the
# export can only be checked on a machine that has them.
HAS_US_RESULTS = (REPO_ROOT / "live" / "selection.json").exists() and any(
    (REPO_ROOT / "results" / "experiments").glob("us_*/*/")
)
needs_us = pytest.mark.skipif(not HAS_US_RESULTS, reason="Alpaca-based results are local only")


@pytest.fixture(scope="module")
def docs_with_us():
    if not HAS_US_RESULTS:
        pytest.skip("Alpaca-based results are local only")
    return ewd.build_documents(include_us=True)


def _walk(obj, path="$"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path, k, v
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, f"{path}[{i}]")


def _curves(obj):
    for path, key, val in _walk(obj):
        if key == "curves":
            for name, curve in val.items():
                yield f"{path}.{name}", curve


def test_production_export_has_no_us_files():
    docs = ewd.build_documents(include_us=False)
    assert set(docs) == {"meta.json", "paper_wig20.json", "paper_ftse.json"}
    assert docs["meta.json"]["us_data"] is False


def test_preview_export_adds_us_files(docs_with_us):
    assert {"us_research.json", "registry.json"} <= set(docs_with_us)


@pytest.mark.parametrize("name", ["paper_wig20.json", "paper_ftse.json", "us_research.json", "registry.json"])
def test_no_forbidden_keys(docs_with_us, name):
    forbidden = re.compile(r"^(open|high|low|close|equity)$|price|fill|cash|qty|quantity|volume|vwap|buying_power",
                           re.IGNORECASE)
    bad = [f"{p}.{k}" for p, k, _ in _walk(docs_with_us[name]) if forbidden.search(str(k))]
    assert bad == []


def test_every_curve_is_normalised_portfolio_level(docs_with_us):
    found = 0
    for name, doc in docs_with_us.items():
        for where, curve in _curves(doc):
            found += 1
            assert curve, f"{name}{where} is empty"
            assert curve[0]["value"] == 1.0, f"{name}{where} does not start at 1.0"
            assert set(curve[0]) == {"date", "value"}, f"{name}{where} carries extra fields"
            # no single-instrument or benchmark series: only strategy / model / variant curves
            assert not re.search(r"buy_and_hold|benchmark|wig20|ftse|dia|spy", where.split(".")[-1], re.I), where
    assert found > 20


def test_guard_rejects_prices_and_unnormalised_curves():
    with pytest.raises(ValueError, match="forbidden key"):
        ewd.assert_derived_only({"rows": [{"date": "2024-01-02", "close": 101.2}]})
    with pytest.raises(ValueError, match="forbidden key"):
        ewd.assert_derived_only({"fill_price": 1.0})
    with pytest.raises(ValueError, match="does not start at 1.0"):
        ewd.assert_derived_only({"curves": {"x": [{"date": "2024-01-02", "value": 100000.0}]}})


def test_written_files_are_strict_json(tmp_path, docs_with_us):
    ewd.write_documents(docs_with_us, tmp_path)
    (tmp_path / "stale.json").write_text("{}", encoding="utf-8")
    ewd.write_documents(ewd.build_documents(include_us=False), tmp_path)
    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["meta.json", "paper_ftse.json", "paper_wig20.json"]
    for p in tmp_path.glob("*.json"):
        json.loads(p.read_text(encoding="utf-8"))  # NaN/Infinity would fail here


def test_headline_matches_published_result():
    docs = ewd.build_documents(include_us=False)
    head = docs["paper_wig20.json"]["headline"][0]
    assert head["test_sharpe"] == pytest.approx(1.06332, abs=1e-5)
    assert docs["paper_wig20.json"]["curves"]["strategy"][-1]["value"] == pytest.approx(1.231, abs=1e-3)


@needs_us
def test_us_forward_test_date(docs_with_us):
    assert docs_with_us["us_research.json"]["forward_test_not_before"] == "2027-05-27"
