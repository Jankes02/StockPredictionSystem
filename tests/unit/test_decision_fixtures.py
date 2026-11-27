"""The committed parity fixtures for the TypeScript DecisionAgent must match
what the current Python DecisionAgent produces."""
import sys

from tests.helpers import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import gen_decision_fixtures as gen  # noqa: E402

sys.path.pop(0)


def test_fixtures_are_up_to_date():
    committed = gen.OUT.read_text(encoding="utf-8")
    assert committed == gen.render(gen.build()), "run: python scripts/gen_decision_fixtures.py"


def test_fixtures_cover_every_branch():
    cases = gen.build()["cases"]
    actions = {d["action"] for c in cases for d in c["expected"]}
    assert actions == {"BUY", "SELL"}
    assert {c["options"]["mode"] for c in cases} == {"passive", "balanced", "aggressive"}
    assert any(c["options"]["maxPositions"] == 0 for c in cases)
    assert any(c["options"]["kindWeights"] for c in cases)
    assert any(s["kind"] == "event" for c in cases for s in c["signals"])
