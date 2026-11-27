"""
Generate parity fixtures for the TypeScript port of DecisionAgent
(web/src/lib/decision.ts): random but seeded synthetic signals, the options
they were decided with, and the decisions of the real Python DecisionAgent.

The signals are synthetic (no market data). Rerun after any change to
src/agents/DecisionAgent.py; tests/unit/test_decision_fixtures.py fails while
the committed file is stale, and web/src/lib/decision.test.ts fails while the
port disagrees with it.

Usage:
    python scripts/gen_decision_fixtures.py
"""
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agents.DecisionAgent import DecisionAgent  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "web" / "src" / "lib" / "__fixtures__" / "decisions.json"
SEED = 20261127
N_CASES = 250

AGENTS = [("macd", "momentum"), ("rsi", "mean_reversion"), ("roc", "momentum"),
          ("bollinger", "volatility"), ("ma_trend", "trend")]
MIN_CONFIDENCES = [0.0, 0.05, 0.1, 0.15, 0.25, 0.4]


def _confidence(rng: random.Random, min_conf: float) -> float:
    r = rng.random()
    if r < 0.1:
        return min_conf  # exactly on the threshold (>= keeps it)
    if r < 0.15:
        return 0.0
    return round(rng.random(), 4)


def make_case(rng: random.Random) -> Dict[str, Any]:
    mode = rng.choice(["passive", "balanced", "aggressive"])
    min_conf = rng.choice(MIN_CONFIDENCES)
    max_positions = rng.choice([None, None, None, 0, 1, 2])
    kind_weights = None
    if rng.random() < 0.2:
        kind_weights = {k: round(rng.uniform(0.2, 2.0), 2) for k in ("trend", "momentum", "mean_reversion", "volatility")}
    signals: List[Dict[str, Any]] = []
    for i in range(rng.randint(1, 3)):
        symbol = f"S{i}"
        agents = list(AGENTS)
        if rng.random() < 0.15:
            agents.append(("pead", "event"))  # kind without a default weight -> 1.0
        if rng.random() < 0.1:
            agents.append(("ma_trend_2", "trend"))  # two trend agents
        for agent, kind in agents:
            signals.append({
                "symbol": symbol, "agent": agent, "kind": kind,
                "signal": rng.choice([-1, 0, 1, 1, -1]),
                "confidence": _confidence(rng, min_conf),
            })
    rng.shuffle(signals)  # symbols interleave; per-symbol order must be preserved
    agent = DecisionAgent(mode=mode, min_confidence=min_conf, max_positions=max_positions, kind_weights=kind_weights)
    return {
        "options": {"mode": mode, "minConfidence": min_conf, "maxPositions": max_positions,
                    "kindWeights": kind_weights},
        "signals": signals,
        "expected": agent.decide(signals),
    }


def build() -> Dict[str, Any]:
    rng = random.Random(SEED)
    return {"seed": SEED, "source": "src/agents/DecisionAgent.py", "cases": [make_case(rng) for _ in range(N_CASES)]}


def render(doc: Dict[str, Any]) -> str:
    return json.dumps(doc, indent=None, separators=(",", ":")) + "\n"


def main() -> None:
    doc = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(doc), encoding="utf-8")
    actions = [d["action"] for c in doc["cases"] for d in c["expected"]]
    print(f"Wrote {len(doc['cases'])} cases ({actions.count('BUY')} BUY, {actions.count('SELL')} SELL) to "
          f"{OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
