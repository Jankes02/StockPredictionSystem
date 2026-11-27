"""
Characterisation tests for DecisionAgent: they pin down the published
behaviour (including its known quirks) so later refactors cannot change it
by accident.
"""
import math

import pytest

from src.agents.DecisionAgent import DEFAULT_KIND_WEIGHTS, DecisionAgent


def sig(symbol, agent, signal, confidence, kind):
    return {"symbol": symbol, "agent": agent, "signal": signal, "confidence": confidence, "kind": kind}


def test_default_family_weights_are_the_published_prior():
    assert DEFAULT_KIND_WEIGHTS == {
        "trend": 1.3,
        "momentum": 1.0,
        "mean_reversion": 0.8,
        "volatility": 0.5,
    }


@pytest.mark.parametrize(
    "mode,expected",
    [("aggressive", "BUY"), ("balanced", "HOLD"), ("passive", "HOLD")],
)
def test_thresholds_per_mode(mode, expected):
    agent = DecisionAgent(mode=mode, min_confidence=0.0)
    decisions = agent.decide([sig("AAA", "macd", 1, 0.35, "momentum")])
    actions = [d["action"] for d in decisions]
    assert actions == ([] if expected == "HOLD" else [expected])


def test_score_is_weighted_sum_of_signed_confidences():
    agent = DecisionAgent(mode="aggressive", min_confidence=0.0)
    decisions = agent.decide([
        sig("AAA", "rsi", 1, 0.5, "mean_reversion"),   # 0.8 * 0.5 = 0.40
        sig("AAA", "macd", -1, 0.05, "momentum"),      # -0.05
    ])
    assert len(decisions) == 1
    assert decisions[0]["action"] == "BUY"
    assert decisions[0]["score"] == pytest.approx(0.35)
    assert decisions[0]["confidence"] == pytest.approx(0.35)


def test_min_confidence_drops_weak_signals():
    agent = DecisionAgent(mode="aggressive", min_confidence=0.4)
    decisions = agent.decide([sig("AAA", "macd", 1, 0.35, "momentum")])
    assert decisions == []


def test_sell_threshold_is_symmetric():
    agent = DecisionAgent(mode="aggressive", min_confidence=0.0)
    decisions = agent.decide([sig("AAA", "macd", -1, 0.31, "momentum")])
    assert [d["action"] for d in decisions] == ["SELL"]


def test_passive_mode_drops_contributions_against_trend():
    agent = DecisionAgent(mode="passive", min_confidence=0.0)
    signals = [
        sig("AAA", "ma_trend", 1, 0.5, "trend"),     # trend up, contributes 0.65
        sig("AAA", "macd", 1, 0.6, "momentum"),      # with trend, 0.6
        sig("AAA", "rsi", -1, 1.0, "mean_reversion"),  # against trend -> dropped
    ]
    decisions = agent.decide(signals)
    assert [d["action"] for d in decisions] == ["BUY"]
    assert decisions[0]["score"] == pytest.approx(1.25)
    assert {c["agent"] for c in decisions[0]["contributing_agents"]} == {"ma_trend", "macd"}


def test_nan_trend_confidence_maps_trend_direction_to_minus_one():
    """Known quirk: a NaN trend total compares False with > 0, giving -1."""
    agent = DecisionAgent(mode="passive", min_confidence=0.0)
    trend_dir = agent._trend_direction([sig("AAA", "ma_trend", 1, math.nan, "trend")])
    assert trend_dir == -1


def test_hold_decisions_are_not_returned():
    agent = DecisionAgent(mode="balanced", min_confidence=0.0)
    assert agent.decide([sig("AAA", "macd", 1, 0.2, "momentum")]) == []


def test_unknown_kind_gets_weight_one():
    agent = DecisionAgent(mode="aggressive", min_confidence=0.0)
    decisions = agent.decide([sig("AAA", "x", 1, 0.3, "something_new")])
    assert decisions[0]["score"] == pytest.approx(0.3)


def test_decisions_follow_first_appearance_order_of_symbols():
    agent = DecisionAgent(mode="aggressive", min_confidence=0.0)
    decisions = agent.decide([
        sig("ZZZ", "macd", 1, 0.9, "momentum"),
        sig("AAA", "macd", 1, 0.5, "momentum"),
    ])
    assert [d["symbol"] for d in decisions] == ["ZZZ", "AAA"]


def test_max_positions_keeps_sells():
    """
    Fixed behaviour: the cap keeps every SELL plus the strongest BUYs. (The
    published version truncated the mixed list and dropped CCC's exit here;
    no published result used max_positions.)
    """
    agent = DecisionAgent(mode="aggressive", min_confidence=0.0, max_positions=2)
    decisions = agent.decide([
        sig("AAA", "macd", 1, 0.9, "momentum"),
        sig("BBB", "macd", 1, 0.8, "momentum"),
        sig("DDD", "macd", 1, 0.5, "momentum"),
        sig("CCC", "macd", -1, 0.4, "momentum"),
    ])
    assert [(d["symbol"], d["action"]) for d in decisions] == [("CCC", "SELL"), ("AAA", "BUY"), ("BBB", "BUY")]


def test_trend_direction_without_trend_weight_key():
    agent = DecisionAgent(mode="passive", min_confidence=0.0, kind_weights={"momentum": 1.0})
    assert agent._trend_direction([sig("AAA", "ma_trend", 1, 0.5, "trend")]) == 1
