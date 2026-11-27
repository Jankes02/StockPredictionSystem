from typing import TypedDict, Literal


class AgentSignal(TypedDict):
    symbol: str
    agent: str
    signal: int           # -1, 0, 1
    confidence: float
    # "event" (e.g. the PEAD agent) is not in DecisionAgent.DEFAULT_KIND_WEIGHTS
    # and therefore gets the neutral weight 1.0.
    kind: Literal["trend", "momentum", "volatility", "mean_reversion", "event"]
