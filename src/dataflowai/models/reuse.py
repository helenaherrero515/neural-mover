"""Future-demand prediction (spec sections 10-12): P(object is accessed within horizon).

Phase 3 replaces the heuristic below with learned predictors (GBDT first, then
sequence and graph models) behind the same interface. Predictions carry an uncertainty
so the controller can fall back to a safe policy when the model is unsure (Risk 4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from dataflowai.core.objects import DataObject, Temperature


@dataclass(frozen=True)
class ReusePrediction:
    probability: float  # P(access within horizon)
    uncertainty: float  # std-dev style spread, 0 = certain


class ReusePredictor(Protocol):
    def predict(self, obj: DataObject, now: float, horizon_s: float) -> ReusePrediction: ...


class RecencyFrequencyPredictor:
    """Treats accesses as a Poisson process with rate estimated from history.

    Rate = access_count / age, damped by time since last access. It is a reference
    point for learned models, not a contribution in itself.
    """

    def __init__(self, idle_halflife_s: float = 30.0) -> None:
        self.idle_halflife_s = idle_halflife_s

    def predict(self, obj: DataObject, now: float, horizon_s: float) -> ReusePrediction:
        age = max(now - obj.created_at, 1e-9)
        idle = max(now - obj.last_access, 0.0)
        rate = (obj.access_count / age) * 0.5 ** (idle / self.idle_halflife_s)
        p = 1.0 - math.exp(-rate * horizon_s)
        # Few observations -> wide uncertainty.
        uncertainty = 1.0 / math.sqrt(obj.access_count + 1)
        return ReusePrediction(p, uncertainty)


def temperature(p: float, hot: float = 0.5, warm: float = 0.1, cold: float = 0.01) -> Temperature:
    if p >= hot:
        return Temperature.HOT
    if p >= warm:
        return Temperature.WARM
    if p >= cold:
        return Temperature.COLD
    return Temperature.DEAD
