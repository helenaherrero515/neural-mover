from __future__ import annotations

from dataflowai.core.objects import DataObject, ObjectType, Temperature
from dataflowai.models.reuse import RecencyFrequencyPredictor, temperature


def _obj(count: int, last: float) -> DataObject:
    return DataObject(
        "b", ObjectType.KV, 1, "t", created_at=0.0, last_access=last, access_count=count
    )


def test_frequent_recent_block_is_hotter() -> None:
    pred = RecencyFrequencyPredictor()
    hot = pred.predict(_obj(10, last=99.0), now=100.0, horizon_s=10.0)
    cold = pred.predict(_obj(3, last=10.0), now=100.0, horizon_s=10.0)
    assert hot.probability > cold.probability
    assert hot.uncertainty < cold.uncertainty


def test_never_accessed_is_dead() -> None:
    p = RecencyFrequencyPredictor().predict(_obj(0, last=0.0), now=50.0, horizon_s=10.0)
    assert temperature(p.probability) == Temperature.DEAD
