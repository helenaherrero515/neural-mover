from __future__ import annotations

from dataflowai.control.safety import ConstraintChecker
from dataflowai.core.actions import Evict, Move, Route
from dataflowai.core.objects import DataObject, ObjectType
from dataflowai.core.state import ClusterState
from dataflowai.core.topology import Topology


def _state(topo: Topology) -> ClusterState:
    state = ClusterState(topo)
    state.place(DataObject("a", ObjectType.KV, 10**8, "gpu0.hbm"))
    return state


def test_valid_move(small_topology: Topology) -> None:
    state = _state(small_topology)
    assert ConstraintChecker().validate(Move("a", "gpu0.hbm", "gpu1.hbm"), state).ok


def test_rejects_capacity_violation(small_topology: Topology) -> None:
    state = _state(small_topology)
    state.place(DataObject("fill", ObjectType.KV, 10**9 - 10, "gpu1.hbm"))
    checker = ConstraintChecker()
    verdict = checker.validate(Move("a", "gpu0.hbm", "gpu1.hbm"), state)
    assert not verdict.ok and verdict.reason == "capacity"
    assert checker.rejections == {"capacity": 1}


def test_rejects_stale_source_and_pinned(small_topology: Topology) -> None:
    state = _state(small_topology)
    checker = ConstraintChecker()
    assert checker.validate(Move("a", "n0.dram", "gpu1.hbm"), state).reason == "stale_source"
    state.objects["a"].pinned = True
    assert checker.validate(Evict("a"), state).reason == "pinned"


def test_rejects_unknown_worker(small_topology: Topology) -> None:
    assert not ConstraintChecker().validate(Route("r", "gpu9"), _state(small_topology)).ok
