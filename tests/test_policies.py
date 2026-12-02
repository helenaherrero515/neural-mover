from __future__ import annotations

from dataflowai.core.actions import Evict, Move
from dataflowai.core.objects import DataObject, ObjectType, Request
from dataflowai.core.specs import LLAMA_3_8B
from dataflowai.core.state import ClusterState
from dataflowai.core.topology import Topology
from dataflowai.policies.base import DataMovementPolicy
from dataflowai.policies.eviction import LFU, LRU, StaticTiering
from dataflowai.policies.routing import KVAwareRouter, LeastLoadedRouter, RoundRobinRouter
from dataflowai.policies.transfer import CostAwareTransfer


def _kv(oid: str, tier: str, size: int = 1000, last: float = 0.0, count: int = 0) -> DataObject:
    return DataObject(oid, ObjectType.KV, size, tier, last_access=last, access_count=count)


def _req(blocks: tuple[str, ...]) -> Request:
    return Request("r", "s", 0.0, 16 * len(blocks), 8, prompt_blocks=blocks)


def test_round_robin_cycles(small_topology: Topology) -> None:
    state = ClusterState(small_topology)
    router = RoundRobinRouter()
    picks = [router.route(_req(()), state) for _ in range(4)]
    assert picks == ["gpu0", "gpu1", "gpu0", "gpu1"]


def test_least_loaded(small_topology: Topology) -> None:
    state = ClusterState(small_topology)
    state.workers["gpu0"].queue.append("x")
    assert LeastLoadedRouter().route(_req(()), state) == "gpu1"


def test_kv_aware_prefers_prefix_holder(small_topology: Topology) -> None:
    state = ClusterState(small_topology)
    state.place(_kv("a", "gpu1.hbm"))
    state.place(_kv("b", "gpu1.hbm"))
    assert KVAwareRouter().route(_req(("a", "b", "c")), state) == "gpu1"


def test_lru_and_lfu_order(small_topology: Topology) -> None:
    state = ClusterState(small_topology)
    state.place(_kv("x", "gpu0.hbm"))
    state.place(_kv("y", "gpu0.hbm"))
    for _ in range(3):
        state.touch("x")  # x: most recent and most frequent
    state.now = 1.0
    state.touch("y")  # y is now most recent, x most frequent
    lru = list(LRU().rank(state.resident("gpu0.hbm"), state))
    lfu = list(LFU().rank(state.resident("gpu0.hbm"), state))
    assert lru[0].id == "x"
    assert lfu[0].id == "y"


def test_static_tiering_steps_down(small_topology: Topology) -> None:
    state = ClusterState(small_topology)
    tiering = StaticTiering()
    assert tiering.demote_target(_kv("a", "gpu0.hbm"), state) == "n0.dram"
    assert tiering.demote_target(_kv("b", "n0.dram"), state) == "n0.cxl"
    assert tiering.demote_target(_kv("c", "n0.cxl"), state) is None


def test_eviction_frees_enough_and_skips_protected(small_topology: Topology) -> None:
    state = ClusterState(small_topology)
    for i in range(4):
        state.place(_kv(f"k{i}", "gpu0.hbm", size=100, last=float(i)))
    policy = DataMovementPolicy(
        RoundRobinRouter(), CostAwareTransfer(LLAMA_3_8B, 16), LRU(), StaticTiering()
    )
    actions = policy.choose_eviction("gpu0.hbm", 150, state, protected={"k0"})
    assert actions == [Move("k1", "gpu0.hbm", "n0.dram"), Move("k2", "gpu0.hbm", "n0.dram")]
    assert all(not isinstance(a, Evict) for a in actions)


def test_cost_aware_moves_over_nvlink_not_when_congested(small_topology: Topology) -> None:
    state = ClusterState(small_topology)
    size = LLAMA_3_8B.kv_bytes_per_token * 16
    state.place(_kv("a", "gpu1.hbm", size=size))
    worker = small_topology.workers["gpu0"]
    policy = CostAwareTransfer(LLAMA_3_8B, 16)
    cands = [(100, state.objects["a"])]
    assert policy.select(_req(()), worker, cands, state) == [state.objects["a"]]
    state.link_busy_until["nvl01"] = 10.0  # link saturated for 10 s
    assert policy.select(_req(()), worker, cands, state) == []
