from __future__ import annotations

from dataflowai.core.specs import LLAMA_3_8B
from dataflowai.core.topology import Topology
from dataflowai.policies.base import DataMovementPolicy
from dataflowai.policies.eviction import LRU, StaticTiering
from dataflowai.policies.routing import KVAwareRouter, RoundRobinRouter
from dataflowai.policies.transfer import CostAwareTransfer, MoveAll, RecomputeAll
from dataflowai.simulator import presets, workloads
from dataflowai.simulator.simulation import Simulation, SimulationResult
from dataflowai.telemetry.recorder import MemoryRecorder

REUSE = workloads.SyntheticSpec(
    200, rate=20.0, prompt_tokens=2048, output_tokens=32, shared_fraction=0.9, n_prefixes=4
)


def _policy(router: object, transfer: object) -> DataMovementPolicy:
    return DataMovementPolicy(router, transfer, LRU(), StaticTiering())  # type: ignore[arg-type]


def _run(
    policy: DataMovementPolicy, topo: Topology | None = None, recorder: MemoryRecorder | None = None
) -> tuple[Simulation, SimulationResult]:
    topo = topo or presets.single_node(gpus=4, hbm_gib=4, dram_gib=16, cxl_gib=16)
    sim = Simulation(
        topo, LLAMA_3_8B, policy, workloads.synthetic(REUSE, 16, seed=1), recorder=recorder
    )
    return sim, sim.run()


def _assert_capacity(sim: Simulation) -> None:
    for tid, tier in sim.topology.tiers.items():
        assert 0 <= sim.state.used(tid) <= tier.capacity_bytes, tid


def test_all_requests_complete_and_capacity_holds() -> None:
    sim, result = _run(_policy(RoundRobinRouter(), CostAwareTransfer(LLAMA_3_8B, 16)))
    assert len(result.records) == REUSE.n_requests
    assert result.counters.dropped_requests == 0
    assert all(r.ttft > 0 and r.e2e >= r.ttft for r in result.records)
    _assert_capacity(sim)


def test_kv_aware_routing_raises_hbm_hits() -> None:
    _, rr = _run(_policy(RoundRobinRouter(), RecomputeAll()))
    _, kv = _run(_policy(KVAwareRouter(), RecomputeAll()))
    rr_hits = rr.summary()["hbm_hit_ratio"]
    kv_hits = kv.summary()["hbm_hit_ratio"]
    assert rr_hits is not None and kv_hits is not None
    assert kv_hits > rr_hits


def test_recompute_all_moves_no_request_bytes() -> None:
    rec = MemoryRecorder()
    _run(_policy(RoundRobinRouter(), RecomputeAll()), recorder=rec)
    assert not [r for r in rec.records if r["reason"] == "transfer"]


def test_move_all_reuses_more_than_recompute_all() -> None:
    _, move = _run(_policy(RoundRobinRouter(), MoveAll()))
    _, recompute = _run(_policy(RoundRobinRouter(), RecomputeAll()))
    assert move.summary()["bytes_moved"] > 0  # type: ignore[operator]
    assert move.summary()["reuse_ratio"] > recompute.summary()["reuse_ratio"]  # type: ignore[operator]


def test_memory_pressure_triggers_demotion() -> None:
    tiny = presets.single_node(gpus=2, hbm_gib=0.25, dram_gib=1, cxl_gib=4)
    sim, result = _run(_policy(KVAwareRouter(), MoveAll()), topo=tiny)
    assert result.counters.demotions > 0
    _assert_capacity(sim)


def test_agentic_sessions_reuse_history() -> None:
    spec = workloads.AgenticSpec(
        n_sessions=4, session_rate=1.0, min_turns=5, max_turns=5, think_time_s=5.0
    )
    sim = Simulation(
        presets.single_node(gpus=2),
        LLAMA_3_8B,
        _policy(KVAwareRouter(), CostAwareTransfer(LLAMA_3_8B, 16)),
        workloads.agentic(spec, 16, seed=0),
    )
    result = sim.run()
    assert len(result.records) == 20
    later_turns = [r for r in result.records if not r.request_id.endswith(".t0")]
    assert all(r.hit_tokens + r.moved_tokens > 0 for r in later_turns)
