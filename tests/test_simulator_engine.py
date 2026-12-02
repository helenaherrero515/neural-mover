from __future__ import annotations

import pytest

from dataflowai.simulator import presets, workloads
from dataflowai.simulator.engine import Engine, Event, EventType


def test_engine_orders_by_time_then_fifo() -> None:
    engine = Engine()
    seen: list[str] = []

    def record(e: Event) -> None:
        seen.append(e.payload)

    engine.on(EventType.REQUEST_ARRIVAL, record)
    engine.schedule(2.0, EventType.REQUEST_ARRIVAL, "c")
    engine.schedule(1.0, EventType.REQUEST_ARRIVAL, "a")
    engine.schedule(1.0, EventType.REQUEST_ARRIVAL, "b")
    assert engine.run() == 3
    assert seen == ["a", "b", "c"]
    assert engine.now == 2.0


def test_engine_rejects_past_events() -> None:
    engine = Engine()
    engine.schedule(1.0, EventType.REQUEST_ARRIVAL)
    engine.run()
    with pytest.raises(ValueError):
        engine.schedule(0.5, EventType.REQUEST_ARRIVAL)


def test_multi_node_preset_is_connected() -> None:
    topo = presets.multi_node(nodes=2, gpus_per_node=2)
    path = topo.path("n0.gpu0.hbm", "n1.gpu1.hbm", 2**20)
    assert path[0].a.startswith("n0") and path[-1].b.startswith("n1")


def test_shared_prefix_blocks_collide() -> None:
    spec = workloads.SyntheticSpec(
        20, rate=1.0, prompt_tokens=64, output_tokens=8, shared_fraction=0.5, n_prefixes=1
    )
    reqs = list(workloads.synthetic(spec, block_tokens=16, seed=0))
    assert all(r.prompt_blocks[:2] == ("p0:0", "p0:1") for r in reqs)
    assert len({r.prompt_blocks[3] for r in reqs}) == len(reqs)


def test_agentic_turn_prefix_is_previous_history() -> None:
    spec = workloads.AgenticSpec(n_sessions=1, session_rate=1.0, min_turns=3, max_turns=3)
    t0, t1, _ = list(workloads.agentic(spec, block_tokens=16, seed=0))
    history = t0.prompt_blocks + t0.output_blocks
    assert t1.prompt_blocks[: len(history)] == history
    assert t0.prompt_blocks[0] == "sys:0"
