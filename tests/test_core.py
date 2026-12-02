from __future__ import annotations

import pytest

from dataflowai.core import costs
from dataflowai.core.actions import Move, to_intent
from dataflowai.core.objects import DataObject, ObjectType
from dataflowai.core.specs import LLAMA_3_8B
from dataflowai.core.state import ClusterState
from dataflowai.core.topology import LinkKind, Topology


def test_kv_bytes_per_token_llama3_8b() -> None:
    # 2 (K,V) * 32 layers * 8 kv heads * 128 dim * 2 bytes = 128 KiB
    assert LLAMA_3_8B.kv_bytes_per_token == 131072


def test_path_prefers_nvlink_between_gpus(small_topology: Topology) -> None:
    path = small_topology.path("gpu0.hbm", "gpu1.hbm", 64 * 2**20)
    assert [link.kind for link in path] == [LinkKind.NVLINK]


def test_path_to_cxl_goes_through_dram(small_topology: Topology) -> None:
    path = small_topology.path("gpu0.hbm", "n0.cxl", 2**20)
    assert [link.id for link in path] == ["pcie0", "cxl0"]


def test_transfer_time_uses_bottleneck(small_topology: Topology) -> None:
    path = small_topology.path("gpu0.hbm", "n0.cxl", 5 * 10**10)
    t = costs.transfer_time(path, 5 * 10**10)
    assert t == pytest.approx(3e-6 + 1.0)  # 50 GB over the 50 GB/s PCIe bottleneck


def test_move_or_recompute_flips_with_bandwidth() -> None:
    ctx = 32 * 1024
    slow = costs.move_or_recompute(LLAMA_3_8B, ctx, bandwidth_Bps=10e9 / 8, effective_flops=5e14)
    fast = costs.move_or_recompute(LLAMA_3_8B, ctx, bandwidth_Bps=400e9 / 8, effective_flops=5e14)
    assert slow.choice == costs.Choice.RECOMPUTE
    assert fast.choice == costs.Choice.MOVE
    assert slow.kv_bytes == fast.kv_bytes == ctx * LLAMA_3_8B.kv_bytes_per_token


def test_attention_makes_late_tokens_costlier() -> None:
    early = costs.prefill_flops(LLAMA_3_8B, 1024, context_tokens=0)
    late = costs.prefill_flops(LLAMA_3_8B, 1024, context_tokens=64 * 1024)
    assert late > early


def test_state_tracks_usage_through_moves(small_topology: Topology) -> None:
    state = ClusterState(small_topology)
    state.place(DataObject("b0", ObjectType.KV, 100, "gpu0.hbm"))
    assert state.used("gpu0.hbm") == 100
    state.relocate("b0", "n0.dram")
    assert state.used("gpu0.hbm") == 0
    assert state.is_resident("b0", "n0.dram")
    state.remove("b0")
    assert state.used("n0.dram") == 0


def test_intent_serialization() -> None:
    intent = to_intent(Move("kv_183", "gpu0.hbm", "gpu1.hbm", priority=7))
    assert intent["action"] == "MOVE"
    assert intent["object_id"] == "kv_183"
