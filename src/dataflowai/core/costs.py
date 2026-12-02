"""Analytic cost model shared by the simulator, heuristic policies, and experiments.

This is the transparent first-order model the learned cost model (Phase 3) must beat.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from dataflowai.core.specs import ModelSpec
from dataflowai.core.topology import Link, LinkKind


def transfer_time(path: Sequence[Link], nbytes: int, utilization: float = 0.0) -> float:
    """Cut-through transfer time: summed latency + bytes over bottleneck bandwidth.

    ``utilization`` in [0, 1) is background load that shrinks available bandwidth.
    """
    if not path:
        return 0.0
    if not 0.0 <= utilization < 1.0:
        raise ValueError("utilization must be in [0, 1)")
    bottleneck = min(link.bandwidth_Bps for link in path) * (1.0 - utilization)
    return sum(link.latency_s for link in path) + nbytes / bottleneck


def prefill_flops(model: ModelSpec, new_tokens: int, context_tokens: int = 0) -> float:
    """FLOPs to compute KV for ``new_tokens`` that follow ``context_tokens`` cached tokens.

    Linear term 2*P*n plus the attention term, which grows with position. The attention
    term is what makes recomputing *late* blocks more expensive than early ones.
    """
    if new_tokens <= 0:
        return 0.0
    linear = 2.0 * model.n_params * new_tokens
    mean_ctx = context_tokens + new_tokens / 2.0
    attention = 4.0 * model.n_layers * model.attn_dim * new_tokens * mean_ctx
    return linear + attention


def recompute_time(
    model: ModelSpec,
    new_tokens: int,
    context_tokens: int,
    effective_flops: float,
    load: float = 0.0,
) -> float:
    if not 0.0 <= load < 1.0:
        raise ValueError("load must be in [0, 1)")
    return prefill_flops(model, new_tokens, context_tokens) / (effective_flops * (1.0 - load))


def decode_step_time(model: ModelSpec, context_tokens: int, hbm_bandwidth_Bps: float) -> float:
    """Memory-bound decode: read all weights + the KV cache once per token (batch 1)."""
    return (model.weight_bytes + model.kv_bytes_per_token * context_tokens) / hbm_bandwidth_Bps


class Choice(StrEnum):
    MOVE = "move"
    RECOMPUTE = "recompute"


@dataclass(frozen=True)
class MoveOrRecompute:
    kv_bytes: int
    move_s: float
    recompute_s: float

    @property
    def choice(self) -> Choice:
        return Choice.MOVE if self.move_s <= self.recompute_s else Choice.RECOMPUTE


def move_or_recompute(
    model: ModelSpec,
    context_tokens: int,
    bandwidth_Bps: float,
    effective_flops: float,
    *,
    latency_s: float = 0.0,
    network_utilization: float = 0.0,
    gpu_load: float = 0.0,
) -> MoveOrRecompute:
    """Experiment 1 decision boundary for a full prefix of ``context_tokens``.

    KV size is derived from (model, context), so the sweep never visits impossible
    (context, KV size) pairs.
    """
    kv_bytes = model.kv_bytes_per_token * context_tokens
    link = Link("probe", "src", "dst", LinkKind.RDMA, bandwidth_Bps, latency_s)
    return MoveOrRecompute(
        kv_bytes=kv_bytes,
        move_s=transfer_time([link], kv_bytes, network_utilization),
        recompute_s=recompute_time(model, context_tokens, 0, effective_flops, gpu_load),
    )
