"""Move-vs-recompute baselines for KV blocks that live off the serving worker."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from dataflowai.core import costs
from dataflowai.core.objects import DataObject, Request
from dataflowai.core.specs import ModelSpec
from dataflowai.core.state import ClusterState
from dataflowai.core.topology import Worker
from dataflowai.policies.base import Candidate


class MoveAll:
    """Always reuse cached KV wherever it lives."""

    def select(
        self,
        request: Request,
        worker: Worker,
        candidates: Sequence[Candidate],
        state: ClusterState,
    ) -> list[DataObject]:
        return [obj for _, obj in candidates]


class RecomputeAll:
    """Never move KV across tiers; recompute anything not already local."""

    def select(
        self,
        request: Request,
        worker: Worker,
        candidates: Sequence[Candidate],
        state: ClusterState,
    ) -> list[DataObject]:
        return []


class CostAwareTransfer:
    """Per-block greedy: move iff (queued link time + transfer) < recompute time.

    Recompute cost depends on the block's position (attention over earlier tokens), and
    move cost includes link backlog, including backlog this selection itself creates.
    This is the B7 static-cost-model baseline the learned policy must beat.
    """

    def __init__(self, model: ModelSpec, block_tokens: int) -> None:
        self.model = model
        self.block_tokens = block_tokens

    def select(
        self,
        request: Request,
        worker: Worker,
        candidates: Sequence[Candidate],
        state: ClusterState,
    ) -> list[DataObject]:
        added: dict[str, float] = defaultdict(float)
        chosen: list[DataObject] = []
        for pos, obj in candidates:
            path = state.topology.path(obj.location, worker.hbm, obj.size_bytes)
            backlog = max((state.link_backlog(lk.id) + added[lk.id] for lk in path), default=0.0)
            xfer = costs.transfer_time(path, obj.size_bytes)
            recompute = costs.recompute_time(
                self.model, self.block_tokens, pos * self.block_tokens, worker.effective_flops
            )
            if backlog + xfer < recompute:
                chosen.append(obj)
                for lk in path:
                    added[lk.id] += xfer
        return chosen
