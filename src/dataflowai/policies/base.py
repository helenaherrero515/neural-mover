"""Policy interfaces.

The spec's hierarchical action design (section 8) maps to four narrow components:

    Router           which worker serves a request            -> Route
    TransferPolicy   which remote KV blocks to move vs. recompute -> Move / Recompute
    EvictionPolicy   which resident blocks to give up under pressure
    PlacementPolicy  where a displaced block goes (lower tier or drop) -> Move / Evict

``DataMovementPolicy`` composes them. Baselines plug in per level; a learned joint
policy can subclass ``DataMovementPolicy`` and override all four decisions at once, which
is exactly the comparison the central thesis (section 87) needs.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from dataflowai.core.actions import Evict, Move, Route
from dataflowai.core.objects import DataObject, Request
from dataflowai.core.state import ClusterState
from dataflowai.core.topology import Worker

# (position of the block in the request's prompt, the block)
Candidate = tuple[int, DataObject]


class Router(Protocol):
    def route(self, request: Request, state: ClusterState) -> str: ...


class TransferPolicy(Protocol):
    def select(
        self,
        request: Request,
        worker: Worker,
        candidates: Sequence[Candidate],
        state: ClusterState,
    ) -> list[DataObject]:
        """Return the subset of off-worker blocks to move; the rest are recomputed."""
        ...


class EvictionPolicy(Protocol):
    def rank(self, candidates: Iterable[DataObject], state: ClusterState) -> Iterable[DataObject]:
        """Order candidates, first = evict first.

        ``candidates`` arrive lazily in LRU order (least recently used first). Return a
        lazy iterable where possible: the caller stops consuming once enough is freed.
        """
        ...


class PlacementPolicy(Protocol):
    def demote_target(self, obj: DataObject, state: ClusterState) -> str | None:
        """Tier to demote ``obj`` into, or None to drop it."""
        ...


@dataclass
class DataMovementPolicy:
    router: Router
    transfer: TransferPolicy
    eviction: EvictionPolicy
    placement: PlacementPolicy
    name: str = "composite"

    def choose_route(self, request: Request, state: ClusterState) -> Route:
        return Route(request.id, self.router.route(request, state))

    def choose_transfer(
        self,
        request: Request,
        worker: Worker,
        candidates: Sequence[Candidate],
        state: ClusterState,
    ) -> list[Move]:
        chosen = self.transfer.select(request, worker, candidates, state)
        return [Move(o.id, o.location, worker.hbm) for o in chosen]

    def choose_eviction(
        self,
        tier: str,
        need_bytes: int,
        state: ClusterState,
        protected: Collection[str] = (),
    ) -> list[Move | Evict]:
        candidates = (o for o in state.resident(tier) if not o.pinned and o.id not in protected)
        actions: list[Move | Evict] = []
        freed = 0
        for obj in self.eviction.rank(candidates, state):
            if freed >= need_bytes:
                break
            dst = self.placement.demote_target(obj, state)
            actions.append(Move(obj.id, tier, dst) if dst else Evict(obj.id))
            freed += obj.size_bytes
        return actions


def prefix_overlap(request: Request, tier: str, state: ClusterState) -> int:
    """Number of leading prompt blocks already resident in ``tier``."""
    n = 0
    for block in request.prompt_blocks:
        if not state.is_resident(block, tier):
            break
        n += 1
    return n
