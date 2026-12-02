"""Eviction ranking (B3 LRU, B4 LFU) and tier placement (B5 static tiering)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from dataflowai.core.objects import DataObject
from dataflowai.core.state import ClusterState
from dataflowai.core.topology import TierKind


class LRU:
    """Relies on candidates arriving in LRU order (see ``ClusterState.resident``): O(k)."""

    def rank(self, candidates: Iterable[DataObject], state: ClusterState) -> Iterable[DataObject]:
        return candidates


class LFU:
    """Full sort, O(n log n) per eviction: slow on very large tiers. Ties broken by LRU."""

    def rank(self, candidates: Iterable[DataObject], state: ClusterState) -> Iterable[DataObject]:
        return sorted(candidates, key=lambda o: (o.access_count, o.last_access, o.id))


class StaticTiering:
    """Demote one step down a fixed hierarchy on the same node; drop at the bottom."""

    def __init__(
        self, order: Sequence[TierKind] = (TierKind.HBM, TierKind.DRAM, TierKind.CXL)
    ) -> None:
        self.order = tuple(order)

    def demote_target(self, obj: DataObject, state: ClusterState) -> str | None:
        tier = state.topology.tiers[obj.location]
        if tier.kind not in self.order:
            return None
        for kind in self.order[self.order.index(tier.kind) + 1 :]:
            below = state.topology.tiers_on(tier.node, kind)
            if below:
                return below[0].id
        return None


class DropOnEvict:
    """No tiering: evicted blocks are gone (vLLM-style HBM-only prefix cache)."""

    def demote_target(self, obj: DataObject, state: ClusterState) -> str | None:
        return None
