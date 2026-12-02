"""Dynamic system state S(t): where every object lives and how busy everything is.

Owned and mutated only by the simulator/executor. Policies receive it read-only by
convention; any change they want must go through a typed action.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from dataflowai.core.objects import DataObject
from dataflowai.core.topology import Topology


@dataclass
class WorkerState:
    id: str
    queue: list[str] = field(default_factory=list)
    active: str | None = None

    @property
    def load(self) -> int:
        """Requests waiting or running."""
        return len(self.queue) + (1 if self.active else 0)


class ClusterState:
    def __init__(self, topology: Topology) -> None:
        self.topology = topology
        self.now = 0.0
        self.objects: dict[str, DataObject] = {}
        self.workers = {wid: WorkerState(wid) for wid in topology.workers}
        self.link_busy_until = {lid: 0.0 for lid in topology.links}
        self._used = {tid: 0 for tid in topology.tiers}
        # Insertion-ordered: oldest access first. Gives O(1) LRU order per tier.
        self._by_tier: dict[str, dict[str, None]] = {tid: {} for tid in topology.tiers}

    # --- queries -------------------------------------------------------------------
    def used(self, tier: str) -> int:
        return self._used[tier]

    def free(self, tier: str) -> int:
        return self.topology.tiers[tier].capacity_bytes - self._used[tier]

    def resident(self, tier: str) -> Iterator[DataObject]:
        """Objects in ``tier``, least recently accessed first. Do not mutate while iterating."""
        for oid in self._by_tier[tier]:
            yield self.objects[oid]

    def is_resident(self, object_id: str, tier: str) -> bool:
        return object_id in self._by_tier[tier]

    def link_backlog(self, link_id: str) -> float:
        """Seconds of already-scheduled traffic ahead of a new transfer on this link."""
        return max(0.0, self.link_busy_until[link_id] - self.now)

    # --- mutations (simulator/executor only) ----------------------------------------
    def touch(self, object_id: str) -> None:
        """Record an access: bumps counters and moves the object to the MRU end."""
        obj = self.objects[object_id]
        obj.touch(self.now)
        order = self._by_tier[obj.location]
        del order[obj.id]
        order[obj.id] = None

    def place(self, obj: DataObject) -> None:
        if obj.id in self.objects:
            raise ValueError(f"object {obj.id} already placed")
        self.objects[obj.id] = obj
        self._attach(obj, obj.location)

    def relocate(self, object_id: str, dst: str) -> None:
        obj = self.objects[object_id]
        self._detach(obj)
        obj.location = dst
        self._attach(obj, dst)

    def remove(self, object_id: str) -> DataObject:
        obj = self.objects.pop(object_id)
        self._detach(obj)
        return obj

    def _attach(self, obj: DataObject, tier: str) -> None:
        self._by_tier[tier][obj.id] = None
        self._used[tier] += obj.size_bytes

    def _detach(self, obj: DataObject) -> None:
        self._by_tier[obj.location].pop(obj.id, None)
        self._used[obj.location] -= obj.size_bytes
