"""Static hardware graph G = (V, E): memory tiers, links, and compute workers."""

from __future__ import annotations

import heapq
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum


class TierKind(StrEnum):
    HBM = "hbm"
    DRAM = "dram"
    CXL = "cxl"
    NVME = "nvme"


class LinkKind(StrEnum):
    NVLINK = "nvlink"
    PCIE = "pcie"
    CXL = "cxl"
    RDMA = "rdma"
    ETHERNET = "ethernet"


@dataclass(frozen=True)
class MemoryTier:
    id: str
    kind: TierKind
    node: str
    capacity_bytes: int
    bandwidth_Bps: float
    latency_s: float


@dataclass(frozen=True)
class Link:
    """Bidirectional link; v0 treats it as one shared FIFO resource (no full duplex)."""

    id: str
    a: str
    b: str
    kind: LinkKind
    bandwidth_Bps: float
    latency_s: float

    def other(self, end: str) -> str:
        return self.b if end == self.a else self.a


@dataclass(frozen=True)
class Worker:
    """A compute device (GPU) and the HBM tier it reads from."""

    id: str
    node: str
    hbm: str
    effective_flops: float


class Topology:
    def __init__(
        self, tiers: Iterable[MemoryTier], links: Iterable[Link], workers: Iterable[Worker]
    ) -> None:
        self.tiers = {t.id: t for t in tiers}
        self.links = {link.id: link for link in links}
        self.workers = {w.id: w for w in workers}
        self._adj: dict[str, list[Link]] = {t: [] for t in self.tiers}
        for link in self.links.values():
            for end in (link.a, link.b):
                if end not in self.tiers:
                    raise ValueError(f"link {link.id} references unknown tier {end}")
                self._adj[end].append(link)
        for w in self.workers.values():
            tier = self.tiers.get(w.hbm)
            if tier is None or tier.kind != TierKind.HBM:
                raise ValueError(f"worker {w.id} must reference an HBM tier")

    def path(self, src: str, dst: str, nbytes: int) -> list[Link]:
        """Cheapest path by store-and-forward time (sum of latency + bytes/bandwidth).

        Path *selection* uses this additive weight; ``costs.transfer_time`` then prices
        the chosen path as cut-through (bottleneck bandwidth). Raises if unreachable.
        """
        if src == dst:
            return []
        dist: dict[str, float] = {src: 0.0}
        prev: dict[str, Link] = {}
        heap: list[tuple[float, str]] = [(0.0, src)]
        while heap:
            d, node = heapq.heappop(heap)
            if node == dst:
                break
            if d > dist[node]:
                continue
            for link in self._adj[node]:
                nxt = link.other(node)
                nd = d + link.latency_s + nbytes / link.bandwidth_Bps
                if nd < dist.get(nxt, float("inf")):
                    dist[nxt] = nd
                    prev[nxt] = link
                    heapq.heappush(heap, (nd, nxt))
        if dst not in prev:
            raise ValueError(f"no path from {src} to {dst}")
        hops: list[Link] = []
        node = dst
        while node != src:
            link = prev[node]
            hops.append(link)
            node = link.other(node)
        hops.reverse()
        return hops

    def tiers_on(self, node: str, kind: TierKind) -> list[MemoryTier]:
        return [t for t in self.tiers.values() if t.node == node and t.kind == kind]
