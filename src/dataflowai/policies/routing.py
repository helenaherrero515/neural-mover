"""Routing baselines B0-B2, B5, B6 (spec section 45)."""

from __future__ import annotations

import itertools
import random

from dataflowai.core.objects import Request
from dataflowai.core.state import ClusterState
from dataflowai.policies.base import prefix_overlap


class RandomRouter:
    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def route(self, request: Request, state: ClusterState) -> str:
        return self._rng.choice(sorted(state.workers))


class RoundRobinRouter:
    def __init__(self) -> None:
        self._counter = itertools.count()

    def route(self, request: Request, state: ClusterState) -> str:
        workers = sorted(state.workers)
        return workers[next(self._counter) % len(workers)]


class LeastLoadedRouter:
    def route(self, request: Request, state: ClusterState) -> str:
        return min(sorted(state.workers), key=lambda w: state.workers[w].load)


class KVAwareRouter:
    """Locality-first: most leading prefix blocks in HBM; ties -> least loaded."""

    def route(self, request: Request, state: ClusterState) -> str:
        topo = state.topology
        return max(
            sorted(state.workers),
            key=lambda w: (
                prefix_overlap(request, topo.workers[w].hbm, state),
                -state.workers[w].load,
            ),
        )


class KVLoadRouter:
    """Weighted locality vs. load, the shape of production KV-aware routers.

    score = alpha * overlap_fraction - (1 - alpha) * load / max_load
    """

    def __init__(self, alpha: float = 0.5) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.alpha = alpha

    def route(self, request: Request, state: ClusterState) -> str:
        topo = state.topology
        n_blocks = max(1, len(request.prompt_blocks))
        max_load = max(1, *(ws.load for ws in state.workers.values()))

        def score(w: str) -> float:
            overlap = prefix_overlap(request, topo.workers[w].hbm, state) / n_blocks
            load = state.workers[w].load / max_load
            return self.alpha * overlap - (1.0 - self.alpha) * load

        return max(sorted(state.workers), key=score)
