"""Telemetry records (spec sections 37-38). These are the DataFlowTrace dataset format."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class MovementEvent:
    """One data movement. Field names follow the spec's telemetry schema."""

    timestamp: float
    object_id: str
    object_type: str
    source: str
    destination: str
    bytes: int
    path: tuple[str, ...]
    latency_us: float
    queue_delay_us: float
    reason: str  # "transfer" | "demote" | "prefetch"
    request_id: str | None = None
    session_id: str | None = None
    kind: str = "movement"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Transition:
    """One (s, a, r, s') sample for supervised / offline-RL training.

    ``state`` and ``next_state`` are flat feature dicts produced by a featurizer, not raw
    simulator objects, so traces stay stable when internals change.
    """

    timestamp: float
    state: dict[str, float]
    action: dict[str, Any]
    reward: float
    next_state: dict[str, float]
    info: dict[str, Any] = field(default_factory=dict)
    kind: str = "transition"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunManifest:
    """Reproducibility header (spec section 39), written first in every trace."""

    experiment_id: str
    seed: int
    policy: str
    workload: str
    topology: str
    model: str
    package_version: str
    config: dict[str, Any]
    kind: str = "manifest"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
