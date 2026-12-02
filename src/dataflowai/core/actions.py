"""Typed intents (spec section 71).

Policies never touch CUDA/NCCL/network primitives. They emit these frozen, serializable
intents; the constraint checker validates them and a deterministic executor runs them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Route:
    request_id: str
    worker_id: str


@dataclass(frozen=True)
class Move:
    object_id: str
    src: str
    dst: str
    priority: int = 0
    deadline_s: float | None = None


@dataclass(frozen=True)
class Prefetch:
    """A Move issued ahead of demand. Executed at background priority."""

    object_id: str
    dst: str


@dataclass(frozen=True)
class Evict:
    object_id: str


@dataclass(frozen=True)
class Recompute:
    request_id: str
    object_ids: tuple[str, ...]


@dataclass(frozen=True)
class Pin:
    object_id: str


@dataclass(frozen=True)
class Unpin:
    object_id: str


Action = Route | Move | Prefetch | Evict | Recompute | Pin | Unpin


def to_intent(action: Action) -> dict[str, Any]:
    """Serialize to the wire/trace format: ``{"action": "MOVE", ...fields}``."""
    return {"action": type(action).__name__.upper(), **asdict(action)}
