"""Data objects and requests: the things that move and the things that cause movement."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ObjectType(StrEnum):
    WEIGHT = "weight"
    KV = "kv"
    ACTIVATION = "activation"
    REQUEST = "request"
    METADATA = "metadata"


class Temperature(StrEnum):
    """Predicted (not observed) access heat of an object. See ``models.reuse``."""

    HOT = "hot"
    WARM = "warm"
    COLD = "cold"
    DEAD = "dead"


@dataclass
class DataObject:
    """A movable unit of state.

    KV blocks are content-addressed: ``id`` is the hash of the token prefix the block
    covers, so two requests sharing a prefix refer to the same object. v0 keeps a single
    location per object (no replicas).
    """

    id: str
    type: ObjectType
    size_bytes: int
    location: str
    owner: str | None = None
    created_at: float = 0.0
    last_access: float = 0.0
    access_count: int = 0
    pinned: bool = False

    def touch(self, now: float) -> None:
        self.last_access = now
        self.access_count += 1


@dataclass(frozen=True)
class Request:
    """An inference request.

    ``prompt_blocks`` are the content hashes of the *full* KV blocks of the prompt, in
    order. ``output_blocks`` are the hashes of the full blocks completed by generation;
    agentic workloads reuse them as the prefix of the next turn.
    """

    id: str
    session_id: str
    arrival_time: float
    prompt_tokens: int
    output_tokens: int
    prompt_blocks: tuple[str, ...] = ()
    output_blocks: tuple[str, ...] = ()
    deadline: float | None = None
    priority: int = 0
