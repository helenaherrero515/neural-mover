"""Executor contract (spec section 67).

The simulator implements these semantics in-process. The Phase 1 runtime implements
the same protocol against real hardware (CUDA IPC / NIXL / RDMA), most likely in a
Rust or C++ data-plane service behind this interface. Only validated intents reach it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class TransferResult:
    object_id: str
    src: str
    dst: str
    bytes: int
    started_at: float
    finished_at: float
    path: tuple[str, ...]


class DataMovementExecutor(Protocol):
    async def move(self, object_id: str, source: str, destination: str) -> TransferResult: ...

    async def prefetch(self, object_id: str, destination: str) -> TransferResult: ...

    async def evict(self, object_id: str) -> None: ...

    async def replicate(
        self, object_id: str, destinations: Sequence[str]
    ) -> list[TransferResult]: ...
