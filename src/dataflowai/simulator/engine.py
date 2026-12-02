"""Minimal deterministic discrete-event engine."""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class EventType(StrEnum):
    REQUEST_ARRIVAL = "request_arrival"
    PREFILL_START = "prefill_start"
    PREFILL_END = "prefill_end"
    REQUEST_COMPLETE = "request_complete"
    KV_MOVE = "kv_move"
    KV_EVICT = "kv_evict"


@dataclass(order=True)
class Event:
    time: float
    seq: int
    type: EventType = field(compare=False)
    payload: Any = field(compare=False, default=None)


Handler = Callable[[Event], None]


class Engine:
    """Pops events in (time, insertion order). Ties are broken FIFO, so runs are
    reproducible for a fixed seed."""

    def __init__(self) -> None:
        self.now = 0.0
        self._heap: list[Event] = []
        self._seq = itertools.count()
        self._handlers: dict[EventType, Handler] = {}

    def on(self, event_type: EventType, handler: Handler) -> None:
        self._handlers[event_type] = handler

    def schedule(self, time: float, event_type: EventType, payload: Any = None) -> None:
        if time < self.now:
            raise ValueError(f"cannot schedule in the past ({time} < {self.now})")
        heapq.heappush(self._heap, Event(time, next(self._seq), event_type, payload))

    def run(self, until: float | None = None) -> int:
        processed = 0
        while self._heap:
            if until is not None and self._heap[0].time > until:
                break
            event = heapq.heappop(self._heap)
            self.now = event.time
            handler = self._handlers.get(event.type)
            if handler is not None:
                handler(event)
            processed += 1
        return processed
