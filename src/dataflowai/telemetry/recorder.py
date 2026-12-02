"""Trace sinks. The simulator and the real runtime write through the same interface."""

from __future__ import annotations

import json
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol


class Record(Protocol):
    def to_dict(self) -> dict[str, Any]: ...


class Recorder(Protocol):
    def emit(self, record: Record) -> None: ...


class NullRecorder:
    def emit(self, record: Record) -> None:
        pass


class MemoryRecorder:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def emit(self, record: Record) -> None:
        self.records.append(record.to_dict())


class JsonlRecorder:
    """Append-only JSON Lines trace. Use as a context manager."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8")

    def emit(self, record: Record) -> None:
        self._fh.write(json.dumps(record.to_dict(), separators=(",", ":")) + "\n")

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> JsonlRecorder:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
