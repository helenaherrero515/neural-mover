from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataflowai.metrics.summary import (
    RequestRecord,
    RunCounters,
    bootstrap_ci,
    percentile,
    regret,
    summarize,
)
from dataflowai.telemetry.recorder import JsonlRecorder
from dataflowai.telemetry.schema import MovementEvent


def test_percentile_interpolates() -> None:
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([5], 99) == 5


def test_dme_undefined_without_movement() -> None:
    rec = RequestRecord("r", 0, 0.1, 1.0, 100, 10, 0, 0, 100)
    s = summarize([rec], RunCounters(makespan=1.0))
    assert s["dme_tokens_per_gb"] is None
    assert s["reuse_ratio"] == 0.0


def test_bootstrap_ci_brackets_mean() -> None:
    mean, lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert lo <= mean <= hi


def test_regret_non_negative() -> None:
    assert regret(3.0, [3.0, 1.0, 5.0]) == 2.0


def test_jsonl_recorder_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "trace.jsonl"
    with JsonlRecorder(out) as rec:
        rec.emit(MovementEvent(0.0, "kv_1", "kv", "a", "b", 64, ("nvl",), 1.0, 0.0, "transfer"))
    row = json.loads(out.read_text().strip())
    assert row["object_id"] == "kv_1" and row["kind"] == "movement"
