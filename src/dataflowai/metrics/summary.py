"""Benchmark metrics (spec sections 41-44) and simple statistics for repeated trials.

Definitions are pinned down here because the spec leaves some of them ambiguous:

* DME (data-movement efficiency) = output tokens / bytes moved. It is undefined (None)
  when nothing moved, and on its own it rewards "never move anything": always report it
  next to latency and recomputed tokens, never alone.
* Reuse ratio (the spec's "avoided recomputation") = prompt tokens served from existing
  KV (local hit or moved) / total prompt tokens.
* Regret needs a hindsight-optimal cost, so it is only computable in simulation.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RequestRecord:
    request_id: str
    arrival: float
    ttft: float
    e2e: float
    prompt_tokens: int
    output_tokens: int
    hit_tokens: int  # prefix already in the serving worker's HBM
    moved_tokens: int  # prefix pulled from another tier/worker
    recomputed_tokens: int


@dataclass
class RunCounters:
    bytes_moved: int = 0
    bytes_by_link_kind: dict[str, int] = field(default_factory=dict)
    demotions: int = 0
    evictions: int = 0
    dropped_requests: int = 0
    rejected_actions: dict[str, int] = field(default_factory=dict)
    makespan: float = 0.0

    def add_bytes(self, link_kind: str, nbytes: int) -> None:
        self.bytes_by_link_kind[link_kind] = self.bytes_by_link_kind.get(link_kind, 0) + nbytes


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        return math.nan
    xs = sorted(values)
    k = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(records: Sequence[RequestRecord], counters: RunCounters) -> dict[str, float | None]:
    ttft = [r.ttft for r in records]
    e2e = [r.e2e for r in records]
    out_tokens = sum(r.output_tokens for r in records)
    prompt_tokens = sum(r.prompt_tokens for r in records)
    reused = sum(r.hit_tokens + r.moved_tokens for r in records)
    hits = sum(r.hit_tokens for r in records)
    span = counters.makespan
    return {
        "requests": float(len(records)),
        "dropped": float(counters.dropped_requests),
        "ttft_p50": percentile(ttft, 50),
        "ttft_p99": percentile(ttft, 99),
        "e2e_p50": percentile(e2e, 50),
        "e2e_p95": percentile(e2e, 95),
        "e2e_p99": percentile(e2e, 99),
        "tokens_per_s": out_tokens / span if span > 0 else None,
        "bytes_moved": float(counters.bytes_moved),
        "bytes_per_token": counters.bytes_moved / out_tokens if out_tokens else None,
        "dme_tokens_per_gb": (
            out_tokens / (counters.bytes_moved / 1e9) if counters.bytes_moved else None
        ),
        "reuse_ratio": reused / prompt_tokens if prompt_tokens else None,
        "hbm_hit_ratio": hits / prompt_tokens if prompt_tokens else None,
        "recomputed_tokens": float(sum(r.recomputed_tokens for r in records)),
        "demotions": float(counters.demotions),
        "evictions": float(counters.evictions),
        "rejected_actions": float(sum(counters.rejected_actions.values())),
    }


def bootstrap_ci(
    samples: Sequence[float], confidence: float = 0.95, n_resamples: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """(mean, low, high) percentile-bootstrap CI over per-trial values."""
    if not samples:
        raise ValueError("no samples")
    rng = random.Random(seed)
    n = len(samples)
    means = sorted(statistics.fmean(rng.choices(samples, k=n)) for _ in range(n_resamples))
    alpha = (1.0 - confidence) / 2.0
    return (
        statistics.fmean(samples),
        percentile(means, 100 * alpha),
        percentile(means, 100 * (1 - alpha)),
    )


def regret(chosen_cost: float, candidate_costs: Sequence[float]) -> float:
    """cost(chosen) - cost(best in hindsight); >= 0 when chosen is among candidates."""
    return chosen_cost - min(candidate_costs)
