"""Synthetic workload generators for the benchmark suite (spec section 40, W1-W7).

KV blocks are content-addressed: requests that share a prefix produce identical block
hashes for that prefix, so reuse emerges from the trace rather than being hard-coded.
"""

from __future__ import annotations

import heapq
import random
from collections.abc import Iterator
from dataclasses import dataclass

from dataflowai.core.objects import Request


@dataclass(frozen=True)
class SyntheticSpec:
    n_requests: int
    rate: float  # Poisson arrivals per second
    prompt_tokens: int
    output_tokens: int
    shared_fraction: float = 0.0  # fraction of prompt blocks drawn from a shared prefix
    n_prefixes: int = 1


def synthetic(spec: SyntheticSpec, block_tokens: int, seed: int) -> Iterator[Request]:
    """W1-W5: fixed-shape requests with optional shared prefixes."""
    if not 0.0 <= spec.shared_fraction <= 1.0:
        raise ValueError("shared_fraction must be in [0, 1]")
    rng = random.Random(seed)
    n_blocks = spec.prompt_tokens // block_tokens
    n_shared = int(n_blocks * spec.shared_fraction)
    t = 0.0
    for i in range(spec.n_requests):
        t += rng.expovariate(spec.rate)
        rid = f"r{i}"
        prefix = f"p{rng.randrange(spec.n_prefixes)}"
        blocks = tuple(f"{prefix}:{b}" if b < n_shared else f"{rid}:{b}" for b in range(n_blocks))
        yield Request(
            id=rid,
            session_id=rid,
            arrival_time=t,
            prompt_tokens=spec.prompt_tokens,
            output_tokens=spec.output_tokens,
            prompt_blocks=blocks,
        )


@dataclass(frozen=True)
class AgenticSpec:
    n_sessions: int
    session_rate: float  # new sessions per second
    min_turns: int = 10
    max_turns: int = 50
    system_prompt_tokens: int = 2048
    turn_tokens: int = 256  # user/tool tokens appended per turn
    output_tokens: int = 256
    think_time_s: float = 2.0  # mean gap between turns (tool latency + user)


def agentic(spec: AgenticSpec, block_tokens: int, seed: int) -> Iterator[Request]:
    """W6: multi-turn sessions whose context grows turn by turn.

    Each turn's prompt is the full session history, so its prefix is the previous turn's
    prompt + output. Arrivals are open-loop (turn n+1 does not wait for turn n to finish);
    keep ``think_time_s`` well above service time or switch to a closed-loop driver.
    """
    rng = random.Random(seed)
    sessions: list[list[Request]] = []
    t = 0.0
    for s in range(spec.n_sessions):
        t += rng.expovariate(spec.session_rate)
        sid = f"s{s}"
        turns = rng.randint(spec.min_turns, spec.max_turns)
        history = spec.system_prompt_tokens
        arrival = t
        reqs: list[Request] = []
        for turn in range(turns):
            prompt = history + spec.turn_tokens
            total = prompt + spec.output_tokens
            hashes = [
                _session_block(sid, b, spec.system_prompt_tokens, block_tokens)
                for b in range(total // block_tokens)
            ]
            n_prompt = prompt // block_tokens
            reqs.append(
                Request(
                    id=f"{sid}.t{turn}",
                    session_id=sid,
                    arrival_time=arrival,
                    prompt_tokens=prompt,
                    output_tokens=spec.output_tokens,
                    prompt_blocks=tuple(hashes[:n_prompt]),
                    output_blocks=tuple(hashes[n_prompt:]),
                )
            )
            history = total
            arrival += rng.expovariate(1.0 / spec.think_time_s)
        sessions.append(reqs)
    yield from heapq.merge(*sessions, key=lambda r: r.arrival_time)


def _session_block(session: str, block: int, system_tokens: int, block_tokens: int) -> str:
    # The system prompt is shared by every session; the rest is session-private.
    if block < system_tokens // block_tokens:
        return f"sys:{block}"
    return f"{session}:{block}"


def mixed(*streams: Iterator[Request]) -> Iterator[Request]:
    """W7: merge workloads by arrival time."""
    yield from heapq.merge(*streams, key=lambda r: r.arrival_time)


# Spec section 40 shapes. Rates are sized to ~60-70% of the capacity of
# presets.single_node(gpus=4) under the v0 batch-1 service model (Llama-3-8B);
# experiment configs override them.
PRESETS: dict[str, SyntheticSpec] = {
    "w1_short": SyntheticSpec(1000, rate=4.0, prompt_tokens=512, output_tokens=128),
    "w2_long": SyntheticSpec(200, rate=0.5, prompt_tokens=32 * 1024, output_tokens=512),
    "w3_very_long": SyntheticSpec(50, rate=0.1, prompt_tokens=128 * 1024, output_tokens=512),
    "w4_prefix_reuse": SyntheticSpec(
        1000, rate=4.0, prompt_tokens=4096, output_tokens=128, shared_fraction=0.9, n_prefixes=8
    ),
    "w5_no_reuse": SyntheticSpec(1000, rate=4.0, prompt_tokens=4096, output_tokens=128),
}
