# Architecture

DataFlowAI is a learned control system for the data plane of LLM inference. This document
describes the code as it exists. The research plan lives in
[`research/plan.md`](research/plan.md), and its critical review in
[`spec-review.md`](spec-review.md).

## Layers

```text
            experiments/  (YAML config -> runner -> repeated trials -> bootstrap CIs)
                 │
                 ▼
 ┌──────────────────────────────── simulator/ ────────────────────────────────┐
 │  workloads ──► Simulation (closed loop on a discrete-event Engine)          │
 │                    │ observe            ▲ measure                           │
 │                    ▼                    │                                   │
 │          policies/  DataMovementPolicy  │   telemetry/  (MovementEvent,     │
 │          router · transfer ·            │                Transition, JSONL) │
 │          eviction · placement           │   metrics/    (TTFT/E2E, DME,     │
 │          (models/ predictors feed these)│                reuse, regret, CI) │
 │                    │ typed intents      │                                   │
 │                    ▼                    │                                   │
 │          control/safety  ConstraintChecker                                  │
 │                    │ validated intents                                      │
 │                    ▼                                                        │
 │          in-process executor ───────────► core/state  ClusterState          │
 └─────────────────────────────────────────────────────────────────────────────┘
                 ▲
       core/  objects · topology · actions · costs · specs   (no dependencies)
```

Dependency rule: `core` imports nothing from the project. `policies`, `control`, `models`,
`telemetry`, and `metrics` import only `core`. `simulator` composes all of them.
`experiments` and `cli` sit on top.

## Module map

| Package | Responsibility | Plan § |
|---|---|---|
| `core/objects.py` | `DataObject` (content-addressed, single location), `Request`, `Temperature` | 9, 10 |
| `core/topology.py` | Static graph G = (V, E): memory tiers, links, workers. Dijkstra path selection | 5, 22, 23 |
| `core/state.py` | Dynamic state S(t): placement index (LRU-ordered per tier), worker queues, link backlog | 6, 53 |
| `core/actions.py` | Typed intents: Route, Move, Prefetch, Evict, Recompute, Pin, Unpin | 7, 71 |
| `core/costs.py` | Analytic transfer, prefill, and decode costs. Move-vs-recompute boundary | 17, 25, 52 |
| `core/specs.py` | `ModelSpec`. KV bytes/token derived from architecture | 83 |
| `policies/` | Router / Transfer / Eviction / Placement components and baselines B0–B7 | 8, 16, 45, 66 |
| `models/reuse.py` | `ReusePredictor` seam with uncertainty, heuristic reference, temperature | 11, 12, 80 |
| `control/safety.py` | Constraint checker: capacity, location, pinning, reachability | 68 |
| `control/executor.py` | Async executor protocol that the hardware data plane will implement | 67 |
| `simulator/` | Event engine, hardware presets, W1–W7 workloads, the closed-loop `Simulation` | 31, 32, 40 |
| `telemetry/` | Movement events, (s, a, r, s') transitions, run manifest, JSONL recorder | 37, 38, 72 |
| `metrics/` | Latency percentiles, throughput, DME, reuse ratio, regret, bootstrap CI | 41–44, 39 |
| `experiments/` | Pydantic config, component registries, multi-repetition runner | 39 |

Planned homes for later phases (create them when the work starts, not before):

| Phase | Goes in |
|---|---|
| 1. Real executor (vLLM KV connector, CUDA IPC / NIXL) | `runtime/` implementing `control.executor.DataMovementExecutor` |
| 1. Hardware telemetry (DCGM/NVML, RDMA counters) | `telemetry/collectors/` |
| 1. Calibration of presets from measurements | `simulator/calibration.py` + measured preset files |
| 3. Learned reuse/latency/cost models | `models/` (behind the existing protocols) |
| 4. Imitation / offline RL / MPC policies | `policies/learned/` subclassing `DataMovementPolicy` |
| 2. Rust/C++ fast-path data plane | `native/` (separate crate, behind the executor protocol) |
| 7. Counterfactual engine, automated ablations | `experiments/counterfactual.py` (forks `Simulation` state) |

## Request lifecycle in the simulator

1. **Arrival.** `policy.choose_route` → `Route` → checker → the worker's FIFO queue.
2. **Prefill start.** Prompt blocks are classified as *local hit* (in this worker's HBM),
   *remote* (on another tier or worker), or *missing*. `policy.choose_transfer` picks which
   remote blocks to **move**; the rest are **recomputed**. Blocks pinned by another
   in-flight request are recomputed without being cached.
3. **Capacity.** If HBM can't hold the new blocks, `policy.choose_eviction` returns demote
   (`Move` down a tier) or `Evict` intents, recursively freeing lower tiers.
4. **Transfers.** Each move reserves every link on its path, FIFO. The request waits for the
   last transfer to finish, then runs prefill compute on the tokens not served from cache.
5. **Decode.** Memory-bound at batch 1: one read of the weights plus the KV cache per token.
6. **Complete.** Pins are released and a `RequestRecord` is written. The next queued request
   starts.

## v0 simplifications (each is a deliberate seam, not an oversight)

- One request at a time per worker. There is no continuous batching, so absolute
  latencies are pessimistic and saturation comes early. Preset arrival rates are sized for
  this.
- KV is tracked at block granularity. Partial tail blocks are always recomputed.
- Each block has one location (no replicas). Recompute relocates the block, so move and
  recompute reach the same end state and differ only in cost.
- Links are single FIFO resources (no full duplex, no multipath split).
- Transfer and prefill compute do not overlap. Layer-wise pipelining is future work.
- Demotions occupy links but do not delay the request that caused them.
- Weights are not modeled as resident objects. `hbm_gib` in presets is the KV budget.

## Calibration

Preset numbers (`simulator/presets.py`) are first-order public figures for an H100-class
node. Phase 1 replaces them with measured bandwidth and latency curves per link and
transfer size, plus measured prefill and decode times. The simulator is used for relative
policy comparison until then, not for absolute claims.

## Running

```bash
pip install -e ".[dev]"
make check                                    # ruff + mypy --strict + pytest
dataflowai surface --model llama-3-8b         # Experiment 1, analytic
dataflowai run configs/experiments/w4_kv_load_cost_aware.yaml --trace-dir runs/
```
