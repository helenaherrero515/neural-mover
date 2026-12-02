# neural-mover

**DataFlowAI: learning data-movement policies for heterogeneous LLM inference.**

LLM inference is increasingly a data-movement problem. Weights, KV cache, and activations
move across HBM, DRAM, CXL, NVMe, NVLink, PCIe, and RDMA. Today, routing, caching, and
transfer decisions are made by separate heuristics. This project asks whether one
state-aware controller that decides *what* moves, *where*, *when*, and *whether to
recompute instead* can beat strong heuristics without moving more data.

> When should an inference system move state, keep it local, move part of it, or
> recompute it?

## Status

Phase 0: simulator and baselines. Everything runs on a laptop, with no GPU.

- Discrete-event simulator of prefill, KV transfer with link contention, and decode
- Content-addressed KV blocks across HBM / DRAM / CXL tiers, on single-node and
  multi-node topologies
- Workloads W1–W7 from the plan, including multi-turn agentic sessions
- Baselines: random, round-robin, least-loaded, KV-aware, and KV+load routing;
  move-all, recompute-all, and cost-aware transfer; LRU and LFU eviction; static tiering
- Typed action intents behind a constraint checker
- JSONL traces in (s, a, r, s') form, and bootstrap confidence intervals over repetitions

## Quickstart

```bash
pip install -e ".[dev]"
make check                         # ruff, mypy --strict, pytest

# Experiment 1: analytic move-vs-recompute decision surface
dataflowai surface --model llama-3-8b

# Run a baseline experiment, with traces
dataflowai run configs/experiments/w4_kv_load_cost_aware.yaml --trace-dir runs/
```

## Layout

```text
src/dataflowai/
  core/          objects, topology, state, typed actions, analytic cost model
  policies/      router / transfer / eviction / placement interfaces + baselines
  models/        predictors (future demand / reuse)
  control/       constraint checker, executor protocol (data-plane boundary)
  simulator/     event engine, hardware presets, workloads, closed-loop simulation
  telemetry/     trace schema and recorders
  metrics/       latency, DME, reuse, regret, bootstrap CIs
  experiments/   YAML config + runner
configs/experiments/   ready-to-run experiment configs
docs/                  architecture, ADRs, research plan, spec review
```

## Documentation

- [Architecture](docs/architecture.md): layers, module map, simulator semantics, v0
  simplifications
- [Spec review](docs/spec-review.md): a critical audit of the research plan, and first
  simulator findings
- [Decision records](docs/adr/)
- [Research plan](docs/research/plan.md)
