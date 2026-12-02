# ADR 0001: Simulator-first, pure-Python core

- Status: accepted
- Date: 2026-12-02

## Context

The plan proposes a Python control plane and a Rust/C++ data plane, plus vLLM, Prometheus,
and GPU telemetry in week 1. It also says to understand the problem in simulation before
touching hardware (§55). Those two instructions conflict.

## Decision

Phase 0 is a pure-Python package with two runtime dependencies (pydantic, PyYAML). A
deterministic discrete-event simulator is the only backend. ML libraries are an optional
`[ml]` extra. No Rust, CUDA, or serving engine yet.

## Consequences

- Fast iteration on policies, metrics, and experiment design. CI needs no GPU.
- Simulator results are relative until calibrated (Phase 1).
- The data-plane boundary is fixed now as the `DataMovementExecutor` protocol, so a native
  implementation can replace the in-process one without touching policies.
- The fast control loop (1–10 ms) is out of scope for Python. It belongs in the native
  data plane.
