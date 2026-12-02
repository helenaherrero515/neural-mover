# ADR 0002: Policies emit typed intents. Only validated intents execute.

- Status: accepted
- Date: 2026-12-02

## Context

Learned policies will propose actions that are wrong in ways we cannot predict. The plan
(§68, §71) requires that a model never manipulates CUDA, NCCL, or network primitives
directly.

## Decision

- Every decision is a frozen dataclass in `core/actions.py`, serializable with `to_intent`.
- Every intent passes `control.safety.ConstraintChecker` before the executor sees it.
  Rejections are counted by reason and show up in experiment results.
- Policies receive `ClusterState` read-only by convention. They do not mutate it.

## Consequences

- One audit point for capacity, location, pinning, reachability, and (later) tenancy,
  quotas, and SLA guards.
- Shadow mode (§69) is easy: run a second policy, validate its intents, log them, and
  don't execute.
- A policy that relies on invalid actions is visible, not silently corrected.
