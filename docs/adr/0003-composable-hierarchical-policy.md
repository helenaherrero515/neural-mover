# ADR 0003: Composable, hierarchical policy interface

- Status: accepted
- Date: 2026-12-02

## Context

The central thesis (§87–88) is that routing, placement, transfer, and recompute decisions
are coupled. Testing it requires comparing *independently optimized components* against
*a joint policy* under identical conditions.

## Decision

`DataMovementPolicy` composes four narrow components: `Router`, `TransferPolicy`
(move vs. recompute), `EvictionPolicy`, and `PlacementPolicy`. Baselines are implemented
per component and mixed through config. A joint (learned) policy subclasses
`DataMovementPolicy` and overrides `choose_route`, `choose_transfer`, and
`choose_eviction` together.

## Consequences

- The baseline matrix (B0–B7) is a set of configs, not separate code paths.
- The ablations in §46 are component swaps.
- A joint policy sees the same state and emits the same intents as the composite. The
  comparison isolates coordination, not plumbing.
