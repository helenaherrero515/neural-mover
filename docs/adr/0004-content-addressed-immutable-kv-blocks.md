# ADR 0004: Content-addressed, immutable KV blocks

- Status: accepted
- Date: 2026-12-02

## Context

Prefix reuse is the main source of avoidable movement and recompute. KV for a block is
valid only if every preceding token is identical.

## Decision

A KV block's id is a hash of the token prefix it covers, as in paged prefix caches. Two
requests that share a prefix refer to the same object. Blocks are immutable once written.
v0 stores one location per block.

## Consequences

- Reuse comes out of the workload trace. It is never asserted by the simulator.
- Only *leading* runs of blocks can be reused. Arbitrary-subset reuse (spec §26) requires
  position-independent caching and is a separate, quality-affecting experiment.
- Immutability means replication (future) needs reference tracking, not coherence.
