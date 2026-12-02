# Critical review of the DataFlowAI plan

A section-by-section audit of [`research/plan.md`](research/plan.md): what holds up, what
contradicts itself, which experiments are designed in a way that would mislead, and what
the codebase does about each point. Section numbers (§) refer to the plan.

## What is strong, and what the architecture keeps

- **Simulator first, heuristics before RL (§18, §31, §80 Risk 1).** This is the right order.
  The repo starts with a discrete-event simulator and a full set of heuristic baselines.
- **Typed intents behind a deterministic executor (§68, §71).** This is the most important
  engineering rule in the plan. Here it is the *only* path to execution:
  `core/actions.py` → `control/safety.py` → simulator / executor. See ADR 0002.
- **Hierarchical action space (§8).** This keeps the problem tractable. It becomes the four
  policy components in `policies/base.py`. See ADR 0003.
- **The central question (§87–88): are routing, caching, and transfer decisions coupled?**
  It is falsifiable. The composable policy interface exists so that "independently
  optimized components" vs. "joint policy" is a one-line config change.

## 1. Sources

- The plan cites six claims (a "2026 survey", the "NVIDIA 2026 research index", Dynamo
  docs) using chat-export markers (`cite…turn…search…`). They point to search results,
  not documents. **None of the cited claims can be verified as written.** The repo copy
  removes the markers. A real bibliography (`docs/research/references.md`, to be created)
  is a Phase 0 deliverable, and a paper cannot cite those claims until it exists.

## 2. Internal contradictions

| Issue | Where | Resolution |
|---|---|---|
| "Understand the problem before touching hardware" vs. Week 1 = Docker + vLLM + GPU telemetry | §55 vs §82 | Follow §55. Week 1 is the simulator and baselines (this commit series). vLLM integration is Phase 1. |
| Phase durations add up to **36–62 weeks plus Phase 8**, but the roadmap is 12 months. Months 9–10 hold multi-node + RDMA + agentic + CXL, which the phase plan budgets **16–26 weeks** for. | §55–63 vs §81 | Treat the 12-month roadmap as the optimistic bound. Cut scope (CXL is the first thing to emulate or drop) rather than compress validation. |
| The repo layout has overlapping homes: `policies/rl` vs `models/policy`, `runtime/scheduler` vs `policies`, `experiments/` vs `research/experiments` | §64 | Single home for each concept (see `docs/architecture.md`). Research notes live in `docs/research/`. |
| 13 actions in the action space, but 4 methods in the policy API. COMPRESS, THROTTLE, RESERVE, and CHANGE_PRIORITY have no defined semantics in the simulator or executor. | §7 vs §66 | v0 implements Route, Move, Prefetch, Evict, Recompute, Pin, and Unpin. The others are added only when an experiment needs them *and* the simulator can model their cost. |

## 3. Experimental design problems

1. **Experiment 1 sweeps KV size and context length as independent variables (§83).** They
   are not independent: KV bytes = context × 2 × layers × kv_heads × head_dim × dtype. Most
   of the 5 × 5 × 5 × 4 grid is physically impossible. *Fix:* `dataflowai surface` derives KV
   size from (model, context). Llama-3-8B at 32K is exactly 4 GiB.
2. **The move-vs-recompute boundary `bytes/bandwidth < flops/compute` (§52) leaves out the
   term that matters most at long context.** Attention FLOPs grow with position, so
   recomputing late blocks costs more than recomputing early ones. It also ignores queueing
   and transfer/compute overlap. *Fix:* `core/costs.py` includes the positional attention
   term, and `CostAwareTransfer` adds link backlog. Layer-wise overlap is future work and is
   flagged in the simulator docstring.
3. **"Selective KV transfer" (§26, §51) treats reuse as an arbitrary subset of blocks.** With
   exact prefix caching, a block's KV is valid only if *every preceding token* matches, so
   reusable blocks are always a leading run. Non-prefix reuse needs position-independent
   caching techniques and changes model outputs. That turns it into a quality experiment as
   well as a systems one. *Fix:* KV blocks are content-addressed by prefix (ADR 0004), so
   the simulator cannot accidentally reuse a block whose prefix differs.
4. **DME = tokens / bytes moved (§42) can be gamed.** "Recompute everything" moves zero bytes
   and gets infinite DME. *Fix:* `metrics/summary.py` returns `None` at zero bytes and
   documents that DME is reported only alongside latency and recomputed tokens.
5. **"Avoided recomputation" (§43) is ambiguous.** The numerator is not defined. *Fix:*
   `reuse_ratio` = prompt tokens served from existing KV (local hit or moved) / prompt tokens.
   `hbm_hit_ratio` is reported separately.
6. **Per-decision regret (§44) is not well-defined in a stateful system.** Changing one
   decision changes every later state. Hindsight-optimal is only computable in simulation,
   and needs counterfactual rollouts rather than a one-step comparison. `metrics.regret` is
   the one-step primitive; rollout-based regret belongs with the counterfactual engine (§48).
7. **Tuning parity is missing from the discovery criteria (§50).** B4/B6/B7 have weights
   (α, β, γ, δ). If the learned policy gets a hyperparameter budget and the baselines don't,
   a 5–10% win is a tuning artifact. Baselines must get the same search budget (Optuna is
   already in the stack). Record this before running any comparison.
8. **Offline RL from heuristic logs (§18–19) has a coverage problem.** LRU and KV-aware
   traces almost never contain "recompute while the network is idle", so CQL and IQL cannot
   evaluate that action. The behavior policy must include randomized exploration in the
   simulator, and its action propensities must be logged for off-policy evaluation.
   `telemetry.schema.Transition.info` is the place to record them.
9. **Generalization across models (§47) needs normalized features.** GQA ratios, MoE, and
   hidden size change bytes-per-token and FLOPs-per-token. A policy trained on raw byte
   counts will not transfer. Features should be expressed in time units, using the cost
   model.
10. **"≥20 repetitions" (§39).** In simulation, repetitions vary only the workload seed, so
    they are cheap. On hardware, 20 × W3 (128K context) is expensive. Budget it in Phase 8.

## 4. Feasibility concerns

- **Fast loop at 1–10 ms (§15) cannot run a learned model per decision in a Python control
  plane.** The fast loop belongs in the data plane, using precomputed tables or a distilled
  policy. Learned models run in the medium loop (100 ms–1 s). This shapes the Rust/C++
  boundary: `control/executor.py` is that seam.
- **CXL hardware (§61) is scarce.** Plan for emulation (a remote NUMA node with latency
  injection) and say so in any results. The simulator treats CXL as one more tier.
- **"Start with vLLM" (§35) understates the integration work.** Moving KV blocks externally
  needs a KV connector or offload interface, not just a serving process. Phase 1 should pick
  one connector API and implement `DataMovementExecutor` against it.
- **Replication (§7) is simpler than it looks, for a reason the plan doesn't mention:** KV
  blocks are immutable once written, so replicas need no coherence protocol, only reference
  tracking. v0 keeps a single location per block. Replicas are an additive change.
- **Security is missing.** Prefix sharing across tenants is a known timing side channel for
  prompt caching. The constraint checker is where tenant isolation goes. "Security" is
  listed in §68 and never defined.
- **Rewards (§20–21).** A weighted sum *and* hard constraints *and* a Pareto frontier are
  three different problem formulations. Each experiment must declare one.

## 5. Findings from the first simulator runs

These come from the baseline sanity run on presets W1/W2/W4/W5 with `single_node(gpus=4)`,
Llama-3-8B, and the v0 batch-1 service model. They are qualitative only; the simulator is
uncalibrated.

- **Locality-only routing collapses under load.** On W4 (90% shared prefix), KV-aware
  routing reached 0.89 reuse but **TTFT p99 ≈ 99 s**, compared with ≈ 2 s for KV+load. Cache
  affinity piles traffic onto a few GPUs. This reproduces the motivation for load-aware KV
  routing in production systems.
- **Static tiering moves dead data.** On W5 (no reuse), every policy moved **~279 GB** of KV
  that was never read again, all of it from HBM→DRAM demotions. This is the concrete case
  for predicted temperature (§10): a block predicted *dead* should be dropped, not demoted.
- **The analytic surface already shows a recompute regime.** For Llama-3-8B with an idle
  GPU, recomputing beats transferring at 10 Gb/s for every context length, and at 25 Gb/s up
  to 16K context (`dataflowai surface`).
