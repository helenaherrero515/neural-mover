> **Repository copy.** Original research plan, unchanged except that six unresolvable
> chat-export citation markers were removed (they referenced search results, not sources).
> See [`../spec-review.md`](../spec-review.md) for the critical review and how the
> codebase resolves the issues it raises.

# DataFlowAI — Autonomous Neural Data-Movement Scheduler
## Detailed Research + Implementation Plan

**Project type:** Computer architecture / distributed systems / ML systems research  
**Primary domain:** LLM inference  
**Core idea:** Learn how to move model weights, KV cache, activations, and requests across heterogeneous compute/memory/network resources to minimize latency, cost, energy, and congestion.

---

# 1. Executive summary

## Research thesis

Modern LLM inference is increasingly a **data-movement problem**.

The decode phase repeatedly reads model weights and an expanding KV cache. At scale, the bottleneck can shift among HBM bandwidth, GPU-to-GPU links, host memory, CXL, network links, and storage. A 2026 survey frames inference around three major I/O flows—weights, KV cache, and activations—and argues that the dominant bottleneck changes as workload and optimization conditions change.

At the systems level, current infrastructure is already moving toward:

- disaggregated prefill/decode,
- KV-aware routing,
- direct GPU-to-GPU KV transfer,
- multi-tier memory,
- dynamic scheduling,
- CXL-based memory,
- network-aware placement.

NVIDIA Dynamo, for example, combines dynamic GPU scheduling, KV-aware routing, disaggregated prefill/decode, accelerated data transfer, and KV-cache offloading.

**DataFlowAI** proposes going one level deeper:

> Instead of using fixed heuristics to decide how data should move through the infrastructure, learn a policy that predicts the future state of the system and dynamically chooses what data should move, where it should move, when it should move, and which path it should take.

The system should learn policies for:

```text
WHAT moves?
    weights
    KV blocks
    activations
    requests
    metadata

WHERE?
    GPU HBM
    GPU-local memory
    peer GPU
    CPU DRAM
    CXL memory
    NVMe
    remote node

WHEN?
    immediately
    delayed
    prefetched
    background

HOW?
    NVLink
    PCIe
    RDMA
    InfiniBand
    Ethernet
    shared memory
```

The key research question is:

> **Can a learned data-movement scheduler outperform strong hand-designed scheduling and caching policies on heterogeneous LLM inference workloads, while using less network bandwidth, lower latency, and fewer unnecessary transfers?**

---

# 2. Why this project is technically interesting

The current research ecosystem already contains separate work on:

- routing,
- scheduling,
- KV-cache management,
- KV transfer,
- networking,
- memory/CXL,
- disaggregated inference.

NVIDIA's 2026 research index lists dozens of works across precisely these areas, including routing/scheduling, KV transfer/networking, memory/CXL, configuration/simulation, and disaggregated serving.

The research opportunity is to treat them as **one coupled control problem**.

A scheduler currently might think:

```text
"GPU 4 has the lowest load."
```

A cache-aware router might think:

```text
"GPU 2 has the requested prefix."
```

A network scheduler might think:

```text
"Link A has more bandwidth."
```

A memory manager might think:

```text
"HBM is full, evict a block."
```

DataFlowAI asks:

> **What if all of these decisions were coordinated by one state-aware controller?**

Example:

```text
Request R
   │
   ├── 70% prefix already on GPU 2
   │
   ├── GPU 2 HBM pressure = 92%
   │
   ├── GPU 4 HBM pressure = 45%
   │
   ├── NVLink GPU2→GPU4 = low latency
   │
   ├── CXL pool = available
   │
   └── network congestion = high
```

A simplistic system chooses GPU 2 because of cache locality.

A load-aware system chooses GPU 4.

A network-aware system chooses another node.

DataFlowAI should reason over the **combined state** and decide whether:

```text
reuse cache on GPU2
OR
move selected KV blocks to GPU4
OR
move cold blocks to CXL
OR
recompute the prefix
OR
route the request elsewhere
```

That is the core research problem.

---

# 3. Project name

## DataFlowAI

### Full name

**DataFlowAI: Learning to Schedule Data Movement in Heterogeneous AI Inference Systems**

Possible paper title:

> **DataFlowAI: Learning Data-Movement Policies for Heterogeneous LLM Inference**

More ambitious title:

> **Learning the Memory and Communication Policy of AI Inference Systems**

---

# 4. Research questions

## RQ1 — Can data movement be learned?

Can a learned policy predict which movement decision minimizes future inference cost?

---

## RQ2 — Can it outperform independent heuristics?

Compare against:

- round robin,
- least-loaded,
- KV-aware routing,
- locality-first routing,
- LRU cache,
- LFU,
- static tiering,
- threshold-based offloading,
- manually tuned network routing.

---

## RQ3 — Can it reason about future demand?

Instead of:

```text
"What is cheapest now?"
```

ask:

```text
"What movement minimizes total cost over the next N seconds?"
```

---

## RQ4 — Can one policy generalize?

Train on:

```text
Model A
Workload A
Hardware A
```

Test on:

```text
Model B
Workload B
Hardware B
```

---

## RQ5 — Can the scheduler discover new policies?

The strongest result is not:

> "RL learned LRU."

It is:

> "The learned scheduler discovered a policy that neither LRU nor LFU nor cache-aware routing reproduces."

---

# 5. Core conceptual model

Represent the infrastructure as a dynamic graph.

```text
G(t) = (V, E, S(t))
```

where:

```text
V = compute / memory / storage nodes
E = communication links
S(t) = dynamic system state
```

Example:

```text
                    NODE 0
        ┌───────────────────────────┐
        │ GPU0 HBM      GPU1 HBM    │
        │   │              │        │
        │   └── NVLink ────┘        │
        │            │              │
        │          PCIe             │
        │            │              │
        │         CPU RAM            │
        └────────────┬───────────────┘
                     │
                   CXL
                     │
              ┌──────▼──────┐
              │ CXL Memory  │
              └──────┬──────┘
                     │
                   RDMA
                     │
        ┌────────────▼──────────────┐
        │          NODE 1           │
        │ GPU2 HBM / GPU3 HBM       │
        └───────────────────────────┘
```

Each edge has:

```text
bandwidth
latency
current utilization
queue depth
energy per byte
failure probability
```

Each memory tier has:

```text
capacity
free capacity
read bandwidth
write bandwidth
read latency
write latency
energy/byte
cost/GB
```

---

# 6. The state space

The controller observes:

## Request state

```text
request_id
session_id
prompt_length
generated_tokens
estimated_remaining_tokens
arrival_time
deadline
priority
prefix_hash
```

## KV state

```text
KV block IDs
block size
age
reuse count
last access
predicted next access
location
replicas
compression level
```

## GPU state

```text
HBM used
HBM free
SM utilization
memory bandwidth
active requests
queue depth
temperature
power
NVLink utilization
PCIe utilization
```

## Network state

```text
link bandwidth
link utilization
queue length
packet loss
RDMA latency
congestion
```

## CXL / DRAM state

```text
capacity
occupancy
read latency
write latency
bandwidth
queue depth
```

## Workload state

```text
arrival rate
request distribution
context-length distribution
output-length distribution
prefix reuse
session locality
concurrency
```

---

# 7. Action space

The scheduler chooses actions such as:

```text
ROUTE(request, worker)

MOVE(kv_block, source, destination)

EVICT(kv_block)

PREFETCH(kv_block, destination)

REPLICATE(kv_block, destination)

COMPRESS(kv_block, format)

DECOMPRESS(kv_block)

PIN(kv_block)

UNPIN(kv_block)

RECOMPUTE(prefix)

THROTTLE(request)

RESERVE(link)

CHANGE_PRIORITY(flow)
```

This is already a large combinatorial action space.

Therefore, the project should not begin with unrestricted reinforcement learning.

---

# 8. Hierarchical action design

Use three levels.

## Level 1 — Placement

```text
Which tier should contain the object?
```

Example:

```text
HBM
DRAM
CXL
NVMe
remote
```

## Level 2 — Routing

```text
Which compute worker should receive the request?
```

## Level 3 — Transfer scheduling

```text
Which transfer should happen now?
```

This makes the action space tractable.

---

# 9. Data objects

Treat all data as objects.

```text
DataObject {
    id
    type
    size
    owner
    source
    destination
    priority
    reuse_probability
    deadline
    temperature
}
```

Types:

```text
WEIGHT
KV
ACTIVATION
REQUEST
METADATA
```

---

# 10. "Temperature" concept

Introduce a unified concept:

## Data temperature

```text
hot
warm
cold
dead
```

Based on:

```text
recent access
access frequency
predicted reuse
session activity
dependency
```

But unlike conventional caching, temperature should be **predicted**.

Example:

```text
KV block A
current access count = 10
last access = 1 sec
predicted next access = 2 sec
→ HOT

KV block B
current access count = 3
last access = 90 sec
predicted next access = 200 sec
→ COLD
```

---

# 11. Predictive data movement

The system should estimate:

```text
P(reuse | state)
```

for every KV object.

Then estimate:

```text
ExpectedCost(location)
```

Example:

```text
Expected cost if HBM:
    memory pressure + low access latency

Expected cost if CXL:
    transfer latency + lower HBM pressure

Expected cost if remote:
    network latency + congestion

Expected cost if evicted:
    recomputation cost
```

Choose:

```text
argmin expected total cost
```

---

# 12. The first major research contribution

Build a model:

## Future Data Demand Predictor

Input:

```text
session history
request sequence
prefix structure
token statistics
KV access history
system state
```

Output:

```text
P(KV block i will be requested within Δt)
```

Possible architectures:

### Baseline

Gradient-boosted trees.

### Neural

Transformer over access history.

### Graph

GNN over:

```text
requests ↔ sessions ↔ prefixes ↔ KV blocks
```

### Advanced

Temporal graph neural network.

The model should predict:

```text
next access
reuse probability
time-to-reuse
future access volume
```

---

# 13. Scheduler architecture

```text
                 Requests
                     │
                     ▼
             ┌──────────────┐
             │ State Builder │
             └──────┬───────┘
                    │
          ┌─────────┴──────────┐
          ▼                    ▼
 ┌────────────────┐   ┌─────────────────┐
 │ Demand Model   │   │ System Model    │
 │ future reuse   │   │ latency/load    │
 └───────┬────────┘   └────────┬────────┘
         │                     │
         └──────────┬──────────┘
                    ▼
            ┌───────────────┐
            │ Cost Predictor│
            └───────┬───────┘
                    ▼
            ┌───────────────┐
            │ Policy Engine │
            └───────┬───────┘
                    ▼
            ┌───────────────┐
            │ Action Planner│
            └───────┬───────┘
                    ▼
            ┌───────────────┐
            │ Data Movement │
            │ Executor      │
            └───────┬───────┘
                    ▼
              Physical system
                    │
                    ▼
                telemetry
                    │
                    └────────────→ learning
```

---

# 14. Control loop

The system operates continuously:

```text
observe
  ↓
predict
  ↓
plan
  ↓
execute
  ↓
measure
  ↓
update
  ↓
observe again
```

This is a closed-loop controller.

---

# 15. Control frequency

Do not use one control frequency.

Use hierarchical timescales.

## Fast loop — 1–10 ms

Handles:

```text
transfer scheduling
queue priority
micro-routing
```

## Medium loop — 100 ms–1 s

Handles:

```text
KV placement
replication
prefetch
worker routing
```

## Slow loop — 10 s–minutes

Handles:

```text
policy updates
capacity decisions
cluster topology
model retraining
```

This separation is crucial.

---

# 16. Baseline scheduler

Before AI, implement:

```text
BaselineScheduler
```

Policies:

### B1 — Round robin

```text
worker = next_worker()
```

### B2 — Least loaded

```text
worker = argmin(load)
```

### B3 — KV locality

```text
worker = max(prefix_overlap)
```

### B4 — KV + load

A weighted combination.

### B5 — LRU tiering

```text
hot → HBM
cold → DRAM
very cold → NVMe
```

### B6 — Cost-aware heuristic

```text
score =
alpha * transfer_latency
+ beta * memory_pressure
+ gamma * network_load
+ delta * recomputation_cost
```

These baselines matter because current production systems already use sophisticated KV-aware routing. NVIDIA documents a routing policy that combines reusable KV state with active load to avoid concentrating work on cache-rich workers.

---

# 17. Learned cost model

For every possible action:

```text
a = move(KV_i, GPU0 → CXL)
```

predict:

```text
Δlatency
Δthroughput
Δnetwork
Δenergy
ΔHBM pressure
Δfuture reuse cost
```

Then:

```text
Cost(a) =
w1*latency
+w2*network
+w3*energy
+w4*memory_pressure
+w5*future_recompute
```

The model becomes a learned simulator.

---

# 18. Recommended learning strategy

Do not start with RL.

Use:

## Phase A — Supervised learning

Collect trajectories from:

```text
LRU
LFU
KV-aware routing
random
oracle simulator
```

Train a model to predict:

```text
action → outcome
```

---

## Phase B — Offline reinforcement learning

Use historical trajectories.

Candidates:

```text
CQL
IQL
Decision Transformer
```

Do not allow the model to explore directly on expensive production infrastructure.

---

## Phase C — Online safe improvement

Use:

```text
candidate policy
      ↓
shadow simulation
      ↓
canary
      ↓
small traffic
      ↓
evaluation
      ↓
promotion
```

---

# 19. Why offline RL is attractive

The action space can be dangerous and expensive.

Offline RL allows:

```text
learn from recorded traces
```

without:

```text
destroying the cluster
```

Dataset:

```text
state
action
next_state
reward
```

Then learn a policy.

---

# 20. Reward function

Start simple.

```text
R =
- latency
- λ1 * transfer_bytes
- λ2 * energy
- λ3 * cost
- λ4 * dropped_requests
- λ5 * SLA_violations
```

But add a constraint formulation.

Optimize:

```text
minimize:
    latency
    bandwidth
    energy
    cost

subject to:
    P99 <= SLA
    throughput >= target
    quality >= target
```

This prevents the agent from achieving a great average while destroying tail latency.

---

# 21. Multi-objective formulation

Maintain the Pareto frontier:

```text
                  throughput
                      ↑
                      |
             A        |      B
                      |
         C            |
                      |
                      +----------------→ energy
```

A policy is interesting if it improves the frontier.

---

# 22. Network scheduler

The network should be modeled explicitly.

For each link:

```text
Link {
    src
    dst
    bandwidth
    latency
    utilization
    queue_depth
    congestion
}
```

Data transfers become flows:

```text
Flow {
    object_id
    bytes
    deadline
    priority
    source
    destination
}
```

The scheduler selects:

```text
which flow
which path
which priority
when
```

---

# 23. Multi-path routing

For larger clusters:

```text
GPU0
  │
  ├── NVLink
  │
  ├── PCIe
  │
  └── NIC
        │
        ├── path A
        ├── path B
        └── path C
```

Learn:

```text
path selection
```

subject to:

```text
bandwidth
latency
congestion
failure
```

---

# 24. KV transfer

Disaggregated serving makes KV transfer a first-class operation.

A request can follow:

```text
client
 ↓
prefill worker
 ↓
KV generation
 ↓
KV transfer
 ↓
decode worker
```

NVIDIA's current architecture explicitly separates prefill and decode and uses direct GPU-to-GPU transfer mechanisms such as NIXL.

DataFlowAI should treat:

```text
KV generation
+
KV placement
+
KV transfer
+
decode placement
```

as one optimization problem.

---

# 25. New research idea: transfer vs recompute

One of the most interesting decisions is:

> **Should the system move KV or recompute it?**

Suppose:

```text
KV size = 8 GB
network = congested
GPU = lightly loaded
```

Moving KV may be worse.

The system should estimate:

```text
Cost(move KV)
vs
Cost(recompute prefix)
```

Then choose.

This creates a learned:

# Recompute-vs-Move policy

That could become a standalone research contribution.

---

# 26. Another research idea: selective KV transfer

Do not always transfer the entire cache.

If:

```text
prefix length = 64K
only 20K blocks will likely be reused
```

move only the useful subset.

```text
KV
├── hot blocks → transfer
├── warm blocks → maybe
└── cold blocks → recompute
```

The scheduler therefore learns:

```text
which blocks are worth moving.
```

This is more interesting than ordinary KV routing.

---

# 27. Another research idea: anticipatory movement

Predict future workload.

Example:

```text
Agent session S
currently executing tool A
```

Model predicts:

```text
70% probability → tool B
20% → tool C
10% → finish
```

If tool B will require a particular context:

```text
prefetch relevant KV
```

before the request arrives.

Now the system becomes:

# Predictive data movement.

---

# 28. Agentic workloads

This is where the project can differentiate itself.

Traditional benchmark:

```text
request → answer
```

Agentic workload:

```text
request
 ↓
reason
 ↓
tool
 ↓
reason
 ↓
tool
 ↓
reason
 ↓
sub-agent
 ↓
reason
```

This produces:

- long-lived sessions,
- repeated prefixes,
- branching state,
- highly variable KV lifetime,
- unpredictable resource demand.

DataFlowAI should explicitly model sessions.

---

# 29. Session graph

Represent:

```text
Session
 ├── Request 1
 │    └── KV
 ├── Tool call
 │    └── KV
 ├── Request 2
 │    └── KV
 └── Sub-agent
      └── KV
```

Use this graph to predict reuse.

This is likely much more useful than treating every request independently.

---

# 30. Graph neural network option

Construct:

```text
Nodes:
    requests
    sessions
    KV blocks
    GPUs
    memory tiers
    links

Edges:
    depends_on
    shares_prefix
    located_on
    connected_to
    likely_to_access
```

Then use a GNN to predict:

```text
future access
movement value
routing cost
```

This is a strong advanced research direction.

---

# 31. Simulation environment

Build a discrete-event simulator first.

Components:

```text
RequestGenerator
KVManager
GPUModel
MemoryModel
NetworkModel
Scheduler
Runtime
Metrics
```

Simulation events:

```text
REQUEST_ARRIVAL
PREFILL_START
PREFILL_END
KV_ALLOC
KV_MOVE
KV_EVICT
DECODE_START
TOKEN_GENERATED
KV_ACCESS
NETWORK_CONGESTION
REQUEST_COMPLETE
```

---

# 32. Simulator fidelity

The simulator does not need perfect GPU execution initially.

It needs accurate:

```text
latency
bandwidth
queueing
memory capacity
transfer costs
```

Calibrate it using real hardware.

---

# 33. Hardware prototype

Start with:

```text
2–4 GPUs
1 node
```

Then:

```text
2 nodes
```

Then:

```text
4+ nodes
```

Do not start with a giant cluster.

---

# 34. Software architecture

Recommended stack:

```text
                    DataFlowAI
                        │
              ┌─────────┴─────────┐
              │                   │
         Control Plane       Data Plane
              │                   │
       Python/Rust           Rust/C++
              │                   │
       Policy / planner      fast executor
              │                   │
              └─────────┬─────────┘
                        │
                 GPU / Network
```

Use Python for research iteration.

Use Rust/C++ for latency-sensitive components.

---

# 35. Suggested components

## Control plane

```text
Python
FastAPI
Pydantic
PostgreSQL
Redis
```

## Optimization

```text
PyTorch
scikit-learn
XGBoost
BoTorch
Optuna
```

## Runtime

```text
Rust
C++
CUDA
```

## Serving

Start with:

```text
vLLM
```

Then add:

```text
SGLang
TensorRT-LLM
```

---

# 36. Observability

Use:

```text
OpenTelemetry
Prometheus
Grafana
```

GPU telemetry:

```text
DCGM
NVML
CUPTI
```

Network:

```text
RDMA counters
ethtool
eBPF
```

System:

```text
perf
iostat
procfs
```

---

# 37. Telemetry schema

Every event should include:

```json
{
  "timestamp": 0,
  "request_id": "r123",
  "session_id": "s44",
  "object_id": "kv_998",
  "object_type": "KV",
  "source": "gpu0_hbm",
  "destination": "gpu3_hbm",
  "bytes": 67108864,
  "path": "nvlink",
  "latency_us": 180,
  "bandwidth_gbps": 291,
  "queue_depth": 4
}
```

This data becomes the training dataset.

---

# 38. Data collection strategy

Record:

```text
state_t
action_t
state_t+1
metrics_t
reward_t
```

This gives:

```text
D = {(s,a,r,s')}
```

which can support:

- supervised learning,
- model-based RL,
- offline RL,
- causal analysis.

---

# 39. Experimental methodology

Every experiment should have:

```text
experiment_id
model
runtime
hardware
workload
scheduler
policy
seed
software versions
driver versions
CUDA version
benchmark configuration
```

Repeat each trial.

Recommended:

```text
>= 20 repetitions
```

for stable microbenchmarks where feasible.

Use bootstrap confidence intervals.

---

# 40. Main benchmark workloads

## W1 — Short context

```text
input: 512
output: 128
```

## W2 — Long context

```text
input: 32K
output: 512
```

## W3 — Very long context

```text
input: 128K+
```

## W4 — Prefix reuse

```text
80–95% shared prefixes
```

## W5 — No reuse

```text
random prompts
```

## W6 — Agentic sessions

```text
10–50 sequential turns
```

## W7 — Mixed workload

Combine all of the above.

---

# 41. Benchmark metrics

## Latency

```text
TTFT
TPOT
E2E
P50
P95
P99
P99.9
```

## Throughput

```text
requests/sec
tokens/sec
GPU tokens/sec
```

## Data movement

```text
bytes moved
bytes/token
KV bytes moved
activation bytes
weight bytes
remote bytes
```

## Network

```text
bandwidth
utilization
queueing
congestion
```

## Memory

```text
HBM utilization
DRAM utilization
CXL utilization
cache hit rate
eviction rate
```

## Energy

```text
J/token
J/request
```

---

# 42. Primary research metric

Create:

# Data Movement Efficiency

```text
DME =
useful tokens generated
/
total bytes moved
```

Then compare policies.

A scheduler that is slightly faster but moves 10× more data may be inferior for scale.

---

# 43. Another important metric

## Avoided recomputation

```text
AR =
tokens that would have been recomputed
/
tokens actually served
```

This directly measures cache effectiveness.

---

# 44. Another metric

## Movement regret

For each decision:

```text
regret =
cost(chosen_action)
-
cost(best_action_in_hindsight)
```

Then:

```text
average_regret
```

becomes a useful measure of scheduler quality.

---

# 45. Experimental baselines

At minimum:

```text
B0 Random
B1 Round Robin
B2 Least Loaded
B3 LRU
B4 LFU
B5 KV-aware
B6 KV + Load
B7 Static cost model
B8 Bayesian optimizer
B9 Supervised learned policy
B10 Offline RL
B11 DataFlowAI
```

Current systems already demonstrate that KV-aware routing can substantially differ from simple load balancing because cache state changes the actual cost of serving a request.

---

# 46. Ablation study

Remove one component at a time.

```text
DataFlowAI
├── no demand predictor
├── no network model
├── no KV predictor
├── no future planning
├── no recompute decision
├── no session graph
└── no learned cost model
```

Measure degradation.

This tells you what actually matters.

---

# 47. Generalization experiments

Train on:

```text
Llama-family
```

Test on:

```text
Qwen-family
Mistral-family
MoE model
```

Train on:

```text
H100
```

Test on:

```text
different GPU
```

Train on:

```text
2 nodes
```

Test on:

```text
4 nodes
```

This is crucial.

Otherwise you may only have a benchmark-specific heuristic.

---

# 48. Counterfactual testing

The system should be able to ask:

> "What would have happened if I had moved this KV block instead?"

Use the simulator to estimate:

```text
counterfactual_state
```

This helps train better policies.

---

# 49. Causal analysis

Suppose DataFlowAI improves P99 by 18%.

Don't stop there.

Test:

```text
Did the improvement come from:
    better locality?
    lower network congestion?
    less HBM pressure?
    fewer recomputations?
    better load balancing?
```

Run controlled ablations.

---

# 50. Novel discovery criteria

A discovery should satisfy:

### D1 — Performance

At least:

```text
5–10% improvement
```

over the strongest baseline in a meaningful workload.

### D2 — Reproducibility

Repeated experiments reproduce the result.

### D3 — Generalization

Works across multiple workloads.

### D4 — Mechanism

You can explain why it works.

### D5 — Novelty

The policy is not simply an existing heuristic with different weights.

---

# 51. Example potential discovery

Imagine the system discovers:

```text
For high-prefix-reuse workloads:

moving only the first X% of KV blocks
+
keeping the remainder local
+
routing future requests by predicted reuse

beats full-KV transfer.
```

Then investigate.

Maybe the reason is:

```text
Most future requests reuse early prefix blocks,
while later blocks have high entropy and low reuse.
```

That becomes a new systems hypothesis.

---

# 52. More ambitious discovery

Suppose it discovers:

```text
Do NOT always maximize cache locality.
```

Instead:

```text
At high network utilization,
intentional recomputation is cheaper than KV transfer.
```

That is extremely interesting.

You could formulate:

```text
transfer_cost(K)
>
recompute_cost(K)
```

as a dynamic decision boundary.

Then derive:

```text
Move if:

bytes / effective_bandwidth
<
recompute_flops / effective_compute
```

but improve it with:

```text
queueing
cache reuse
energy
future demand
```

Now you've developed a general policy.

---

# 53. The theoretical layer

Define:

```text
M = memory state
N = network state
W = workload state
C = compute state
```

The system state:

```text
S = f(M,N,W,C)
```

Action:

```text
A = π(S)
```

Transition:

```text
S(t+1) = F(S(t), A(t), W(t))
```

Objective:

```text
π* = argminπ E[
    Σ_t γ^t C(S_t,A_t)
]
```

This is a constrained stochastic control problem.

---

# 54. Why this can become a real research field

The deeper abstraction is:

```text
AI workload
     ↓
data dependencies
     ↓
data objects
     ↓
memory hierarchy
     ↓
communication graph
     ↓
learned control policy
```

This is essentially:

> **Machine learning for distributed data movement.**

Not merely:

> "ML serving optimization."

That distinction matters.

---

# 55. Implementation phases

## Phase 0 — Literature + simulator

Duration:

```text
2–4 weeks
```

Build:

```text
literature database
system model
discrete-event simulator
baseline policies
```

Goal:

> Understand the problem before touching hardware.

---

# 56. Phase 1 — Single-node prototype

Duration:

```text
4–6 weeks
```

Hardware:

```text
2–4 GPUs
```

Implement:

```text
KV manager
telemetry
movement executor
baseline scheduler
```

Goal:

> Measure real movement costs.

---

# 57. Phase 2 — Network-aware scheduler

Duration:

```text
4–6 weeks
```

Add:

```text
RDMA
GPU-to-GPU transfer
network telemetry
flow scheduling
```

Goal:

> Make movement decisions across nodes.

---

# 58. Phase 3 — Predictive model

Duration:

```text
4–8 weeks
```

Train:

```text
KV reuse predictor
network latency predictor
movement cost predictor
```

Goal:

> Predict future movement cost.

---

# 59. Phase 4 — Learned scheduler

Duration:

```text
6–10 weeks
```

Start with:

```text
supervised imitation
```

Then:

```text
offline RL
```

Goal:

> Beat heuristic policies.

---

# 60. Phase 5 — Agentic workloads

Duration:

```text
4–6 weeks
```

Add:

```text
session graphs
tool-call patterns
multi-turn workloads
branching context
```

Goal:

> Test long-lived state.

---

# 61. Phase 6 — CXL / multi-tier memory

Duration:

```text
6–10 weeks
```

Add:

```text
HBM
DRAM
CXL
NVMe
```

Goal:

> Learn cross-tier placement.

---

# 62. Phase 7 — Autonomous discovery

Duration:

```text
6–12 weeks
```

Add:

```text
experiment planner
hypothesis generator
counterfactual engine
automated ablation
```

Goal:

> Discover new data-movement policies.

---

# 63. Phase 8 — Paper-quality evaluation

Build:

```text
benchmark suite
baseline implementations
statistical analysis
reproducibility package
artifact
```

Then run:

```text
100s–1000s experiments
```

depending on hardware budget.

---

# 64. Repository architecture

```text
dataflowai/
│
├── simulator/
│   ├── events/
│   ├── gpu/
│   ├── memory/
│   ├── network/
│   └── workloads/
│
├── runtime/
│   ├── kv/
│   ├── transfer/
│   ├── routing/
│   └── scheduler/
│
├── models/
│   ├── reuse/
│   ├── latency/
│   ├── bandwidth/
│   ├── cost/
│   └── policy/
│
├── policies/
│   ├── round_robin/
│   ├── lru/
│   ├── kv_aware/
│   ├── learned/
│   └── rl/
│
├── telemetry/
│   ├── gpu/
│   ├── network/
│   ├── memory/
│   └── traces/
│
├── experiments/
│   ├── configs/
│   ├── runners/
│   ├── analysis/
│   └── reports/
│
├── research/
│   ├── hypotheses/
│   ├── experiments/
│   ├── evidence/
│   └── papers/
│
└── docs/
```

---

# 65. First prototype API

```python
scheduler.observe(state)

action = scheduler.plan(
    request=request,
    kv_state=kv_state,
    network_state=network_state
)

executor.execute(action)

result = metrics.collect()

scheduler.update(
    state=state,
    action=action,
    result=result
)
```

---

# 66. Policy API

```python
class DataMovementPolicy:

    def choose_route(self, request, state):
        ...

    def choose_placement(self, object, state):
        ...

    def choose_transfer(self, transfers, state):
        ...

    def choose_eviction(self, objects, state):
        ...
```

---

# 67. Executor API

```python
class DataMovementExecutor:

    async def move(
        self,
        object_id,
        source,
        destination
    ):
        ...

    async def prefetch(
        self,
        object_id,
        destination
    ):
        ...

    async def evict(
        self,
        object_id
    ):
        ...

    async def replicate(
        self,
        object_id,
        destinations
    ):
        ...
```

---

# 68. Policy safety

The learned policy must never have unrestricted authority.

Use:

```text
Policy
 ↓
Constraint Checker
 ↓
Action Validator
 ↓
Executor
```

Reject actions that violate:

```text
memory capacity
network capacity
SLA
security
resource quotas
```

---

# 69. Shadow mode

Before production:

```text
real system
    │
    ├── actual scheduler
    │
    └── DataFlowAI shadow scheduler
```

DataFlowAI makes decisions but does not execute them.

Compare:

```text
actual decision
vs
AI decision
```

Then estimate counterfactual benefit.

---

# 70. Canary mode

Then:

```text
1%
 ↓
5%
 ↓
10%
 ↓
25%
 ↓
50%
 ↓
100%
```

Promotion only occurs if:

```text
P99 improves
AND
error rate doesn't increase
AND
network doesn't saturate
AND
cost improves
```

---

# 71. Important engineering rule

**Never let the model directly manipulate CUDA/NCCL/network primitives.**

The model produces:

```text
typed intent
```

Example:

```json
{
  "action": "MOVE_KV",
  "object_id": "kv_183",
  "source": "gpu0",
  "destination": "gpu3",
  "priority": 7,
  "deadline_us": 1200
}
```

A deterministic executor validates and executes it.

---

# 72. Research dataset

Create:

# DataFlowTrace

A dataset of:

```text
workload
system state
data placement
movement
network state
latency
throughput
energy
```

Each trace:

```text
timestamp
request
session
KV
GPU
memory
network
action
outcome
```

This dataset itself could become a contribution.

---

# 73. Dataset generation

Generate traces from:

```text
real hardware
+
simulator
```

Tag each sample:

```text
optimal action
near-optimal action
bad action
```

Then train:

```text
ranking model
```

instead of predicting a single action.

---

# 74. Candidate policy model

A useful architecture:

```text
Request encoder
      │
      ▼
Session encoder
      │
      ▼
KV graph encoder
      │
      ▼
Hardware graph encoder
      │
      ▼
Network graph encoder
      │
      └──────────┐
                 ▼
          Cross-attention
                 │
                 ▼
          Action scorer
                 │
                 ▼
        top-K candidate actions
                 │
                 ▼
          learned cost model
                 │
                 ▼
             best action
```

This is likely a better long-term architecture than a single giant policy network.

---

# 75. Why graph learning is appropriate

The system is naturally a graph:

```text
requests ↔ sessions ↔ KV blocks
                 │
                 ▼
                GPU
                 │
                 ▼
               memory
                 │
                 ▼
               network
```

A flat feature vector loses important topology.

A graph representation can encode:

```text
who depends on what
where data lives
which paths exist
which resources are shared
```

---

# 76. Model-based approach

An even more interesting architecture:

```text
real system
     ↓
learn dynamics model
     ↓
simulate candidate actions
     ↓
evaluate futures
     ↓
choose action
```

This is model-predictive control.

At every decision:

```text
predict 100 possible futures
score them
execute first action
observe
repeat
```

This may be more sample-efficient than pure RL.

---

# 77. Recommended final algorithm

I would eventually aim for:

## Learned Model Predictive Data-Movement Control

```text
1. Observe system
2. Predict future demand
3. Generate candidate actions
4. Simulate 5–50 steps
5. Score futures
6. Choose best first action
7. Execute
8. Observe reality
9. Correct model
10. Repeat
```

This combines:

- forecasting,
- learned system models,
- combinatorial optimization,
- MPC,
- reinforcement learning,
- graph neural networks.

That is a serious research system.

---

# 78. Strongest potential contribution

The strongest paper would not claim:

> "Our neural network is 8% faster."

Instead:

> **We show that future-aware data movement is a first-class optimization dimension for LLM inference, and that a learned model-predictive scheduler can outperform cache-locality and load-based heuristics by jointly optimizing KV placement, recomputation, routing, and network transfer.**

Then demonstrate:

```text
multiple models
multiple workloads
multiple cluster sizes
multiple hardware configurations
```

---

# 79. Potential papers

The project can produce multiple papers.

## Paper 1

**Predictive KV Movement for Long-Context LLM Serving**

Focus:

```text
reuse prediction
move vs recompute
```

---

## Paper 2

**Learning Data Movement Policies for Distributed LLM Inference**

Focus:

```text
network
routing
KV transfer
```

---

## Paper 3

**Model-Predictive Control for Heterogeneous AI Memory**

Focus:

```text
HBM
DRAM
CXL
NVMe
```

---

## Paper 4

**DataFlowAI**

Full system.

---

# 80. Biggest technical risks

## Risk 1 — RL does not beat heuristics

Solution:

Start with prediction and model-based planning.

---

## Risk 2 — Simulator is inaccurate

Solution:

Continuously calibrate simulator with hardware.

---

## Risk 3 — State space explodes

Solution:

Hierarchical action space + candidate pruning.

---

## Risk 4 — Prediction is unreliable

Solution:

Use uncertainty estimates.

Example:

```text
P(reuse)=0.72 ± 0.18
```

When uncertainty is high:

```text
run safer policy
```

---

## Risk 5 — Network overhead dominates

Solution:

Measure transfer cost before executing movement.

---

## Risk 6 — Learned policy overfits

Solution:

Cross-model and cross-hardware evaluation.

---

# 81. 12-month implementation roadmap

## Months 1–2

Build:

```text
single-node simulator
benchmark harness
telemetry
KV object model
baseline policies
```

---

## Months 3–4

Build:

```text
real GPU movement executor
multi-GPU KV manager
network telemetry
```

---

## Months 5–6

Build:

```text
KV reuse predictor
movement cost model
learned routing
```

---

## Months 7–8

Build:

```text
offline RL
model-predictive controller
counterfactual simulator
```

---

## Months 9–10

Add:

```text
multi-node
RDMA
agentic sessions
CXL/DRAM tiering
```

---

## Months 11–12

Run:

```text
full benchmark
ablation
generalization
reproduction
paper
```

---

# 82. First 30-day implementation plan

## Week 1

Implement:

```text
Docker environment
vLLM
Prometheus
GPU telemetry
benchmark harness
```

Create:

```text
short-context
long-context
prefix-reuse
```

workloads.

---

## Week 2

Implement:

```text
KV object tracker
KV location map
KV block movement
GPU-to-GPU transfer measurement
```

Measure:

```text
bytes
latency
bandwidth
```

---

## Week 3

Implement:

```text
round-robin
least-loaded
KV-aware
LRU
```

Build benchmark comparison.

---

## Week 4

Implement:

```text
KV reuse prediction
movement cost prediction
```

Then answer:

> Can we predict whether moving a KV block will actually be worthwhile?

That is the first scientific milestone.

---

# 83. First experiment

The very first serious experiment should be:

## Move vs recompute

Variables:

```text
KV size:
16 MB
64 MB
256 MB
1 GB
4 GB

Network:
10 Gb/s
25 Gb/s
100 Gb/s
200 Gb/s
400 Gb/s

GPU load:
10%
30%
50%
70%
90%

Context:
4K
16K
32K
128K
```

Measure:

```text
move latency
recompute latency
future reuse benefit
```

Generate the decision surface:

```text
             Network bandwidth
                     →
      ┌──────────────────────────────┐
      │ recompute │ move │ move      │
KV    │ recompute │ move │ move      │
size  │ recompute │ move │ move      │
  ↓   │ recompute │ move │ move      │
      └──────────────────────────────┘
```

Then compare that surface with a learned model.

---

# 84. Second experiment

## Partial KV movement

Ask:

> Does moving only the predicted-high-value KV blocks outperform moving the entire KV cache?

Compare:

```text
0%
25%
50%
75%
100%
```

under varying:

```text
prefix reuse
network congestion
context length
```

This could produce a very interesting result.

---

# 85. Third experiment

## Future-aware routing

Compare:

```text
round robin
load aware
KV aware
future-aware
```

Workload:

```text
multi-turn agents
```

Question:

> Can predicting the next state of an agent session improve current routing?

---

# 86. Fourth experiment

## HBM/DRAM/CXL

Compare:

```text
LRU
LFU
static tiering
threshold tiering
learned placement
```

Measure:

```text
HBM utilization
P99
throughput
movement bytes
```

---

# 87. Fifth experiment

## Joint policy

Combine:

```text
routing
placement
transfer
recompute
```

Compare against optimizing each independently.

This tests the central thesis:

> **The decisions are coupled.**

---

# 88. The final scientific question

After all this, the project should answer:

> **Does jointly learning where data should live, when it should move, and whether it should move at all produce a better inference system than optimizing routing, caching, and networking independently?**

If the answer is yes, that is a substantial result.

---

# 89. Long-term vision

The project can eventually expand beyond KV cache.

```text
                 DataFlowAI
                     │
       ┌─────────────┼─────────────┐
       ▼             ▼             ▼
      KV           Weights      Activations
       │             │             │
       └─────────────┼─────────────┘
                     ▼
              Data movement
                     │
       ┌─────────────┼─────────────┐
       ▼             ▼             ▼
      HBM           CXL          Network
       │             │             │
       └─────────────┼─────────────┘
                     ▼
                AI runtime
```

Then eventually:

```text
LLM inference
      ↓
MoE inference
      ↓
multimodal inference
      ↓
agentic systems
      ↓
training
      ↓
distributed AI
```

---

# 90. Final architecture

```text
                          USER / WORKLOAD
                                │
                                ▼
                    ┌─────────────────────┐
                    │ Workload Forecaster │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Global State Graph  │
                    │                     │
                    │ sessions            │
                    │ requests            │
                    │ KV                  │
                    │ GPUs                │
                    │ memory              │
                    │ network             │
                    └──────────┬──────────┘
                               │
              ┌────────────────┼────────────────┐
              ▼                ▼                ▼
       Demand Predictor   Network Model   Memory Model
              │                │                │
              └────────────────┼────────────────┘
                               ▼
                    ┌─────────────────────┐
                    │ Learned Dynamics    │
                    │ Model               │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Candidate Generator │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Model Predictive    │
                    │ Controller          │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Constraint Checker  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Data Movement       │
                    │ Executor            │
                    └──────────┬──────────┘
                               │
            ┌──────────────────┼──────────────────┐
            ▼                  ▼                  ▼
           HBM                CXL              NETWORK
            │                  │                  │
            └──────────────────┼──────────────────┘
                               ▼
                         INFERENCE ENGINE
                               │
                               ▼
                           TELEMETRY
                               │
                               ▼
                     ┌───────────────────┐
                     │ Online Evaluation │
                     └─────────┬─────────┘
                               │
                               ▼
                         MODEL UPDATE
                               │
                               └───────────────↺
```

---

# 91. Final recommendation

If the goal is **maximum technical depth + genuine research potential**, I would not position DataFlowAI as:

> "an AI scheduler."

Position it as:

> **A learned control system for the data plane of AI inference.**

That framing is much stronger.

The core innovation is the transition:

```text
static heuristics
      ↓
state-aware heuristics
      ↓
learned prediction
      ↓
learned control
      ↓
model-predictive data movement
```

And the most interesting first scientific problem is:

> **When should an AI system move state, keep state local, partially move state, or recompute it?**

That single question connects:

- GPU architecture
- memory systems
- networking
- distributed systems
- LLM inference
- cache theory
- predictive modeling
- reinforcement learning
- model-predictive control
- computer architecture

If you can answer that rigorously—and demonstrate that the learned policy discovers a non-obvious regime where **recompute beats transfer**, or **partial transfer beats full transfer**, or **future-aware placement beats locality-only routing**—you have the seed of a real systems research contribution.

