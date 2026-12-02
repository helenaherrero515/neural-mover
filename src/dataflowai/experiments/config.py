"""Experiment configuration (spec section 39) and component registries."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field

from dataflowai.core.objects import Request
from dataflowai.core.specs import MODELS, ModelSpec
from dataflowai.core.topology import Topology
from dataflowai.policies.base import (
    DataMovementPolicy,
    EvictionPolicy,
    PlacementPolicy,
    Router,
    TransferPolicy,
)
from dataflowai.policies.eviction import LFU, LRU, DropOnEvict, StaticTiering
from dataflowai.policies.routing import (
    KVAwareRouter,
    KVLoadRouter,
    LeastLoadedRouter,
    RandomRouter,
    RoundRobinRouter,
)
from dataflowai.policies.transfer import CostAwareTransfer, MoveAll, RecomputeAll
from dataflowai.simulator import presets, workloads


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TopologyConfig(_Strict):
    preset: Literal["single_node", "multi_node"] = "single_node"
    params: dict[str, Any] = Field(default_factory=dict)


class WorkloadConfig(_Strict):
    kind: Literal["synthetic", "agentic"] = "synthetic"
    preset: str | None = None  # a key of workloads.PRESETS; fields below override it
    params: dict[str, Any] = Field(default_factory=dict)


class PolicyConfig(_Strict):
    router: str = "round_robin"
    router_params: dict[str, Any] = Field(default_factory=dict)
    transfer: str = "cost_aware"
    eviction: str = "lru"
    placement: str = "static_tiering"

    @property
    def name(self) -> str:
        return f"{self.router}/{self.transfer}/{self.eviction}/{self.placement}"


class ExperimentConfig(_Strict):
    experiment_id: str
    seed: int = 0
    repetitions: int = Field(default=1, ge=1)
    model: str = "llama-3-8b"
    block_tokens: int = Field(default=16, ge=1)
    topology: TopologyConfig = TopologyConfig()
    workload: WorkloadConfig = WorkloadConfig(preset="w4_prefix_reuse")
    policy: PolicyConfig = PolicyConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        with Path(path).open(encoding="utf-8") as fh:
            return cls.model_validate(yaml.safe_load(fh))

    # --- builders -------------------------------------------------------------------
    def build_model(self) -> ModelSpec:
        try:
            return MODELS[self.model]
        except KeyError:
            raise ValueError(f"unknown model {self.model!r}; known: {sorted(MODELS)}") from None

    def build_topology(self) -> Topology:
        factory = presets.TOPOLOGIES[self.topology.preset]
        return factory(**self.topology.params)

    def build_workload(self, seed: int) -> Iterator[Request]:
        wl = self.workload
        if wl.kind == "agentic":
            return workloads.agentic(workloads.AgenticSpec(**wl.params), self.block_tokens, seed)
        base = asdict(workloads.PRESETS[wl.preset]) if wl.preset else {}
        spec = workloads.SyntheticSpec(**{**base, **wl.params})
        return workloads.synthetic(spec, self.block_tokens, seed)

    def build_policy(self, seed: int) -> DataMovementPolicy:
        p, model = self.policy, self.build_model()
        routers: dict[str, Callable[[], Router]] = {
            "random": lambda: RandomRouter(seed=seed),
            "round_robin": RoundRobinRouter,
            "least_loaded": LeastLoadedRouter,
            "kv_aware": KVAwareRouter,
            "kv_load": lambda: KVLoadRouter(**p.router_params),
        }
        transfers: dict[str, Callable[[], TransferPolicy]] = {
            "move_all": MoveAll,
            "recompute_all": RecomputeAll,
            "cost_aware": lambda: CostAwareTransfer(model, self.block_tokens),
        }
        evictions: dict[str, Callable[[], EvictionPolicy]] = {"lru": LRU, "lfu": LFU}
        placements: dict[str, Callable[[], PlacementPolicy]] = {
            "static_tiering": StaticTiering,
            "drop": DropOnEvict,
        }
        return DataMovementPolicy(
            router=_pick(routers, p.router, "router")(),
            transfer=_pick(transfers, p.transfer, "transfer")(),
            eviction=_pick(evictions, p.eviction, "eviction")(),
            placement=_pick(placements, p.placement, "placement")(),
            name=p.name,
        )


T = TypeVar("T")


def _pick(registry: dict[str, T], key: str, kind: str) -> T:
    if key not in registry:
        raise ValueError(f"unknown {kind} {key!r}; known: {sorted(registry)}")
    return registry[key]
