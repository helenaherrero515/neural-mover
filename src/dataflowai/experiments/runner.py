"""Run an experiment config for N repetitions and aggregate with bootstrap CIs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataflowai import __version__
from dataflowai.experiments.config import ExperimentConfig
from dataflowai.metrics.summary import bootstrap_ci
from dataflowai.simulator.simulation import Simulation
from dataflowai.telemetry.recorder import JsonlRecorder, NullRecorder, Recorder
from dataflowai.telemetry.schema import RunManifest


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    trials: list[dict[str, float | None]]

    def aggregate(self) -> dict[str, dict[str, float]]:
        """Per metric: mean and 95% bootstrap CI across repetitions."""
        out: dict[str, dict[str, float]] = {}
        for key in self.trials[0]:
            values = [v for t in self.trials if (v := t[key]) is not None and not math.isnan(v)]
            if values:
                mean, lo, hi = bootstrap_ci(values, seed=self.config.seed)
                out[key] = {"mean": mean, "ci_low": lo, "ci_high": hi}
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.config.experiment_id,
            "policy": self.config.policy.name,
            "repetitions": len(self.trials),
            "aggregate": self.aggregate(),
        }


def run_experiment(
    config: ExperimentConfig, trace_dir: str | Path | None = None
) -> ExperimentResult:
    trials: list[dict[str, float | None]] = []
    for rep in range(config.repetitions):
        seed = config.seed + rep
        recorder: Recorder = NullRecorder()
        if trace_dir is not None:
            recorder = JsonlRecorder(Path(trace_dir) / f"{config.experiment_id}.rep{rep}.jsonl")
        try:
            recorder.emit(
                RunManifest(
                    experiment_id=config.experiment_id,
                    seed=seed,
                    policy=config.policy.name,
                    workload=config.workload.preset or config.workload.kind,
                    topology=config.topology.preset,
                    model=config.model,
                    package_version=__version__,
                    config=config.model_dump(),
                )
            )
            sim = Simulation(
                config.build_topology(),
                config.build_model(),
                config.build_policy(seed),
                config.build_workload(seed),
                block_tokens=config.block_tokens,
                recorder=recorder,
            )
            trials.append(sim.run().summary())
        finally:
            if isinstance(recorder, JsonlRecorder):
                recorder.close()
    return ExperimentResult(config, trials)
