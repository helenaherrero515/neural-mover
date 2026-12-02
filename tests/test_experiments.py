from __future__ import annotations

from pathlib import Path

import pytest

from dataflowai.cli import main
from dataflowai.experiments.config import ExperimentConfig
from dataflowai.experiments.runner import run_experiment

CONFIGS = Path(__file__).parent.parent / "configs" / "experiments"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.stem)
def test_shipped_configs_validate_and_build(path: Path) -> None:
    cfg = ExperimentConfig.from_yaml(path)
    cfg.build_policy(cfg.seed)
    cfg.build_topology()
    next(iter(cfg.build_workload(cfg.seed)))


def test_runner_aggregates_and_writes_traces(tmp_path: Path) -> None:
    cfg = ExperimentConfig.model_validate(
        {
            "experiment_id": "smoke",
            "repetitions": 2,
            "workload": {"preset": "w4_prefix_reuse", "params": {"n_requests": 40}},
            "policy": {"router": "kv_load", "transfer": "move_all"},
        }
    )
    result = run_experiment(cfg, trace_dir=tmp_path)
    agg = result.aggregate()
    assert agg["requests"]["mean"] == 40
    assert agg["ttft_p50"]["ci_low"] <= agg["ttft_p50"]["mean"] <= agg["ttft_p50"]["ci_high"]
    assert len(list(tmp_path.glob("smoke.rep*.jsonl"))) == 2


def test_unknown_component_is_rejected() -> None:
    cfg = ExperimentConfig.model_validate({"experiment_id": "x", "policy": {"router": "magic"}})
    with pytest.raises(ValueError, match="unknown router"):
        cfg.build_policy(0)


def test_surface_cli(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["surface"]) == 0
    out = capsys.readouterr().out
    assert "reco" in out and "move" in out
