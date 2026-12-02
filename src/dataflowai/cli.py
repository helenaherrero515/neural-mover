"""Command-line entry point: ``dataflowai run`` and ``dataflowai surface``."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from dataflowai.core.costs import move_or_recompute
from dataflowai.core.specs import MODELS
from dataflowai.experiments.config import ExperimentConfig
from dataflowai.experiments.runner import run_experiment
from dataflowai.simulator.presets import GPU_EFFECTIVE_FLOPS

_CONTEXTS = (4096, 16384, 32768, 131072)
_GBPS = (10, 25, 100, 200, 400)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dataflowai")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run an experiment config")
    run.add_argument("config", help="path to an experiment YAML")
    run.add_argument("--trace-dir", help="write JSONL traces here")

    surface = sub.add_parser("surface", help="analytic move-vs-recompute decision surface")
    surface.add_argument("--model", default="llama-3-8b", choices=sorted(MODELS))
    surface.add_argument("--gpu-load", type=float, default=0.0)
    surface.add_argument("--net-util", type=float, default=0.0)

    args = parser.parse_args(argv)
    if args.command == "run":
        result = run_experiment(ExperimentConfig.from_yaml(args.config), args.trace_dir)
        print(json.dumps(result.to_dict(), indent=2))
    else:
        _print_surface(args.model, args.gpu_load, args.net_util)
    return 0


def _print_surface(model_name: str, gpu_load: float, net_util: float) -> None:
    """Spec section 83, with KV size derived from context instead of swept separately."""
    model = MODELS[model_name]
    print(f"{model_name}  gpu_load={gpu_load:.0%}  net_util={net_util:.0%}")
    print(f"{'context':>8} {'KV':>9} | " + " ".join(f"{g:>7}G" for g in _GBPS))
    for ctx in _CONTEXTS:
        cells = []
        kv_gib = 0.0
        for gbps in _GBPS:
            d = move_or_recompute(
                model,
                ctx,
                gbps * 1e9 / 8,
                GPU_EFFECTIVE_FLOPS,
                network_utilization=net_util,
                gpu_load=gpu_load,
            )
            kv_gib = d.kv_bytes / 2**30
            cells.append(f"{d.choice.value[:4]:>8}")
        print(f"{ctx:>8} {kv_gib:>7.2f}Gi | " + " ".join(cells))


if __name__ == "__main__":
    raise SystemExit(main())
