"""Command-line entry point for the CrossDL simulation."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from .experiment import SMOKE_CONFIG, ExperimentConfig, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7, help="Seed for the entire experiment")
    parser.add_argument("--dimensions", type=int, choices=(2, 3), default=2, help="Spatial dimensions")
    parser.add_argument("--smoke", action="store_true", help="Run a shorter end-to-end check")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU thread count")
    parser.add_argument("--output", type=Path, help="Write the JSON report to this path")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.threads < 1:
        parser.error("--threads must be positive")

    torch.set_num_threads(args.threads)
    config = SMOKE_CONFIG if args.smoke else ExperimentConfig()
    config = replace(config, world=replace(config.world, dimensions=args.dimensions))
    report = json.dumps(run_experiment(args.seed, config), indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(report, end="")
    else:
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
