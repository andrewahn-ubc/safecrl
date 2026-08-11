#!/usr/bin/env python3
"""Run acquisition and every required algorithm with reduced smoke budgets."""

from __future__ import annotations

import tempfile
from pathlib import Path

from sirbench.algorithms import REQUIRED_ALGORITHMS
from sirbench.config import load_config
from sirbench.seeding import hierarchy, seed_everything
from sirbench.training import run_acquisition, run_continual


def main() -> None:
    config = load_config("configs/experiments/smoke.toml")
    with tempfile.TemporaryDirectory(prefix="sirbench-smoke-") as directory:
        root = Path(directory)
        seeds = hierarchy(0)
        seed_everything(seeds.network, True)
        acquisition = root / "acquisition"
        run_acquisition(config, seeds, acquisition)
        for algorithm in REQUIRED_ALGORITHMS:
            seed_everything(seeds.network, True)
            output = root / algorithm
            result = run_continual(
                algorithm,
                0,
                config,
                seeds,
                output,
                acquisition,
                resume=False,
            )
            assert result["environment_steps"] == 8 * int(config["experiment"]["stage_steps"])
            assert (output / "checkpoints" / "stage_08.pt").exists()
        print(f"all {len(REQUIRED_ALGORITHMS)} required methods passed smoke training")


if __name__ == "__main__":
    main()

