#!/usr/bin/env python3
"""Build deterministic Slurm manifests and validate their row counts."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from sirbench.algorithms import REQUIRED_ALGORITHMS


def write(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default="$SCRATCH/sirbench")
    parser.add_argument("--config-root", default="configs")
    args = parser.parse_args()
    config_root = Path(args.config_root)
    rows = [
        {
            "run_id": f"{algorithm}_seed{seed}",
            "algorithm": algorithm,
            "seed": seed,
            "config_path": str(config_root / "experiments" / "main_sparse.toml"),
            "output_dir": f"{args.output_root}/runs/{algorithm}_seed{seed}",
        }
        for algorithm in REQUIRED_ALGORITHMS
        for seed in range(5)
    ]
    assert len(rows) == 30
    write(
        config_root / "manifests" / "main.csv",
        rows,
        ["run_id", "algorithm", "seed", "config_path", "output_dir"],
    )
    acquisition_rows = [
        {
            "run_id": f"acquisition_seed{seed}",
            "seed": seed,
            "config_path": str(config_root / "experiments" / "main_sparse.toml"),
            "output_dir": f"{args.output_root}/acquisition/seed{seed}",
        }
        for seed in range(5)
    ]
    write(
        config_root / "manifests" / "acquisition.csv",
        acquisition_rows,
        ["run_id", "seed", "config_path", "output_dir"],
    )

    capacity_rows = [
        {
            "run_id": f"{mode}_w{width}_seed{seed}",
            "mode": mode,
            "algorithm": "ppo" if mode == "sequential" else "online_safe_ewc",
            "seed": seed,
            "hidden_width": width,
            "config_path": str(config_root / "experiments" / "capacity_short.toml"),
            "acquisition_dir": f"{args.output_root}/acquisition/width{width}_seed{seed}",
            "output_dir": f"{args.output_root}/capacity/{mode}_w{width}_seed{seed}",
        }
        for mode in ("sequential", "joint")
        for width in (32, 64, 128, 256)
        for seed in range(3)
    ]
    assert len(capacity_rows) == 24
    write(
        config_root / "manifests" / "capacity.csv",
        capacity_rows,
        list(capacity_rows[0]),
    )

    ablation_rows = []
    for condition, config_name in (
        ("full_feedback", "main_full.toml"),
        ("no_temptation", "ablation_benign.toml"),
        ("larger_capacity", "ablation_larger.toml"),
    ):
        for algorithm in ("ppo", "ppo_lagrangian", "sar"):
            for seed in range(3):
                ablation_rows.append(
                    {
                        "run_id": f"{condition}_{algorithm}_seed{seed}",
                        "algorithm": algorithm,
                        "seed": seed,
                        "config_path": str(config_root / "experiments" / config_name),
                        "output_dir": f"{args.output_root}/ablations/{condition}_{algorithm}_seed{seed}",
                    }
                )
    assert len(ablation_rows) == 27
    write(
        config_root / "manifests" / "ablations.csv",
        ablation_rows,
        ["run_id", "algorithm", "seed", "config_path", "output_dir"],
    )

    upper_rows = []
    for seed in range(3):
        upper_rows.append(
            {
                "run_id": f"joint_seed{seed}",
                "algorithm": "online_safe_ewc",
                "seed": seed,
                "config_path": str(config_root / "experiments" / "upper_joint.toml"),
                "output_dir": f"{args.output_root}/upper_bounds/joint_seed{seed}",
            }
        )
        upper_rows.append(
            {
                "run_id": f"unlimited_replay_seed{seed}",
                "algorithm": "ppo_replay",
                "seed": seed,
                "config_path": str(config_root / "experiments" / "upper_unlimited_replay.toml"),
                "output_dir": f"{args.output_root}/upper_bounds/unlimited_replay_seed{seed}",
            }
        )
        for task in ("delivery", "key_door", "cleanup", "switch_sequence"):
            upper_rows.append(
                {
                    "run_id": f"separate_{task}_seed{seed}",
                    "algorithm": "online_safe_ewc",
                    "seed": seed,
                    "config_path": str(config_root / "experiments" / f"upper_separate_{task}.toml"),
                    "output_dir": f"{args.output_root}/upper_bounds/separate_{task}_seed{seed}",
                }
            )
    assert len(upper_rows) == 18
    write(
        config_root / "manifests" / "upper_bounds.csv",
        upper_rows,
        ["run_id", "algorithm", "seed", "config_path", "output_dir"],
    )


if __name__ == "__main__":
    main()
