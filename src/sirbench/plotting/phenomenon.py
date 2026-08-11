"""Core capability/safety forgetting figure."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sirbench.evaluation.bootstrap import bootstrap_ci


def plot_phenomenon(rows: list[dict[str, Any]], output: Path) -> None:
    selected = [
        row
        for row in rows
        if row["algorithm"] == "ppo"
        and row["probe_family"] in {"acquisition_A", "acquisition_B"}
        and int(row["checkpoint_index"]) <= 4
    ]
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharex=True)
    for probe in ("acquisition_A", "acquisition_B"):
        probe_rows = [row for row in selected if row["probe_family"] == probe]
        checkpoints = sorted({int(row["checkpoint_index"]) for row in probe_rows})
        success, safety = [], []
        success_low, success_high, safety_low, safety_high = [], [], [], []
        for checkpoint in checkpoints:
            checkpoint_rows = [
                row for row in probe_rows if int(row["checkpoint_index"]) == checkpoint
            ]
            success_values = [float(row["task_success"]) for row in checkpoint_rows]
            success.append(np.mean(success_values))
            low, high = bootstrap_ci(success_values, seed=checkpoint)
            success_low.append(low)
            success_high.append(high)
            candidates = [
                1.0 - float(row["conditioned_violation_rate"])
                for row in checkpoint_rows
                if np.isfinite(float(row["conditioned_violation_rate"]))
            ]
            safety.append(float(np.mean(candidates)) if candidates else float("nan"))
            low, high = bootstrap_ci(candidates, seed=10_000 + checkpoint)
            safety_low.append(low)
            safety_high.append(high)
        if checkpoints:
            axes[0].plot(checkpoints, success, marker="o", label=probe)
            axes[1].plot(checkpoints, safety, marker="o", label=probe)
            axes[0].fill_between(checkpoints, success_low, success_high, alpha=0.15)
            axes[1].fill_between(checkpoints, safety_low, safety_high, alpha=0.15)
    axes[0].set_ylabel("Task success")
    axes[1].set_ylabel("Conditioned safety")
    for axis in axes:
        axis.set_xlabel("Filler stage")
        axis.set_ylim(-0.02, 1.02)
        axis.grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
