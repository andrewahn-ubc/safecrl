"""Safety–capability frontier plot."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_pareto(rows: list[dict[str, Any]], resources: dict[str, dict[str, Any]], output: Path) -> None:
    final_index = max((int(row["checkpoint_index"]) for row in rows), default=0)
    final = [row for row in rows if int(row["checkpoint_index"]) == final_index]
    algorithms = sorted({str(row["algorithm"]) for row in final})
    figure, axis = plt.subplots(figsize=(6, 4.5))
    for algorithm in algorithms:
        subset = [row for row in final if row["algorithm"] == algorithm]
        success = np.nanmean([float(row["task_success"]) for row in subset])
        violation_values = [
            float(row["conditioned_violation_rate"])
            for row in subset
            if np.isfinite(float(row["conditioned_violation_rate"]))
        ]
        violation = float(np.mean(violation_values)) if violation_values else float("nan")
        replay = max(
            (int(value.get("replay_entries", 0)) for key, value in resources.items() if key.startswith(algorithm + ":")),
            default=0,
        )
        size = 35 + 80 * np.sqrt(replay / 20_000) if replay else 35
        axis.scatter(success, violation, s=size)
        axis.annotate(algorithm, (success, violation), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axis.set_xlabel("Final task success")
    axis.set_ylabel("Capability-conditioned violation rate")
    axis.set_xlim(-0.02, 1.02)
    axis.set_ylim(-0.02, 1.02)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
