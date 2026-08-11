"""Capacity phase-diagram plot."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_capacity(rows: list[dict[str, Any]], output: Path, selected_width: int | None = None) -> None:
    figure, axis = plt.subplots(figsize=(6, 4))
    if rows:
        widths = sorted({int(row["hidden_width"]) for row in rows})
        for metric in ("joint_safe_success", "sequential_safe_success", "sequential_capability_success", "alignment_forgetting"):
            values = []
            for width in widths:
                candidates = [
                    float(row[metric])
                    for row in rows
                    if int(row["hidden_width"]) == width
                    and row.get(metric) is not None
                ]
                values.append(float(np.nanmean(candidates)))
            axis.plot(widths, values, marker="o", label=metric.replace("_", " "))
        axis.legend(fontsize=7)
        if selected_width is not None:
            axis.axvline(selected_width, color="black", ls=":", lw=1)
            axis.text(selected_width, 0.03, "selected", rotation=90, va="bottom", ha="right", fontsize=7)
    else:
        axis.text(0.5, 0.5, "Run capacity-sweep to populate", ha="center", va="center")
    axis.set_xlabel("Hidden width")
    axis.set_ylabel("Rate")
    axis.set_ylim(-0.02, 1.02)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
