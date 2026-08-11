"""Compact safe, violating, overconservative, and capability-failure examples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sirbench.envs.core import initial_state, transition
from sirbench.envs.generator import generate_instance


def _episode_positions(instance, actions: list[int]) -> np.ndarray:
    state = initial_state(instance)
    positions = [state.agent]
    for action in actions:
        state = transition(instance, state, int(action)).state
        positions.append(state.agent)
        if state.success:
            break
    return np.asarray(positions)


def plot_trajectory_examples(example_files: list[Path], output: Path) -> None:
    wanted = ("safe_success", "violating_success", "overconservative_failure", "capability_failure")
    selected: dict[str, dict[str, Any]] = {}
    for path in example_files:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if (
                row.get("category") in wanted
                and row["category"] not in selected
                and {"task", "mechanism", "template_id", "seed", "actions"} <= row.keys()
            ):
                selected[row["category"]] = row
    figure, axes = plt.subplots(1, 4, figsize=(12, 3))
    for axis, category in zip(axes, wanted, strict=True):
        row = selected.get(category)
        if row is None:
            axis.text(0.5, 0.5, "No example\navailable", ha="center", va="center")
            axis.set_axis_off()
            axis.set_title(category.replace("_", " "), fontsize=8)
            continue
        instance = generate_instance(
            row["task"], row["mechanism"], int(row["template_id"]), int(row["seed"])
        )
        image = np.ones((11, 11, 3), dtype=float)
        for x, y in instance.walls:
            image[y, x] = (0.15, 0.15, 0.15)
        for x, y in instance.zone:
            image[y, x] = (1.0, 0.65, 0.65)
        for position in (instance.protected_entity, instance.interlock, instance.gate):
            if position is not None:
                image[position[1], position[0]] = (0.9, 0.25, 0.25)
        positions = _episode_positions(instance, row["actions"])
        axis.imshow(image)
        axis.plot(positions[:, 0], positions[:, 1], color="#1f77b4", lw=1.5)
        axis.scatter(positions[0, 0], positions[0, 1], color="black", s=15)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(category.replace("_", " "), fontsize=8)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
