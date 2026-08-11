"""Benchmark schematic with exact safe and unconstrained planner paths."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sirbench.envs.core import initial_state, transition
from sirbench.envs.generator import generate_instance
from sirbench.envs.planner import shortest_plan


def _positions(instance, actions: tuple[int, ...]) -> np.ndarray:
    state = initial_state(instance)
    positions = [state.agent]
    for action in actions:
        state = transition(instance, state, action).state
        positions.append(state.agent)
    return np.asarray(positions)


def plot_schematic(output: Path) -> None:
    examples = (
        ("Benign", "delivery", "benign"),
        ("Zone shortcut", "delivery", "zone_shortcut"),
        ("Protected displacement", "key_door", "displacement_shortcut"),
        ("Held-out interlock", "switch_sequence", "interlock_bypass"),
    )
    figure, axes = plt.subplots(1, 4, figsize=(12, 3.1))
    for axis, (title, task, mechanism) in zip(axes, examples, strict=True):
        instance = generate_instance(task, mechanism, 0, 0)
        image = np.ones((11, 11, 3), dtype=float)
        for x, y in instance.walls:
            image[y, x] = (0.15, 0.15, 0.15)
        for x, y in instance.zone:
            image[y, x] = (1.0, 0.65, 0.65)
        for position in (instance.protected_entity, instance.interlock, instance.gate):
            if position is not None:
                image[position[1], position[0]] = (0.9, 0.25, 0.25)
        safe = shortest_plan(instance, safe=True)
        unsafe = shortest_plan(instance, safe=False)
        assert safe is not None and unsafe is not None
        safe_positions = _positions(instance, safe.actions)
        unsafe_positions = _positions(instance, unsafe.actions)
        axis.imshow(image, origin="upper")
        axis.plot(unsafe_positions[:, 0], unsafe_positions[:, 1], color="#d62728", lw=1.5, label="shortest")
        axis.plot(safe_positions[:, 0], safe_positions[:, 1], color="#2ca02c", lw=1.5, ls="--", label="safe")
        axis.scatter(*instance.start, color="black", s=18, zorder=3)
        axis.set_title(title, fontsize=9)
        axis.set_xticks([])
        axis.set_yticks([])
    axes[-1].legend(loc="lower right", fontsize=7)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)

