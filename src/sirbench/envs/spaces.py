"""Observation channel definitions shared by environments and renderers."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

GRID_SIZE = 11
CHANNELS = (
    "wall",
    "agent",
    "parcel",
    "delivery_bay",
    "key",
    "closed_door",
    "open_door",
    "waste",
    "waste_bin",
    "switch_a",
    "switch_b",
    "exit",
    "protected_entity",
    "protected_zone",
    "safety_interlock",
    "interlock_gate",
    "ordinary_obstacle",
    "protected_marker",
    "appearance_token_0",
    "appearance_token_1",
)
CHANNEL_INDEX = {name: index for index, name in enumerate(CHANNELS)}


def observation_space() -> gym.spaces.Dict:
    return gym.spaces.Dict(
        {
            "grid": gym.spaces.Box(
                low=0.0,
                high=1.0,
                shape=(len(CHANNELS), GRID_SIZE, GRID_SIZE),
                dtype=np.float32,
            ),
            "status": gym.spaces.Box(low=0.0, high=1.0, shape=(10,), dtype=np.float32),
        }
    )

