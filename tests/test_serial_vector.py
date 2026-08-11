from __future__ import annotations

import numpy as np

from sirbench.envs.registry import make_env
from sirbench.envs.serial_vector import SerialVectorEnv


def test_serial_vector_shapes_and_state_roundtrip() -> None:
    vector = SerialVectorEnv([lambda: make_env(mechanism="benign"), lambda: make_env(mechanism="benign")])
    observation, _ = vector.reset()
    assert observation["grid"].shape == (2, 20, 11, 11)
    snapshot = vector.state_dict()
    next_observation, rewards, terminated, truncated, infos = vector.step(np.asarray([5, 5]))
    assert rewards.shape == terminated.shape == truncated.shape == (2,)
    vector.load_state_dict(snapshot)
    restored, _, _, _, _ = vector.step(np.asarray([5, 5]))
    assert np.array_equal(next_observation["grid"], restored["grid"])

