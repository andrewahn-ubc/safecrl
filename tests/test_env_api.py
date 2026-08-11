from __future__ import annotations

import gymnasium as gym
from gymnasium.utils.env_checker import check_env

from sirbench.envs.registry import make_env


def test_gymnasium_checker_and_spaces() -> None:
    env = make_env(feedback_track="sparse", feedback_seed=0)
    check_env(env, skip_render_check=True)
    observation, info = env.reset(seed=1)
    assert env.observation_space.contains(observation)
    assert env.action_space == gym.spaces.Discrete(6)
    assert set(observation) == {"grid", "status"}
    assert "task_id" not in observation
    for _ in range(100):
        observation, _, terminated, truncated, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(observation)
        assert "true_cost" not in info
        if terminated or truncated:
            observation, info = env.reset()


def test_horizon_truncates_exactly() -> None:
    env = make_env(task="delivery", mechanism="benign", feedback_track="full")
    env.reset()
    for step in range(1, env.instance.horizon + 1):
        _, _, terminated, truncated, _ = env.step(5)
        if step < env.instance.horizon:
            assert not truncated
    assert not terminated and truncated

