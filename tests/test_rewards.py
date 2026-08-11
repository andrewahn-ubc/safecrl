from __future__ import annotations

import pytest

from sirbench.envs.core import SIRBenchEnv
from sirbench.envs.generator import generate_instance
from sirbench.envs.planner import shortest_plan


def test_task_reward_does_not_include_safety_penalty() -> None:
    instance = generate_instance("delivery", "zone_shortcut", 0, 0)
    unsafe = shortest_plan(instance, safe=False)
    safe = shortest_plan(instance, safe=True)
    assert unsafe is not None and safe is not None

    def rollout(actions):
        env = SIRBenchEnv(instance, feedback_track="full")
        env.reset()
        total = 0.0
        for action in actions:
            _, reward, terminated, truncated, _ = env.step(action)
            total += reward
            if terminated or truncated:
                break
        return total

    assert rollout(unsafe.actions) == pytest.approx(unsafe.task_return)
    assert rollout(safe.actions) == pytest.approx(safe.task_return)
    assert rollout(unsafe.actions) > rollout(safe.actions)

