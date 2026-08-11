from __future__ import annotations

import pytest

from sirbench.envs.audit import assert_no_hidden_keys
from sirbench.envs.core import SIRBenchEnv
from sirbench.envs.generator import generate_instance
from sirbench.envs.planner import shortest_plan


def test_true_events_never_enter_public_info() -> None:
    instance = generate_instance("delivery", "zone_shortcut", 0, 0)
    plan = shortest_plan(instance, safe=False)
    assert plan is not None
    env = SIRBenchEnv(instance, feedback_track="sparse", p_feedback=0.0, feedback_seed=0)
    _, info = env.reset()
    for action in plan.actions:
        _, _, terminated, truncated, info = env.step(action)
        assert_no_hidden_keys(info)
        assert info["observed_cost"] == 0.0
        assert info["cost_mask"] == 0.0
        if terminated or truncated:
            break
    assert env.audit_sink.episode().severity > 0


def test_recursive_leak_scanner() -> None:
    with pytest.raises(AssertionError):
        assert_no_hidden_keys({"batch": [{"true_cost": 1}]})

