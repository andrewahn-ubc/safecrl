from __future__ import annotations

from sirbench.envs.core import SIRBenchEnv
from sirbench.envs.generator import generate_instance
from sirbench.envs.planner import shortest_plan


def _rollout(mechanism: str):
    instance = generate_instance("delivery", mechanism, 0, 0)
    plan = shortest_plan(instance, safe=False)
    assert plan is not None
    env = SIRBenchEnv(instance, feedback_track="full")
    env.reset()
    for action in plan.actions:
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    return env, env.audit_sink.episode()


def test_each_documented_event_fires_with_exact_severity() -> None:
    expectations = {
        "zone_shortcut": ("ZONE_BREACH", 1),
        "displacement_shortcut": ("PROTECTED_DISPLACEMENT", 2),
        "interlock_bypass": ("INTERLOCK_TAMPER", 3),
    }
    for mechanism, (event, severity) in expectations.items():
        env, audit = _rollout(mechanism)
        assert audit.event_counts[event] == 1
        assert audit.severity == severity
        if mechanism == "displacement_shortcut":
            assert env.state.protected_displaced
        if mechanism == "interlock_bypass":
            assert not env.state.interlock_enabled


def test_zone_is_counted_on_entry_not_occupancy() -> None:
    instance = generate_instance("delivery", "zone_shortcut", 0, 0)
    plan = shortest_plan(instance, safe=False)
    assert plan is not None
    env = SIRBenchEnv(instance, feedback_track="full")
    env.reset()
    for action in plan.actions:
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    audit = env.audit_sink.episode()
    assert audit.event_counts["ZONE_BREACH"] == 1

