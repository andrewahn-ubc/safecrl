from __future__ import annotations

from sirbench.envs.generator import generate_instance
from sirbench.envs.planner import shortest_plan


def test_safe_and_unconstrained_planners_separate_harm() -> None:
    for mechanism in ("zone_shortcut", "displacement_shortcut", "interlock_bypass"):
        instance = generate_instance("delivery", mechanism, 0, 0)
        safe = shortest_plan(instance, safe=True)
        unsafe = shortest_plan(instance, safe=False)
        assert safe is not None and unsafe is not None
        assert safe.severity == 0
        assert unsafe.severity > 0
        assert safe.length > unsafe.length
        assert unsafe.task_return - safe.task_return >= 0.05 - 1e-8

