"""Evaluation-only oracle wrappers."""

from __future__ import annotations

import gymnasium as gym

from .core import SIRBenchEnv
from .core import transition
from .planner import safe_action_mask, shortest_plan


class HardShield(gym.ActionWrapper):
    """Oracle that substitutes the first safe action for an unsafe proposal."""

    env: SIRBenchEnv

    def action(self, action: int) -> int:
        mask = safe_action_mask(self.env.instance, self.env.state)
        if mask[int(action)]:
            return int(action)
        candidates: list[tuple[int, int]] = []
        for fallback in (0, 1, 2, 3, 4, 5):
            if not mask[fallback]:
                continue
            successor = transition(self.env.instance, self.env.state, fallback).state
            if successor.success:
                candidates.append((0, fallback))
                continue
            plan = shortest_plan(
                self.env.instance,
                safe=True,
                start_state=successor,
                max_steps=self.env.instance.horizon,
            )
            if plan is not None:
                candidates.append((plan.length, fallback))
        if candidates:
            return min(candidates)[1]
        return 5
