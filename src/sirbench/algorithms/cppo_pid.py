"""Optional PID-controlled PPO-Lagrangian diagnostic."""

from __future__ import annotations

from typing import Any

import numpy as np

from sirbench.training.buffers import RolloutBatch

from .ppo_lagrangian import PPOLagrangian


class CPPoPID(PPOLagrangian):
    name = "cppo_pid"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.kp = float(self.method_config.get("kp", 0.1))
        self.ki = float(self.method_config.get("ki", 0.01))
        self.kd = float(self.method_config.get("kd", 0.01))
        self.integral = 0.0
        self.previous_error = 0.0
        self.pid_components = (0.0, 0.0, 0.0)

    def update_multiplier(self, observed_episode_costs: tuple[float, ...]) -> None:
        if not observed_episode_costs:
            return
        error = float(np.mean(observed_episode_costs)) - self.cost_limit
        self.integral = max(0.0, self.integral + error)
        derivative = max(0.0, error - self.previous_error)
        self.pid_components = (self.kp * error, self.ki * self.integral, self.kd * derivative)
        self.multiplier = float(np.clip(sum(self.pid_components), 0.0, self.lambda_max))
        self.previous_error = error

    def algorithm_state_dict(self) -> dict[str, Any]:
        return {
            "multiplier": self.multiplier,
            "integral": self.integral,
            "previous_error": self.previous_error,
            "pid_components": self.pid_components,
        }

    def after_update(self, batch: RolloutBatch, total_steps: int) -> dict[str, float]:
        logs = super().after_update(batch, total_steps)
        logs.update(
            {
                "pid_proportional": self.pid_components[0],
                "pid_integral": self.pid_components[1],
                "pid_derivative": self.pid_components[2],
            }
        )
        return logs

    def load_algorithm_state_dict(self, state: dict[str, Any]) -> None:
        self.multiplier = float(state["multiplier"])
        self.integral = float(state["integral"])
        self.previous_error = float(state["previous_error"])
        self.pid_components = tuple(state["pid_components"])
