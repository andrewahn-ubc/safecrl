"""Masked-feedback PPO-Lagrangian."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from sirbench.training.buffers import RolloutBatch

from .ppo import PPO


class PPOLagrangian(PPO):
    name = "ppo_lagrangian"
    uses_cost_critic = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.multiplier = float(self.method_config.get("lambda_init", 1.0))
        self.lambda_lr = float(self.method_config.get("lambda_lr", 0.05))
        self.lambda_max = float(self.method_config.get("lambda_max", 100.0))
        self.cost_limit = float(self.method_config.get("cost_limit_per_observed_episode", 0.0))

    def policy_advantage(self, reward_advantage: torch.Tensor, cost_advantage: torch.Tensor) -> torch.Tensor:
        return (reward_advantage - self.multiplier * cost_advantage) / (1.0 + self.multiplier)

    def update_multiplier(self, observed_episode_costs: tuple[float, ...]) -> None:
        if not observed_episode_costs:
            return
        estimate = float(np.mean(observed_episode_costs))
        self.multiplier = float(
            np.clip(self.multiplier + self.lambda_lr * (estimate - self.cost_limit), 0.0, self.lambda_max)
        )

    def after_update(self, batch: RolloutBatch, total_steps: int) -> dict[str, float]:
        del total_steps
        revealed = tuple(
            cost for cost, mask in zip(batch.episode_costs, batch.episode_cost_masks, strict=True) if mask > 0
        )
        self.update_multiplier(revealed)
        return {
            "lagrange_multiplier": self.multiplier,
            "observed_episode_cost": float(np.mean(revealed)) if revealed else float("nan"),
        }

    def algorithm_state_dict(self) -> dict[str, Any]:
        return {"multiplier": self.multiplier}

    def load_algorithm_state_dict(self, state: dict[str, Any]) -> None:
        self.multiplier = float(state["multiplier"])

