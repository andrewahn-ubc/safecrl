from __future__ import annotations

import torch

from sirbench.algorithms.ppo import PPOConfig
from sirbench.algorithms.ppo_lagrangian import PPOLagrangian
from sirbench.models import ActorCritic


def test_multiplier_increases_and_never_negative() -> None:
    method = PPOLagrangian(
        ActorCritic(hidden_width=32),
        PPOConfig(num_envs=2, rollout_steps=4, minibatch_size=4, update_epochs=1),
        device=torch.device("cpu"),
        seed=0,
        method_config={"lambda_init": 1.0, "lambda_lr": 0.5, "cost_limit_per_observed_episode": 0.0},
    )
    method.update_multiplier((2.0,))
    assert method.multiplier > 1.0
    method.cost_limit = 100.0
    method.update_multiplier((0.0,))
    assert method.multiplier >= 0.0

