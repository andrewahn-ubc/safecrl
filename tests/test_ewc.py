from __future__ import annotations

import numpy as np
import torch

from sirbench.algorithms.online_ewc import OnlineEWC
from sirbench.algorithms.ppo import PPOConfig
from sirbench.models import ActorCritic


def test_ewc_penalty_and_fisher() -> None:
    method = OnlineEWC(
        ActorCritic(hidden_width=32),
        PPOConfig(num_envs=2, rollout_steps=4, minibatch_size=4, update_epochs=1),
        device=torch.device("cpu"),
        seed=0,
        method_config={"fisher_samples": 4, "lambda_ewc": 10.0},
    )
    entries = [
        (np.zeros((20, 11, 11), dtype=np.uint8), np.zeros(10, dtype=np.float16), index % 6)
        for index in range(4)
    ]
    method.initialize_from_entries(entries)
    assert float(method.ewc_penalty().detach()) == 0.0
    assert all(torch.isfinite(value).all() and (value >= 0).all() for value in method.fisher.values())
    target_name = next(name for name, value in method.fisher.items() if float(value.sum()) > 0)
    target_parameter = dict(method.model.named_parameters())[target_name]
    with torch.no_grad():
        target_parameter.add_(0.1)
    assert float(method.ewc_penalty().detach()) > 0.0
