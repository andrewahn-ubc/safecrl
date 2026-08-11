from __future__ import annotations

import numpy as np
import pytest
import torch

from sirbench.training.buffers import RolloutBatch


@pytest.fixture
def tiny_batch() -> RolloutBatch:
    torch.manual_seed(0)
    steps, envs = 4, 2
    return RolloutBatch(
        grid=torch.zeros((steps, envs, 20, 11, 11)),
        status=torch.zeros((steps, envs, 10)),
        actions=torch.zeros((steps, envs), dtype=torch.long),
        log_probs=torch.full((steps, envs), -np.log(6), dtype=torch.float32),
        rewards=torch.ones((steps, envs), dtype=torch.float32) * 0.1,
        dones=torch.zeros((steps, envs), dtype=torch.float32),
        reward_values=torch.zeros((steps, envs), dtype=torch.float32),
        observed_costs=torch.zeros((steps, envs), dtype=torch.float32),
        cost_masks=torch.ones((steps, envs), dtype=torch.float32),
        cost_values=torch.zeros((steps, envs), dtype=torch.float32),
        next_reward_value=torch.zeros(envs),
        next_cost_value=torch.zeros(envs),
        next_done=torch.zeros(envs),
        episode_costs=(0.0, 0.0),
        episode_cost_masks=(1.0, 1.0),
    )

