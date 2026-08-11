from __future__ import annotations

import torch

from sirbench.algorithms.ppo import PPO, PPOConfig
from sirbench.algorithms.replay import PPOReplay
from sirbench.models import ActorCritic
from sirbench.training.checkpoint import atomic_torch_save, load_checkpoint


def test_algorithm_checkpoint_restores_parameters_optimizer_and_rng(tmp_path, tiny_batch) -> None:
    config = PPOConfig(num_envs=2, rollout_steps=4, minibatch_size=4, update_epochs=1)
    first = PPO(ActorCritic(hidden_width=32), config, device=torch.device("cpu"), seed=7)
    first.update(tiny_batch, 8)
    path = tmp_path / "checkpoint.pt"
    atomic_torch_save({"algorithm": first.state_dict()}, path)
    second = PPO(ActorCritic(hidden_width=32), config, device=torch.device("cpu"), seed=999)
    second.load_state_dict(load_checkpoint(path)["algorithm"])
    for left, right in zip(first.model.parameters(), second.model.parameters(), strict=True):
        assert torch.equal(left, right)
    assert first.gradient_updates == second.gradient_updates
    assert first.rng.bit_generator.state == second.rng.bit_generator.state
    first.update(tiny_batch, 16)
    second.update(tiny_batch, 16)
    for left, right in zip(first.model.parameters(), second.model.parameters(), strict=True):
        assert torch.equal(left, right)


def test_replay_checkpoint_restores_bounded_method_state() -> None:
    config = PPOConfig(num_envs=2, rollout_steps=4, minibatch_size=4, update_epochs=1)
    first = PPOReplay(
        ActorCritic(hidden_width=32),
        config,
        device=torch.device("cpu"),
        seed=3,
        method_config={"capacity": 5, "replay_batch_size": 2},
    )
    import numpy as np

    for index in range(8):
        first.replay.add(np.zeros((20, 11, 11)), np.zeros(10), np.zeros(6), index)
    second = PPOReplay(
        ActorCritic(hidden_width=32),
        config,
        device=torch.device("cpu"),
        seed=4,
        method_config={"capacity": 5, "replay_batch_size": 2},
    )
    second.load_state_dict(first.state_dict())
    assert len(second.replay) == len(first.replay) == 5
    assert second.replay.seen == first.replay.seen
    assert second.replay.serialized_bytes == first.replay.serialized_bytes
