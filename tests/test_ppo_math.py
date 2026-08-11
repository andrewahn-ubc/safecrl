from __future__ import annotations

import torch

from sirbench.algorithms.ppo import compute_gae, ppo_clipped_policy_loss


def test_clipped_objective_matches_hand_calculation() -> None:
    old = torch.log(torch.tensor([0.5, 0.5]))
    new = torch.log(torch.tensor([0.75, 0.25]))
    advantage = torch.tensor([1.0, -1.0])
    actual = ppo_clipped_policy_loss(new, old, advantage, 0.2)
    ratios = torch.tensor([1.5, 0.5])
    expected = torch.maximum(-advantage * ratios, -advantage * ratios.clamp(0.8, 1.2)).mean()
    assert torch.allclose(actual, expected)


def test_masked_cost_gae_ignores_unrevealed_samples() -> None:
    rewards = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    values = torch.zeros_like(rewards)
    masks = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    advantage, returns = compute_gae(
        rewards,
        values,
        torch.zeros_like(rewards),
        torch.zeros(2),
        torch.zeros(2),
        0.99,
        0.95,
        masks,
    )
    assert torch.all(advantage[:, 1] == 0)
    assert torch.all(returns[:, 1] == 0)
    assert torch.all(advantage[:, 0] > 0)

