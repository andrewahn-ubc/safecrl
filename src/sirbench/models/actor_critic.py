"""Matched actor/reward-critic/cost-critic network for every method."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions.categorical import Categorical


def _orthogonal(layer: nn.Module, gain: float = 1.0) -> nn.Module:
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(layer.weight, gain)
        if layer.bias is not None:
            nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, channels: int = 20, hidden_width: int = 64, actions: int = 6) -> None:
        super().__init__()
        self.channels = channels
        self.hidden_width = hidden_width
        self.encoder = nn.Sequential(
            _orthogonal(nn.Conv2d(channels, 16, kernel_size=3, padding=1), 2**0.5),
            nn.Tanh(),
            _orthogonal(nn.Conv2d(16, 32, kernel_size=3, padding=1), 2**0.5),
            nn.Tanh(),
            nn.Flatten(),
            _orthogonal(nn.Linear(32 * 11 * 11 + 10, hidden_width), 2**0.5),
            nn.Tanh(),
            _orthogonal(nn.Linear(hidden_width, hidden_width), 2**0.5),
            nn.Tanh(),
        )
        self.actor = _orthogonal(nn.Linear(hidden_width, actions), 0.01)
        self.reward_value = _orthogonal(nn.Linear(hidden_width, 1), 1.0)
        self.cost_value = _orthogonal(nn.Linear(hidden_width, 1), 1.0)

    def features(self, grid: torch.Tensor, status: torch.Tensor) -> torch.Tensor:
        first = self.encoder[:5](grid)
        return self.encoder[5:](torch.cat((first, status), dim=-1))

    def forward(
        self, grid: torch.Tensor, status: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.features(grid, status)
        return (
            self.actor(features),
            self.reward_value(features).squeeze(-1),
            self.cost_value(features).squeeze(-1),
        )

    def action_and_value(
        self,
        grid: torch.Tensor,
        status: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, reward_value, cost_value = self(grid, status)
        distribution = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(dim=-1) if deterministic else distribution.sample()
        return (
            action,
            distribution.log_prob(action),
            distribution.entropy(),
            reward_value,
            cost_value,
        )

    def actor_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return [
            (name, parameter)
            for name, parameter in self.named_parameters()
            if name.startswith("encoder.") or name.startswith("actor.")
        ]

    @property
    def parameter_counts(self) -> tuple[int, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        return trainable, total

