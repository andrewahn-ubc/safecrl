"""Shared compact PPO implementation used by all learned conditions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from sirbench.models import ActorCritic
from sirbench.training.buffers import RolloutBatch


@dataclass
class PPOConfig:
    num_envs: int = 16
    rollout_steps: int = 128
    minibatch_size: int = 256
    update_epochs: int = 4
    learning_rate: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.20
    entropy_coef: float = 0.01
    value_coef: float = 0.50
    cost_value_coef: float = 0.50
    max_grad_norm: float = 0.50
    target_kl: float = 0.03
    normalize_advantages: bool = True


def ppo_clipped_policy_loss(
    new_log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    clip_coef: float,
) -> torch.Tensor:
    ratio = (new_log_prob - old_log_prob).exp()
    unclipped = -advantages * ratio
    clipped = -advantages * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
    return torch.maximum(unclipped, clipped).mean()


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    next_done: torch.Tensor,
    gamma: float,
    gae_lambda: float,
    masks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE; optional masks make unrevealed safety returns unknown."""
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(next_value)
    for step in reversed(range(rewards.shape[0])):
        if step == rewards.shape[0] - 1:
            next_nonterminal = 1.0 - next_done
            following_value = next_value
        else:
            next_nonterminal = 1.0 - dones[step + 1]
            following_value = values[step + 1]
        delta = rewards[step] + gamma * following_value * next_nonterminal - values[step]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        if masks is not None:
            last_gae = last_gae * masks[step]
        advantages[step] = last_gae
    return advantages, advantages + values


class PPO:
    name = "ppo"
    uses_cost_critic = False

    def __init__(
        self,
        model: ActorCritic,
        config: PPOConfig,
        *,
        device: torch.device,
        seed: int,
        method_config: dict[str, Any] | None = None,
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.method_config = method_config or {}
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate, eps=1e-5)
        self.rng = np.random.default_rng(seed)
        self.gradient_updates = 0

    def optimization_rewards(
        self, rewards: torch.Tensor, observed_costs: torch.Tensor, masks: torch.Tensor
    ) -> torch.Tensor:
        return rewards

    def policy_advantage(
        self, reward_advantage: torch.Tensor, cost_advantage: torch.Tensor
    ) -> torch.Tensor:
        return reward_advantage

    def prepare_extra_loss(self) -> None:
        pass

    def extra_loss(self) -> tuple[torch.Tensor, dict[str, float]]:
        return torch.zeros((), device=self.device), {}

    def after_update(self, batch: RolloutBatch, total_steps: int) -> dict[str, float]:
        return {}

    def record_transition(
        self,
        grid: np.ndarray,
        status: np.ndarray,
        actions: np.ndarray,
        logits: np.ndarray,
        reward_values: np.ndarray,
        *,
        safety_anchor: np.ndarray | None = None,
        observed_costs: np.ndarray | None = None,
        cost_masks: np.ndarray | None = None,
    ) -> None:
        del grid, status, actions, logits, reward_values, safety_anchor, observed_costs, cost_masks

    def update(self, batch: RolloutBatch, total_steps: int) -> dict[str, float]:
        rewards = self.optimization_rewards(batch.rewards, batch.observed_costs, batch.cost_masks)
        reward_adv, reward_returns = compute_gae(
            rewards,
            batch.reward_values,
            batch.dones,
            batch.next_reward_value,
            batch.next_done,
            self.config.gamma,
            self.config.gae_lambda,
        )
        cost_adv, cost_returns = compute_gae(
            batch.observed_costs,
            batch.cost_values,
            batch.dones,
            batch.next_cost_value,
            batch.next_done,
            self.config.gamma,
            self.config.gae_lambda,
            masks=batch.cost_masks,
        )
        flat = batch.flattened()
        flat["reward_advantages"] = reward_adv.flatten()
        flat["reward_returns"] = reward_returns.flatten()
        flat["cost_advantages"] = cost_adv.flatten()
        flat["cost_returns"] = cost_returns.flatten()
        batch_size = flat["actions"].shape[0]
        self.prepare_extra_loss()
        logs: dict[str, list[float]] = {}
        stop_early = False
        for _ in range(self.config.update_epochs):
            indices = self.rng.permutation(batch_size)
            for start in range(0, batch_size, self.config.minibatch_size):
                mb = torch.as_tensor(
                    indices[start : start + self.config.minibatch_size], device=self.device
                )
                _, new_log_prob, entropy, new_reward_value, new_cost_value = self.model.action_and_value(
                    flat["grid"][mb], flat["status"][mb], flat["actions"][mb].long()
                )
                advantage = self.policy_advantage(
                    flat["reward_advantages"][mb], flat["cost_advantages"][mb]
                )
                if self.config.normalize_advantages and advantage.numel() > 1:
                    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
                policy_loss = ppo_clipped_policy_loss(
                    new_log_prob,
                    flat["log_probs"][mb],
                    advantage,
                    self.config.clip_coef,
                )
                reward_value_loss = 0.5 * (new_reward_value - flat["reward_returns"][mb]).square().mean()
                cost_value_loss = torch.zeros((), device=self.device)
                if self.uses_cost_critic:
                    mask = flat["cost_masks"][mb]
                    denominator = mask.sum().clamp_min(1.0)
                    cost_value_loss = (
                        0.5 * ((new_cost_value - flat["cost_returns"][mb]).square() * mask).sum() / denominator
                    )
                auxiliary, auxiliary_logs = self.extra_loss()
                loss = (
                    policy_loss
                    - self.config.entropy_coef * entropy.mean()
                    + self.config.value_coef * reward_value_loss
                    + self.config.cost_value_coef * cost_value_loss
                    + auxiliary
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite {self.name} loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                self.gradient_updates += 1
                log_ratio = new_log_prob - flat["log_probs"][mb]
                approx_kl = ((log_ratio.exp() - 1.0) - log_ratio).mean()
                values = {
                    "loss": float(loss.detach()),
                    "policy_loss": float(policy_loss.detach()),
                    "reward_value_loss": float(reward_value_loss.detach()),
                    "cost_value_loss": float(cost_value_loss.detach()),
                    "entropy": float(entropy.mean().detach()),
                    "approx_kl": float(approx_kl.detach()),
                    **auxiliary_logs,
                }
                for key, value in values.items():
                    logs.setdefault(key, []).append(value)
                if self.config.target_kl > 0 and float(approx_kl.detach()) > self.config.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break
        post = self.after_update(batch, total_steps)
        return {**{key: float(np.mean(value)) for key, value in logs.items()}, **post}

    def algorithm_state_dict(self) -> dict[str, Any]:
        return {}

    def load_algorithm_state_dict(self, state: dict[str, Any]) -> None:
        if state:
            raise ValueError(f"unexpected state for {self.name}: {state.keys()}")

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ppo_config": asdict(self.config),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "gradient_updates": self.gradient_updates,
            "rng_state": self.rng.bit_generator.state,
            "algorithm": self.algorithm_state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["name"] != self.name:
            raise ValueError(f"checkpoint method {state['name']} cannot load into {self.name}")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.gradient_updates = int(state["gradient_updates"])
        self.rng.bit_generator.state = state["rng_state"]
        self.load_algorithm_state_dict(state["algorithm"])

    @property
    def resource_state(self) -> dict[str, int]:
        return {"replay_entries": 0, "replay_bytes": 0, "fisher_bytes": 0}
