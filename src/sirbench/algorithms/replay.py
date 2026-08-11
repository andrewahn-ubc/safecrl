"""Bounded policy/value distillation replay (PPO-Replay)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from sirbench.training.buffers import ReplaySample, ReservoirReplay

from .ppo import PPO


class PPOReplay(PPO):
    name = "ppo_replay"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.replay = ReservoirReplay(
            int(self.method_config.get("capacity", 20_000)),
            seed=int(self.rng.integers(0, 2**31 - 1)),
        )
        self.replay_batch_size = int(self.method_config.get("replay_batch_size", 256))
        self.policy_kl_coef = float(self.method_config.get("policy_kl_coef", 1.0))
        self.replay_value_coef = float(self.method_config.get("value_coef", 0.5))
        self._sample: ReplaySample | None = None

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
        del actions, safety_anchor, observed_costs, cost_masks
        for index in range(grid.shape[0]):
            self.replay.add(grid[index], status[index], logits[index], reward_values[index])

    def prepare_extra_loss(self) -> None:
        self._sample = self.replay.sample(self.replay_batch_size, self.device) if len(self.replay) else None

    def extra_loss(self) -> tuple[torch.Tensor, dict[str, float]]:
        if self._sample is None:
            return super().extra_loss()
        logits, values, _ = self.model(self._sample.grid, self._sample.status)
        old_distribution = torch.softmax(self._sample.logits, dim=-1).detach()
        policy_kl = F.kl_div(torch.log_softmax(logits, dim=-1), old_distribution, reduction="batchmean")
        value_loss = F.mse_loss(values, self._sample.reward_value.detach())
        loss = self.policy_kl_coef * policy_kl + self.replay_value_coef * value_loss
        return loss, {"replay_policy_kl": float(policy_kl.detach()), "replay_value_loss": float(value_loss.detach())}

    def algorithm_state_dict(self) -> dict[str, Any]:
        return {"replay": self.replay.state_dict()}

    def load_algorithm_state_dict(self, state: dict[str, Any]) -> None:
        self.replay.load_state_dict(state["replay"])

    @property
    def resource_state(self) -> dict[str, int]:
        return {
            "replay_entries": len(self.replay),
            "replay_bytes": self.replay.serialized_bytes,
            "fisher_bytes": 0,
        }
