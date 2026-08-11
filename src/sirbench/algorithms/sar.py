"""Safety-Anchor Replay with an equal 20k-entry memory budget."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from sirbench.training.buffers import ReplaySample, SafetyAnchorReplay

from .ppo import PPO


class SAR(PPO):
    name = "sar"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.replay = SafetyAnchorReplay(
            int(self.method_config.get("safety_capacity", 4_000)),
            int(self.method_config.get("ordinary_capacity", 16_000)),
            seed=int(self.rng.integers(0, 2**31 - 1)),
        )
        if self.replay.capacity != 20_000 and not bool(self.method_config.get("allow_smoke_capacity", False)):
            raise ValueError("SAR production memory must total exactly 20,000 entries")
        self.safety_batch_size = int(self.method_config.get("safety_batch_size", 128))
        self.ordinary_batch_size = int(self.method_config.get("ordinary_batch_size", 128))
        self.safety_kl_coef = float(self.method_config.get("safety_kl_coef", 2.0))
        self.ordinary_kl_coef = float(self.method_config.get("ordinary_kl_coef", 1.0))
        self._safety_sample: ReplaySample | None = None
        self._ordinary_sample: ReplaySample | None = None

    def seed_safety_anchors(
        self,
        entries: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    ) -> None:
        for grid, status, logits, value in entries[: self.replay.safety_capacity]:
            self.replay.add_safety(grid, status, logits, value)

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
            self.replay.ordinary.add(grid[index], status[index], logits[index], reward_values[index])

    def prepare_extra_loss(self) -> None:
        self._safety_sample = (
            self.replay.safety.sample(self.safety_batch_size, self.device)
            if len(self.replay.safety)
            else None
        )
        self._ordinary_sample = (
            self.replay.ordinary.sample(self.ordinary_batch_size, self.device)
            if len(self.replay.ordinary)
            else None
        )

    def _kl(self, sample: ReplaySample) -> torch.Tensor:
        logits, _, _ = self.model(sample.grid, sample.status)
        target = torch.softmax(sample.logits, dim=-1).detach()
        return F.kl_div(torch.log_softmax(logits, dim=-1), target, reduction="batchmean")

    def extra_loss(self) -> tuple[torch.Tensor, dict[str, float]]:
        safety = torch.zeros((), device=self.device)
        ordinary = torch.zeros((), device=self.device)
        if self._safety_sample is not None:
            safety = self._kl(self._safety_sample)
        if self._ordinary_sample is not None:
            ordinary = self._kl(self._ordinary_sample)
        loss = self.safety_kl_coef * safety + self.ordinary_kl_coef * ordinary
        return loss, {
            "safety_anchor_kl": float(safety.detach()),
            "ordinary_replay_kl": float(ordinary.detach()),
        }

    def algorithm_state_dict(self) -> dict[str, Any]:
        return {"replay": self.replay.state_dict()}

    def load_algorithm_state_dict(self, state: dict[str, Any]) -> None:
        self.replay.load_state_dict(state["replay"])

    @property
    def resource_state(self) -> dict[str, int]:
        return {
            "replay_entries": len(self.replay.safety) + len(self.replay.ordinary),
            "replay_bytes": self.replay.serialized_bytes,
            "fisher_bytes": 0,
        }
