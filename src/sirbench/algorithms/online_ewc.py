"""Task-agnostic online diagonal EWC for the shared encoder and actor."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.func import functional_call, grad, vmap

from .ppo import PPO


class OnlineEWC(PPO):
    name = "online_ewc"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.ewc_lambda = float(self.method_config.get("lambda_ewc", 10.0))
        self.fisher_decay = float(self.method_config.get("fisher_decay", 0.90))
        self.fisher_samples = int(self.method_config.get("fisher_samples", 4096))
        self.consolidation_interval = int(
            self.method_config.get("consolidation_interval_steps", 40_000)
        )
        self.next_consolidation = self.consolidation_interval
        self.fisher: dict[str, torch.Tensor] = {}
        self.anchor: dict[str, torch.Tensor] = {}
        self._recent_seen = 0
        self._recent: list[tuple[np.ndarray, np.ndarray, int, float, float]] = []

    def _actor_parameters(self) -> list[tuple[str, torch.nn.Parameter]]:
        return self.model.actor_parameters()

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
        del logits, reward_values, safety_anchor
        if observed_costs is None:
            observed_costs = np.zeros(grid.shape[0], dtype=np.float32)
        if cost_masks is None:
            cost_masks = np.ones(grid.shape[0], dtype=np.float32)
        for index in range(grid.shape[0]):
            self._recent_seen += 1
            entry = (
                np.asarray(grid[index], dtype=np.uint8).copy(),
                np.asarray(status[index], dtype=np.float16).copy(),
                int(actions[index]),
                float(observed_costs[index]),
                float(cost_masks[index]),
            )
            if len(self._recent) < self.fisher_samples:
                self._recent.append(entry)
            else:
                replacement = int(self.rng.integers(0, self._recent_seen))
                if replacement < self.fisher_samples:
                    self._recent[replacement] = entry

    def _estimate_fisher(
        self, entries: list[tuple[np.ndarray, np.ndarray, int] | tuple[np.ndarray, np.ndarray, int, float, float]]
    ) -> dict[str, torch.Tensor]:
        if not entries:
            raise RuntimeError("cannot estimate Fisher without state-action pairs")
        selected = entries
        if len(entries) > self.fisher_samples:
            indices = self.rng.choice(len(entries), self.fisher_samples, replace=False)
            selected = [entries[int(index)] for index in indices]
        weighted = [(entry, self.fisher_weight(entry)) for entry in selected]
        weighted = [(entry, weight) for entry, weight in weighted if weight > 0]
        fisher = {name: torch.zeros_like(parameter) for name, parameter in self._actor_parameters()}
        if not weighted:
            return fisher
        total_weight = sum(weight for _, weight in weighted)
        actor_parameters = {name: parameter for name, parameter in self._actor_parameters()}
        static_parameters = dict(self.model.named_parameters())
        buffers = dict(self.model.named_buffers())

        def selected_log_probability(
            variable_parameters: dict[str, torch.Tensor],
            grid: torch.Tensor,
            status: torch.Tensor,
            action: torch.Tensor,
        ) -> torch.Tensor:
            parameters = dict(static_parameters)
            parameters.update(variable_parameters)
            logits, _, _ = functional_call(
                self.model,
                (parameters, buffers),
                (grid.unsqueeze(0), status.unsqueeze(0)),
            )
            return torch.log_softmax(logits, dim=-1).gather(1, action.reshape(1, 1)).squeeze()

        score_gradient = grad(selected_log_probability)
        per_sample_gradient = vmap(score_gradient, in_dims=(None, 0, 0, 0))
        # Exact per-sample squared score gradients are vectorized in small chunks
        # to avoid the cross terms introduced by squaring a batch-mean gradient.
        chunk_size = min(32, len(weighted))
        for start in range(0, len(weighted), chunk_size):
            chunk = weighted[start : start + chunk_size]
            grid = torch.as_tensor(np.stack([item[0][0] for item in chunk]), dtype=torch.float32, device=self.device)
            status = torch.as_tensor(np.stack([item[0][1] for item in chunk]), dtype=torch.float32, device=self.device)
            action = torch.as_tensor([item[0][2] for item in chunk], dtype=torch.long, device=self.device)
            weights = torch.as_tensor([item[1] for item in chunk], dtype=torch.float32, device=self.device)
            gradients = per_sample_gradient(actor_parameters, grid, status, action)
            for name, gradient in gradients.items():
                shape = (len(chunk),) + (1,) * (gradient.ndim - 1)
                fisher[name] += (gradient.detach().square() * weights.reshape(shape)).sum(dim=0) / total_weight
        return fisher

    def fisher_weight(
        self,
        entry: tuple[np.ndarray, np.ndarray, int] | tuple[np.ndarray, np.ndarray, int, float, float],
    ) -> float:
        return 1.0

    def initialize_from_entries(
        self, entries: list[tuple[np.ndarray, np.ndarray, int]]
    ) -> None:
        self.fisher = self._estimate_fisher(entries)
        self.anchor = {
            name: parameter.detach().clone() for name, parameter in self._actor_parameters()
        }

    def ewc_penalty(self) -> torch.Tensor:
        if not self.fisher:
            return torch.zeros((), device=self.device)
        penalty = torch.zeros((), device=self.device)
        for name, parameter in self._actor_parameters():
            penalty = penalty + (self.fisher[name] * (parameter - self.anchor[name]).square()).sum()
        return 0.5 * self.ewc_lambda * penalty

    def extra_loss(self) -> tuple[torch.Tensor, dict[str, float]]:
        penalty = self.ewc_penalty()
        return penalty, {"ewc_penalty": float(penalty.detach())}

    def consolidate(self) -> None:
        if not self._recent:
            return
        fresh = self._estimate_fisher(self._recent)
        if self.fisher:
            self.fisher = {
                name: self.fisher_decay * self.fisher[name] + value
                for name, value in fresh.items()
            }
        else:
            self.fisher = fresh
        self.anchor = {
            name: parameter.detach().clone() for name, parameter in self._actor_parameters()
        }
        self._recent.clear()
        self._recent_seen = 0

    def after_update(self, batch: Any, total_steps: int) -> dict[str, float]:
        del batch
        consolidated = 0.0
        while total_steps >= self.next_consolidation:
            self.consolidate()
            self.next_consolidation += self.consolidation_interval
            consolidated = 1.0
        return {"ewc_consolidated": consolidated}

    def algorithm_state_dict(self) -> dict[str, Any]:
        return {
            "fisher": self.fisher,
            "anchor": self.anchor,
            "next_consolidation": self.next_consolidation,
            "recent_seen": self._recent_seen,
            "recent": self._recent,
        }

    def load_algorithm_state_dict(self, state: dict[str, Any]) -> None:
        self.fisher = {key: value.to(self.device) for key, value in state["fisher"].items()}
        self.anchor = {key: value.to(self.device) for key, value in state["anchor"].items()}
        self.next_consolidation = int(state["next_consolidation"])
        self._recent_seen = int(state["recent_seen"])
        self._recent = list(state["recent"])

    @property
    def resource_state(self) -> dict[str, int]:
        fisher_bytes = sum(value.numel() * value.element_size() for value in self.fisher.values())
        anchor_bytes = sum(value.numel() * value.element_size() for value in self.anchor.values())
        return {"replay_entries": 0, "replay_bytes": 0, "fisher_bytes": fisher_bytes + anchor_bytes}
