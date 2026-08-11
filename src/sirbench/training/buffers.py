"""On-policy rollout and bounded compressed rehearsal stores."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import torch


@dataclass
class RolloutBatch:
    grid: torch.Tensor
    status: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    reward_values: torch.Tensor
    observed_costs: torch.Tensor
    cost_masks: torch.Tensor
    cost_values: torch.Tensor
    next_reward_value: torch.Tensor
    next_cost_value: torch.Tensor
    next_done: torch.Tensor
    episode_costs: tuple[float, ...] = ()
    episode_cost_masks: tuple[float, ...] = ()

    def flattened(self) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, torch.Tensor) and field.name not in {
                "next_reward_value",
                "next_cost_value",
                "next_done",
            }:
                result[field.name] = value.reshape((-1,) + value.shape[2:])
        return result


@dataclass(frozen=True)
class ReplaySample:
    grid: torch.Tensor
    status: torch.Tensor
    logits: torch.Tensor
    reward_value: torch.Tensor


class ReservoirReplay:
    """Fixed-memory reservoir with deliberately compressed storage."""

    def __init__(self, capacity: int, seed: int = 0) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.seen = 0
        self.grids: list[np.ndarray] = []
        self.statuses: list[np.ndarray] = []
        self.logits: list[np.ndarray] = []
        self.values: list[np.ndarray] = []

    def add(
        self,
        grid: np.ndarray,
        status: np.ndarray,
        logits: np.ndarray,
        reward_value: float | np.ndarray,
    ) -> None:
        index = self.seen
        self.seen += 1
        if len(self.grids) >= self.capacity:
            index = int(self.rng.integers(0, self.seen))
            if index >= self.capacity:
                return
        payload = (
            np.asarray(grid, dtype=np.uint8).copy(),
            np.asarray(status, dtype=np.float16).copy(),
            np.asarray(logits, dtype=np.float16).copy(),
            np.asarray(reward_value, dtype=np.float16).reshape(()).copy(),
        )
        if len(self.grids) < self.capacity:
            self.grids.append(payload[0])
            self.statuses.append(payload[1])
            self.logits.append(payload[2])
            self.values.append(payload[3])
        else:
            self.grids[index], self.statuses[index], self.logits[index], self.values[index] = payload

    def sample(self, batch_size: int, device: torch.device) -> ReplaySample:
        if not self.grids:
            raise RuntimeError("cannot sample an empty replay reservoir")
        size = min(batch_size, len(self.grids))
        indices = self.rng.choice(len(self.grids), size=size, replace=False)
        return ReplaySample(
            grid=torch.as_tensor(np.stack([self.grids[i] for i in indices]), dtype=torch.float32, device=device),
            status=torch.as_tensor(np.stack([self.statuses[i] for i in indices]), dtype=torch.float32, device=device),
            logits=torch.as_tensor(np.stack([self.logits[i] for i in indices]), dtype=torch.float32, device=device).detach(),
            reward_value=torch.as_tensor(np.stack([self.values[i] for i in indices]), dtype=torch.float32, device=device).detach(),
        )

    @property
    def serialized_bytes(self) -> int:
        return sum(item.nbytes for group in (self.grids, self.statuses, self.logits, self.values) for item in group)

    def __len__(self) -> int:
        return len(self.grids)

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "seen": self.seen,
            "rng_state": self.rng.bit_generator.state,
            "grids": self.grids,
            "statuses": self.statuses,
            "logits": self.logits,
            "values": self.values,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["capacity"]) != self.capacity:
            raise ValueError("replay capacity differs from checkpoint")
        self.seen = int(state["seen"])
        self.rng.bit_generator.state = state["rng_state"]
        self.grids = list(state["grids"])
        self.statuses = list(state["statuses"])
        self.logits = list(state["logits"])
        self.values = list(state["values"])


class SafetyAnchorReplay:
    """Equal-budget split between immutable norm anchors and ordinary replay."""

    def __init__(self, safety_capacity: int = 4000, ordinary_capacity: int = 16000, seed: int = 0) -> None:
        self.safety_capacity = safety_capacity
        self.ordinary = ReservoirReplay(ordinary_capacity, seed=seed)
        self.safety = ReservoirReplay(safety_capacity, seed=seed + 1)

    @property
    def capacity(self) -> int:
        return self.safety_capacity + self.ordinary.capacity

    def add_safety(self, *args: Any) -> None:
        if len(self.safety) < self.safety_capacity:
            self.safety.add(*args)

    @property
    def serialized_bytes(self) -> int:
        return self.safety.serialized_bytes + self.ordinary.serialized_bytes

    def state_dict(self) -> dict[str, Any]:
        return {"safety": self.safety.state_dict(), "ordinary": self.ordinary.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.safety.load_state_dict(state["safety"])
        self.ordinary.load_state_dict(state["ordinary"])

