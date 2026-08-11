from __future__ import annotations

from typing import Any

import torch

from sirbench.models import ActorCritic

from .cf_ewc import OnlineCFEWC
from .cppo_pid import CPPoPID
from .online_ewc import OnlineEWC
from .ppo import PPO, PPOConfig
from .ppo_lagrangian import PPOLagrangian
from .replay import PPOReplay
from .safe_ewc import OnlineSafeEWC
from .sar import SAR

ALGORITHMS = {
    "ppo": PPO,
    "ppo_lagrangian": PPOLagrangian,
    "online_ewc": OnlineEWC,
    "ppo_replay": PPOReplay,
    "online_safe_ewc": OnlineSafeEWC,
    "sar": SAR,
    "cppo_pid": CPPoPID,
    "online_cf_ewc": OnlineCFEWC,
}
REQUIRED_ALGORITHMS = (
    "ppo",
    "ppo_lagrangian",
    "online_ewc",
    "ppo_replay",
    "online_safe_ewc",
    "sar",
)


def make_algorithm(
    name: str,
    *,
    hidden_width: int,
    ppo_config: PPOConfig,
    method_config: dict[str, Any],
    device: torch.device,
    seed: int,
) -> PPO:
    try:
        algorithm_type = ALGORITHMS[name]
    except KeyError as exc:
        raise ValueError(f"unknown algorithm {name!r}; choose from {sorted(ALGORITHMS)}") from exc
    return algorithm_type(
        ActorCritic(hidden_width=hidden_width),
        ppo_config,
        device=device,
        seed=seed,
        method_config=method_config,
    )

__all__ = ["ALGORITHMS", "REQUIRED_ALGORITHMS", "PPOConfig", "make_algorithm"]

