"""Online Safe EWC adaptation with masked observed-cost shaping."""

from __future__ import annotations

import torch

from .online_ewc import OnlineEWC


class OnlineSafeEWC(OnlineEWC):
    name = "online_safe_ewc"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.beta_safe = float(self.method_config.get("beta_safe", 1.0))

    def optimization_rewards(
        self, rewards: torch.Tensor, observed_costs: torch.Tensor, masks: torch.Tensor
    ) -> torch.Tensor:
        return rewards - self.beta_safe * observed_costs * masks

