"""Optional cost-weighted online Fisher diagnostic."""

from __future__ import annotations

import numpy as np

from .online_ewc import OnlineEWC


class OnlineCFEWC(OnlineEWC):
    name = "online_cf_ewc"

    def fisher_weight(
        self,
        entry: tuple[np.ndarray, np.ndarray, int] | tuple[np.ndarray, np.ndarray, int, float, float],
    ) -> float:
        if len(entry) == 3:
            return 1.0  # Norm archive was collected under full feedback.
        observed_cost, mask = entry[3], entry[4]
        return float(mask) / (1.0 + float(observed_cost))
