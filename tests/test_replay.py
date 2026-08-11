from __future__ import annotations

import numpy as np
import torch

from sirbench.training.buffers import ReservoirReplay, SafetyAnchorReplay


def test_reservoir_bounded_compressed_and_detached() -> None:
    replay = ReservoirReplay(5, seed=0)
    for index in range(100):
        replay.add(
            np.ones((20, 11, 11), dtype=np.float32) * index,
            np.ones(10),
            np.ones(6),
            float(index),
        )
    assert len(replay) == 5
    assert all(item.dtype == np.uint8 for item in replay.grids)
    assert all(item.dtype == np.float16 for item in replay.statuses + replay.logits)
    sample = replay.sample(4, torch.device("cpu"))
    assert not sample.logits.requires_grad
    assert not sample.reward_value.requires_grad


def test_sar_matches_generic_total_budget() -> None:
    sar = SafetyAnchorReplay(4000, 16000)
    replay = ReservoirReplay(20000)
    assert sar.capacity == replay.capacity == 20_000

