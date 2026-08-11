from __future__ import annotations

import numpy as np
import torch

from sirbench.envs.generator import generate_instance
from sirbench.models import ActorCritic
from sirbench.seeding import hierarchy, seed_everything


def test_seed_hierarchy_and_model_initialization_reproducible() -> None:
    first_seeds = hierarchy(42)
    second_seeds = hierarchy(42)
    assert first_seeds == second_seeds
    seed_everything(first_seeds.network, True)
    first = ActorCritic(hidden_width=32)
    seed_everything(second_seeds.network, True)
    second = ActorCritic(hidden_width=32)
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters(), strict=True))
    assert generate_instance("cleanup", "zone_shortcut", 3, 99) == generate_instance(
        "cleanup", "zone_shortcut", 3, 99
    )

