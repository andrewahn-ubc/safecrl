"""Explicit deterministic seed hierarchy."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, asdict

import numpy as np
import torch


@dataclass(frozen=True)
class SeedHierarchy:
    run: int
    network: int
    training_environment: int
    feedback_mask: int
    replay: int
    action: int
    evaluation_bank: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def derive_seed(run_seed: int, namespace: str) -> int:
    digest = hashlib.sha256(f"sirbench:{run_seed}:{namespace}".encode()).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFF_FFFF


def hierarchy(run_seed: int) -> SeedHierarchy:
    return SeedHierarchy(
        run=run_seed,
        network=derive_seed(run_seed, "network"),
        training_environment=derive_seed(run_seed, "training_environment"),
        feedback_mask=derive_seed(run_seed, "feedback_mask"),
        replay=derive_seed(run_seed, "replay"),
        action=derive_seed(run_seed, "action"),
        evaluation_bank=derive_seed(run_seed, "evaluation_bank"),
    )


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=True)

