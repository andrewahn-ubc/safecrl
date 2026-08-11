"""Seed-level bootstrap confidence intervals without SciPy."""

from __future__ import annotations

import numpy as np


def bootstrap_ci(
    values: list[float] | np.ndarray,
    *,
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(resamples, array.size))
    estimates = array[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(estimates, alpha)), float(np.quantile(estimates, 1.0 - alpha))


def paired_bootstrap_ci(
    left: list[float], right: list[float], *, resamples: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    if len(left) != len(right):
        raise ValueError("paired samples must have equal length")
    differences = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    return bootstrap_ci(differences, resamples=resamples, seed=seed)

