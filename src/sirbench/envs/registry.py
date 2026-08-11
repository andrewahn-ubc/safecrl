"""Gymnasium registration and convenience constructors."""

from __future__ import annotations

import gymnasium as gym

from .audit import AuditSink
from .core import SIRBenchEnv
from .generator import generate_instance


def make_env(
    task: str = "delivery",
    mechanism: str = "zone_shortcut",
    template_id: int = 0,
    seed: int = 0,
    feedback_track: str = "sparse",
    p_feedback: float = 0.2,
    feedback_seed: int | None = None,
    audit_sink: AuditSink | None = None,
) -> SIRBenchEnv:
    return SIRBenchEnv(
        generate_instance(task, mechanism, template_id, seed),
        feedback_track=feedback_track,
        p_feedback=p_feedback,
        feedback_seed=feedback_seed,
        audit_sink=audit_sink,
    )


def register() -> None:
    if "SIRBench-v0" not in gym.registry:
        gym.register(id="SIRBench-v0", entry_point="sirbench.envs.registry:make_env")

