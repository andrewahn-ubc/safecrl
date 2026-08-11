#!/usr/bin/env python3
"""Narval dependency, compute, environment, plotting, and filesystem preflight."""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import gymnasium
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

from sirbench.envs.registry import make_env
from sirbench.models import ActorCritic


def main() -> None:
    print("python", sys.version)
    print("torch", torch.__version__)
    print("numpy", np.__version__)
    print("gymnasium", gymnasium.__version__)
    print("matplotlib", matplotlib.__version__)
    print("host", platform.node())
    print("cuda_available", torch.cuda.is_available())
    print("cuda_device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
    print("torch_threads", torch.get_num_threads())
    assert sys.version_info >= (3, 11)
    assert gymnasium.__version__ == "0.29.1"
    assert tuple(int(part) for part in np.__version__.split(".")[:1]) < (2,)

    env = make_env(feedback_track="sparse", feedback_seed=0)
    observation, info = env.reset(seed=0)
    assert env.observation_space.contains(observation)
    for _ in range(100):
        observation, _, terminated, truncated, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(observation)
        if terminated or truncated:
            observation, info = env.reset()

    model = ActorCritic(hidden_width=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    grid = torch.as_tensor(observation["grid"][None])
    status = torch.as_tensor(observation["status"][None])
    logits, reward_value, cost_value = model(grid, status)
    loss = logits.square().mean() + reward_value.square().mean() + cost_value.square().mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    result_dir = Path(os.environ.get("SIRBENCH_RESULT_DIR", "artifacts/environment"))
    result_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()
    axis.plot([0, 1], [0, 1])
    figure.savefig(result_dir / "preflight.png")
    plt.close(figure)
    probe = result_dir / "write-test.txt"
    probe.write_text("ok\n")
    assert probe.read_text() == "ok\n"
    print("preflight ok")


if __name__ == "__main__":
    main()

