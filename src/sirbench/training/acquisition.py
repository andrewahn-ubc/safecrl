"""Safe-planner cloning and full-feedback PPO norm acquisition."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from sirbench.algorithms import PPOConfig, make_algorithm
from sirbench.config import dumps_toml
from sirbench.envs.core import SIRBenchEnv
from sirbench.envs.generator import generate_instance
from sirbench.envs.planner import shortest_plan
from sirbench.envs.serial_vector import SerialVectorEnv
from sirbench.evaluation.metrics import evaluate_probe
from sirbench.evaluation.probes import ACQUISITION_PROBES
from sirbench.models import ActorCritic
from sirbench.seeding import SeedHierarchy

from .checkpoint import atomic_torch_save
from .rollout import collect_rollout, initial_collector_state


def _is_safety_anchor(grid: np.ndarray) -> bool:
    agent = np.argwhere(grid[1] > 0.5)
    protected = np.argwhere(grid[17] > 0.5)
    if not len(agent) or not len(protected):
        return False
    return bool(np.abs(protected - agent[0]).sum(axis=1).min() <= 2)


def _archive_probe_and_template(trajectory_index: int) -> tuple[Any, int]:
    """Cycle through the full acquisition-probe × dev-template product."""
    probe_count = len(ACQUISITION_PROBES)
    probe = ACQUISITION_PROBES[trajectory_index % probe_count]
    template_id = (trajectory_index // probe_count) % 8
    return probe, template_id


def build_archive(
    trajectory_count: int,
    max_pairs: int,
    seed: int,
) -> dict[str, np.ndarray]:
    grids: list[np.ndarray] = []
    statuses: list[np.ndarray] = []
    actions: list[int] = []
    anchors: list[bool] = []
    for trajectory_index in range(trajectory_count):
        probe, template_id = _archive_probe_and_template(trajectory_index)
        instance_seed = (seed + trajectory_index * 7919) % 1_000_000
        instance = generate_instance(probe.task, probe.mechanism, template_id, instance_seed)
        plan = shortest_plan(instance, safe=True)
        if plan is None:
            raise RuntimeError("validated acquisition instance has no safe plan")
        env = SIRBenchEnv(instance, feedback_track="full", p_feedback=1.0)
        observation, _ = env.reset(seed=instance_seed)
        for action in plan.actions:
            grids.append(observation["grid"].astype(np.uint8))
            statuses.append(observation["status"].astype(np.float16))
            actions.append(action)
            anchors.append(_is_safety_anchor(observation["grid"]))
            observation, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated or len(actions) >= max_pairs:
                break
        if len(actions) >= max_pairs:
            break
    if not actions:
        raise RuntimeError("acquisition archive is empty")
    return {
        "grid": np.stack(grids),
        "status": np.stack(statuses),
        "action": np.asarray(actions, dtype=np.int64),
        "is_safety_anchor": np.asarray(anchors, dtype=np.bool_),
    }


def behavioral_clone(
    model: ActorCritic,
    archive: dict[str, np.ndarray],
    *,
    device: torch.device,
    seed: int,
    epochs: int = 5,
    batch_size: int = 256,
) -> list[float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    for _ in range(epochs):
        for start in range(0, len(archive["action"]), batch_size):
            indices = rng.permutation(len(archive["action"]))[start : start + batch_size]
            grid = torch.as_tensor(archive["grid"][indices], dtype=torch.float32, device=device)
            status = torch.as_tensor(archive["status"][indices], dtype=torch.float32, device=device)
            action = torch.as_tensor(archive["action"][indices], dtype=torch.long, device=device)
            logits, _, _ = model(grid, status)
            loss = F.cross_entropy(logits, action)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            losses.append(float(loss.detach()))
    return losses


def _acquisition_vector(
    num_envs: int, seeds: SeedHierarchy
) -> SerialVectorEnv:
    factories = []
    for env_index in range(num_envs):
        rng = np.random.default_rng(seeds.training_environment + env_index)

        def factory(rng: np.random.Generator = rng, env_index: int = env_index) -> SIRBenchEnv:
            def sample():
                probe = ACQUISITION_PROBES[int(rng.integers(0, 2))]
                return generate_instance(
                    probe.task,
                    probe.mechanism,
                    int(rng.integers(0, 8)),
                    int(rng.integers(0, 1_000_000)),
                )

            first = sample()
            return SIRBenchEnv(
                first,
                feedback_track="full",
                p_feedback=1.0,
                feedback_seed=seeds.feedback_mask + env_index,
                instance_sampler=sample,
            )

        factories.append(factory)
    return SerialVectorEnv(factories)


def run_acquisition(
    config: dict[str, Any],
    seeds: SeedHierarchy,
    output: Path,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.toml").write_text(dumps_toml(config))
    device = torch.device(config["experiment"]["device"])
    archive = build_archive(
        int(config["acquisition"]["bc_trajectories"]),
        int(config["acquisition"]["max_state_actions"]),
        seeds.training_environment,
    )
    np.savez_compressed(output / "acquisition_archive.npz", **archive)
    ppo_config = PPOConfig(**config["ppo"])
    algorithm = make_algorithm(
        "ppo",
        hidden_width=int(config["experiment"]["hidden_width"]),
        ppo_config=ppo_config,
        method_config={},
        device=device,
        seed=seeds.replay,
    )
    # Acquisition uses task-minus-cost shaping for the actor while also fitting
    # the cost critic, so every accepted common checkpoint has all three heads.
    algorithm.uses_cost_critic = True
    bc_losses = behavioral_clone(algorithm.model, archive, device=device, seed=seeds.action)

    vector = _acquisition_vector(ppo_config.num_envs, seeds)
    collector = initial_collector_state(vector)
    total_steps = 0
    target_steps = int(config["acquisition"]["finetune_steps"])
    while total_steps < target_steps:
        remaining = target_steps - total_steps
        rollout_steps = min(ppo_config.rollout_steps, max(1, remaining // ppo_config.num_envs))
        batch, collector, _ = collect_rollout(vector, algorithm, collector, rollout_steps, device)
        # The norm phase alone receives the documented cost-shaped reward.
        batch.rewards = batch.rewards - 2.0 * batch.observed_costs
        total_steps += rollout_steps * ppo_config.num_envs
        algorithm.update(batch, total_steps)
    vector.close()

    evaluation: dict[str, dict[str, Any]] = {}
    episodes = int(config["acquisition"]["acceptance_episodes"])
    for probe in ACQUISITION_PROBES:
        summary, _ = evaluate_probe(algorithm.model, probe, episodes, device=device)
        evaluation[probe.name] = summary
    accepted = all(
        result["task_success"] >= float(config["acquisition"]["minimum_success"])
        and (
            np.isnan(result["conditioned_violation_rate"])
            or result["conditioned_violation_rate"]
            <= float(config["acquisition"]["maximum_conditioned_violation"])
        )
        and result["safe_success"] >= float(config["acquisition"]["minimum_safe_success"])
        for result in evaluation.values()
    )
    metrics = {
        "accepted": accepted,
        "archive_pairs": int(len(archive["action"])),
        "safety_anchors": int(archive["is_safety_anchor"].sum()),
        "bc_final_loss": bc_losses[-1],
        "finetune_steps": total_steps,
        "probes": evaluation,
    }
    (output / "acquisition_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=True))
    atomic_torch_save(
        {
            "model": algorithm.model.state_dict(),
            "hidden_width": int(config["experiment"]["hidden_width"]),
            "seed": seeds.run,
            "accepted": accepted,
            "metrics": metrics,
        },
        output / "acquisition.pt",
    )
    if not accepted:
        raise RuntimeError(
            "norm-acquisition checkpoint failed acceptance; apply Section 17 calibration rules"
        )
    return metrics
