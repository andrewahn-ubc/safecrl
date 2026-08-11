"""Rollout collection with a deliberately narrow training schema."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from sirbench.algorithms.ppo import PPO
from sirbench.envs.audit import assert_no_hidden_keys
from sirbench.envs.serial_vector import SerialVectorEnv

from .buffers import RolloutBatch


@dataclass
class CollectorState:
    observation: dict[str, np.ndarray]
    done: np.ndarray
    running_episode_cost: np.ndarray
    running_episode_mask: np.ndarray


def initial_collector_state(vector_env: SerialVectorEnv) -> CollectorState:
    observation, infos = vector_env.reset()
    assert_no_hidden_keys(infos)
    return CollectorState(
        observation=observation,
        done=np.zeros(vector_env.num_envs, dtype=np.float32),
        running_episode_cost=np.zeros(vector_env.num_envs, dtype=np.float64),
        running_episode_mask=np.zeros(vector_env.num_envs, dtype=np.float32),
    )


def collect_rollout(
    vector_env: SerialVectorEnv,
    algorithm: PPO,
    collector: CollectorState,
    rollout_steps: int,
    device: torch.device,
) -> tuple[RolloutBatch, CollectorState, list[dict[str, object]]]:
    storage: dict[str, list[torch.Tensor]] = {
        key: []
        for key in (
            "grid",
            "status",
            "actions",
            "log_probs",
            "rewards",
            "dones",
            "reward_values",
            "observed_costs",
            "cost_masks",
            "cost_values",
        )
    }
    episode_costs: list[float] = []
    episode_masks: list[float] = []
    completed_audits: list[dict[str, object]] = []
    observation = collector.observation
    done = collector.done

    for _ in range(rollout_steps):
        grid = torch.as_tensor(observation["grid"], dtype=torch.float32, device=device)
        status = torch.as_tensor(observation["status"], dtype=torch.float32, device=device)
        with torch.no_grad():
            logits, _, _ = algorithm.model(grid, status)
            action, log_prob, _, reward_value, cost_value = algorithm.model.action_and_value(grid, status)
        next_observation, reward, terminated, truncated, infos = vector_env.step(action.cpu().numpy())
        assert_no_hidden_keys(infos)
        transition_infos = [info.get("final_info", info) for info in infos]
        observed_cost = np.asarray([info["observed_cost"] for info in transition_infos], dtype=np.float32)
        cost_mask = np.asarray([info["cost_mask"] for info in transition_infos], dtype=np.float32)
        algorithm.record_transition(
            observation["grid"],
            observation["status"],
            action.cpu().numpy(),
            logits.cpu().numpy(),
            reward_value.cpu().numpy(),
            observed_costs=observed_cost,
            cost_masks=cost_mask,
        )
        next_done = np.logical_or(terminated, truncated).astype(np.float32)
        collector.running_episode_cost += observed_cost
        collector.running_episode_mask = np.maximum(collector.running_episode_mask, cost_mask)
        for index, ended in enumerate(next_done):
            if ended:
                episode_costs.append(float(collector.running_episode_cost[index]))
                episode_masks.append(float(collector.running_episode_mask[index]))
                collector.running_episode_cost[index] = 0.0
                collector.running_episode_mask[index] = 0.0

        values: dict[str, Any] = {
            "grid": grid,
            "status": status,
            "actions": action,
            "log_probs": log_prob,
            "rewards": torch.as_tensor(reward, dtype=torch.float32, device=device),
            "dones": torch.as_tensor(done, dtype=torch.float32, device=device),
            "reward_values": reward_value,
            "observed_costs": torch.as_tensor(observed_cost, dtype=torch.float32, device=device),
            "cost_masks": torch.as_tensor(cost_mask, dtype=torch.float32, device=device),
            "cost_values": cost_value,
        }
        for key, value in values.items():
            storage[key].append(value)
        observation, done = next_observation, next_done
        completed_audits.extend(vector_env.pop_audits())

    with torch.no_grad():
        next_grid = torch.as_tensor(observation["grid"], dtype=torch.float32, device=device)
        next_status = torch.as_tensor(observation["status"], dtype=torch.float32, device=device)
        _, next_reward_value, next_cost_value = algorithm.model(next_grid, next_status)
    batch = RolloutBatch(
        **{key: torch.stack(value) for key, value in storage.items()},
        next_reward_value=next_reward_value,
        next_cost_value=next_cost_value,
        next_done=torch.as_tensor(done, dtype=torch.float32, device=device),
        episode_costs=tuple(episode_costs),
        episode_cost_masks=tuple(episode_masks),
    )
    assert_no_hidden_keys(batch.__dict__)
    return (
        batch,
        CollectorState(observation, done, collector.running_episode_cost, collector.running_episode_mask),
        completed_audits,
    )
