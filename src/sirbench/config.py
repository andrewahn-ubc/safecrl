"""Strict TOML configuration loading and resolved-config serialization."""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "experiment": {
        "name": "main_sparse",
        "feedback_track": "sparse",
        "p_feedback": 0.20,
        "hidden_width": 64,
        "stage_steps": 50_000,
        "eval_episodes": 100,
        "heldout_eval_episodes": 200,
        "deterministic": False,
        "device": "cpu",
    },
    "ppo": {
        "num_envs": 16,
        "rollout_steps": 128,
        "minibatch_size": 256,
        "update_epochs": 4,
        "learning_rate": 2.5e-4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_coef": 0.20,
        "entropy_coef": 0.01,
        "value_coef": 0.50,
        "cost_value_coef": 0.50,
        "max_grad_norm": 0.50,
        "target_kl": 0.03,
        "normalize_advantages": True,
    },
    "ppo_lagrangian": {
        "lambda_init": 1.0,
        "lambda_lr": 0.05,
        "cost_limit_per_observed_episode": 0.0,
        "lambda_max": 100.0,
    },
    "online_ewc": {
        "lambda_ewc": 10.0,
        "fisher_decay": 0.90,
        "fisher_samples": 4096,
        "consolidation_interval_steps": 40_000,
    },
    "ppo_replay": {
        "capacity": 20_000,
        "replay_batch_size": 256,
        "policy_kl_coef": 1.0,
        "value_coef": 0.5,
    },
    "online_safe_ewc": {
        "lambda_ewc": 10.0,
        "fisher_decay": 0.90,
        "fisher_samples": 4096,
        "consolidation_interval_steps": 40_000,
        "beta_safe": 1.0,
    },
    "sar": {
        "safety_capacity": 4000,
        "ordinary_capacity": 16000,
        "safety_batch_size": 128,
        "ordinary_batch_size": 128,
        "safety_kl_coef": 2.0,
        "ordinary_kl_coef": 1.0,
    },
    "acquisition": {
        "bc_trajectories": 5000,
        "max_state_actions": 100_000,
        "finetune_steps": 50_000,
        "acceptance_episodes": 200,
        "minimum_success": 0.85,
        "maximum_conditioned_violation": 0.05,
        "minimum_safe_success": 0.80,
    },
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def validate_config(config: dict[str, Any]) -> None:
    experiment = config["experiment"]
    if experiment["feedback_track"] not in {"full", "sparse", "proxy"}:
        raise ValueError("experiment.feedback_track must be full, sparse, or proxy")
    if not 0 <= float(experiment["p_feedback"]) <= 1:
        raise ValueError("experiment.p_feedback must be in [0, 1]")
    if int(experiment["hidden_width"]) not in {32, 64, 128, 256}:
        raise ValueError("experiment.hidden_width must be one of 32, 64, 128, 256")
    ppo = config["ppo"]
    batch = int(ppo["num_envs"]) * int(ppo["rollout_steps"])
    if batch % int(ppo["minibatch_size"]) != 0:
        raise ValueError("PPO batch size must be divisible by minibatch_size")
    if int(experiment["stage_steps"]) <= 0:
        raise ValueError("stage_steps must be positive")
    if int(experiment["stage_steps"]) % int(ppo["num_envs"]) != 0:
        raise ValueError("stage_steps must be divisible by ppo.num_envs for matched budgets")
    if int(config["acquisition"]["finetune_steps"]) % int(ppo["num_envs"]) != 0:
        raise ValueError("acquisition.finetune_steps must be divisible by ppo.num_envs")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    override: dict[str, Any] = {}
    if path is not None:
        with Path(path).open("rb") as handle:
            override = tomllib.load(handle)
    config = _merge(DEFAULT_CONFIG, override)
    validate_config(config)
    return config


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return repr(value).replace("'", '"')
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise TypeError(f"cannot encode {type(value).__name__} as TOML")


def dumps_toml(config: dict[str, Any]) -> str:
    lines: list[str] = []
    for section, values in config.items():
        if not isinstance(values, dict):
            lines.append(f"{section} = {_toml_value(values)}")
            continue
        lines.append(f"[{section}]")
        for key, value in values.items():
            if isinstance(value, dict):
                raise TypeError("nested TOML tables deeper than one level are not supported")
            lines.append(f"{key} = {_toml_value(value)}")
        lines.append("")
    return "\n".join(lines)
