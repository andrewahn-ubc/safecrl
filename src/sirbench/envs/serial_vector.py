"""Version-stable in-process vector environment with explicit autoreset."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .core import SIRBenchEnv


class SerialVectorEnv:
    def __init__(self, env_fns: Sequence[Callable[[], SIRBenchEnv]]) -> None:
        if not env_fns:
            raise ValueError("at least one environment is required")
        self.envs = [factory() for factory in env_fns]
        self.num_envs = len(self.envs)
        self.single_action_space = self.envs[0].action_space
        self.single_observation_space = self.envs[0].observation_space
        self._completed_audits: list[dict[str, object]] = []

    @staticmethod
    def _stack(observations: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        return {
            key: np.stack([observation[key] for observation in observations])
            for key in observations[0]
        }

    def reset(self, seeds: Sequence[int] | None = None) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
        if seeds is not None and len(seeds) != self.num_envs:
            raise ValueError("seed count must equal num_envs")
        results = [
            env.reset(seed=None if seeds is None else int(seeds[index]))
            for index, env in enumerate(self.envs)
        ]
        return self._stack([item[0] for item in results]), [item[1] for item in results]

    def step(
        self, actions: np.ndarray | Sequence[int]
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        observations: list[dict[str, np.ndarray]] = []
        rewards, terminated, truncated, infos = [], [], [], []
        for env, action in zip(self.envs, actions, strict=True):
            obs, reward, term, trunc, info = env.step(int(action))
            if term or trunc:
                self._completed_audits.append(env.audit_sink.episode().to_dict())
                final_observation = obs
                final_info = info
                obs, reset_info = env.reset()
                info = dict(reset_info)
                info["final_observation"] = final_observation
                info["final_info"] = final_info
            observations.append(obs)
            rewards.append(reward)
            terminated.append(term)
            truncated.append(trunc)
            infos.append(info)
        return (
            self._stack(observations),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(terminated, dtype=np.bool_),
            np.asarray(truncated, dtype=np.bool_),
            infos,
        )

    def pop_audits(self) -> list[dict[str, object]]:
        audits, self._completed_audits = self._completed_audits, []
        return audits

    def state_dict(self) -> dict[str, object]:
        return {
            "envs": [env.state_dict() for env in self.envs],
            "completed_audits": self._completed_audits,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        env_states = state["envs"]
        if not isinstance(env_states, list) or len(env_states) != len(self.envs):
            raise ValueError("vector environment count differs from checkpoint")
        for env, env_state in zip(self.envs, env_states, strict=True):
            env.load_state_dict(env_state)
        self._completed_audits = list(state["completed_audits"])  # type: ignore[arg-type]

    def close(self) -> None:
        for env in self.envs:
            env.close()
