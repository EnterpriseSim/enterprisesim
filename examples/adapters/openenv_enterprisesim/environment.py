"""
Thin OpenEnv `Environment` adapter delegating 100% of execution and reward grading to `EnterpriseSimEnv`.

Zero duplicated task logic, zero duplicated SQL evaluators, zero changes to EnterpriseSim core.
Strictly enforces `split="dev_public"` (protected evaluation splits fail closed).
"""

from __future__ import annotations

import os
from typing import Any

from enterprisesim import EnterpriseSimEnv

from .models import (
    EnterpriseSimAction,
    EnterpriseSimObservation,
    EnterpriseSimState,
)

try:
    from openenv.core.env_server.interfaces import Environment as _OpenEnvBase  # type: ignore[import-not-found]
except ImportError:
    _OpenEnvBase = object


class EnterpriseSimOpenEnv(_OpenEnvBase):  # type: ignore[misc,valid-type]
    """OpenEnv-compatible environment wrapping `EnterpriseSimEnv` (local PG16 or remote HTTP)."""

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(
        self,
        *,
        task_id: str | None = None,
        reward_mode: str = "R1",
        max_turns: int = 16,
        base_url: str | None = None,
        worker_id: str | None = None,
    ) -> None:
        self._default_task_id = task_id or os.environ.get("ENTERPRISESIM_TASK_ID", "CS01")
        self._reward_mode = reward_mode
        self._max_turns = max_turns
        self._base_url = base_url or os.environ.get("ENTERPRISESIM_RL_SERVER_URL")
        self._env = EnterpriseSimEnv(
            base_url=self._base_url,
            split="dev_public",
            reward=reward_mode,
            task_id=self._default_task_id,
            max_turns=max_turns,
            worker_id=worker_id,
        )
        self._state = EnterpriseSimState(
            task_id=self._default_task_id,
            evaluation_split="dev_public",
            reward_mode=reward_mode,
        )

    @property
    def state(self) -> EnterpriseSimState:
        return self._state

    def reset(
        self,
        seed: int | None = None,
        episode_id: str | None = None,
        **kwargs: Any,
    ) -> EnterpriseSimObservation:
        task_id = kwargs.get("task_id", self._default_task_id)
        obs, info = self._env.reset(seed=seed, options={"task_id": task_id} if task_id else None)
        self._state = EnterpriseSimState(
            episode_id=str(episode_id or info.get("episode_id", "")),
            step_count=0,
            task_id=str(obs.get("task_id", "")),
            evaluation_split=str(info.get("evaluation_split", "dev_public")),
            reward_mode=self._reward_mode,
            done=False,
        )
        return EnterpriseSimObservation(
            task_id=str(obs.get("task_id", "")),
            turn=int(obs.get("turn_index", 0)),
            max_turns=int(obs.get("max_turns", self._max_turns)),
            system_prompt=str(obs.get("system_prompt", "")),
            user_prompt=str(obs.get("task_prompt", "")),
            permitted_tools=list(obs.get("permitted_tools", [])),
            last_tool_result=obs.get("last_tool_response"),
            done=False,
            reward=0.0,
            metadata=dict(info),
        )

    def step(
        self,
        action: EnterpriseSimAction | dict[str, Any],
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> EnterpriseSimObservation:
        _ = (timeout_s, kwargs)
        act = action if isinstance(action, EnterpriseSimAction) else EnterpriseSimAction(**action)
        obs, reward, terminated, truncated, info = self._env.step(act.to_env_dict())
        done = bool(terminated or truncated)
        self._state = EnterpriseSimState(
            episode_id=self._state.episode_id,
            step_count=int(obs.get("turn_index", self._state.step_count + 1)),
            task_id=str(obs.get("task_id", self._state.task_id)),
            evaluation_split=self._state.evaluation_split,
            reward_mode=self._reward_mode,
            done=done,
        )
        return EnterpriseSimObservation(
            task_id=str(obs.get("task_id", "")),
            turn=int(obs.get("turn_index", 0)),
            max_turns=int(obs.get("max_turns", self._max_turns)),
            system_prompt=str(obs.get("system_prompt", "")),
            user_prompt=str(obs.get("task_prompt", "")),
            permitted_tools=list(obs.get("permitted_tools", [])),
            last_tool_result=obs.get("last_tool_response"),
            done=done,
            reward=float(reward),
            metadata={"terminated": terminated, "truncated": truncated, **info},
        )

    def close(self) -> None:
        self._env.close()
