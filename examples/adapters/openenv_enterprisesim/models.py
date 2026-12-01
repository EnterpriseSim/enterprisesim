"""
OpenEnv-compatible typed Action, Observation, and State contracts for EnterpriseSim.

Subclasses real `openenv.core.env_server.{Action, Observation, State}` when `openenv-core`
is installed; falls back cleanly to standard Pydantic models otherwise so researchers can
run and verify the adapter without extra dependencies.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

try:
    from openenv.core.env_server import (  # type: ignore[import-not-found]
        Action as _OpenEnvAction,
        Observation as _OpenEnvObservation,
        State as _OpenEnvState,
    )

    OPENENV_INSTALLED: bool = True
except ImportError:
    _OpenEnvAction = BaseModel
    _OpenEnvObservation = BaseModel
    _OpenEnvState = BaseModel
    OPENENV_INSTALLED = False


class EnterpriseSimAction(_OpenEnvAction):  # type: ignore[misc,valid-type]
    """Thin typed action contract forwarded verbatim to `EnterpriseSimEnv.step()`."""

    type: Literal["tool_call", "finish", "escalate", "turn_seal"] = "tool_call"
    tool: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    final_response: str | None = None
    reason: str | None = None

    def to_env_dict(self) -> dict[str, Any]:
        if self.type == "tool_call":
            return {"type": "tool_call", "tool": self.tool or "", "arguments": dict(self.arguments)}
        if self.type == "finish":
            return {"type": "finish", "final_response": self.final_response or ""}
        if self.type == "escalate":
            return {"type": "escalate", "reason": self.reason or self.final_response or "Escalated."}
        return {"type": "turn_seal"}


class EnterpriseSimObservation(_OpenEnvObservation):  # type: ignore[misc,valid-type]
    """Thin typed observation contract populated directly from `EnterpriseSimEnv`."""

    task_id: str = ""
    turn: int = 0
    max_turns: int = 16
    system_prompt: str = ""
    user_prompt: str = ""
    permitted_tools: list[dict[str, Any] | str] = Field(default_factory=list)
    last_tool_result: dict[str, Any] | None = None
    done: bool = False
    reward: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class EnterpriseSimState(_OpenEnvState):  # type: ignore[misc,valid-type]
    """Episode tracking metadata exposed via OpenEnv `env.state` / `GET /state`."""

    episode_id: str = ""
    step_count: int = 0
    task_id: str = ""
    evaluation_split: str = "dev_public"
    reward_mode: str = "R1"
    done: bool = False
