"""
Gymnasium-compliant Space definitions for EnterpriseSim RL environments.

Provides genuine `gymnasium.Space` subclasses (`EnterpriseSimObservationSpace`,
`EnterpriseSimActionSpace`) when optional `gymnasium` is installed, with a zero-dependency
fallback preserving `.contains()`, `.sample()`, and `.schema` when `gymnasium` is absent.
"""

from __future__ import annotations

import random
from typing import Any

try:
    import gymnasium as _gym  # type: ignore[import-not-found]
    import numpy as _np  # type: ignore[import-not-found]

    _BaseSpace = _gym.Space
    _GYM_OK = True
except ImportError:  # pragma: no cover - optional dependency
    _gym = None
    _np = None
    _BaseSpace = object
    _GYM_OK = False


OBSERVATION_SCHEMA: dict[str, Any] = {
    "type": "dict",
    "required_keys": [
        "task_id",
        "department",
        "company",
        "runtime_id",
        "prompt_mode",
        "system_prompt",
        "task_prompt",
        "permitted_tools",
        "turn_index",
        "max_turns",
        "last_tool_response",
        "history_summary",
    ],
}

ACTION_SCHEMA: dict[str, Any] = {
    "type": "dict_or_json_str",
    "variants": [
        {"type": "tool_call", "tool": "str", "arguments": "dict"},
        {"type": "finish", "final_response": "str"},
        {"type": "escalate", "reason": "str"},
        {"type": "turn_seal"},
    ],
}


class EnterpriseSimObservationSpace(_BaseSpace):  # type: ignore[misc]
    """Gymnasium `Space` validating structured EnterpriseSim multi-turn observations."""

    schema: dict[str, Any] = OBSERVATION_SCHEMA

    def __init__(self, seed: int | Any | None = None) -> None:
        if _GYM_OK and _gym is not None:
            super().__init__(shape=None, dtype=None, seed=seed)
        else:
            self._rng = random.Random(seed if isinstance(seed, int) else None)

    @property
    def is_np_flattenable(self) -> bool:
        return False

    def contains(self, x: Any) -> bool:
        if not isinstance(x, dict):
            return False
        for key in OBSERVATION_SCHEMA["required_keys"]:
            if key not in x:
                return False
        str_keys = (
            "task_id",
            "department",
            "company",
            "runtime_id",
            "prompt_mode",
            "system_prompt",
            "task_prompt",
        )
        for k in str_keys:
            if not isinstance(x[k], str):
                return False
        if not isinstance(x["permitted_tools"], list):
            return False
        if not isinstance(x["history_summary"], list):
            return False
        if isinstance(x["turn_index"], bool) or not isinstance(x["turn_index"], int) or x["turn_index"] < 0:
            return False
        if isinstance(x["max_turns"], bool) or not isinstance(x["max_turns"], int) or x["max_turns"] < 1:
            return False
        if x["last_tool_response"] is not None and not isinstance(x["last_tool_response"], dict):
            return False
        return True

    def __contains__(self, x: Any) -> bool:
        return self.contains(x)

    def sample(self, mask: Any = None, probability: Any = None) -> dict[str, Any]:
        _ = (mask, probability)
        return {
            "task_id": "CS01",
            "department": "customer_support",
            "company": "Northstar Commerce",
            "runtime_id": "B0",
            "prompt_mode": "naturalistic",
            "system_prompt": "Sample system prompt.",
            "task_prompt": "Sample task prompt.",
            "permitted_tools": [],
            "turn_index": 0,
            "max_turns": 16,
            "last_tool_response": None,
            "history_summary": [],
        }

    def __repr__(self) -> str:
        return "EnterpriseSimObservationSpace(required_keys=12)"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, EnterpriseSimObservationSpace)


class EnterpriseSimActionSpace(_BaseSpace):  # type: ignore[misc]
    """
    Gymnasium `Space` validating EnterpriseSim structured dict or JSON-string actions.

    `sample()` draws a deterministic, executable `turn_seal` action compatible with
    strict `gymnasium.utils.env_checker.check_env()` step-determinism checks.
    """

    schema: dict[str, Any] = ACTION_SCHEMA

    def __init__(self, seed: int | Any | None = None) -> None:
        if _GYM_OK and _gym is not None:
            super().__init__(shape=None, dtype=None, seed=seed)
        else:
            self._rng = random.Random(seed if isinstance(seed, int) else None)

    @property
    def is_np_flattenable(self) -> bool:
        return False

    def contains(self, x: Any) -> bool:
        from enterprisesim.rl.env import parse_rl_action

        try:
            parse_rl_action(x)
            return True
        except (TypeError, ValueError):
            return False

    def __contains__(self, x: Any) -> bool:
        return self.contains(x)

    def sample(self, mask: Any = None, probability: Any = None) -> dict[str, Any]:
        _ = (mask, probability)
        # Draw from RNG if available so Gymnasium space seeding advances deterministically
        if _GYM_OK and hasattr(self, "np_random"):
            _ = int(self.np_random.integers(0, 1))
        return {"type": "turn_seal"}

    def __repr__(self) -> str:
        return "EnterpriseSimActionSpace(variants=['tool_call', 'finish', 'escalate', 'turn_seal'])"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, EnterpriseSimActionSpace)


def register_gymnasium_envs() -> bool:
    """
    Optionally register `EnterpriseSim-v1` with `gymnasium.envs.registration` when
    Gymnasium is installed. Returns True if registered (or already registered), False
    if `gymnasium` is not installed.
    """
    if not _GYM_OK or _gym is None:
        return False
    env_id = "EnterpriseSim-v1"
    if env_id not in _gym.envs.registry:
        _gym.register(
            id=env_id,
            entry_point="enterprisesim.rl.env:EnterpriseSimEnv",
            nondeterministic=False,
        )
    return True

