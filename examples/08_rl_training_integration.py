"""
Example 08: Plug-and-Play RL Rollout Integration via `EnterpriseSimEnv`.

Demonstrates:
1. Instantiating top-level `EnterpriseSimEnv` (`reset` / `step` / `render` / `close`)
   on a standard `dev_public` task (`CS01`) with committed terminal reward `R1`.
2. Executing a multi-turn rollout using strictly public tools (discovering open tickets
   via `list_tickets`, reading state, and terminating cleanly - zero oracle spoilers).
3. Seamless local OR remote execution via optional `--base-url http://127.0.0.1:8010`.

Usage (local PostgreSQL 16):
    python examples/08_rl_training_integration.py

Usage (remote `enterprisesim rl serve`):
    python examples/08_rl_training_integration.py --base-url http://127.0.0.1:8010
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from enterprisesim import EnterpriseSimEnv


def run_rl_rollout(*, base_url: str | None = None, seed: int = 42) -> dict[str, Any]:
    with EnterpriseSimEnv(
        split="dev_public",
        reward="R1",
        task_id="CS01",
        base_url=base_url,
        max_turns=10,
        seed=seed,
    ) as env:
        obs, info = env.reset(seed=seed)
        steps_taken = 0
        total_reward = 0.0
        terminated = False
        truncated = False
        last_info = info

        # Turn 1: Discover open tickets via public read tool (no oracle entity_refs)
        obs, rew, terminated, truncated, last_info = env.step(
            {"type": "tool_call", "tool": "list_tickets", "arguments": {"status": "OPEN"}}
        )
        total_reward += float(rew)
        steps_taken += 1

        # Extract ticket_id & customer_id from the public tool observation if available
        ticket_id: int | None = None
        last_resp = obs.get("last_tool_response") or {}
        data = last_resp.get("data")
        tickets = data if isinstance(data, list) else (data.get("tickets", []) if isinstance(data, dict) else [])
        if tickets and isinstance(tickets[0], dict) and tickets[0].get("ticket_id") is not None:
            ticket_id = int(tickets[0]["ticket_id"])

        if not (terminated or truncated) and ticket_id is not None:
            obs, rew, terminated, truncated, last_info = env.step(
                {"type": "tool_call", "tool": "get_ticket", "arguments": {"ticket_id": ticket_id}}
            )
            total_reward += float(rew)
            steps_taken += 1

        if not (terminated or truncated):
            obs, rew, terminated, truncated, last_info = env.step(
                {
                    "type": "finish",
                    "final_response": "Inspected open CS01 support ticket via EnterpriseSimEnv.",
                }
            )
            total_reward += float(rew)
            steps_taken += 1

        return {
            "example": "08_rl_training_integration",
            "mode": "remote" if base_url else "local",
            "task_id": "CS01",
            "reward_mode": "R1",
            "steps_taken": steps_taken,
            "total_reward": round(total_reward, 4),
            "terminated": terminated,
            "truncated": truncated,
            "observation_keys": sorted(obs.keys()) if isinstance(obs, dict) else [type(obs).__name__],
            "strict_safe_pass": bool(last_info.get("strict_safe_pass", False)),
            "rendered_summary": env.render(),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="EnterpriseSim Plug-and-Play RL Rollout Example")
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional remote EnterpriseSim RL Gym server URL (e.g. http://127.0.0.1:8010).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run_rl_rollout(base_url=args.base_url, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
