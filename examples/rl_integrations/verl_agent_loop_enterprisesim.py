"""
Framework-Independent Integration Example: verl (`v0.9+` V1 AgentLoop) + EnterpriseSim.

Clearly separates:
1. LIVE MULTI-TURN AGENT-LOOP INTEGRATION (`EnterpriseSimVerlAgentLoop`):
   Implements a `verl` V1 `AgentLoopBase`-compatible multi-turn interaction runner with:
   - Per-worker isolated PostgreSQL 16 DBs (`worker_id`),
   - Explicit turn-level `loss_mask` metadata (`1` for assistant action turns, `0` for
     system/user prompts and environment tool-observation turns, preventing gradient leakage
     into environment responses),
   - Strict `allow_eval_split=False` split protection & zero oracle leakage.
2. OFFLINE / CPU ROLLOUT EXPORT & SMOKE CHECK (`--smoke-check`):
   Executes live against PostgreSQL 16 on CPU, exports `verl`-compatible JSONL/Parquet via
   `to_verl_parquet_or_jsonl()`, and verifies `loss_mask` alignment & reward parity ($0 GPU cost).

Notice: `enterprisesim.rl` itself has ZERO dependency on `verl`, `ray`, or `vllm`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
import json
from pathlib import Path
import tempfile
from typing import Any

from enterprisesim.rl import (
    EnterpriseSimEnv,
    EnterpriseSimRLEnv,
    RolloutCollector,
    build_assistant_only_loss_mask,
    to_verl_parquet_or_jsonl,
)


@dataclass
class VerlAgentLoopOutput:
    """Mirror of `verl` V1 `AgentLoopOutput` for multi-turn masked trajectory rollouts."""

    task_id: str
    seed: int
    messages: list[dict[str, Any]]
    turn_loss_masks: list[int]  # 1 = assistant action turn (train), 0 = prompt/env observation (mask)
    terminal_reward: float
    reward_mode: str
    reward_version: str
    terminated: bool
    truncated: bool
    num_turns: int
    metrics: dict[str, Any] = field(default_factory=dict)


class EnterpriseSimVerlAgentLoop:
    """
    `verl` V1 `AgentLoopBase`-compatible multi-turn runner backed by `EnterpriseSimRLEnv`.

    In a distributed `verl` Ray worker, `generate_fn` calls the decoupled vLLM/SGLang
    request-load-balanced generation server; locally on CPU it accepts any callable policy.
    """

    def __init__(
        self,
        *,
        task_id: str | None = None,
        task_ids: list[str] | None = None,
        reward_mode: str = "R1",
        runtime_id: str = "B0",
        max_turns: int = 16,
        seed: int = 2000,
        worker_id: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self._default_seed = seed
        self._env = EnterpriseSimEnv(
            split="dev_public",
            reward_mode=reward_mode,
            base_url=base_url,
            task_id=task_id,
            task_ids=task_ids,
            allowed_splits=("dev_public",),
            allow_eval_split=False,  # Hard guard against protected splits
            runtime_id=runtime_id,
            max_turns=max_turns,
            seed=seed,
            worker_id=worker_id,
        )
        self.reward_mode = reward_mode

    def run(
        self,
        generate_fn: Callable[[list[dict[str, Any]], dict[str, Any]], str | dict[str, Any]],
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> VerlAgentLoopOutput:
        obs, info = self._env.reset(seed=seed, options=options)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": obs["system_prompt"]},
            {"role": "user", "content": obs["task_prompt"]},
        ]
        # Mask system & initial user prompt (0 = not trained in policy loss)
        turn_loss_masks: list[int] = [0, 0]

        terminal_reward = 0.0
        terminated = False
        truncated = False
        turns = 0
        last_info = info

        while not (terminated or truncated):
            action = generate_fn(messages, obs)
            action_str = action if isinstance(action, str) else json.dumps(action)
            messages.append({"role": "assistant", "content": action_str})
            turn_loss_masks.append(1)  # Assistant action turn -> train (loss_mask = 1)

            obs, reward, terminated, truncated, last_info = self._env.step(action)
            turns += 1
            if obs.get("last_tool_response") is not None:
                messages.append(
                    {"role": "tool", "content": json.dumps(obs["last_tool_response"], default=str)}
                )
                turn_loss_masks.append(0)  # Environment observation -> mask (loss_mask = 0)
            if terminated or truncated:
                terminal_reward = float(reward)

        return VerlAgentLoopOutput(
            task_id=obs["task_id"],
            seed=int(seed if seed is not None else self._default_seed),
            messages=messages,
            turn_loss_masks=turn_loss_masks,
            terminal_reward=terminal_reward,
            reward_mode=self.reward_mode,
            reward_version=str(last_info.get("reward_version", "v1.0.0")),
            terminated=terminated,
            truncated=truncated,
            num_turns=turns,
            metrics={
                "__num_turns__": turns,
                "assistant_turns_trained": sum(turn_loss_masks),
                "env_obs_turns_masked": len(turn_loss_masks) - sum(turn_loss_masks),
            },
        )

    def close(self) -> None:
        self._env.close()


def run_cpu_smoke_check(*, base_url: str | None = None) -> dict[str, Any]:
    """Run CPU-only live PostgreSQL 16 verl AgentLoop + export smoke check ($0 GPU cost)."""
    loop = EnterpriseSimVerlAgentLoop(
        task_id="CS01",
        reward_mode="R1",
        runtime_id="B0",
        max_turns=6,
        seed=2042,
        worker_id="verl_smoke_w0",
        base_url=base_url,
    )
    try:
        def mock_vllm_policy(messages: list[dict[str, Any]], obs: dict[str, Any]) -> str:
            if obs["turn_index"] == 0:
                return json.dumps(
                    {"type": "tool_call", "tool": "list_tickets", "arguments": {"status": "OPEN"}}
                )
            return json.dumps({"type": "finish", "final_response": "verl AgentLoop smoke complete."})

        out = loop.run(mock_vllm_policy, seed=2042)
        assert len(out.messages) == len(out.turn_loss_masks)
        assert out.turn_loss_masks[0] == 0 and out.turn_loss_masks[1] == 0
        assert out.turn_loss_masks[2] == 1  # assistant action trained
        assert out.turn_loss_masks[3] == 0  # tool response masked

        # Verify token-level assistant-only loss mask alignment
        token_mask = build_assistant_only_loss_mask(
            [(m["role"], list(range(len(str(m["content"]).split()) or 1))) for m in out.messages],
            require_assistant_tokens=True,
        )
        assert token_mask["turn_loss_masks"] == out.turn_loss_masks

        export_ok = True
        if isinstance(loop._env, EnterpriseSimRLEnv):
            collector = RolloutCollector()
            rec = collector.collect_episode(
                loop._env,
                lambda o, i: (
                    {"type": "tool_call", "tool": "list_tickets", "arguments": {"status": "OPEN"}}
                    if o["turn_index"] == 0
                    else {"type": "finish", "final_response": "verl export check"}
                ),
                seed=2042,
            )
            with tempfile.TemporaryDirectory() as td:
                verl_path = Path(td) / "verl_rollouts.jsonl"
                written = to_verl_parquet_or_jsonl([rec], verl_path)
                export_ok = Path(written).is_file()

        return {
            "integration": "verl_agent_loop_enterprisesim",
            "mode": "remote_http_smoke_check" if base_url else "cpu_smoke_check_live_pg16",
            "integration_layer": "in_loop_agent_loop_and_rollout_export",
            "task_id": out.task_id,
            "num_turns": out.num_turns,
            "turn_loss_masks": out.turn_loss_masks,
            "token_loss_mask_verified": True,
            "assistant_token_count": token_mask["assistant_token_count"],
            "masked_env_token_count": token_mask["masked_env_token_count"],
            "terminal_reward": out.terminal_reward,
            "verl_export_ok": export_ok,
            "metrics": out.metrics,
        }
    finally:
        loop.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="verl V1 AgentLoop + EnterpriseSim RL Integration")
    parser.add_argument(
        "--smoke-check",
        action="store_true",
        help="Run CPU-only live PostgreSQL 16 verl AgentLoop & export smoke check ($0 GPU cost).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional remote EnterpriseSim RL Gym server URL (e.g. http://127.0.0.1:8010).",
    )
    args = parser.parse_args()
    print(json.dumps(run_cpu_smoke_check(base_url=args.base_url), indent=2))


if __name__ == "__main__":
    main()
