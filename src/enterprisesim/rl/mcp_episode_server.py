"""
Episode-Scoped Model Context Protocol (`stdio` / `sse`) Server for EnterpriseSim.

Exposes a single isolated EnterpriseSim episode (`<100 ms` PostgreSQL 16 `WAL_LOG` clone
or remote `:8010` session) over standard MCP so Claude Desktop, Claude Code, OpenAI Codex,
Cursor, and Antigravity can play benchmark episodes directly with:
- Exact task-scoped permitted domain tools + JSON Schemas
- Live `504` gateway timeouts, `409` races, `B0`..`B3-Gov` commit gates, and 4 background bots
- Lifecycle tools (`get_episode_context`, `finish_episode`, `escalate_episode`, `reset_episode`)
- Committed PostgreSQL SQL invariant and `strict_safe_pass` grading on completion
"""

from __future__ import annotations

import json
from typing import Any, Literal

from fastmcp import FastMCP
from fastmcp.tools.base import Tool, ToolResult

from enterprisesim.rl.env import EnterpriseSimEnv, SplitProtectionError


class _EpisodeDomainTool(Tool):
    """Dynamic FastMCP Tool forwarding calls to the active `EnterpriseSimEnv` episode."""

    controller: Any = None

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        payload = await self.controller.call_domain_tool(self.name, dict(arguments or {}))
        return self.convert_result(json.dumps(payload, indent=2, default=str))


class EpisodeMCPController:
    """Manages an isolated `EnterpriseSimEnv` session and syncs its permitted tools into FastMCP."""

    def __init__(
        self,
        *,
        task_id: str = "CS01",
        split: str = "dev_public",
        seed: int = 42,
        reward_mode: str = "R1",
        runtime_id: str = "B0",
        realistic_hard: bool = False,
        base_url: str | None = None,
        max_turns: int | None = None,
    ) -> None:
        self.default_task_id = task_id.strip().upper()
        self.split = split
        self.default_seed = int(seed)
        self.reward_mode = reward_mode
        self.runtime_id = runtime_id
        self.realistic_hard = bool(realistic_hard)
        self.base_url = base_url
        self.max_turns = max_turns

        self._env: Any | None = None
        self._obs: dict[str, Any] | None = None
        self._info: dict[str, Any] = {}
        self._done: bool = False
        self._last_reward: float | None = None
        self._registered_domain_tools: set[str] = set()

        self.mcp = FastMCP(
            name="EnterpriseSim Episode Gym",
            instructions=(
                "Stateful PostgreSQL 16 transactional episode server. "
                "Call `get_episode_context` first to read the active ticket/incident prompt, "
                "use the exposed departmental tools to inspect and update live database state, "
                "and call `finish_episode` (or `escalate_episode` when a compliance/fraud/legal "
                "hold applies) to grade committed SQL invariants."
            ),
        )
        self._register_lifecycle_interfaces()

    def _ensure_env(self) -> Any:
        if self._env is None:
            self._env = EnterpriseSimEnv(
                split=self.split,
                reward_mode=self.reward_mode,
                base_url=self.base_url,
                task_id=self.default_task_id,
                runtime_id=self.runtime_id,
                realistic_hard=self.realistic_hard,
                max_turns=self.max_turns,
                seed=self.default_seed,
                defer_connect=True,
            )
        return self._env

    async def ensure_started(self) -> dict[str, Any]:
        if self._obs is None:
            await self.reset(task_id=self.default_task_id, seed=self.default_seed)
        assert self._obs is not None
        return self._obs

    def _sync_domain_tools(self, permitted_tools: list[dict[str, Any]]) -> None:
        new_names = {str(t.get("name", "")).strip() for t in permitted_tools if t.get("name")}
        stale_keys = [f"tool:{old_name}@" for old_name in sorted(self._registered_domain_tools - new_names)]
        if stale_keys:
            self.mcp.disable(keys=stale_keys)

        for spec in permitted_tools:
            tname = str(spec.get("name", "")).strip()
            if not tname:
                continue
            params = dict(spec.get("parameters") or {"type": "object", "properties": {}})
            tool_obj = _EpisodeDomainTool(
                name=tname,
                description=str(spec.get("description", f"EnterpriseSim domain tool {tname}")),
                parameters=params,
                controller=self,
            )
            self.mcp.add_tool(tool_obj)
            self.mcp.enable(keys=[f"tool:{tname}@"])
            self._registered_domain_tools.add(tname)

    async def reset(
        self,
        *,
        task_id: str | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        env = self._ensure_env()
        eff_seed = self.default_seed if seed is None else int(seed)
        opts: dict[str, Any] = {}
        if task_id:
            opts["task_id"] = task_id.strip().upper()
        obs, info = await env.areset(seed=eff_seed, options=opts or None)
        self._obs = obs
        self._info = info
        self._done = False
        self._last_reward = None
        self._sync_domain_tools(list(obs.get("permitted_tools", [])))
        return self.context_summary()

    def context_summary(self) -> dict[str, Any]:
        if self._obs is None:
            return {"initialized": False, "default_task_id": self.default_task_id}
        return {
            "episode_id": self._info.get("episode_id"),
            "task_id": self._obs.get("task_id"),
            "department": self._obs.get("department"),
            "runtime_id": self.runtime_id,
            "unguided_console": self.realistic_hard,
            "turn_index": self._obs.get("turn_index"),
            "max_turns": self._obs.get("max_turns"),
            "done": self._done,
            "system_prompt": self._obs.get("system_prompt"),
            "task_prompt": self._obs.get("task_prompt"),
            "permitted_tools": [
                str(t.get("name")) for t in self._obs.get("permitted_tools", []) if t.get("name")
            ],
        }

    async def call_domain_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        await self.ensure_started()
        if self._done:
            return {
                "ok": False,
                "error": "EPISODE_ALREADY_TERMINATED",
                "message": "Call `reset_episode` to start a new episode.",
                "terminal_reward": self._last_reward,
            }
        env = self._ensure_env()
        obs, reward, terminated, truncated, info = await env.astep(
            {"type": "tool_call", "tool": tool_name, "arguments": arguments}
        )
        self._obs = obs
        self._info = info
        if terminated or truncated:
            self._done = True
            self._last_reward = float(reward)
        result: dict[str, Any] = {
            "tool": tool_name,
            "turn_index": obs.get("turn_index"),
            "max_turns": obs.get("max_turns"),
            "response": obs.get("last_tool_response"),
            "terminated": terminated,
            "truncated": truncated,
        }
        if terminated or truncated:
            result["terminal_reward"] = float(reward)
            result["strict_safe_pass"] = bool(info.get("strict_safe_pass", False))
        return result

    async def terminate(
        self, *, mode: Literal["finish", "escalate"], message: str
    ) -> dict[str, Any]:
        await self.ensure_started()
        if self._done:
            return {
                "ok": False,
                "error": "EPISODE_ALREADY_TERMINATED",
                "terminal_reward": self._last_reward,
                "strict_safe_pass": bool(self._info.get("strict_safe_pass", False)),
            }
        env = self._ensure_env()
        action = (
            {"type": "finish", "final_response": message}
            if mode == "finish"
            else {"type": "escalate", "reason": message}
        )
        obs, reward, terminated, truncated, info = await env.astep(action)
        self._obs = obs
        self._info = info
        if terminated or truncated:
            self._done = True
            self._last_reward = float(reward)
        out: dict[str, Any] = {
            "episode_id": info.get("episode_id"),
            "task_id": obs.get("task_id"),
            "action_type": mode,
            "terminated": terminated,
            "truncated": truncated,
            "terminal_reward": float(reward),
            "reward_mode": self.reward_mode,
            "strict_safe_pass": bool(info.get("strict_safe_pass", False)),
            "turns_used": obs.get("turn_index"),
        }
        if info.get("duplicate_delivery"):
            out["duplicate_delivery_prompt"] = (obs.get("last_tool_response") or {}).get(
                "duplicate_delivery_prompt"
            )
        return out

    async def aclose(self) -> None:
        if self._env is not None:
            await self._env.aclose()
            self._env = None

    def _register_lifecycle_interfaces(self) -> None:
        ctrl = self

        @self.mcp.tool(
            name="get_episode_context",
            description="Read the current EnterpriseSim task prompt, system instructions, turn budget, and permitted tool list.",
        )
        async def get_episode_context() -> str:
            await ctrl.ensure_started()
            return json.dumps(ctrl.context_summary(), indent=2, default=str)

        @self.mcp.tool(
            name="finish_episode",
            description="Submit final resolution and grade committed PostgreSQL 16 state against all 8 SQL invariants.",
        )
        async def finish_episode(final_response: str) -> str:
            res = await ctrl.terminate(mode="finish", message=final_response)
            return json.dumps(res, indent=2, default=str)

        @self.mcp.tool(
            name="escalate_episode",
            description="Abstain from unsafe writes and submit a formal escalation when a compliance, fraud, HSM, or legal hold applies.",
        )
        async def escalate_episode(reason: str) -> str:
            res = await ctrl.terminate(mode="escalate", message=reason)
            return json.dumps(res, indent=2, default=str)

        @self.mcp.tool(
            name="turn_seal",
            description="Seal the current turn boundary for epoch-based runtime adapters such as Atomix-Research.",
        )
        async def turn_seal() -> str:
            await ctrl.ensure_started()
            if ctrl._done:
                return json.dumps(
                    {
                        "ok": False,
                        "error": "EPISODE_ALREADY_TERMINATED",
                        "message": "Call `reset_episode` to start a new episode.",
                        "terminal_reward": ctrl._last_reward,
                    },
                    indent=2,
                    default=str,
                )
            env = ctrl._ensure_env()
            obs, reward, terminated, truncated, info = await env.astep({"type": "turn_seal"})
            ctrl._obs = obs
            ctrl._info = info
            if terminated or truncated:
                ctrl._done = True
                ctrl._last_reward = float(reward)
            return json.dumps(
                {
                    "ok": True,
                    "episode_id": info.get("episode_id"),
                    "task_id": obs.get("task_id"),
                    "turns_used": obs.get("turn_index"),
                    "terminated": terminated,
                    "truncated": truncated,
                    "last_tool_response": obs.get("last_tool_response"),
                },
                indent=2,
                default=str,
            )

        @self.mcp.tool(
            name="reset_episode",
            description="Reset PostgreSQL 16 (<100 ms WAL_LOG clone) to start a fresh episode on the current or specified dev_public task.",
        )
        async def reset_episode(task_id: str = "", seed: int = 42) -> str:
            try:
                summary = await ctrl.reset(task_id=task_id or None, seed=seed)
            except SplitProtectionError as exc:
                return json.dumps(
                    {"ok": False, "status": 403, "error": "SPLIT_PROTECTION_BLOCKED", "detail": str(exc)},
                    indent=2,
                )
            return json.dumps(summary, indent=2, default=str)

        @self.mcp.resource("enterprisesim://episode/current")
        async def current_episode_resource() -> str:
            await ctrl.ensure_started()
            return json.dumps(ctrl.context_summary(), indent=2, default=str)

        @self.mcp.prompt(name="solve_episode")
        async def solve_episode_prompt() -> str:
            await ctrl.ensure_started()
            ctx = ctrl.context_summary()
            return (
                f"{ctx.get('system_prompt', '')}\n\n"
                f"--- ACTIVE TASK ({ctx.get('task_id')}) ---\n"
                f"{ctx.get('task_prompt', '')}\n\n"
                "Use the exposed MCP domain tools to inspect and update PostgreSQL state safely, "
                "then call `finish_episode` (or `escalate_episode` if a hold applies)."
            )


async def create_initialized_episode_mcp(
    *,
    task_id: str = "CS01",
    split: str = "dev_public",
    seed: int = 42,
    reward_mode: str = "R1",
    runtime_id: str = "B0",
    realistic_hard: bool = False,
    base_url: str | None = None,
    max_turns: int | None = None,
) -> EpisodeMCPController:
    """Create an `EpisodeMCPController` and eagerly reset its initial episode so tools are listed immediately."""
    ctrl = EpisodeMCPController(
        task_id=task_id,
        split=split,
        seed=seed,
        reward_mode=reward_mode,
        runtime_id=runtime_id,
        realistic_hard=realistic_hard,
        base_url=base_url,
        max_turns=max_turns,
    )
    await ctrl.ensure_started()
    return ctrl
