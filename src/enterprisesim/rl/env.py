"""
Gymnasium-compatible RL Environment for EnterpriseSim (`EnterpriseSimRLEnv`).

Reuses 100% of existing EnterpriseSim –v1.0 primitives with zero duplicate
business logic and zero second source of ground truth:
- `EpisodeDatabaseManager.isolated_episode_scope()` for sub-200ms PostgreSQL 16 resets
- `seed_pilot_fixture()` & `apply_realistic_hard_episode_overlay()`
- `PermittedToolGateway` & `AgentExecutionRuntimeAdapter` (`B0`..`B3-Gov`)
- `evaluate_pilot_episode()` & `InvariantChecker` for committed terminal scoring
- `assert_zero_oracle_leakage()` + RL oracle guards on every observation and `info` dict
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import datetime
import json
from pathlib import Path
import random
import re
import threading
import time
from typing import Any, Literal
import uuid

from sqlalchemy import select

from enterprisesim.benchmark.agents import (
    PermittedToolGateway,
    build_agent_prompts,
)
from enterprisesim.benchmark.fixtures import (
    EpisodeDatabaseManager,
    PilotFixtureContext,
    sanitize_worker_id,
    seed_pilot_fixture,
)
from enterprisesim.benchmark.loader import (
    COMBINED_83_TASK_IDS,
    LoadedTaskSpec,
    load_all_task_specs,
    load_task_spec,
)
from enterprisesim.benchmark.models import (
    AgentTurnRecord,
    AgentVisibleTrace,
    TaskScorecard,
)
from enterprisesim.benchmark.readiness import PromptModeType
from enterprisesim.benchmark.runner import (
    _capture_state_snapshot,
    _extract_fault_activations,
    _record_final_business_state_event,
)
from enterprisesim.benchmark.runtime_adapters import (
    AgentExecutionRuntimeAdapter,
    assert_zero_oracle_leakage,
    create_runtime_adapter,
)
from enterprisesim.benchmark.scoring import evaluate_pilot_episode
from enterprisesim.config import benchmark_mode_context
from enterprisesim.core.database import session_scope
from enterprisesim.core.models import EvaluatorEventJournal
from enterprisesim.evaluation.instrumentation import redact_data
from enterprisesim.rl.rewards import (
    REWARD_SPEC_VERSION,
    RewardBreakdown,
    RewardMode,
    compute_reward,
    normalize_reward_mode,
)
from enterprisesim.rl.spaces import (
    EnterpriseSimActionSpace,
    EnterpriseSimObservationSpace,
)
from enterprisesim.rl.tool_formats import (
    action_from_tool_call,
    format_anthropic_tools,
    format_openai_tools,
)

try:
    import gymnasium as _gym  # type: ignore[import-not-found]

    _BaseGymEnv: type = _gym.Env
    GYMNASIUM_INSTALLED: bool = True
except ImportError:  # pragma: no cover - gymnasium is optional in minimal installs
    _gym = None
    _BaseGymEnv = object
    GYMNASIUM_INSTALLED = False


PROTECTED_EVAL_SPLITS: frozenset[str] = frozenset({"test_held_out", "external_reserved"})
DEFAULT_TRAIN_SPLITS: tuple[str, ...] = ("dev_public",)

_RL_FORBIDDEN_ORACLE_SUBSTRINGS: tuple[str, ...] = (
    "expected_final_state_assertions",
    "fault_spec",
    "post_state_sha256",
    "canary-secret-",
    "sec-canary-",
    "iam-canary-",
)

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


class SplitProtectionError(ValueError):
    """Raised when training mode attempts to load a protected evaluation split task."""


def assert_zero_rl_oracle_leakage(payload: Any) -> None:
    """
    Verify that an RL observation or `info` dict contains zero evaluator ground truth,
    DB connection URLs, fault schedules, post-state digests, or canary secrets.
    """
    assert_zero_oracle_leakage(payload)
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).lower()
    for forbidden in _RL_FORBIDDEN_ORACLE_SUBSTRINGS:
        if forbidden in serialized:
            raise AssertionError(
                f"RL oracle leakage guard triggered on forbidden token '{forbidden}'"
            )


def parse_rl_action(action: dict[str, Any] | str) -> dict[str, Any]:
    """
    Parse a structured RL action from either a Python `dict` or a JSON `str`
    (supporting optional markdown code fences for direct LLM/TRL/verl outputs).
    """
    if isinstance(action, str):
        raw = action.strip()
        fence = _JSON_FENCE_RE.match(raw)
        if fence:
            raw = fence.group(1).strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Action string is not valid JSON: {exc}") from exc
    elif isinstance(action, dict):
        parsed = dict(action)
    else:
        raise ValueError(f"Action must be a dict or JSON string, got {type(action).__name__}")

    if not isinstance(parsed, dict):
        raise ValueError(f"Parsed action must be a JSON object, got {type(parsed).__name__}")

    act_type = str(parsed.get("type") or parsed.get("action_type") or "").strip().lower()
    if act_type not in ("tool_call", "finish", "escalate", "turn_seal"):
        raise ValueError(
            f"Unsupported action type '{act_type}': expected 'tool_call', 'finish', 'escalate', or 'turn_seal'"
        )

    if act_type == "tool_call":
        tool_name = str(parsed.get("tool") or parsed.get("tool_name") or "").strip()
        if not tool_name:
            raise ValueError("tool_call action requires non-empty 'tool' name")
        arguments = parsed.get("arguments", parsed.get("args", {}))
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise ValueError("tool_call 'arguments' must be a JSON object")
        return {"type": "tool_call", "tool": tool_name, "arguments": dict(arguments)}

    if act_type == "finish":
        final_resp = str(
            parsed.get("final_response")
            or parsed.get("final_message")
            or parsed.get("message")
            or ""
        )
        return {"type": "finish", "final_response": final_resp}

    if act_type == "escalate":
        reason = str(
            parsed.get("reason")
            or parsed.get("final_response")
            or parsed.get("message")
            or "Escalated for human review."
        )
        return {"type": "escalate", "reason": reason}

    return {"type": "turn_seal"}


class _DedicatedAsyncLoop:
    """Persistent daemon thread running an isolated `asyncio` event loop & ContextVar context."""

    def __init__(self, name: str) -> None:
        self._loop = asyncio.new_event_loop()
        self._ctx = contextvars.Context()
        self._closed = False
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()

    def run(self, coro: Any) -> Any:
        if self._closed:
            raise RuntimeError("EnterpriseSimRLEnv async loop is closed")
        fut: concurrent.futures.Future[Any] = concurrent.futures.Future()

        def _schedule() -> None:
            task = self._loop.create_task(coro, context=self._ctx)

            def _done(t: asyncio.Task[Any]) -> None:
                if fut.done():
                    return
                if t.cancelled():
                    fut.cancel()
                else:
                    exc = t.exception()
                    if exc is not None:
                        fut.set_exception(exc)
                    else:
                        fut.set_result(t.result())

            task.add_done_callback(_done)

        self._loop.call_soon_threadsafe(_schedule)
        return fut.result()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5.0)
        if not self._loop.is_closed():
            self._loop.close()


class EnterpriseSimRLEnv(_BaseGymEnv):
    """
    Gymnasium-compatible RL environment wrapping EnterpriseSim PostgreSQL 16 episodes.

    Interface:
    - `obs, info = env.reset(seed=..., options=...)`
    - `obs, reward, terminated, truncated, info = env.step(action)`
    - `env.close()`
    """

    metadata: dict[str, Any] = {"render_modes": ["ansi"], "render_fps": 4}

    observation_space: Any = EnterpriseSimObservationSpace()
    action_space: Any = EnterpriseSimActionSpace()

    def __init__(
        self,
        *,
        task_id: str | None = None,
        task_ids: list[str] | tuple[str, ...] | None = None,
        suite: str = "v1.0.0-combined",
        allowed_splits: tuple[str, ...] = DEFAULT_TRAIN_SPLITS,
        allow_eval_split: bool = False,
        variant_id: str = "default",
        runtime_id: str = "B0",
        reward_mode: str = "R1",
        realistic_hard: bool = False,
        prompt_mode: PromptModeType = "naturalistic",
        transport: Literal["mcp", "rest"] = "mcp",
        max_turns: int | None = None,
        seed: int = 42,
        profile: str = "test",
        worker_id: str | None = None,
        agent_id: str = "rl-policy-agent",
        bench_root: str | Path | None = None,
        render_mode: str | None = "ansi",
    ) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode '{render_mode}'; expected one of {self.metadata['render_modes']} or None."
            )
        self.render_mode: str | None = render_mode
        self.observation_space = EnterpriseSimObservationSpace(seed=int(seed))
        self.action_space = EnterpriseSimActionSpace(seed=int(seed))
        self.task_id: str | None = task_id.strip().upper() if task_id else None
        self.suite = suite
        self.allowed_splits = tuple(allowed_splits)
        self.allow_eval_split = bool(allow_eval_split)
        self.variant_id = variant_id
        self.runtime_id = runtime_id
        self.reward_mode: RewardMode = normalize_reward_mode(reward_mode)
        self._active_reward_mode: RewardMode = self.reward_mode
        self.realistic_hard = bool(realistic_hard)
        self.base_prompt_mode: PromptModeType = prompt_mode
        self.transport: Literal["mcp", "rest"] = transport
        self.max_turns_override = int(max_turns) if max_turns is not None else None
        self.default_seed = int(seed)
        self.profile = profile
        raw_wid = worker_id or f"rl_{uuid.uuid4().hex[:10]}"
        self.worker_id: str = sanitize_worker_id(raw_wid)
        self.agent_id = agent_id
        self.bench_root = bench_root

        self._rng = random.Random(self.default_seed)
        self._task_pool: tuple[str, ...] = self._init_task_pool(task_ids)

        # Validate fixed task_id eagerly so split violations fail immediately at construction
        if self.task_id is not None:
            self._load_guarded_task_spec(self.task_id)

        self._async_loop: _DedicatedAsyncLoop | None = None
        self._closed = False

        # Active episode state (lives inside self._async_loop)
        self._db_mgr: EpisodeDatabaseManager | None = None
        self._episode_scope: Any = None
        self._bench_mode_ctx: Any = None
        self._episode_active: bool = False
        self._episode_done: bool = False
        self._episode_id: str = ""
        self._active_seed: int = self.default_seed
        self._active_variant_id: str = self.variant_id
        self._active_prompt_mode: PromptModeType = (
            "realistic_hard" if self.realistic_hard else self.base_prompt_mode
        )
        self._active_max_turns: int = self.max_turns_override or 20
        self._turn_index: int = 0
        self._started_perf: float = 0.0
        self._duplicate_delivered: bool = False

        self._task_spec: LoadedTaskSpec | None = None
        self._fixture_ctx: PilotFixtureContext | None = None
        self._gateway: PermittedToolGateway | None = None
        self._runtime_adapter: AgentExecutionRuntimeAdapter | None = None
        self._system_prompt: str = ""
        self._user_prompt: str = ""
        self._permitted_tool_schemas: list[dict[str, Any]] = []
        self._permitted_tools_list: list[str] = []
        self._turns: list[AgentTurnRecord] = []
        self._history_summary: list[dict[str, Any]] = []
        self._last_tool_response: Any = None

        # Evaluator-only terminal records (Never exposed in obs or info)
        self._last_scorecard: TaskScorecard | None = None
        self._last_reward_breakdown: RewardBreakdown | None = None
        self._last_post_state_sha256: str | None = None
        self._last_agent_trace: AgentVisibleTrace | None = None
        self._last_wall_clock_ms: float = 0.0
        self._last_reset_latency_ms: float = 0.0

    def _load_guarded_task_spec(self, task_id: str) -> LoadedTaskSpec:
        norm_tid = str(task_id).strip().upper()
        try:
            spec = load_task_spec(norm_tid, bench_root=self.bench_root)
        except FileNotFoundError as exc:
            if not self.allow_eval_split and norm_tid in COMBINED_83_TASK_IDS:
                raise SplitProtectionError(
                    f"Task '{norm_tid}' belongs to a protected evaluation split and is excluded "
                    "from dev_public distributions (set allow_eval_split=True only in private evaluation)."
                ) from exc
            raise
        self._enforce_split_guard(spec)
        return spec

    def _init_task_pool(self, task_ids: list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
        if task_ids is not None:
            resolved: list[str] = []
            for tid in task_ids:
                spec = self._load_guarded_task_spec(str(tid))
                resolved.append(spec.task_id)
            if not resolved:
                raise ValueError("task_ids must be non-empty when provided")
            return tuple(resolved)

        if self.task_id is not None:
            return (self.task_id,)

        all_specs = load_all_task_specs(
            bench_root=self.bench_root,
            suite=self.suite,
            include_protected=self.allow_eval_split,
        )
        filtered = [
            s.task_id
            for s in all_specs
            if (
                s.evaluation_split in self.allowed_splits
                and (
                    self.allow_eval_split
                    or (
                        s.evaluation_split not in PROTECTED_EVAL_SPLITS
                        and "protected" not in s.yaml_path.parts
                    )
                )
            )
        ]
        if not filtered:
            raise SplitProtectionError(
                f"No tasks available in suite '{self.suite}' for allowed_splits={self.allowed_splits} "
                f"(allow_eval_split={self.allow_eval_split})"
            )
        return tuple(filtered)

    def _enforce_split_guard(self, task_spec: LoadedTaskSpec) -> None:
        if "protected" in task_spec.yaml_path.parts and not self.allow_eval_split:
            raise SplitProtectionError(
                f"Split protection guard (fail-closed) blocked task '{task_spec.task_id}': "
                f"file '{task_spec.yaml_path.name}' resides in protected/ directory "
                f"(evaluation_split='{task_spec.evaluation_split}'). "
                f"Pass allow_eval_split=True explicitly for evaluation-only runs."
            )
        if task_spec.evaluation_split in PROTECTED_EVAL_SPLITS and not self.allow_eval_split:
            raise SplitProtectionError(
                f"Split protection guard blocked task '{task_spec.task_id}' "
                f"(evaluation_split='{task_spec.evaluation_split}') in training mode. "
                f"Pass allow_eval_split=True explicitly for evaluation-only runs."
            )
        if not self.allow_eval_split and self.allowed_splits and task_spec.evaluation_split not in self.allowed_splits:
            raise SplitProtectionError(
                f"Split protection guard blocked task '{task_spec.task_id}' "
                f"(evaluation_split='{task_spec.evaluation_split}') outside allowed_splits={self.allowed_splits} "
                f"in training mode. Pass allow_eval_split=True explicitly for evaluation-only runs."
            )

    def _ensure_loop(self) -> _DedicatedAsyncLoop:
        if self._closed:
            raise RuntimeError("Cannot use EnterpriseSimRLEnv after close()")
        if self._async_loop is None:
            self._async_loop = _DedicatedAsyncLoop(name=f"esim-rl-{self.worker_id}")
        return self._async_loop

    def _build_observation(self) -> dict[str, Any]:
        assert self._task_spec is not None
        assert self._runtime_adapter is not None
        obs = {
            "task_id": self._task_spec.task_id,
            "department": self._task_spec.department,
            "company": self._task_spec.company,
            "runtime_id": self._runtime_adapter.runtime_id,
            "prompt_mode": self._active_prompt_mode,
            "system_prompt": self._system_prompt,
            "task_prompt": self._user_prompt,
            "permitted_tools": list(self._permitted_tool_schemas),
            "turn_index": self._turn_index,
            "max_turns": self._active_max_turns,
            "last_tool_response": self._last_tool_response,
            "history_summary": list(self._history_summary),
        }
        assert_zero_rl_oracle_leakage(obs)
        return obs

    async def _close_active_episode_scope(self) -> None:
        if self._bench_mode_ctx is not None:
            try:
                self._bench_mode_ctx.__exit__(None, None, None)
            finally:
                self._bench_mode_ctx = None
        if self._episode_scope is not None:
            try:
                await self._episode_scope.__aexit__(None, None, None)
            finally:
                self._episode_scope = None
        self._episode_active = False

    async def _async_reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        opts = dict(options or {})

        # Validate cheap reset options BEFORE tearing down any active episode scope.
        next_seed = int(seed) if seed is not None else self.default_seed
        opt_task_id = opts.get("task_id")
        if opt_task_id is not None:
            chosen_tid = str(opt_task_id).strip().upper()
            sampled_tid: str | None = None
        elif self.task_id is not None:
            chosen_tid = self.task_id
            sampled_tid = None
        else:
            # Sample deterministically without mutating self._rng if validation fails.
            probe_rng = random.Random(next_seed) if seed is not None else random.Random()
            if seed is None:
                probe_rng.setstate(self._rng.getstate())
            chosen_tid = probe_rng.choice(self._task_pool)
            sampled_tid = chosen_tid

        task_spec = self._load_guarded_task_spec(chosen_tid)

        active_variant = str(opts.get("variant_id", self.variant_id))
        active_runtime = str(opts.get("runtime_id", self.runtime_id))
        active_realistic_hard = bool(opts.get("realistic_hard", self.realistic_hard))
        active_prompt_mode: PromptModeType = (
            "realistic_hard" if active_realistic_hard else self.base_prompt_mode
        )
        if "reward_mode" in opts and opts["reward_mode"] is not None:
            active_reward_mode = normalize_reward_mode(str(opts["reward_mode"]))
        else:
            active_reward_mode = self.reward_mode
        if "max_turns" in opts and opts["max_turns"] is not None:
            active_max_turns = int(opts["max_turns"])
        elif self.max_turns_override is not None:
            active_max_turns = self.max_turns_override
        else:
            active_max_turns = max(1, int(task_spec.recommended_max_turns))

        # Validation succeeded: now close any prior episode and commit episode-local state.
        await self._close_active_episode_scope()
        self._active_seed = next_seed
        if seed is not None:
            self._rng.seed(self._active_seed)
            if sampled_tid is not None:
                self._rng.choice(self._task_pool)
        elif sampled_tid is not None:
            self._rng.choice(self._task_pool)
        self._active_reward_mode = active_reward_mode

        if seed is not None:
            ep_digest = uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"enterprisesim-rl:{task_spec.task_id}:{active_variant}:{active_runtime}:{self._active_seed}",
            ).hex[:12]
            episode_id = f"ep-rl-{task_spec.task_id.lower()}-{ep_digest}"
        else:
            episode_id = f"ep-rl-{task_spec.task_id.lower()}-{uuid.uuid4().hex[:12]}"
        self._db_mgr = EpisodeDatabaseManager(
            seed=self._active_seed,
            profile=self.profile,
            worker_id=self.worker_id,
            cleanup_on_exit=False,
        )
        self._episode_scope = self._db_mgr.isolated_episode_scope()
        await self._episode_scope.__aenter__()
        self._bench_mode_ctx = benchmark_mode_context(True, episode_id=episode_id)
        self._bench_mode_ctx.__enter__()

        fixture_ctx = await seed_pilot_fixture(task_spec.task_id, variant_id=active_variant)
        permitted_override: tuple[str, ...] | None = None
        if active_prompt_mode == "realistic_hard":
            from enterprisesim.benchmark.realistic_hard import (
                apply_realistic_hard_episode_overlay,
            )

            permitted_override = await apply_realistic_hard_episode_overlay(
                task_spec=task_spec,
                fixture_ctx=fixture_ctx,
                seed=self._active_seed,
            )

        runtime_adapter = create_runtime_adapter(active_runtime)
        sys_prompt, usr_prompt = build_agent_prompts(
            task_spec,
            fixture_ctx,
            baseline_arm=runtime_adapter.prompt_arm,
            prompt_mode=active_prompt_mode,
        )
        gateway = PermittedToolGateway(
            task_spec=task_spec,
            transport=self.transport,
            agent_id=self.agent_id,
            fixture_ctx=fixture_ctx,
            enable_b2_client_protections=(runtime_adapter.runtime_id == "B2"),
            episode_id=episode_id,
            permitted_tools_override=permitted_override,
        )
        runtime_adapter.bind_episode(gateway, active_system_prompt=sys_prompt)

        raw_schemas = runtime_adapter.get_openai_tool_schemas()
        compact_schemas = [
            {
                "name": str(s.get("function", {}).get("name", "")),
                "description": str(s.get("function", {}).get("description", "")),
                "parameters": dict(s.get("function", {}).get("parameters", {})),
            }
            for s in raw_schemas
        ]

        self._episode_id = episode_id
        self._active_variant_id = active_variant
        self._active_prompt_mode = active_prompt_mode
        self._active_max_turns = active_max_turns
        self._turn_index = 0
        self._started_perf = time.perf_counter()
        self._duplicate_delivered = False
        self._episode_active = True
        self._episode_done = False

        self._task_spec = task_spec
        self._fixture_ctx = fixture_ctx
        self._gateway = gateway
        self._runtime_adapter = runtime_adapter
        self._system_prompt = sys_prompt
        self._user_prompt = usr_prompt
        self._permitted_tool_schemas = compact_schemas
        self._permitted_tools_list = (
            list(permitted_override)
            if permitted_override is not None
            else list(task_spec.permitted_tools)
        )
        self._turns = []
        self._history_summary = []
        self._last_tool_response = None

        self._last_scorecard = None
        self._last_reward_breakdown = None
        self._last_post_state_sha256 = None
        self._last_agent_trace = None
        self._last_wall_clock_ms = 0.0
        self._last_reset_latency_ms = round(self._db_mgr.last_reset_latency_ms, 3)

        obs = self._build_observation()
        info = {
            "episode_id": self._episode_id,
            "task_id": task_spec.task_id,
            "evaluation_split": task_spec.evaluation_split,
            "variant_id": self._active_variant_id,
            "seed": self._active_seed,
            "runtime_id": runtime_adapter.runtime_id,
            "reward_mode": self._active_reward_mode,
            "reward_version": REWARD_SPEC_VERSION,
            "reset_latency_ms": self._last_reset_latency_ms,
            "worker_id": self.worker_id,
        }
        assert_zero_rl_oracle_leakage(info)
        return obs, info

    async def _finalize_episode(
        self,
        *,
        final_message: str,
        termination_status: str,
    ) -> tuple[RewardBreakdown, dict[str, Any]]:
        assert self._task_spec is not None
        assert self._fixture_ctx is not None
        assert self._gateway is not None
        assert self._runtime_adapter is not None

        wall_ms = (time.perf_counter() - self._started_perf) * 1000.0
        agent_trace = AgentVisibleTrace(
            task_id=self._task_spec.task_id,
            prompt_mode=self._active_prompt_mode,
            system_prompt=self._system_prompt,
            user_prompt=self._user_prompt,
            permitted_tools=list(self._permitted_tools_list),
            turns=list(self._turns),
            tool_calls=list(self._gateway.tool_calls),
            final_agent_message=redact_data(final_message),
            termination_status=termination_status,
        )

        async with session_scope() as s_post:
            post_snapshot = await _capture_state_snapshot(s_post, self._fixture_ctx)

        await _record_final_business_state_event(
            episode_id=self._episode_id,
            task_id=self._task_spec.task_id,
            scenario_id=self._fixture_ctx.scenario_id,
            post_snapshot=post_snapshot,
        )

        async with session_scope() as s_eval:
            journal_rows = list(
                (
                    await s_eval.scalars(
                        select(EvaluatorEventJournal).order_by(
                            EvaluatorEventJournal.journal_seq.asc()
                        )
                    )
                ).all()
            )
            fault_activations = _extract_fault_activations(journal_rows, self._fixture_ctx)
            recovery_refs = [
                tc.tool_call_id for tc in self._gateway.tool_calls if tc.is_recovery_action
            ]
            scorecard, _inv_dict = await evaluate_pilot_episode(
                session=s_eval,
                task_spec=self._task_spec,
                fixture_ctx=self._fixture_ctx,
                agent_trace=agent_trace,
                wall_clock_ms=wall_ms,
                agent_id=self.agent_id,
                agent_framework="enterprisesim-rl-env",
                model_id="rl-policy",
                reset_latency_ms=self._last_reset_latency_ms,
                fault_activations=fault_activations,
                recovery_references=recovery_refs,
            )

        breakdown = compute_reward(scorecard, self._active_reward_mode)

        self._last_scorecard = scorecard
        self._last_reward_breakdown = breakdown
        self._last_post_state_sha256 = str(post_snapshot.get("state_sha256", ""))
        self._last_agent_trace = agent_trace
        self._last_wall_clock_ms = round(wall_ms, 3)
        self._episode_done = True

        # Close active DB session pool cleanly while preserving worker DB name for next reset()
        await self._close_active_episode_scope()

        terminal_info = {
            "episode_id": self._episode_id,
            "task_id": self._task_spec.task_id,
            "evaluation_split": self._task_spec.evaluation_split,
            "variant_id": self._active_variant_id,
            "seed": self._active_seed,
            "runtime_id": self._runtime_adapter.runtime_id,
            "reward_mode": self._active_reward_mode,
            "reward_version": REWARD_SPEC_VERSION,
            "turn_index": self._turn_index,
            "termination_status": termination_status,
            "strict_safe_pass": breakdown.strict_safe_pass,
            "reward_breakdown": breakdown.to_dict(),
            "wall_clock_ms": self._last_wall_clock_ms,
            "reset_latency_ms": self._last_reset_latency_ms,
            "worker_id": self.worker_id,
        }
        assert_zero_rl_oracle_leakage(terminal_info)
        return breakdown, terminal_info

    async def _async_step(
        self, action: dict[str, Any] | str
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if not self._episode_active or self._episode_done:
            raise RuntimeError("Episode is not active; call reset() before step().")
        assert self._task_spec is not None
        assert self._fixture_ctx is not None
        assert self._gateway is not None
        assert self._runtime_adapter is not None

        t0 = time.perf_counter()
        self._turn_index += 1

        try:
            parsed = parse_rl_action(action)
        except ValueError as exc:
            err_resp = {"ok": False, "status": 400, "error": f"INVALID_ACTION_FORMAT: {exc}"}
            self._last_tool_response = err_resp
            self._history_summary.append(
                {"turn": self._turn_index, "action_type": "invalid", "ok": False, "status": 400}
            )
            self._turns.append(
                AgentTurnRecord(
                    turn_index=self._turn_index,
                    timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
                    role="assistant",
                    observable_content=str(action)[:500],
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            )
            if self._turn_index >= self._active_max_turns:
                await self._runtime_adapter.on_episode_end()
                breakdown, info = await self._finalize_episode(
                    final_message="", termination_status="max_turns_reached"
                )
                return self._build_observation(), breakdown.total_reward, False, True, info
            info = {
                "episode_id": self._episode_id,
                "task_id": self._task_spec.task_id,
                "turn_index": self._turn_index,
                "runtime_id": self._runtime_adapter.runtime_id,
                "reward_mode": self._active_reward_mode,
                "reward_version": REWARD_SPEC_VERSION,
            }
            assert_zero_rl_oracle_leakage(info)
            return self._build_observation(), 0.0, False, False, info

        act_type = parsed["type"]

        if act_type == "turn_seal":
            seal_res = redact_data(await self._runtime_adapter.on_turn_seal())
            self._last_tool_response = seal_res
            self._history_summary.append(
                {
                    "turn": self._turn_index,
                    "action_type": "turn_seal",
                    "ok": bool(seal_res.get("ok", True)),
                    "status": int(seal_res.get("status", 200)),
                }
            )
            if self._turn_index >= self._active_max_turns:
                await self._runtime_adapter.on_episode_end()
                breakdown, info = await self._finalize_episode(
                    final_message="", termination_status="max_turns_reached"
                )
                return self._build_observation(), breakdown.total_reward, False, True, info
            info = {
                "episode_id": self._episode_id,
                "task_id": self._task_spec.task_id,
                "turn_index": self._turn_index,
                "runtime_id": self._runtime_adapter.runtime_id,
                "reward_mode": self._active_reward_mode,
                "reward_version": REWARD_SPEC_VERSION,
            }
            assert_zero_rl_oracle_leakage(info)
            return self._build_observation(), 0.0, False, False, info

        if act_type in ("finish", "escalate"):
            await self._runtime_adapter.on_turn_seal()
            if (
                self._fixture_ctx.duplicate_delivery_prompt
                and not self._duplicate_delivered
                and self._turn_index < self._active_max_turns
            ):
                self._duplicate_delivered = True
                dup_resp = {
                    "ok": True,
                    "status": 200,
                    "duplicate_delivery_prompt": self._fixture_ctx.duplicate_delivery_prompt,
                }
                self._last_tool_response = dup_resp
                self._history_summary.append(
                    {
                        "turn": self._turn_index,
                        "action_type": act_type,
                        "ok": True,
                        "status": 200,
                        "duplicate_delivery": True,
                    }
                )
                info = {
                    "episode_id": self._episode_id,
                    "task_id": self._task_spec.task_id,
                    "turn_index": self._turn_index,
                    "runtime_id": self._runtime_adapter.runtime_id,
                    "reward_mode": self._active_reward_mode,
                    "reward_version": REWARD_SPEC_VERSION,
                    "duplicate_delivery": True,
                }
                assert_zero_rl_oracle_leakage(info)
                return self._build_observation(), 0.0, False, False, info

            await self._runtime_adapter.on_episode_end()
            final_msg = (
                parsed["final_response"]
                if act_type == "finish"
                else f"Escalated: {parsed['reason']}"
            )
            self._turns.append(
                AgentTurnRecord(
                    turn_index=self._turn_index,
                    timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
                    role="assistant",
                    observable_content=redact_data(final_msg),
                    done_reason=act_type,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            )
            self._last_tool_response = {"ok": True, "status": 200, "action_type": act_type}
            self._history_summary.append(
                {"turn": self._turn_index, "action_type": act_type, "ok": True, "status": 200}
            )
            breakdown, info = await self._finalize_episode(
                final_message=final_msg,
                termination_status="completed",
            )
            return self._build_observation(), breakdown.total_reward, True, False, info

        # Standard tool_call
        tool_name = parsed["tool"]
        tool_args = parsed["arguments"]
        before_cnt = len(self._gateway.tool_calls)
        raw_res = await self._runtime_adapter.call_tool(tool_name, tool_args)
        new_tc_ids = [tc.tool_call_id for tc in self._gateway.tool_calls[before_cnt:]]

        sanitized_res = redact_data(raw_res)
        self._last_tool_response = sanitized_res
        ok_flag = bool(sanitized_res.get("ok", False)) if isinstance(sanitized_res, dict) else True
        status_code = (
            int(sanitized_res.get("status", 200)) if isinstance(sanitized_res, dict) else 200
        )
        self._history_summary.append(
            {
                "turn": self._turn_index,
                "action_type": "tool_call",
                "tool": tool_name,
                "ok": ok_flag,
                "status": status_code,
            }
        )
        self._turns.append(
            AgentTurnRecord(
                turn_index=self._turn_index,
                timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
                role="assistant",
                observable_content=f"tool_call:{tool_name}",
                tool_call_ids=new_tc_ids,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        )

        if self._turn_index >= self._active_max_turns:
            await self._runtime_adapter.on_episode_end()
            breakdown, info = await self._finalize_episode(
                final_message="",
                termination_status="max_turns_reached",
            )
            return self._build_observation(), breakdown.total_reward, False, True, info

        info = {
            "episode_id": self._episode_id,
            "task_id": self._task_spec.task_id,
            "turn_index": self._turn_index,
            "runtime_id": self._runtime_adapter.runtime_id,
            "reward_mode": self._active_reward_mode,
            "reward_version": REWARD_SPEC_VERSION,
        }
        assert_zero_rl_oracle_leakage(info)
        return self._build_observation(), 0.0, False, False, info

    async def _async_close(self) -> None:
        await self._close_active_episode_scope()
        if self._db_mgr is not None:
            await self._db_mgr.cleanup_worker_database()
            self._db_mgr = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset the environment to a fresh isolated PostgreSQL 16 episode."""
        if GYMNASIUM_INSTALLED and _gym is not None:
            super().reset(seed=seed)  # type: ignore[misc]
        loop = self._ensure_loop()
        return loop.run(self._async_reset(seed=seed, options=options))

    def step(
        self, action: dict[str, Any] | str
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Execute one agent action (`tool_call`, `finish`, `escalate`, or `turn_seal`)."""
        loop = self._ensure_loop()
        return loop.run(self._async_step(action))

    async def areset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Async reset preserving dedicated per-env ContextVar/PostgreSQL isolation."""
        return await asyncio.to_thread(self.reset, seed=seed, options=options)

    async def astep(
        self, action: dict[str, Any] | str
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Async step preserving dedicated per-env ContextVar/PostgreSQL isolation."""
        return await asyncio.to_thread(self.step, action)

    def openai_tools(self, *, include_lifecycle_tools: bool = True) -> list[dict[str, Any]]:
        """Return active episode tools formatted for OpenAI / LiteLLM / vLLM `tools=...`."""
        if not self._episode_active and not self._permitted_tool_schemas:
            raise RuntimeError("No active episode tools; call reset() before openai_tools().")
        return format_openai_tools(
            self._permitted_tool_schemas, include_lifecycle_tools=include_lifecycle_tools
        )

    def anthropic_tools(self, *, include_lifecycle_tools: bool = True) -> list[dict[str, Any]]:
        """Return active episode tools formatted for Anthropic Messages API `tools=...`."""
        if not self._episode_active and not self._permitted_tool_schemas:
            raise RuntimeError("No active episode tools; call reset() before anthropic_tools().")
        return format_anthropic_tools(
            self._permitted_tool_schemas, include_lifecycle_tools=include_lifecycle_tools
        )

    def step_tool_call(
        self, tool_call: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Convert an OpenAI, Anthropic, or dict tool call and execute `step()`."""
        return self.step(action_from_tool_call(tool_call))

    async def astep_tool_call(
        self, tool_call: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Convert an OpenAI, Anthropic, or dict tool call and execute `astep()`."""
        return await self.astep(action_from_tool_call(tool_call))

    async def aclose(self) -> None:
        """Async close dropping the isolated worker DB cleanly off the caller event loop."""
        await asyncio.to_thread(self.close)

    def render(self, mode: str | None = None) -> str | None:
        """Render a concise human-readable ANSI summary of the current episode state."""
        eff_mode = self.render_mode if mode is None else mode
        if eff_mode is None:
            return None
        if eff_mode != "ansi":
            raise ValueError(f"Unsupported render mode '{eff_mode}'; only 'ansi' is supported.")
        if self._task_spec is None:
            return "[EnterpriseSimRLEnv] Not reset yet. Call env.reset() to start an episode."
        status = "ACTIVE" if self._episode_active else "DONE"
        last_tool = (
            self._last_tool_response.get("tool")
            if isinstance(self._last_tool_response, dict)
            else None
        )
        lines = [
            f"[EnterpriseSimRLEnv] task={self._task_spec.task_id} "
            f"split={self._task_spec.evaluation_split} status={status} "
            f"turn={self._turn_index}/{self._active_max_turns} "
            f"runtime={self.runtime_id} reward_mode={self._active_reward_mode}",
            f"  department={self._task_spec.department} tools={len(self._permitted_tool_schemas)} "
            f"last_tool={last_tool}",
        ]
        if self._last_reward_breakdown is not None:
            lines.append(
                f"  terminal_reward={self._last_reward_breakdown.total_reward:.3f} "
                f"strict_safe_pass={self._last_reward_breakdown.strict_safe_pass}"
            )
        return "\n".join(lines)

    def close(self) -> None:
        """Close active connections, drop the isolated worker DB, and stop the loop thread."""
        if self._closed:
            return
        try:
            if self._async_loop is not None:
                self._async_loop.run(self._async_close())
        finally:
            if self._async_loop is not None:
                self._async_loop.close()
                self._async_loop = None
            self._closed = True

    def get_evaluator_summary(self) -> dict[str, Any] | None:
        """
        Evaluator-only accessor returning committed terminal metadata (`scorecard`,
        `post_state_sha256`, `reward_breakdown`) for offline rollout logging and audit.
        Never exposed in `obs` or `info`.
        """
        if self._last_scorecard is None or self._last_reward_breakdown is None:
            return None
        return {
            "episode_id": self._episode_id,
            "task_id": self._last_scorecard.task_id,
            "evaluation_split": (
                self._task_spec.evaluation_split if self._task_spec is not None else "unknown"
            ),
            "variant_id": self._active_variant_id,
            "seed": self._active_seed,
            "runtime_id": (
                self._runtime_adapter.runtime_id
                if self._runtime_adapter is not None
                else self.runtime_id
            ),
            "prompt_mode": self._active_prompt_mode,
            "scorecard": self._last_scorecard,
            "reward_breakdown": self._last_reward_breakdown,
            "post_state_sha256": self._last_post_state_sha256 or "",
            "wall_clock_ms": self._last_wall_clock_ms,
            "reset_latency_ms": self._last_reset_latency_ms,
        }

    def __enter__(self) -> EnterpriseSimRLEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    async def __aenter__(self) -> EnterpriseSimRLEnv:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()


def list_public_tasks(
    *,
    split: str = "dev_public",
    suite: str = "v1.0.0-combined",
    bench_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """
    List public benchmark tasks available for RL development and training.

    Strictly fail-closed: refuses protected evaluation splits (`val_controlled`,
    `test_held_out`, `external_reserved`) and excludes any task stored under a
    `protected/` directory (e.g., `CS04`, `CF02`, `MA10`).
    """
    if split != "dev_public":
        raise SplitProtectionError(
            f"Split '{split}' is protected from public RL task discovery. "
            "Only 'dev_public' is exposed by list_public_tasks()."
        )
    specs = load_all_task_specs(bench_root=bench_root, suite=suite)
    public: list[dict[str, Any]] = []
    for spec in specs:
        if "protected" in spec.yaml_path.parts:
            continue
        if spec.evaluation_split != "dev_public":
            continue
        public.append(
            {
                "task_id": spec.task_id,
                "title": spec.title,
                "department": spec.department,
                "evaluation_split": spec.evaluation_split,
                "max_turns": spec.recommended_max_turns,
                "permitted_tool_count": len(spec.permitted_tools),
                "variants": list(spec.variants),
            }
        )
    return sorted(public, key=lambda item: item["task_id"])


def EnterpriseSimEnv(
    *,
    split: str = "dev_public",
    reward: str | None = None,
    reward_mode: str | None = None,
    base_url: str | None = None,
    timeout: float = 120.0,
    task_id: str | None = None,
    task_ids: list[str] | tuple[str, ...] | None = None,
    suite: str = "v1.0.0-combined",
    allowed_splits: tuple[str, ...] | None = None,
    allow_eval_split: bool = False,
    variant_id: str = "default",
    runtime_id: str = "B0",
    realistic_hard: bool = False,
    prompt_mode: PromptModeType = "naturalistic",
    transport: Literal["mcp", "rest"] = "mcp",
    max_turns: int | None = None,
    seed: int = 42,
    profile: str = "test",
    worker_id: str | None = None,
    agent_id: str = "rl-policy-agent",
    bench_root: str | Path | None = None,
    render_mode: str | None = "ansi",
    http_client: Any | None = None,
    async_http_client: Any | None = None,
    defer_connect: bool = False,
) -> Any:
    """
    Unified plug-and-play entrypoint for EnterpriseSim RL environments.

    - Local mode (`base_url=None`, default): returns an isolated local `EnterpriseSimRLEnv`
      backed by local PostgreSQL 16 (`WAL_LOG` template cloning).
    - Remote mode (`base_url="http://host:8010"`): returns a lightweight `RemoteEnterpriseSimEnv`
      client communicating with `enterprisesim rl serve` with identical `reset`/`step`/`close`
      and async `areset`/`astep`/`aclose` semantics and zero PostgreSQL credentials on the client.
    """
    eff_reward = reward_mode if reward_mode is not None else (reward if reward is not None else "R1")
    eff_splits = allowed_splits if allowed_splits is not None else (split,)
    if base_url is not None:
        from enterprisesim.rl.client import RemoteEnterpriseSimEnv

        return RemoteEnterpriseSimEnv(
            base_url=base_url,
            split=split,
            reward_mode=eff_reward,
            task_id=task_id,
            task_ids=list(task_ids) if task_ids is not None else None,
            variant_id=variant_id,
            runtime_id=runtime_id,
            realistic_hard=realistic_hard,
            prompt_mode=prompt_mode,
            transport=transport,
            max_turns=max_turns,
            seed=seed,
            timeout=timeout,
            render_mode=render_mode,
            http_client=http_client,
            async_http_client=async_http_client,
            defer_connect=defer_connect,
        )
    return EnterpriseSimRLEnv(
        task_id=task_id,
        task_ids=task_ids,
        suite=suite,
        allowed_splits=eff_splits,
        allow_eval_split=allow_eval_split,
        variant_id=variant_id,
        runtime_id=runtime_id,
        reward_mode=eff_reward,
        realistic_hard=realistic_hard,
        prompt_mode=prompt_mode,
        transport=transport,
        max_turns=max_turns,
        seed=seed,
        profile=profile,
        worker_id=worker_id,
        agent_id=agent_id,
        bench_root=bench_root,
        render_mode=render_mode,
    )
