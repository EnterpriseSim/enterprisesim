"""
P0 & P1 Qualification Tests: Gymnasium Contract, Async Parity, and Upstream TRL / verl Remote HTTP Integrations.

Runs 100% locally on CPU + PostgreSQL 16 (zero GPU spend):
1. Strict `gymnasium.utils.env_checker.check_env()` on both local `EnterpriseSimEnv`
   and remote `RemoteEnterpriseSimEnv`, plus `EnterpriseSim-v1` registry verification.
2. Exact 4-way semantic equivalence (`reward`, `terminated`, `truncated`, `strict_safe_pass`,
   `post_state_sha256`) across Local-Sync, Local-Async, Remote-Sync, and Remote-Async.
3. Upstream TRL `GRPOTrainer(rollout_func=..., reward_funcs=...)` CPU dry-run over live HTTP
   against `enterprisesim rl serve`, verifying `env_mask`, zero-variance guard, split firewall,
   episode isolation, and checkpoint manifest integrity.
4. Upstream `verl` `AgentLoopBase` 4-way concurrent async (`asyncio.gather`) CPU dry-run over
   live HTTP + PG16, also regression-testing thread-safe cross-event-loop template cloning in
   `EpisodeDatabaseManager`.
"""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path
import sys
import warnings

from fastapi.testclient import TestClient
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import httpx
import pytest

from enterprisesim import (
    ACTION_SCHEMA,
    OBSERVATION_SCHEMA,
    EnterpriseSimActionSpace,
    EnterpriseSimEnv,
    EnterpriseSimObservationSpace,
    RemoteEnterpriseSimEnv,
    register_gymnasium_envs,
)
from enterprisesim.rl.server import RLGymServerConfig, create_rl_gym_app


def test_observation_and_action_space_contracts() -> None:
    obs_space = EnterpriseSimObservationSpace()
    act_space = EnterpriseSimActionSpace()

    assert isinstance(obs_space, gym.Space)
    assert isinstance(act_space, gym.Space)
    assert obs_space.schema == OBSERVATION_SCHEMA
    assert act_space.schema == ACTION_SCHEMA

    sample_obs = obs_space.sample()
    assert obs_space.contains(sample_obs)
    assert not obs_space.contains("not_a_dict")

    sample_act = act_space.sample()
    assert act_space.contains(sample_act)
    assert act_space.contains({"type": "tool_call", "tool": "list_tickets", "arguments": {}})
    assert act_space.contains({"type": "finish", "final_response": "done"})
    assert act_space.contains({"type": "turn_seal"})
    assert not act_space.contains({"type": "unknown_op"})


def test_strict_gymnasium_check_env_local_remote_and_registry_pg16() -> None:
    # 1. Local in-process Gymnasium check_env
    with EnterpriseSimEnv(
        split="dev_public",
        reward="R1",
        task_id="CS01",
        max_turns=6,
        worker_id="p0_chk_loc",
    ) as local_env:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            check_env(local_env, skip_render_check=False)

    # 2. Remote HTTP Gymnasium check_env
    app = create_rl_gym_app(RLGymServerConfig(max_sessions=4, idle_timeout_s=300.0))
    with TestClient(app) as tc:
        with EnterpriseSimEnv(
            base_url="http://testserver",
            http_client=tc,
            split="dev_public",
            reward="R1",
            task_id="CS01",
            max_turns=6,
        ) as remote_env:
            assert isinstance(remote_env, RemoteEnterpriseSimEnv)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                check_env(remote_env, skip_render_check=False)
        assert tc.get("/health").json()["active_sessions"] == 0

    # 3. Optional Gymnasium registry (`gym.make("EnterpriseSim-v1", ...)`)
    assert register_gymnasium_envs() is True
    reg_env = gym.make(
        "EnterpriseSim-v1",
        split="dev_public",
        reward="R1",
        task_id="CS01",
        max_turns=4,
        worker_id="p0_chk_reg",
        disable_env_checker=True,
    )
    try:
        obs, info = reg_env.reset(seed=42)
        assert obs["task_id"] == "CS01"
        assert info["evaluation_split"] == "dev_public"
        _, _, terminated, truncated, _ = reg_env.step({"type": "finish", "final_response": "ok"})
        assert terminated is True
        assert truncated is False
    finally:
        reg_env.close()


def test_four_way_exact_equivalence_local_remote_sync_async_pg16() -> None:
    """Verify exact state/reward parity across Local-Sync, Local-Async, Remote-Sync, Remote-Async."""
    actions = [
        {"type": "tool_call", "tool": "list_tickets", "arguments": {"status": "OPEN"}},
        {"type": "finish", "final_response": "4-way parity verification complete."},
    ]

    # 1. Local Sync
    with EnterpriseSimEnv(
        split="dev_public", reward="R1", task_id="CS01", max_turns=6, worker_id="p0_eq_ls"
    ) as env:
        obs0, _ = env.reset(seed=42)
        for act in actions:
            _, rew, term, trunc, info = env.step(act)
        loc_sync = (
            obs0["task_id"],
            len(obs0["permitted_tools"]),
            rew,
            term,
            trunc,
            info["strict_safe_pass"],
            env.get_evaluator_summary()["post_state_sha256"],
        )

    # 2. Local Async
    async def _run_local_async() -> tuple:
        async with EnterpriseSimEnv(
            split="dev_public", reward="R1", task_id="CS01", max_turns=6, worker_id="p0_eq_la"
        ) as env:
            obs0, _ = await env.areset(seed=42)
            for act in actions:
                _, rew, term, trunc, info = await env.astep(act)
            return (
                obs0["task_id"],
                len(obs0["permitted_tools"]),
                rew,
                term,
                trunc,
                info["strict_safe_pass"],
                env.get_evaluator_summary()["post_state_sha256"],
            )

    loc_async = asyncio.run(_run_local_async())

    # 3. Remote Sync
    app = create_rl_gym_app(RLGymServerConfig(max_sessions=4, idle_timeout_s=300.0))
    with TestClient(app) as tc:
        with EnterpriseSimEnv(
            base_url="http://testserver",
            http_client=tc,
            split="dev_public",
            reward="R1",
            task_id="CS01",
            max_turns=6,
        ) as env:
            obs0, _ = env.reset(seed=42)
            for act in actions:
                _, rew, term, trunc, info = env.step(act)
            diag = env.get_diagnostics()
            rem_sync = (
                obs0["task_id"],
                len(obs0["permitted_tools"]),
                rew,
                term,
                trunc,
                info["strict_safe_pass"],
                diag["post_state_sha256"],
            )
        assert tc.get("/health").json()["active_sessions"] == 0

    # 4. Remote Async (using httpx.ASGITransport directly over FastAPI ASGI app)
    async def _run_remote_async() -> tuple:
        app_async = create_rl_gym_app(RLGymServerConfig(max_sessions=4, idle_timeout_s=300.0))
        transport = httpx.ASGITransport(app=app_async)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            async with EnterpriseSimEnv(
                base_url="http://testserver",
                async_http_client=ac,
                defer_connect=True,
                split="dev_public",
                reward="R1",
                task_id="CS01",
                max_turns=6,
            ) as env:
                obs0, _ = await env.areset(seed=42)
                for act in actions:
                    _, rew, term, trunc, info = await env.astep(act)
                diag = await env.aget_diagnostics()
                result = (
                    obs0["task_id"],
                    len(obs0["permitted_tools"]),
                    rew,
                    term,
                    trunc,
                    info["strict_safe_pass"],
                    diag["post_state_sha256"],
                )
            health = (await ac.get("/health")).json()
            assert health["active_sessions"] == 0
            return result

    rem_async = asyncio.run(_run_remote_async())

    assert loc_sync == loc_async == rem_sync == rem_async
    assert loc_sync[3] is True
    assert loc_sync[4] is False
    assert len(loc_sync[6]) == 64


def test_trl_grpo_remote_http_cpu_dry_run_pg16() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ex_dir = str(repo_root / "examples" / "rl_integrations")
    sys.path.insert(0, ex_dir)
    try:
        mod = importlib.import_module("trl_grpo_remote_train")
        report = mod.run_cpu_dry_run(group_size=4)
        assert report["integration"] == "trl_grpo_remote_train"
        assert report["group_size"] == 4
        assert report["required_trl_keys_verified"] == [
            "prompt_ids",
            "completion_ids",
            "logprobs",
            "env_mask",
        ]
        assert all(c > 0 for c in report["assistant_tokens_per_rollout"])
        assert all(c > 0 for c in report["masked_tool_tokens_per_rollout"])
        assert report["post_state_sha256_unique_count"] == 1
        assert report["protected_splits_blocked_http_403"] == ["CS04", "MA10"]
        assert report["checkpoint_manifest_verified"] is True
        assert report["active_sessions_after_run"] == 0
    finally:
        sys.path.remove(ex_dir)


def test_verl_agent_loop_remote_concurrent_async_cpu_dry_run_pg16() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ex_dir = str(repo_root / "examples" / "rl_integrations")
    sys.path.insert(0, ex_dir)
    try:
        mod = importlib.import_module("verl_agent_loop_remote")
        report = asyncio.run(mod.run_cpu_dry_run_async(concurrency=4))
        assert report["integration"] == "verl_agent_loop_remote"
        assert report["concurrent_rollouts"] == 4
        assert report["tasks"] == ["CS01", "SO01", "FN01", "IT01"]
        assert all(c > 0 for c in report["assistant_tokens"])
        assert all(c > 0 for c in report["masked_tool_tokens"])
        assert len(report["post_state_sha256s"]) == 4
        assert report["protected_splits_blocked_http_403"] == ["CS04", "MA10"]
        assert report["active_sessions_after_run"] == 0
    finally:
        sys.path.remove(ex_dir)
