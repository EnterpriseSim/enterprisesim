"""Regression tests for v1.0.1 SDK, RL server/client, rollout, loader, and CLI hardening."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from enterprisesim.benchmark.loader import PILOT_TASK_IDS, resolve_bench_root, validate_task_dict
from enterprisesim.cli import app as cli_app
from enterprisesim.rl.client import RemoteEnterpriseSimEnv
from enterprisesim.rl.env import EnterpriseSimEnv, EnterpriseSimRLEnv
from enterprisesim.rl.rollout import RolloutCollector
from enterprisesim.rl.server import RLGymServerConfig, create_rl_gym_app
from enterprisesim.rl.vec_env import EnterpriseSimVecEnv


def test_default_task_pool_construction_local_remote_and_vector() -> None:
    """Finding #1: Default suite must work across local, vector, and HTTP server entrypoints."""
    env = EnterpriseSimEnv()
    try:
        assert len(env._task_pool) == 26
    finally:
        env.close()

    vec = EnterpriseSimVecEnv(n_workers=1)
    try:
        assert len(vec.envs[0]._task_pool) == 26
    finally:
        vec.close()

    app = create_rl_gym_app(RLGymServerConfig(max_sessions=2))
    with TestClient(app) as client:
        resp = client.post("/envs", json={})
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["task_pool_size"] == 26
        del_resp = client.delete(f"/envs/{data['session_id']}")
        assert del_resp.status_code == 200


def test_remote_sdk_forwards_rest_transport() -> None:
    """Finding #2: EnterpriseSimEnv(base_url=..., transport='rest') must configure REST on server."""
    app = create_rl_gym_app(RLGymServerConfig(max_sessions=2))
    with TestClient(app) as client:
        env = EnterpriseSimEnv(
            base_url="http://testserver",
            task_id="CS01",
            transport="rest",
            http_client=client,
        )
        try:
            mgr = app.state.rl_session_manager
            managed = mgr._sessions[env.session_id].env
            assert managed.transport == "rest"
        finally:
            env.close()


def test_reset_reward_mode_override_is_episode_local() -> None:
    """Finding #3: reset(options={'reward_mode': 'R2'}) must not permanently overwrite R1 default."""
    env = EnterpriseSimEnv(task_id="CS01", reward_mode="R1", seed=42)
    try:
        _, info1 = env.reset(seed=42)
        _, info2 = env.reset(seed=42, options={"reward_mode": "R2"})
        _, info3 = env.reset(seed=42)
        assert [info1["reward_mode"], info2["reward_mode"], info3["reward_mode"]] == [
            "R1",
            "R2",
            "R1",
        ]
    finally:
        env.close()


def test_pooled_env_construction_uses_cached_schema_validator() -> None:
    """Finding #4: Warm pooled env creation must not re-run full JSON Schema meta-validation 83 times."""
    # Warm the schema validator cache
    env0 = EnterpriseSimEnv()
    env0.close()

    t0 = time.perf_counter()
    env1 = EnterpriseSimEnv()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    env1.close()
    assert elapsed_ms < 1200.0, f"Pooled EnterpriseSimEnv() took {elapsed_ms:.1f}ms"


def test_cached_validator_isolated_from_caller_schema_mutation() -> None:
    task = {"x": "text"}
    schema = {"type": "object", "properties": {"x": {"type": "string"}}}
    validate_task_dict(task, schema=schema)

    schema["properties"]["x"]["type"] = "integer"
    original_schema = {"type": "object", "properties": {"x": {"type": "string"}}}
    validate_task_dict(task, schema=original_schema)


def test_rejected_reset_preserves_active_episode() -> None:
    """Finding #5: Invalid reset options must fail before tearing down a working episode."""
    env = EnterpriseSimEnv(task_id="CS01", seed=42)
    try:
        env.reset(seed=42)
        with pytest.raises(FileNotFoundError):
            env.reset(options={"task_id": "NO_SUCH_TASK"})
        # Active episode must still accept a step cleanly
        obs, _rew, term, trunc, _info = env.step(
            {"type": "tool_call", "tool": "list_tickets", "arguments": {}}
        )
        assert isinstance(obs, dict)
        assert obs.get("last_tool_response", {}).get("ok") is True
        assert not term and not trunc
    finally:
        env.close()


def test_rl_smoke_non_cs01_does_not_falsely_report_ok_when_tool_fails() -> None:
    """Finding #6: rl smoke --task SO01 must fail non-zero when zero-arg tool call returns 422."""
    runner = CliRunner()
    res = runner.invoke(cli_app, ["rl", "smoke", "--task", "SO01", "--seed", "42", "--json"])
    assert res.exit_code != 0
    payload = json.loads(res.output)
    assert payload["task_id"] == "SO01"
    assert payload["first_tool_ok"] is False


def test_bench_root_explicit_path_authoritative_and_empty_catalog_rejected(tmp_path: Path) -> None:
    """Finding #7: Nonexistent explicit bench_root must fail, and empty catalog must exit non-zero."""
    with pytest.raises(FileNotFoundError):
        resolve_bench_root(tmp_path / "does_not_exist")

    real_root = resolve_bench_root()
    fake_root = tmp_path / "empty_bench"
    (fake_root / "schemas").mkdir(parents=True)
    (fake_root / "dev_public").mkdir(parents=True)
    (fake_root / "schemas" / "benchmark_task.schema.json").write_text(
        (real_root / "schemas" / "benchmark_task.schema.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    runner = CliRunner()
    res = runner.invoke(cli_app, ["benchmark", "validate", "--bench-root", str(fake_root)])
    assert res.exit_code != 0


def test_rollout_collectors_keep_final_tool_response_on_truncation() -> None:
    """Finding #8: Truncating tool turn must still record the returned tool response in messages."""
    def one_tool_policy(_obs, _info):
        return {"type": "tool_call", "tool": "list_tickets", "arguments": {}}

    collector = RolloutCollector()
    env = EnterpriseSimEnv(task_id="CS01", max_turns=1, seed=42)
    try:
        rec = collector.collect_episode(env, one_tool_policy, seed=42)
        roles = [m["role"] for m in rec.messages if m["role"] in ("assistant", "tool")]
        assert roles == ["assistant", "tool"]
    finally:
        env.close()

    vec = EnterpriseSimVecEnv(n_workers=1, task_id="CS01", max_turns=1, seed=42)
    try:
        recs = collector.collect_batch(vec, one_tool_policy, seeds=[42])
        roles = [m["role"] for m in recs[0].messages if m["role"] in ("assistant", "tool")]
        assert roles == ["assistant", "tool"]
    finally:
        vec.close()


def test_async_client_sync_close_does_not_strand_server_session() -> None:
    """Finding #9: Sync close() on async-only RemoteEnterpriseSimEnv must not poison aclose()."""
    async def _run() -> None:
        app = create_rl_gym_app(RLGymServerConfig(max_sessions=1))
        asgi_transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=asgi_transport, base_url="http://testserver") as aclient:
            async with EnterpriseSimEnv(
                base_url="http://testserver",
                task_id="CS01",
                async_http_client=aclient,
            ) as env:
                with pytest.raises(RuntimeError, match="aclose"):
                    env.close()
            # __aexit__ -> aclose() must have released the single session slot
            resp = await aclient.post("/envs", json={"task_id": "CS01"})
            assert resp.status_code == 200, resp.text
            await aclient.delete(f"/envs/{resp.json()['session_id']}")

    asyncio.run(_run())


def test_deferred_self_owned_async_client_allows_sync_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deferred RemoteEnterpriseSimEnv with self-owned async client must allow sync close()."""

    def _fake_reset(self, *, seed=None, options=None):
        return (
            {
                "task_id": "CS01",
                "department": "CS",
                "system_prompt": "",
                "task_prompt": "",
                "permitted_tools": [],
                "turn_index": 0,
                "max_turns": 10,
                "last_tool_response": None,
                "history_summary": "",
            },
            {"task_id": "CS01", "seed": seed, "reward_mode": self.reward_mode},
        )

    monkeypatch.setattr(EnterpriseSimRLEnv, "reset", _fake_reset)

    app = create_rl_gym_app(RLGymServerConfig(max_sessions=1))
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started, "Loopback RL Gym server failed to start"

    base_url = f"http://127.0.0.1:{port}"

    async def _run() -> None:
        env = RemoteEnterpriseSimEnv(
            task_id="CS01",
            defer_connect=True,
            base_url=base_url,
        )
        try:
            obs, info = await env.areset(seed=42)
            assert obs["task_id"] == "CS01"
            assert info["seed"] == 42
            assert env.session_id
            assert env._owns_async_client is True
            assert env._async_client is not None
            assert env._client is None

            env.close()
            assert env._closed is True

            health = httpx.get(f"{base_url}/health", timeout=5.0)
            assert health.status_code == 200
            assert health.json()["active_sessions"] == 0

            resp = httpx.post(f"{base_url}/envs", json={"task_id": "CS01"}, timeout=5.0)
            assert resp.status_code == 200, resp.text
            httpx.delete(f"{base_url}/envs/{resp.json()['session_id']}", timeout=5.0)
        finally:
            await env.aclose()
            assert env._async_client is None

    try:
        asyncio.run(_run())
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        sock.close()


def test_benchmark_list_pilot_only_shows_five_pilots() -> None:
    """Finding #10: benchmark list --pilot-only must list only PILOT_TASK_IDS (5 tasks)."""
    runner = CliRunner()
    res = runner.invoke(cli_app, ["benchmark", "list", "--pilot-only"])
    assert res.exit_code == 0, res.output
    assert f"({len(PILOT_TASK_IDS)} Tasks)" in res.output
    for tid in PILOT_TASK_IDS:
        assert tid in res.output
