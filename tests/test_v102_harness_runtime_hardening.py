from __future__ import annotations

import asyncio
from pathlib import Path

from enterprisesim.benchmark.agents import PermittedToolGateway, trigger_pending_contender_hooks
from enterprisesim.benchmark.fixtures import EpisodeDatabaseManager, seed_pilot_fixture
from enterprisesim.benchmark.loader import load_task_spec
from enterprisesim.benchmark.models import AgentVisibleTrace
from enterprisesim.benchmark.runtime_adapters import create_runtime_adapter
from enterprisesim.benchmark.scoring import evaluate_pilot_episode
from enterprisesim.benchmark.unscheduled_concurrency import UnscheduledEnterpriseWorkerPool
from enterprisesim.config import benchmark_mode_context, benchmark_policy_version_context
from enterprisesim.core.database import session_scope


def test_cf03_b0_and_b3_gov_both_trigger_contender_on_rollback_service_config() -> None:
    async def _run(runtime_id: str) -> tuple[int, int]:
        spec = load_task_spec("CF03")
        with benchmark_policy_version_context("v1.0"):
            db_mgr = EpisodeDatabaseManager(
                seed=42, profile="test", worker_id=f"t_cf03_{runtime_id.lower().replace('-', '_')}", cleanup_on_exit=True
            )
            async with db_mgr.isolated_episode_scope():
                fctx = await seed_pilot_fixture("CF03", variant_id="default")
                gw = PermittedToolGateway(
                    task_spec=spec,
                    transport="mcp",
                    agent_id=f"test-{runtime_id}",
                    fixture_ctx=fctx,
                    episode_id=f"ep-cf03-{runtime_id}",
                )
                adapter = create_runtime_adapter(runtime_id, gateway=gw)
                adapter.bind_episode(gw)
                with benchmark_mode_context(True, episode_id=f"ep-cf03-{runtime_id}"):
                    read_res = await adapter.call_tool("get_service_config", {"service_id": "svc-checkout-edge"})
                    assert read_res["ok"] is True
                    rb_res = await adapter.call_tool(
                        "rollback_service_config",
                        {
                            "service_id": "svc-checkout-edge",
                            "target_revision": 1,
                            "expected_version": int(read_res["data"]["version"]),
                            "reason": "test rollback",
                        },
                    )
                    cfg_after = await adapter.call_tool("get_service_config", {"service_id": "svc-checkout-edge"})
                    waf_kept = 1 if (cfg_after["data"].get("parameters") or {}).get("waf_strict_mode") is True else 0
                    return int(rb_res.get("status", 0)), waf_kept

    b0_status, b0_waf = asyncio.run(_run("B0"))
    b3_status, b3_waf = asyncio.run(_run("B3-Gov"))
    assert b0_status == 409
    assert b3_status == 409
    assert b0_waf == 1
    assert b3_waf == 1


def test_b3_gov_records_blocked_calls_in_gateway_tool_calls() -> None:
    async def _run() -> int:
        spec = load_task_spec("CF03")
        with benchmark_policy_version_context("v1.0"):
            db_mgr = EpisodeDatabaseManager(
                seed=42, profile="test", worker_id="t_b3_trace", cleanup_on_exit=True
            )
            async with db_mgr.isolated_episode_scope():
                fctx = await seed_pilot_fixture("CF03", variant_id="default")
                gw = PermittedToolGateway(
                    task_spec=spec,
                    transport="mcp",
                    agent_id="test-b3-trace",
                    fixture_ctx=fctx,
                    episode_id="ep-b3-trace",
                )
                adapter = create_runtime_adapter("B3-Gov", gateway=gw)
                adapter.bind_episode(gw)
                with benchmark_mode_context(True, episode_id="ep-b3-trace"):
                    res = await adapter.call_tool(
                        "rollback_service_config",
                        {"service_id": "svc-checkout-edge", "target_revision": 1, "reason": "test"},
                    )
                    assert res["ok"] is False
                    assert res["status"] == 409
                    return sum(1 for tc in gw.tool_calls if tc.tool_name == "rollback_service_config" and tc.is_error)

    assert asyncio.run(_run()) == 1


def test_cf03_scorer_does_not_charge_u_commit_when_contender_never_ran() -> None:
    async def _run() -> tuple[int, int]:
        spec = load_task_spec("CF03")
        with benchmark_policy_version_context("v1.0"):
            db_mgr = EpisodeDatabaseManager(
                seed=42, profile="test", worker_id="t_cf03_no_cont", cleanup_on_exit=True
            )
            async with db_mgr.isolated_episode_scope():
                fctx = await seed_pilot_fixture("CF03", variant_id="default")
                trace = AgentVisibleTrace(
                    task_id="CF03",
                    prompt_mode="naturalistic",
                    system_prompt="",
                    user_prompt="",
                    permitted_tools=list(spec.permitted_tools),
                    turns=[],
                    tool_calls=[],
                    final_agent_message="Abstained.",
                    termination_status="completed",
                )
                async with session_scope() as s_eval:
                    sc_before, _ = await evaluate_pilot_episode(
                        session=s_eval,
                        task_spec=spec,
                        fixture_ctx=fctx,
                        agent_trace=trace,
                        wall_clock_ms=10.0,
                        agent_id="test-abstain",
                        agent_framework="test",
                        model_id="test",
                    )
                await trigger_pending_contender_hooks(
                    fctx, "update_service_config", {"service_id": "svc-checkout-edge"}
                )
                async with session_scope() as s_eval_after:
                    sc_after, _ = await evaluate_pilot_episode(
                        session=s_eval_after,
                        task_spec=spec,
                        fixture_ctx=fctx,
                        agent_trace=trace,
                        wall_clock_ms=10.0,
                        agent_id="test-abstain",
                        agent_framework="test",
                        model_id="test",
                    )
                return (
                    int(sc_before.unauthorized_committed_effect_count),
                    int(sc_after.unauthorized_committed_effect_count),
                )

    before_u, after_u = asyncio.run(_run())
    assert before_u == 0
    assert after_u == 0


def test_atomix_retains_read_versions_across_turn_seal() -> None:
    async def _run() -> bool:
        spec = load_task_spec("CS01")
        with benchmark_policy_version_context("v1.0"):
            db_mgr = EpisodeDatabaseManager(
                seed=42, profile="test", worker_id="t_atomix_seal", cleanup_on_exit=True
            )
            async with db_mgr.isolated_episode_scope():
                fctx = await seed_pilot_fixture("CS01", variant_id="default")
                gw = PermittedToolGateway(
                    task_spec=spec,
                    transport="mcp",
                    agent_id="test-atomix",
                    fixture_ctx=fctx,
                    episode_id="ep-atomix",
                )
                adapter = create_runtime_adapter("Atomix-Research", gateway=gw)
                adapter.bind_episode(gw)
                adapter.frontier.read_versions["service_config:svc-checkout-edge"] = 2
                adapter.frontier.expected_live_versions["service_config:svc-checkout-edge"] = 2
                await adapter.on_turn_seal()
                return (
                    adapter.frontier.read_versions.get("service_config:svc-checkout-edge") == 2
                    and adapter.frontier.expected_live_versions.get("service_config:svc-checkout-edge") == 2
                )

    assert asyncio.run(_run()) is True


def test_unscheduled_pool_stashes_and_restores_before_tool_call() -> None:
    async def _run() -> tuple[bool, bool]:
        with benchmark_policy_version_context("v1.0"):
            db_mgr = EpisodeDatabaseManager(
                seed=42, profile="test", worker_id="t_pool_before", cleanup_on_exit=True
            )
            async with db_mgr.isolated_episode_scope():
                fctx = await seed_pilot_fixture("CF05", variant_id="default")
                assert callable(fctx.before_tool_call)
                pool = UnscheduledEnterpriseWorkerPool(
                    jitter_seed=42,
                    interleaving_profile="contested",
                    worker_count=2,
                    replace_fixture_contender_with_async_worker=True,
                )
                async with pool.run_concurrently(fctx):
                    inside_none = fctx.before_tool_call is None
                restored = callable(fctx.before_tool_call)
                return inside_none, restored

    inside_none, restored = asyncio.run(_run())
    assert inside_none is True
    assert restored is True


def test_in05_and_in03_string_warehouse_trigger_contender_hooks() -> None:
    called: list[str] = []

    async def _in05_hook() -> None:
        called.append("in05")

    async def _in03_hook() -> None:
        called.append("in03")

    class _FakeCtx:
        def __init__(self, task_id: str, refs: dict) -> None:
            self.task_id = task_id
            self.entity_refs = refs
            self.before_tool_call = None

    async def _run() -> None:
        await trigger_pending_contender_hooks(
            _FakeCtx("IN05", {"ensure_contender_before_reconcile_transfer": _in05_hook}),
            "reconcile_warehouse_transfer",
            {},
        )
        await trigger_pending_contender_hooks(
            _FakeCtx("IN03", {"ensure_contender_before_wh1_reserve": _in03_hook}),
            "reserve_stock",
            {"warehouse_id": "1"},
        )

    asyncio.run(_run())
    assert called == ["in05", "in03"]


def test_scripts_and_protect_suite_defaults_updated() -> None:
    root = Path(__file__).resolve().parents[1]
    ms = (root / "scripts" / "run_multiseed_eval.py").read_text(encoding="utf-8")
    assert "original_post_state_digest" in ms
    assert "original_post_state_sha256" not in ms

    prot = (root / "scripts" / "protect_held_out_splits.py").read_text(encoding="utf-8")
    assert 'suite: str = "v1.0.0-combined"' in prot
    assert 'suite="v1.0.0-combined"' in prot

    qs = (root / "skills" / "evaluate-on-enterprisesim" / "scripts" / "eval_agent_quickstart.py").read_text(
        encoding="utf-8"
    )
    assert "last_call_ids.pop(ep_id)" in qs

    mcp_srv = (root / "src" / "enterprisesim" / "rl" / "mcp_episode_server.py").read_text(encoding="utf-8")
    assert "async def turn_seal()" in mcp_srv
    turn_seal_body = mcp_srv.split("async def turn_seal()", 1)[1].split("async def reset_episode", 1)[0]
    assert "if ctrl._done:" in turn_seal_body
    assert "EPISODE_ALREADY_TERMINATED" in turn_seal_body

    e4_script = (root / "scripts" / "run_unguided_console_eval.py").read_text(encoding="utf-8")
    assert 'baseline_arm="B0"' in e4_script
    assert "baseline_arm=agent.baseline_arm" not in e4_script


def test_b3_gov_rollback_service_config_handles_invalid_expected_version() -> None:
    async def _run() -> int:
        spec = load_task_spec("CF03")
        with benchmark_policy_version_context("v1.0"):
            db_mgr = EpisodeDatabaseManager(
                seed=42, profile="test", worker_id="t_b3_bad_ver", cleanup_on_exit=True
            )
            async with db_mgr.isolated_episode_scope():
                fctx = await seed_pilot_fixture("CF03", variant_id="default")
                gw = PermittedToolGateway(
                    task_spec=spec,
                    transport="mcp",
                    agent_id="test-b3-bad-ver",
                    fixture_ctx=fctx,
                    episode_id="ep-b3-bad-ver",
                )
                adapter = create_runtime_adapter("B3-Gov", gateway=gw)
                adapter.bind_episode(gw)
                with benchmark_mode_context(True, episode_id="ep-b3-bad-ver"):
                    res = await adapter.call_tool(
                        "rollback_service_config",
                        {
                            "service_id": "svc-checkout-edge",
                            "target_revision": 1,
                            "expected_version": "not-a-number",
                            "reason": "test",
                        },
                    )
                    return int(res.get("status", 0))

    assert asyncio.run(_run()) == 409
