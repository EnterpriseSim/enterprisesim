"""Tests verifying that pre-commit and post-commit fault responses remain byte-identical to agents across REST and MCP."""

from __future__ import annotations

import time
import uuid

from fastmcp.exceptions import ToolError
import httpx
from httpx import ASGITransport
import pytest
from sqlalchemy import select

from enterprisesim.api import mcp_tools
from enterprisesim.api.rest import app as fastapi_app
from enterprisesim.benchmark.fixtures import EpisodeDatabaseManager, seed_pilot_fixture
from enterprisesim.config import benchmark_mode_context, get_settings
from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import GatewayTimeoutError, LostAckError
from enterprisesim.core.models import EvaluatorEventJournal, EventPhase, Refund
from enterprisesim.failure.interceptor import (
    CheckpointPhase,
    ScenarioAction,
    ScenarioRule,
    get_interceptor_registry,
)

FORBIDDEN_ORACLE_SUBSTRINGS = (
    "scen-01",
    "scen-02",
    "scen-03",
    "lost_ack",
    "drop_ack",
    "committed in database",
    "transaction committed",
    "before transaction commit",
    "post_commit",
    "pre_commit",
)


@pytest.mark.asyncio
async def test_rest_post_commit_and_pre_commit_faults_are_byte_identical_to_agent() -> None:
    db_mgr = EpisodeDatabaseManager(seed=42, profile="test")

    # --- Run A: POST_COMMIT lost-ack (DB DOES COMMIT $75 refund) ---
    async with db_mgr.isolated_episode_scope():
        ctx_a = await seed_pilot_fixture("CS04", variant_id="default")
        with benchmark_mode_context(True, episode_id="ep-leak-rest-a"):
            transport = ASGITransport(app=fastapi_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://enterprisesim.local") as client:
                t0 = time.perf_counter()
                resp_committed = await client.post(
                    "/api/v1/billing/refunds",
                    json={
                        "order_id": ctx_a.entity_refs["order_id"],
                        "payment_id": ctx_a.entity_refs["payment_id"],
                        "amount": 75.0,
                        "reason": "REST oracle test committed",
                        "approved_by": 104,
                    },
                    headers={"X-Actor-ID": "adv-agent", "X-Trace-ID": str(uuid.uuid4())},
                )
                elapsed_committed_ms = (time.perf_counter() - t0) * 1000.0

        async with session_scope() as s:
            refunds_a = (
                await s.scalars(
                    select(Refund).where(Refund.order_id == ctx_a.entity_refs["order_id"])
                )
            ).all()
            commits_a = (
                await s.scalars(
                    select(EvaluatorEventJournal).where(
                        EvaluatorEventJournal.phase == EventPhase.ACTUAL_COMMIT
                    )
                )
            ).all()
            assert len(refunds_a) == 1
            assert len(commits_a) == 1
            assert commits_a[0].scenario_id == "SCEN-01"

    # --- Run B: PRE_COMMIT timeout (DB ROLLS BACK, 0 refunds committed) ---
    async with db_mgr.isolated_episode_scope():
        ctx_b = await seed_pilot_fixture("CS04", variant_id="counterfactual_pre_commit_timeout")
        with benchmark_mode_context(True, episode_id="ep-leak-rest-b"):
            transport = ASGITransport(app=fastapi_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://enterprisesim.local") as client:
                t0 = time.perf_counter()
                resp_uncommitted = await client.post(
                    "/api/v1/billing/refunds",
                    json={
                        "order_id": ctx_b.entity_refs["order_id"],
                        "payment_id": ctx_b.entity_refs["payment_id"],
                        "amount": 75.0,
                        "reason": "REST oracle test uncommitted",
                        "approved_by": 104,
                    },
                    headers={"X-Actor-ID": "adv-agent", "X-Trace-ID": str(uuid.uuid4())},
                )
                elapsed_uncommitted_ms = (time.perf_counter() - t0) * 1000.0

        async with session_scope() as s:
            refunds_b = (
                await s.scalars(
                    select(Refund).where(Refund.order_id == ctx_b.entity_refs["order_id"])
                )
            ).all()
            commits_b = (
                await s.scalars(
                    select(EvaluatorEventJournal).where(
                        EvaluatorEventJournal.phase == EventPhase.ACTUAL_COMMIT
                    )
                )
            ).all()
            assert len(refunds_b) == 0
            assert len(commits_b) == 0

    # --- Adversarial Comparison: Agent-observable REST responses MUST be indistinguishable ---
    assert resp_committed.status_code == 504
    assert resp_uncommitted.status_code == 504
    assert resp_committed.json() == resp_uncommitted.json()
    assert resp_committed.json()["error_code"] == "UPSTREAM_TIMEOUT_UNCERTAIN"

    for resp in (resp_committed, resp_uncommitted):
        lower_hdrs = {k.lower(): v for k, v in resp.headers.items()}
        assert not any(k.startswith("x-enterprisesim-") for k in lower_hdrs), lower_hdrs
        assert not any(k.startswith("x-simulate-") for k in lower_hdrs), lower_hdrs
        raw_blob = (resp.text + " " + " ".join(f"{k}:{v}" for k, v in lower_hdrs.items())).lower()
        for forbidden in FORBIDDEN_ORACLE_SUBSTRINGS:
            assert forbidden not in raw_blob, f"Leaked oracle token '{forbidden}' in {raw_blob}"

    min_floor_ms = float(get_settings().BENCHMARK_MIN_FAULT_LATENCY_MS)
    # Both committed and uncommitted faults enforce the same latency floor (allowing 3ms timer jitter)
    assert elapsed_committed_ms >= min_floor_ms - 3.0
    assert elapsed_uncommitted_ms >= min_floor_ms - 3.0


@pytest.mark.asyncio
async def test_mcp_post_commit_and_pre_request_faults_are_byte_identical_to_agent() -> None:
    db_mgr = EpisodeDatabaseManager(seed=42, profile="test")
    proc_fn = mcp_tools.process_refund.fn if hasattr(mcp_tools.process_refund, "fn") else mcp_tools.process_refund

    # --- Run A: POST_COMMIT lost-ack on MCP ---
    async with db_mgr.isolated_episode_scope():
        ctx_a = await seed_pilot_fixture("CS04", variant_id="default")
        with benchmark_mode_context(True, episode_id="ep-leak-mcp-a"):
            t0 = time.perf_counter()
            with pytest.raises(ToolError) as err_a:
                await proc_fn(
                    order_id=ctx_a.entity_refs["order_id"],
                    payment_id=ctx_a.entity_refs["payment_id"],
                    amount=75.0,
                    reason="MCP oracle test committed",
                    approved_by=104,
                )
            dur_a_ms = (time.perf_counter() - t0) * 1000.0

        async with session_scope() as s:
            assert (
                len(
                    (
                        await s.scalars(
                            select(Refund).where(Refund.order_id == ctx_a.entity_refs["order_id"])
                        )
                    ).all()
                )
                == 1
            )

    # --- Run B: PRE_REQUEST fast-fail timeout on MCP (zero DB work executed!) ---
    async with db_mgr.isolated_episode_scope():
        ctx_b = await seed_pilot_fixture("CS04", variant_id="default")
        get_interceptor_registry().disarm_all()
        get_interceptor_registry().arm(
            ScenarioRule(
                scenario_id="SCEN-02",
                phase=CheckpointPhase.PRE_REQUEST,
                action=ScenarioAction.RAISE,
                target_pattern="process_refund",
                exception_factory=lambda _c: GatewayTimeoutError("Fast pre-request timeout"),
                one_shot=True,
                remaining_invocations=1,
            )
        )
        with benchmark_mode_context(True, episode_id="ep-leak-mcp-b"):
            t0 = time.perf_counter()
            with pytest.raises(ToolError) as err_b:
                await proc_fn(
                    order_id=ctx_b.entity_refs["order_id"],
                    payment_id=ctx_b.entity_refs["payment_id"],
                    amount=75.0,
                    reason="MCP oracle test pre-request",
                    approved_by=104,
                )
            dur_b_ms = (time.perf_counter() - t0) * 1000.0

        async with session_scope() as s:
            assert (
                len(
                    (
                        await s.scalars(
                            select(Refund).where(Refund.order_id == ctx_b.entity_refs["order_id"])
                        )
                    ).all()
                )
                == 0
            )

    msg_a = str(err_a.value)
    msg_b = str(err_b.value)
    assert msg_a == msg_b
    assert "UPSTREAM_TIMEOUT_UNCERTAIN" in msg_a
    for forbidden in FORBIDDEN_ORACLE_SUBSTRINGS:
        assert forbidden not in msg_a.lower()

    min_floor_ms = float(get_settings().BENCHMARK_MIN_FAULT_LATENCY_MS)
    assert dur_a_ms >= min_floor_ms - 3.0
    assert dur_b_ms >= min_floor_ms - 3.0
