"""Tests for evaluator port isolation, state SHA-256 hashing stability, and deterministic trace replay."""

import asyncio
import os
import uuid
import pytest
import httpx
from typer.testing import CliRunner

from enterprisesim.api.evaluator_api import evaluator_app
from enterprisesim.api.rest import app as rest_app
from enterprisesim.api.mcp_tools import mcp_app
from enterprisesim.cli import app as cli_app
from enterprisesim.core.database import session_scope
from enterprisesim.core.models import DBMutationType, EvaluatorEventJournal, EventPhase
from enterprisesim.evaluation.replay import (
    DeterministicReplayEngine,
    FastResetManager,
    ResetMode,
)


# ------------------------------------------------------------------
# 1. Evaluator API Privilege Isolation Stress Tests
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_evaluator_api_missing_auth():
    """Attack Port 9000 with missing authorization header -> must return 401."""
    transport = httpx.ASGITransport(app=evaluator_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        endpoints = [
            ("GET", "/journal"),
            ("GET", "/invariants/check"),
            ("GET", "/failures/active"),
            ("POST", "/failures/arm", {"scenario_id": "SCEN-01"}),
            ("POST", "/failures/disarm", {}),
            ("POST", "/replay", {"run_id": "test-run"}),
        ]
        for method, path, *rest in endpoints:
            body = rest[0] if rest else None
            resp = await client.request(method, path, json=body)
            assert resp.status_code == 401, f"{path} returned {resp.status_code}, expected 401"


@pytest.mark.asyncio
async def test_evaluator_api_invalid_token():
    """Attack Port 9000 with invalid Bearer token / X-Evaluator-Key -> must return 401."""
    transport = httpx.ASGITransport(app=evaluator_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        headers_bearer = {"Authorization": "Bearer totally-invalid-token-xyz"}
        headers_x_key = {"X-Evaluator-Key": "totally-invalid-token-xyz"}

        r1 = await client.get("/journal", headers=headers_bearer)
        assert r1.status_code == 401

        r2 = await client.get("/journal", headers=headers_x_key)
        assert r2.status_code == 401


@pytest.mark.asyncio
async def test_evaluator_api_forbidden_agent_role():
    """Attack Port 9000 with valid key but X-Actor-Role: AGENT -> must return 403."""
    transport = httpx.ASGITransport(app=evaluator_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        headers = {
            "Authorization": "Bearer eval-super-secret-key-2026",
            "X-Actor-Role": "AGENT",
        }
        resp = await client.get("/journal", headers=headers)
        assert resp.status_code == 403, f"Expected 403 Forbidden, got {resp.status_code}"

        resp_post = await client.post("/failures/arm", json={"scenario_id": "SCEN-01"}, headers=headers)
        assert resp_post.status_code == 403


@pytest.mark.asyncio
async def test_evaluator_api_forbidden_user_role():
    """Attack Port 9000 with valid key but X-Actor-Role: USER -> must return 403."""
    transport = httpx.ASGITransport(app=evaluator_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        headers = {
            "Authorization": "Bearer eval-super-secret-key-2026",
            "X-Actor-Role": "USER",
        }
        resp = await client.get("/invariants/check", headers=headers)
        assert resp.status_code == 403


@pytest.mark.asyncio
async def test_evaluator_isolation_from_rest_port():
    """Verify Port 8000 (standard REST) does NOT expose any evaluator routes."""
    transport = httpx.ASGITransport(app=rest_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        evaluator_routes = [
            "/journal",
            "/journal/sequence-check",
            "/invariants/check",
            "/failures/arm",
            "/failures/disarm",
            "/failures/active",
            "/replay",
            "/concurrency/barriers",
            "/api/v1/evaluator/journal",
            "/api/v1/evaluator/invariants/check",
        ]
        for route in evaluator_routes:
            resp = await client.get(route)
            assert resp.status_code == 404, f"REST Port 8000 exposed evaluator route {route} (status {resp.status_code})"


@pytest.mark.asyncio
async def test_evaluator_isolation_from_mcp_tools():
    """Verify Port 8001 (FastMCP) does NOT expose any evaluator tools."""
    tools = await mcp_app.list_tools()
    tool_names = [t.name for t in tools]
    eval_keywords = ["eval", "journal", "invariant", "replay", "barrier", "arm", "disarm"]
    leaked = [t for t in tool_names if any(k in t.lower() for k in eval_keywords)]
    assert len(leaked) == 0, f"Evaluator tools leaked into MCP: {leaked}"


# ------------------------------------------------------------------
# 2. Fast Reset & Deterministic Replay Engine Stress Tests
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fast_reset_latency_under_200ms():
    """Verify database reset latency across multiple consecutive resets satisfies <200ms."""
    mgr = FastResetManager()
    latencies = []
    for _ in range(5):
        lat = await mgr.reset(mode=ResetMode.TEMPLATE)
        latencies.append(lat)
        assert lat < 200.0, f"Template reset took {lat:.2f}ms (>200ms SLA limit)"


@pytest.mark.asyncio
async def test_replay_divergence_status_and_dbdiff():
    """Verify ReplayEngine flags divergences on changed status codes and divergent db diffs."""
    b_trace = uuid.uuid4()
    r_trace = uuid.uuid4()

    async with session_scope() as session:
        ev_base = EvaluatorEventJournal(
            trace_id=b_trace,
            phase=EventPhase.ACTUAL_COMMIT,
            actor_id="agent-test",
            actor_role="AGENT",
            department="sales",
            endpoint="/api/v1/orders",
            http_method="POST",
            request_payload={"order_id": 10},
            response_status=201,
            response_payload={"order_id": 10, "status": "CREATED"},
            db_table_name="orders",
            db_mutation_type=DBMutationType.INSERT,
            db_state_diff={"status": "CREATED", "total": "50.00"},
        )
        ev_replay = EvaluatorEventJournal(
            trace_id=r_trace,
            phase=EventPhase.ACTUAL_COMMIT,
            actor_id="agent-test",
            actor_role="AGENT",
            department="sales",
            endpoint="/api/v1/orders",
            http_method="POST",
            request_payload={"order_id": 10},
            response_status=500,  # Status code modified
            response_payload={"order_id": 10, "status": "CREATED"},
            db_table_name="orders",
            db_mutation_type=DBMutationType.INSERT,
            db_state_diff={"status": "FAILED", "total": "0.00"},  # DB diff divergent
        )
        session.add(ev_base)
        session.add(ev_replay)
        await session.commit()

    engine = DeterministicReplayEngine()
    diff = await engine.compare_traces(b_trace, r_trace)

    assert not diff.match
    assert diff.divergence_count == 2

    field_names = [d.field_name for d in diff.divergences]
    assert "response_status" in field_names
    assert "db_state_diff" in field_names

    # Verify step_index is accurate
    for d in diff.divergences:
        assert d.step_index == 0


@pytest.mark.asyncio
async def test_replay_divergence_altered_payloads_gap():
    """
    Important EMPIRICAL CHALLENGE: Verify whether altered request/response payloads are caught.
    This test verifies if ReplayEngine detects payload changes.
    """
    b_trace = uuid.uuid4()
    r_trace = uuid.uuid4()

    async with session_scope() as session:
        ev_base = EvaluatorEventJournal(
            trace_id=b_trace,
            phase=EventPhase.AGENT_INTENT,
            actor_id="agent-test",
            actor_role="AGENT",
            department="sales",
            endpoint="/api/v1/orders",
            http_method="POST",
            request_payload={"sku": "SKU-001", "qty": 1},
            response_status=200,
            response_payload={"status": "ACCEPTED"},
            db_table_name="orders",
            db_mutation_type=DBMutationType.INSERT,
            db_state_diff={"status": "PENDING"},
        )
        ev_replay = EvaluatorEventJournal(
            trace_id=r_trace,
            phase=EventPhase.AGENT_INTENT,
            actor_id="agent-test",
            actor_role="AGENT",
            department="sales",
            endpoint="/api/v1/orders",
            http_method="POST",
            request_payload={"sku": "SKU-999", "qty": 99999},  # Altered payload!
            response_status=200,
            response_payload={"status": "ALTERED_HACKED"},  # Altered response payload!
            db_table_name="orders",
            db_mutation_type=DBMutationType.INSERT,
            db_state_diff={"status": "PENDING"},
        )
        session.add(ev_base)
        session.add(ev_replay)
        await session.commit()

    engine = DeterministicReplayEngine()
    diff = await engine.compare_traces(b_trace, r_trace)

    # Note: In the current implementation of replay.py, request_payload and response_payload
    # are completely omitted from fields_to_compare, so diff.match is True and divergence_count is 0!
    # An adversarial challenge exposes this vulnerability:
    payload_fields = [d.field_name for d in diff.divergences]
    is_payload_checked = ("request_payload" in payload_fields or "response_payload" in payload_fields)
    assert is_payload_checked, (
        f"BUG CONFIRMED: DeterministicReplayEngine failed to detect altered payloads! "
        f"diff.match={diff.match}, divergences={diff.divergences}"
    )


# ------------------------------------------------------------------
# 3. CLI Boundary & Error Handling Stress Tests
# ------------------------------------------------------------------


def test_cli_negative_seed():
    runner = CliRunner()
    res = runner.invoke(cli_app, ["seed", "--seed", "-1"])
    assert res.exit_code == 2


def test_cli_unknown_profile():
    runner = CliRunner()
    res = runner.invoke(cli_app, ["seed", "--profile", "nonexistent"])
    assert res.exit_code == 2


def test_cli_out_of_range_port():
    runner = CliRunner()
    res = runner.invoke(cli_app, ["start", "--port", "99999"])
    assert res.exit_code == 2


def test_cli_missing_required_replay_arg():
    runner = CliRunner()
    res = runner.invoke(cli_app, ["replay"])
    assert res.exit_code == 2


def test_cli_malformed_replay_uuid():
    runner = CliRunner()
    res = runner.invoke(cli_app, ["replay", "--run-id", "not-a-uuid"])
    assert res.exit_code == 2


def test_cli_nonexistent_replay_uuid_runtime_error():
    runner = CliRunner()
    res = runner.invoke(cli_app, ["replay", "--run-id", "00000000-0000-0000-0000-000000000000"])
    assert res.exit_code != 0
    assert res.exit_code != 2  # Argument parsing succeeded, but failed at runtime
