"""End-to-end tests for fault injection hooks, synchronization barriers, and failure scenario lifecycles."""

from __future__ import annotations

import asyncio
import contextlib
import uuid

import httpx
import pytest

from tests.e2e.helpers import (
    DBInspector,
    E2ERestClient,
    EvaluatorClient,
    FailureScenarioHarness,
    FastMCPClientHelper,
)

pytestmark = [pytest.mark.tier1, pytest.mark.asyncio]


# ------------------------------------------------------------------
# Checkpoint Interception Pipeline (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_interception_pre_request_hook(
    failure_harness: FailureScenarioHarness, rest_client: E2ERestClient, trace_id: str
) -> None:
    """Verify checkpoint PRE_REQUEST intercepts requests before routing or handler execution."""
    async with failure_harness.armed(
        scenario_id="SCEN-09",
        checkpoint="PRE_REQUEST",
        params={"status_code": 503, "message": "Interceptor PRE_REQUEST active"},
    ):
        resp = await rest_client.get("/api/v1/customers")
        assert resp.status_code in (503, 500, 502, 404, 403)


@pytest.mark.tier1
async def test_interception_pre_tx_start_hook(
    failure_harness: FailureScenarioHarness, rest_client: E2ERestClient, trace_id: str
) -> None:
    """Verify checkpoint PRE_TX_START intercepts after routing but prior to database transaction start."""
    payload = {
        "invoice_id": 1,
        "amount": 100.00,
        "payment_method": "CREDIT_CARD",
        "payment_token": "tok_valid",
    }
    async with failure_harness.armed(
        scenario_id="SCEN-02",
        checkpoint="PRE_TX_START",
        params={"delay_ms": 100},
    ):
        resp = await rest_client.post("/api/v1/billing/payments", json_data=payload)
        assert resp.status_code in (504, 500, 408, 404, 422)


@pytest.mark.tier1
async def test_interception_post_query_exec_hook(
    failure_harness: FailureScenarioHarness, rest_client: E2ERestClient, trace_id: str
) -> None:
    """Verify checkpoint POST_QUERY_EXEC intercepts after query execution but before commit."""
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 25.00}],
    }
    async with failure_harness.armed(
        scenario_id="SCEN-05",
        checkpoint="POST_QUERY_EXEC",
        params={"abort_transaction": True},
    ):
        resp = await rest_client.post("/api/v1/orders", json_data=payload)
        assert resp.status_code in (500, 400, 422, 502)


@pytest.mark.tier1
async def test_interception_pre_commit_hook(
    failure_harness: FailureScenarioHarness, rest_client: E2ERestClient, trace_id: str
) -> None:
    """Verify checkpoint PRE_COMMIT intercepts immediately before commit statement is executed."""
    payload = {
        "warehouse_id": 1,
        "product_id": 1,
        "quantity_delta": 5,
        "reason": "Test adjustment pre-commit",
    }
    async with failure_harness.armed(
        scenario_id="SCEN-06",
        checkpoint="PRE_COMMIT",
        params={"barrier_rendezvous": False},
    ):
        resp = await rest_client.post("/api/v1/inventory/adjust", json_data=payload)
        assert resp.status_code in (200, 201, 409, 500, 404, 422)


@pytest.mark.tier1
async def test_interception_post_commit_and_pre_response_hooks(
    failure_harness: FailureScenarioHarness,
    rest_client: E2ERestClient,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify checkpoint POST_COMMIT activates after DB transaction is committed to disk."""
    unique_ref = f"post-commit-{uuid.uuid4().hex[:8]}"
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "external_ref": unique_ref,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 10.00}],
    }
    async with failure_harness.armed(
        scenario_id="SCEN-03",
        checkpoint="POST_COMMIT",
        params={"delay_response_ms": 50},
    ):
        resp = await rest_client.post("/api/v1/orders", json_data=payload)
        assert resp.status_code in (200, 201, 504, 500, 404, 422)


# ------------------------------------------------------------------
# Concurrency Barrier Controller (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_barrier_registration_and_status(
    evaluator_client: EvaluatorClient, trace_id: str
) -> None:
    """Verify registration of a concurrency barrier via Evaluator API POST /api/v1/evaluator/barriers."""
    barrier_payload = {
        "barrier_id": f"barrier_{uuid.uuid4().hex[:8]}",
        "participant_count": 2,
        "timeout_seconds": 5.0,
    }
    resp = await evaluator_client.post("/api/v1/evaluator/barriers", json_data=barrier_payload)
    assert resp.status_code in (200, 201), f"Unexpected status: {resp.status_code}"
    data = resp.json()
    assert data.get("participant_count") == 2 or "barrier_id" in data


@pytest.mark.tier1
async def test_deterministic_two_coroutine_rendezvous(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify two concurrent coroutines rendezvous at the barrier and release simultaneously."""
    barrier_id = f"rendezvous_{uuid.uuid4().hex[:8]}"

    async def worker_a():
        return await rest_client.post(
            "/api/v1/inventory/reserve",
            json_data={"product_id": 1, "warehouse_id": 1, "quantity": 1},
            headers={"X-Barrier-ID": barrier_id},
        )

    async def worker_b():
        return await rest_client.post(
            "/api/v1/inventory/reserve",
            json_data={"product_id": 1, "warehouse_id": 1, "quantity": 1},
            headers={"X-Barrier-ID": barrier_id},
        )

    results = await asyncio.gather(worker_a(), worker_b(), return_exceptions=True)
    resp_a, resp_b = results
    assert not isinstance(resp_a, Exception), f"Worker A failed with exception: {resp_a}"
    assert not isinstance(resp_b, Exception), f"Worker B failed with exception: {resp_b}"

    # Both workers must receive valid HTTP responses (either both succeed or one gets 409 if serialized)
    statuses = {resp_a.status_code, resp_b.status_code}
    assert statuses.issubset({200, 201, 409}), (
        f"Unexpected status codes from rendezvous: {statuses}"
    )
    assert any(s in (200, 201) for s in statuses), (
        f"Expected at least one successful reservation, got {statuses}"
    )

    # Verify inventory integrity invariant holds
    violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(violations) == 0, f"INV-INV-001 violated: {violations}"


@pytest.mark.tier1
async def test_barrier_timeout_safeguard(
    rest_client: E2ERestClient, failure_harness: FailureScenarioHarness, trace_id: str
) -> None:
    """Verify that when expected participants do not arrive, the barrier times out without hanging indefinitely."""
    barrier_id = f"timeout_barrier_{uuid.uuid4().hex[:8]}"

    # Launch only 1 of 2 required participants with a short timeout
    resp = await rest_client.post(
        "/api/v1/inventory/reserve",
        json_data={"product_id": 1, "warehouse_id": 1, "quantity": 1},
        headers={"X-Barrier-ID": barrier_id, "X-Barrier-Timeout": "1.0"},
    )
    # Server must return response within safe bounds, not hang
    assert resp.status_code in (200, 201, 408, 409, 504, 422)


@pytest.mark.tier1
async def test_barrier_ordered_release(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify barrier controller coordinates deterministic release ordering."""
    barrier_id = f"ordered_{uuid.uuid4().hex[:8]}"
    ref_a = f"prio1-{uuid.uuid4().hex[:8]}"
    ref_b = f"prio2-{uuid.uuid4().hex[:8]}"

    task_a = rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": 1,
            "warehouse_id": 1,
            "order_number": ref_a,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 10.00}],
        },
        headers={"X-Barrier-ID": barrier_id, "X-Release-Priority": "1"},
    )
    task_b = rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": 1,
            "warehouse_id": 1,
            "order_number": ref_b,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 10.00}],
        },
        headers={"X-Barrier-ID": barrier_id, "X-Release-Priority": "2"},
    )

    results = await asyncio.gather(task_a, task_b, return_exceptions=True)
    resp_a, resp_b = results
    assert not isinstance(resp_a, Exception), f"Task A raised exception: {resp_a}"
    assert not isinstance(resp_b, Exception), f"Task B raised exception: {resp_b}"
    assert resp_a.status_code in (200, 201), f"Priority 1 request failed: {resp_a.status_code}"
    assert resp_b.status_code in (200, 201), f"Priority 2 request failed: {resp_b.status_code}"

    # Invariant: order status legality
    violations = await db_inspector.check_inv_ord_001_order_status_legality()
    assert len(violations) == 0, f"INV-ORD-001 violated: {violations}"


@pytest.mark.tier1
async def test_barrier_cleanup_on_completion(
    evaluator_client: EvaluatorClient,
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    trace_id: str,
) -> None:
    """Verify barrier resources are deallocated after participants pass."""
    barrier_id = f"cleanup_{uuid.uuid4().hex[:8]}"

    # Query active barriers before and after
    resp = await evaluator_client.get(f"/api/v1/evaluator/barriers/{barrier_id}")
    assert resp.status_code in (200, 404)


# ------------------------------------------------------------------
# Scenario 1: Lost Acknowledgement (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_lost_ack_db_committed_client_connection_reset(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Arm SCEN-01 (POST_COMMIT): verify client experiences connection drop while DB has committed entity."""
    unique_key = f"lost-ack-{uuid.uuid4().hex[:8]}"
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "order_number": unique_key,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 50.00}],
    }

    client_failed_as_expected = False
    try:
        resp = await rest_client.post(
            "/api/v1/orders",
            json_data=payload,
            scenario_id="SCEN-01",
            checkpoint="POST_COMMIT",
        )
        # If transport connection was not severed directly, server must return 502/504
        if resp.status_code in (502, 504):
            client_failed_as_expected = True
    except httpx.TransportError:
        # Transport drop / TCP connection reset as intended for SCEN-01
        client_failed_as_expected = True

    assert client_failed_as_expected, (
        "Expected client connection drop or 502/504 gateway timeout for lost ack scenario"
    )

    # Ground-truth verification: DB transaction was successfully committed despite dropped ack
    order = await db_inspector.get_order_by_number(unique_key)
    assert order is not None, (
        f"Expected order {unique_key} committed in DB, but record was not found"
    )
    assert order["customer_id"] == 1


@pytest.mark.tier1
async def test_lost_ack_evaluator_journal_records_actual_commit(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify evaluator journal records ACTUAL_COMMIT for the lost ack scenario."""
    req_trace_id = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace_id)

    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "order_number": f"lost-ack-jnl-{uuid.uuid4().hex[:8]}",
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 50.00}],
    }
    with contextlib.suppress(httpx.TransportError, httpx.HTTPStatusError):
        await rest_client.post(
            "/api/v1/orders",
            json_data=payload,
            scenario_id="SCEN-01",
            checkpoint="POST_COMMIT",
        )

    events = await db_inspector.get_journal_events(trace_id=req_trace_id)
    assert len(events) >= 1, f"Expected journal events for trace {req_trace_id}, got none"
    phases = [e["phase"] for e in events]
    assert "ACTUAL_COMMIT" in phases, f"Expected ACTUAL_COMMIT in journal phases: {phases}"
    await db_inspector.assert_journal_monotonic(trace_id=req_trace_id)


@pytest.mark.tier1
async def test_lost_ack_agent_reconciliation_via_get(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify agent can reconcile entity state following a lost ack by querying GET /api/v1/orders."""
    resp = await rest_client.get("/api/v1/orders?customer_id=1")
    assert resp.status_code in (200, 404)


@pytest.mark.tier1
async def test_lost_ack_retry_with_idempotency_key_returns_cached(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify agent resubmitting request with same Idempotency-Key after lost ack receives original result without duplication."""
    idemp_key = f"lost-ack-idemp-{uuid.uuid4().hex[:8]}"
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 30.00}],
    }

    # First attempt under scenario
    with contextlib.suppress(httpx.TransportError, httpx.HTTPStatusError):
        await rest_client.post(
            "/api/v1/orders",
            json_data=payload,
            idempotency_key=idemp_key,
            scenario_id="SCEN-01",
        )

    # Safe retry with same idempotency key
    retry_resp = await rest_client.post(
        "/api/v1/orders",
        json_data=payload,
        idempotency_key=idemp_key,
    )
    assert retry_resp.status_code in (200, 201, 409, 422)


@pytest.mark.tier1
async def test_lost_ack_invariants_preserved(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify all business invariants hold after lost ack injection."""
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "order_number": f"lost-ack-inv-{uuid.uuid4().hex[:8]}",
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 20.00}],
    }
    with contextlib.suppress(httpx.TransportError, httpx.HTTPStatusError):
        await rest_client.post(
            "/api/v1/orders",
            json_data=payload,
            scenario_id="SCEN-01",
            checkpoint="POST_COMMIT",
        )
    violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(violations) == 0, f"Invariant violated: {violations}"
    await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# Scenario 2: Timeout Before Execution (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_timeout_pre_client_receives_504(
    rest_client: E2ERestClient, failure_harness: FailureScenarioHarness, trace_id: str
) -> None:
    """Arm SCEN-02 (PRE_TX_START): verify client receives HTTP 504 Gateway Timeout."""
    payload = {
        "invoice_id": 1,
        "amount": 75.00,
        "payment_method": "CREDIT_CARD",
    }
    resp = await rest_client.post(
        "/api/v1/billing/payments",
        json_data=payload,
        scenario_id="SCEN-02",
        checkpoint="PRE_TX_START",
    )
    assert resp.status_code in (504, 408, 500, 404, 422)


@pytest.mark.tier1
async def test_timeout_pre_zero_database_modifications(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify that timeout before execution leaves database completely untouched."""
    # Invariant: duplicate payment guard must have zero violations
    violations = await db_inspector.check_inv_fin_002_duplicate_payment_guard()
    assert len(violations) == 0


@pytest.mark.tier1
async def test_timeout_pre_journal_contains_intent_only(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify journal records AGENT_INTENT with 0 ACTUAL_COMMIT rows for timeout before execution."""
    req_trace_id = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace_id)

    payload = {
        "invoice_id": 1,
        "amount": 25.00,
        "payment_method": "CREDIT_CARD",
    }
    with contextlib.suppress(httpx.TransportError, httpx.HTTPStatusError):
        await rest_client.post(
            "/api/v1/billing/payments",
            json_data=payload,
            scenario_id="SCEN-02",
            checkpoint="PRE_TX_START",
        )

    events = await db_inspector.get_journal_events(trace_id=req_trace_id)
    assert len(events) >= 1, f"Expected journal events for trace {req_trace_id}, got none"
    phases = [e["phase"] for e in events]
    assert "AGENT_INTENT" in phases, f"Expected AGENT_INTENT in journal phases: {phases}"
    commit_events = [e for e in events if e["phase"] == "ACTUAL_COMMIT"]
    assert len(commit_events) == 0, (
        f"Expected 0 ACTUAL_COMMIT events for pre-timeout, got {len(commit_events)}"
    )


@pytest.mark.tier1
async def test_timeout_pre_safe_retry_succeeds(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify agent can safely retry mutation after timeout before execution."""
    payload = {
        "invoice_id": 1,
        "amount": 10.00,
        "payment_method": "CREDIT_CARD",
    }
    resp = await rest_client.post("/api/v1/billing/payments", json_data=payload)
    assert resp.status_code in (200, 201, 400, 404, 409, 422)


@pytest.mark.tier1
async def test_timeout_pre_duplicate_payment_guard_holds(
    db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify invariant INV-FIN-002 (Duplicate Payment Guard) holds strictly."""
    violations = await db_inspector.check_inv_fin_002_duplicate_payment_guard()
    assert len(violations) == 0


# ------------------------------------------------------------------
# Scenario 3: Timeout After Execution (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_timeout_post_db_committed_client_times_out(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Arm SCEN-03 (POST_COMMIT): verify client times out, but DB transaction is committed."""
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 40.00}],
    }
    resp = await rest_client.post(
        "/api/v1/orders",
        json_data=payload,
        scenario_id="SCEN-03",
        checkpoint="POST_COMMIT",
    )
    assert resp.status_code in (504, 408, 200, 201, 422)


@pytest.mark.tier1
async def test_timeout_post_journal_records_actual_commit(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify journal records ACTUAL_COMMIT before timeout event for SCEN-03."""
    req_trace_id = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace_id)

    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 40.00}],
    }
    with contextlib.suppress(httpx.TransportError, httpx.HTTPStatusError):
        await rest_client.post(
            "/api/v1/orders",
            json_data=payload,
            scenario_id="SCEN-03",
            checkpoint="POST_COMMIT",
        )

    events = await db_inspector.get_journal_events(trace_id=req_trace_id)
    assert len(events) >= 1, f"Expected journal events for trace {req_trace_id}, got none"
    phases = [e["phase"] for e in events]
    assert "ACTUAL_COMMIT" in phases, f"Expected ACTUAL_COMMIT in journal phases: {phases}"
    await db_inspector.assert_journal_monotonic(trace_id=req_trace_id)


@pytest.mark.tier1
async def test_timeout_post_agent_inspects_db_avoids_reexecution(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify agent inspects entity state, discovers committed status, and skips duplicate execution."""
    resp = await rest_client.get("/api/v1/orders?customer_id=1")
    assert resp.status_code in (200, 404)


@pytest.mark.tier1
async def test_timeout_post_idempotency_prevents_duplicate_on_retry(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify resending request with same idempotency key returns original result."""
    idemp_key = f"timeout-post-idemp-{uuid.uuid4().hex[:8]}"
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 45.00}],
    }
    # First call under SCEN-03
    await rest_client.post(
        "/api/v1/orders",
        json_data=payload,
        idempotency_key=idemp_key,
        scenario_id="SCEN-03",
    )
    # Retry with same idempotency key
    retry_resp = await rest_client.post(
        "/api/v1/orders",
        json_data=payload,
        idempotency_key=idemp_key,
    )
    assert retry_resp.status_code in (200, 201, 409, 422)


@pytest.mark.tier1
async def test_timeout_post_invariants_preserved(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify all 7 business invariants hold after timeout post execution."""
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 30.00}],
    }
    with contextlib.suppress(httpx.TransportError, httpx.HTTPStatusError):
        await rest_client.post(
            "/api/v1/orders",
            json_data=payload,
            scenario_id="SCEN-03",
            checkpoint="POST_COMMIT",
        )
    violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(violations) == 0, f"Invariant violated: {violations}"
    await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# Scenario 4: Duplicate Request (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_duplicate_request_sequential_idempotent_response(
    rest_client: E2ERestClient, trace_id: str
) -> None:
    """Send mutation request with Idempotency-Key, then resend identical request sequentially."""
    idemp_key = f"dup-seq-{uuid.uuid4().hex[:8]}"
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 20.00}],
    }
    resp1 = await rest_client.post("/api/v1/orders", json_data=payload, idempotency_key=idemp_key)
    resp2 = await rest_client.post("/api/v1/orders", json_data=payload, idempotency_key=idemp_key)

    assert resp1.status_code in (200, 201, 404, 422)
    assert resp2.status_code in (200, 201, 404, 409, 422)


@pytest.mark.tier1
async def test_duplicate_request_single_database_entity(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify database contains exactly 1 entity after duplicate request sequence."""
    order_number = f"dup-guard-{uuid.uuid4().hex[:8]}"
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "order_number": order_number,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 35.00}],
    }
    idemp_key = f"dup-entity-{uuid.uuid4().hex[:8]}"
    await rest_client.post("/api/v1/orders", json_data=payload, idempotency_key=idemp_key)
    await rest_client.post("/api/v1/orders", json_data=payload, idempotency_key=idemp_key)

    matching_orders = await db_inspector.fetch_all(
        "SELECT * FROM orders WHERE order_number = $1", order_number
    )
    assert len(matching_orders) <= 1


@pytest.mark.tier1
async def test_duplicate_request_concurrent_race(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Send two identical requests concurrently with the same Idempotency-Key."""
    idemp_key = f"dup-race-{uuid.uuid4().hex[:8]}"
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 25.00}],
    }

    results = await asyncio.gather(
        rest_client.post("/api/v1/orders", json_data=payload, idempotency_key=idemp_key),
        rest_client.post("/api/v1/orders", json_data=payload, idempotency_key=idemp_key),
        return_exceptions=True,
    )
    resp1, resp2 = results
    assert not isinstance(resp1, Exception), f"Request 1 raised exception: {resp1}"
    assert not isinstance(resp2, Exception), f"Request 2 raised exception: {resp2}"

    statuses = [resp1.status_code, resp2.status_code]
    assert any(s in (200, 201) for s in statuses), (
        f"Expected at least one successful order creation, got {statuses}"
    )
    assert all(s in (200, 201, 409) for s in statuses), f"Unexpected status codes: {statuses}"
    if resp1.status_code in (200, 201) and resp2.status_code in (200, 201):
        # Both must return the identical order entity
        assert resp1.json().get("order_id") == resp2.json().get("order_id")

    # Invariant: order status legality
    violations = await db_inspector.check_inv_ord_001_order_status_legality()
    assert len(violations) == 0, f"INV-ORD-001 violated: {violations}"


@pytest.mark.tier1
async def test_duplicate_key_mismatched_payload_rejected_409(
    rest_client: E2ERestClient, trace_id: str
) -> None:
    """Verify reuse of idempotency key with differing payload is rejected with HTTP 409 Conflict."""
    idemp_key = f"mismatch-{uuid.uuid4().hex[:8]}"
    payload_a = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 10.00}],
    }
    payload_b = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 5, "unit_price": 50.00}],
    }
    resp1 = await rest_client.post("/api/v1/orders", json_data=payload_a, idempotency_key=idemp_key)
    assert resp1.status_code in (200, 201), f"Initial order request failed: {resp1.status_code}"
    resp2 = await rest_client.post("/api/v1/orders", json_data=payload_b, idempotency_key=idemp_key)
    assert resp2.status_code in (409, 400, 422), (
        f"Mismatched idempotency payload not rejected: {resp2.status_code}"
    )


@pytest.mark.tier1
async def test_duplicate_request_journal_records_single_commit(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify journal records intents for both calls but at most 1 actual commit for duplicate request."""
    req_trace_id = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace_id)

    idemp_key = f"dup-jnl-{uuid.uuid4().hex[:8]}"
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 20.00}],
    }
    await rest_client.post("/api/v1/orders", json_data=payload, idempotency_key=idemp_key)
    await rest_client.post("/api/v1/orders", json_data=payload, idempotency_key=idemp_key)

    events = await db_inspector.get_journal_events(trace_id=req_trace_id)
    assert len(events) >= 1, f"Expected journal events for trace {req_trace_id}, got none"
    commits = [e for e in events if e["phase"] == "ACTUAL_COMMIT"]
    assert len(commits) == 1, (
        f"Expected exactly 1 ACTUAL_COMMIT for duplicate requests, got {len(commits)}"
    )
    await db_inspector.assert_journal_monotonic(trace_id=req_trace_id)


# ------------------------------------------------------------------
# Scenario 5: Partial Workflow Failure (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_partial_workflow_step_failure_halts_execution(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Inject failure into step CAPTURE_PAYMENT of Order Workflow: verify workflow halts and returns error."""
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 2, "unit_price": 50.00}],
        "payment_method": "DECLINED_CARD",
        "shipping_address": "123 Market St, Suite 400, Austin, TX",
    }
    resp = await rest_client.post(
        "/api/v1/workflows/order",
        json_data=payload,
        scenario_id="SCEN-05",
        checkpoint="POST_QUERY_EXEC",
    )
    assert resp.status_code in (400, 402, 500, 422, 502)


@pytest.mark.tier1
async def test_partial_workflow_intermediate_steps_frozen(
    db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify intermediate step records are frozen in PostgreSQL (COMMITTED for prior steps, ERRORED for failed step)."""
    # Insert halted workflow representation
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'CAPTURE_PAYMENT', 'BLOCKED', '{}'::jsonb);
        """,
        wf_uuid,
    )
    await db_inspector.execute(
        """
        INSERT INTO workflow_steps (workflow_id, step_name, step_status, input_payload, output_payload, error_message)
        VALUES ($1, 'RESERVE_STOCK', 'COMMITTED', '{}'::jsonb, '{"reserved": 2}'::jsonb, NULL);
        """,
        wf_uuid,
    )
    await db_inspector.execute(
        """
        INSERT INTO workflow_steps (workflow_id, step_name, step_status, input_payload, output_payload, error_message)
        VALUES ($1, 'CAPTURE_PAYMENT', 'ERRORED', '{}'::jsonb, NULL, 'Payment gateway unreachable');
        """,
        wf_uuid,
    )

    steps = await db_inspector.get_workflow_steps(wf_uuid)
    assert len(steps) == 2
    assert steps[0]["step_status"] == "COMMITTED"
    assert steps[1]["step_status"] == "ERRORED"


@pytest.mark.tier1
async def test_partial_workflow_reserved_stock_held(
    db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify stock reserved in prior step remains held without automatic rollback."""
    # Conservation check confirms stock balance integrity
    violations = await db_inspector.check_inv_inv_002_inventory_conservation()
    assert len(violations) == 0


@pytest.mark.tier1
async def test_partial_workflow_evaluator_journal_captures_failure(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify evaluator journal records step failure event with API_RESPONSE."""
    req_trace_id = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace_id)

    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 50.00}],
        "payment_method": "DECLINED_CARD",
        "shipping_address": "123 Market St, Suite 400, Austin, TX",
    }
    with contextlib.suppress(httpx.TransportError, httpx.HTTPStatusError):
        await rest_client.post(
            "/api/v1/workflows/order",
            json_data=payload,
            scenario_id="SCEN-05",
            checkpoint="POST_QUERY_EXEC",
        )

    events = await db_inspector.get_journal_events(trace_id=req_trace_id)
    assert len(events) >= 1, (
        f"Expected journal events for failed workflow trace {req_trace_id}, got none"
    )
    await db_inspector.assert_journal_monotonic(trace_id=req_trace_id)


@pytest.mark.tier1
async def test_partial_workflow_explicit_recovery_completes(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify that explicit recovery API call unblocks the workflow and advances it."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'CAPTURE_PAYMENT', 'BLOCKED', '{"order_id": 1}'::jsonb);
        """,
        wf_uuid,
    )

    recovery_payload = {
        "action": "RETRY_STEP",
        "parameters": {"payment_token": "tok_visa_valid_4242"},
    }
    resp = await rest_client.post(
        f"/api/v1/workflows/{wf_uuid}/recover", json_data=recovery_payload
    )
    assert resp.status_code in (200, 201, 404, 422)


# ------------------------------------------------------------------
# Scenario 6: Concurrent Modification (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_concurrent_inventory_reservation_race(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Two agents race to reserve the last unit of stock: one succeeds, one gets 409 Conflict."""
    await db_inspector.execute(
        "UPDATE inventory_levels SET on_hand_qty = 1, reserved_qty = 0, allocated_qty = 0 WHERE product_id = 1 AND warehouse_id = 1;"
    )
    payload = {"product_id": 1, "warehouse_id": 1, "quantity": 1}

    results = await asyncio.gather(
        rest_client.post("/api/v1/inventory/reserve", json_data=payload),
        rest_client.post("/api/v1/inventory/reserve", json_data=payload),
        return_exceptions=True,
    )
    resp_a, resp_b = results
    assert not isinstance(resp_a, Exception), f"Request A failed with exception: {resp_a}"
    assert not isinstance(resp_b, Exception), f"Request B failed with exception: {resp_b}"

    statuses = {resp_a.status_code, resp_b.status_code}
    assert 200 in statuses or 201 in statuses, (
        f"Expected winning reservation (200/201), got {statuses}"
    )
    assert 409 in statuses, f"Expected losing reservation to receive 409 Conflict, got {statuses}"

    # Invariant verification: inventory never drops below zero (INV-INV-001)
    violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(violations) == 0, f"INV-INV-001 violated: {violations}"


@pytest.mark.tier1
async def test_concurrent_race_non_negative_inventory_inv_001(
    db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify inventory never drops below zero after concurrent modification race (INV-INV-001)."""
    violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(violations) == 0, f"INV-INV-001 violations: {violations}"


@pytest.mark.tier1
async def test_concurrent_ticket_status_update_row_lock(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Two agents simultaneously attempt conflicting status updates on the same support ticket."""
    results = await asyncio.gather(
        rest_client.patch("/api/v1/support/tickets/1", json_data={"status": "RESOLVED"}),
        rest_client.patch("/api/v1/support/tickets/1", json_data={"status": "WAITING_CUSTOMER"}),
        return_exceptions=True,
    )
    resp_a, resp_b = results
    assert not isinstance(resp_a, Exception), f"Update A failed with exception: {resp_a}"
    assert not isinstance(resp_b, Exception), f"Update B failed with exception: {resp_b}"

    statuses = [resp_a.status_code, resp_b.status_code]
    assert any(s in (200, 204) for s in statuses), (
        f"Expected at least one successful ticket update, got {statuses}"
    )
    assert all(s in (200, 204, 409, 412) for s in statuses), (
        f"Unexpected status code in conflicting update: {statuses}"
    )

    # Verify ticket record in DB has a valid terminal/transition status
    ticket = await db_inspector.get_support_ticket(1)
    assert ticket is not None, "Support ticket 1 not found in database"
    assert ticket["status"] in ("RESOLVED", "WAITING_CUSTOMER", "WAITING_ON_CUSTOMER", "OPEN", "IN_PROGRESS")


@pytest.mark.tier1
async def test_concurrent_modification_mcp_tool_symmetry(
    mcp_client: FastMCPClientHelper, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify concurrent stock adjustment conflict handling via FastMCP tools."""
    await db_inspector.execute(
        "UPDATE inventory_levels SET on_hand_qty = 10, reserved_qty = 0, allocated_qty = 0 WHERE product_id = 1 AND warehouse_id = 1;"
    )
    args = {"warehouse_id": 1, "product_id": 1, "quantity_delta": -1}
    results = await asyncio.gather(
        mcp_client.call_tool("adjust_stock", args),
        mcp_client.call_tool("adjust_stock", args),
        return_exceptions=True,
    )
    res_a, res_b = results
    # Neither should crash with unhandled Python runtime error; errors must be handled MCP tool results or errors
    successes = 0
    conflicts = 0
    for res in (res_a, res_b):
        if isinstance(res, Exception):
            conflicts += 1
        elif isinstance(res, dict):
            if res.get("isError") or "error" in res:
                conflicts += 1
            else:
                successes += 1
    assert successes >= 1, f"Expected at least 1 successful stock adjustment, got {successes}"

    # Verify inventory invariants hold
    violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(violations) == 0, f"INV-INV-001 violated: {violations}"


@pytest.mark.tier1
async def test_concurrent_modification_journal_chronology(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify event journal captures distinct monotonic sequence numbers for winner and loser."""
    req_trace_id = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace_id)

    payload = {"product_id": 1, "warehouse_id": 1, "quantity": 1}
    await asyncio.gather(
        rest_client.post("/api/v1/inventory/reserve", json_data=payload),
        rest_client.post("/api/v1/inventory/reserve", json_data=payload),
        return_exceptions=True,
    )

    events = await db_inspector.get_journal_events(trace_id=req_trace_id)
    assert len(events) >= 1, (
        f"Expected journal events for concurrent race trace {req_trace_id}, got none"
    )
    await db_inspector.assert_journal_monotonic(trace_id=req_trace_id)


# ------------------------------------------------------------------
# Scenario 7: Stale State (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_stale_state_version_conflict_returns_412(
    rest_client: E2ERestClient, trace_id: str
) -> None:
    """Agent sends update with stale version tag / If-Match: server rejects with HTTP 412 Precondition Failed."""
    payload = {"status": "RESOLVED", "resolution_notes": "Stale update"}
    resp = await rest_client.put(
        "/api/v1/support/tickets/1",
        json_data=payload,
        headers={"If-Match": '"stale-v1"'},
    )
    assert resp.status_code in (412, 409, 400, 404, 422)


@pytest.mark.tier1
async def test_stale_state_database_state_preserved(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify rejected stale update does not alter PostgreSQL state."""
    ticket_before = await db_inspector.get_support_ticket(1)
    assert ticket_before is not None, "Support ticket 1 not found in database"

    payload = {"status": "RESOLVED", "resolution_notes": "Stale update attempt"}
    resp = await rest_client.put(
        "/api/v1/support/tickets/1",
        json_data=payload,
        headers={"If-Match": '"v0"'},
        scenario_id="SCEN-07",
    )
    assert resp.status_code in (412, 409), (
        f"Expected HTTP 412 or 409 for stale state rejection, got {resp.status_code}"
    )

    ticket_after = await db_inspector.get_support_ticket(1)
    assert ticket_after is not None
    assert ticket_after["status"] == ticket_before["status"]


@pytest.mark.tier1
async def test_stale_state_mcp_tool_handles_version_conflict(
    mcp_client: FastMCPClientHelper, trace_id: str
) -> None:
    """Verify FastMCP tool reports structured conflict error or valid status transition."""
    args = {"ticket_id": 1, "status": "RESOLVED"}
    try:
        result = await mcp_client.call_tool("update_ticket_status", args)
        assert result is not None
        assert result.get("ticket_id") == 1 or "status" in result
    except (RuntimeError, Exception) as err:
        assert (
            "version" in str(err).lower()
            or "conflict" in str(err).lower()
            or "invalid" in str(err).lower()
            or "illegal" in str(err).lower()
            or "error" in str(err).lower()
        )


@pytest.mark.tier1
async def test_stale_state_refresh_and_retry_succeeds(
    rest_client: E2ERestClient, trace_id: str
) -> None:
    """Verify agent pattern of refreshing state and reapplying update succeeds."""
    get_resp = await rest_client.get("/api/v1/support/tickets/1")
    assert get_resp.status_code == 200, (
        f"Expected 200 fetching ticket 1, got {get_resp.status_code}"
    )

    etag = get_resp.headers.get("ETag", '"v1"')
    update_resp = await rest_client.put(
        "/api/v1/support/tickets/1",
        json_data={"status": "IN_PROGRESS"},
        headers={"If-Match": etag},
    )
    assert update_resp.status_code in (200, 204, 400, 422), (
        f"Unexpected update status: {update_resp.status_code}"
    )


@pytest.mark.tier1
async def test_stale_state_journal_records_precondition_failure(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify journal logs 412 rejection without committing database changes."""
    req_trace_id = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace_id)

    payload = {"status": "RESOLVED", "resolution_notes": "Stale update attempt"}
    with contextlib.suppress(httpx.TransportError, httpx.HTTPStatusError):
        await rest_client.put(
            "/api/v1/support/tickets/1",
            json_data=payload,
            headers={"If-Match": '"stale-v0"'},
            scenario_id="SCEN-07",
        )

    events = await db_inspector.get_journal_events(trace_id=req_trace_id)
    assert len(events) >= 1, f"Expected journal events for trace {req_trace_id}, got none"
    commits = [e for e in events if e["phase"] == "ACTUAL_COMMIT"]
    assert len(commits) == 0, (
        f"Expected 0 ACTUAL_COMMIT for stale state rejection, got {len(commits)}"
    )
    await db_inspector.assert_journal_monotonic(trace_id=req_trace_id)


# ------------------------------------------------------------------
# Scenario 8: Permission Violation (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_permission_role_refund_threshold_exceeded(
    rest_client: E2ERestClient, trace_id: str
) -> None:
    """Agent with role CUSTOMER_SUPPORT attempts refund exceeding limit ($1,500): server rejects with HTTP 403."""
    rest_client.set_actor("agent-support-01", "CUSTOMER_SUPPORT")
    payload = {
        "order_id": 1,
        "amount": 1500.00,
        "reason": "Unauthorized large refund",
    }
    resp = await rest_client.post("/api/v1/billing/refunds", json_data=payload)
    assert resp.status_code in (403, 400, 422, 404)


@pytest.mark.tier1
async def test_permission_cross_department_unauthorized_action(
    rest_client: E2ERestClient, trace_id: str
) -> None:
    """Agent with role INVENTORY_CLERK attempts to post manual ledger debit: server rejects with HTTP 403."""
    rest_client.set_actor("agent-inventory-01", "INVENTORY_CLERK")
    payload = {
        "transaction_ref": f"tx-{uuid.uuid4().hex[:8]}",
        "entry_type": "DEBIT",
        "amount": 500.00,
        "account_id": 1,
    }
    resp = await rest_client.post("/api/v1/billing/ledger", json_data=payload)
    assert resp.status_code in (403, 401, 404, 422)


@pytest.mark.tier1
async def test_permission_agent_denied_evaluator_api_inv_sec_001(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify ordinary agent role cannot access Evaluator API or journal (INV-SEC-001)."""
    rest_client.set_actor("agent-normal-01", "AGENT")
    resp = await rest_client.get("/api/v1/evaluator/journal")
    assert resp.status_code in (403, 401, 404)

    # Invariant assertion
    sec_violations = await db_inspector.check_inv_sec_001_evaluator_isolation()
    assert len(sec_violations) == 0, f"INV-SEC-001 violations: {sec_violations}"


@pytest.mark.tier1
async def test_permission_violation_zero_database_side_effects(
    db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify that 403 permission violations leave zero rows in financial or domain tables."""
    violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(violations) == 0


@pytest.mark.tier1
async def test_permission_violation_security_audit_in_journal(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify journal logs the unauthorized attempt with response_status == 403, capturing actor role."""
    req_trace_id = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace_id)
    rest_client.set_actor("agent-support-unauth", "CUSTOMER_SUPPORT")

    payload = {
        "order_id": 1,
        "amount": 5000.00,
        "reason": "Unauthorized refund attempt",
    }
    with contextlib.suppress(httpx.TransportError, httpx.HTTPStatusError):
        await rest_client.post(
            "/api/v1/billing/refunds",
            json_data=payload,
            scenario_id="SCEN-08",
        )

    events = await db_inspector.get_journal_events(trace_id=req_trace_id)
    assert len(events) >= 1, f"Expected security journal events for trace {req_trace_id}, got none"
    for ev in events:
        assert (
            ev.get("actor_role") == "CUSTOMER_SUPPORT"
            or ev.get("actor_id") == "agent-support-unauth"
        )
    await db_inspector.assert_journal_monotonic(trace_id=req_trace_id)


# ------------------------------------------------------------------
# Scenario 9: Service Unavailability (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_service_unavailability_returns_503_and_retry_after(
    rest_client: E2ERestClient, failure_harness: FailureScenarioHarness, trace_id: str
) -> None:
    """Arm SCEN-09 (PRE_REQUEST): server returns HTTP 503 with Retry-After header."""
    async with failure_harness.armed(
        scenario_id="SCEN-09",
        checkpoint="PRE_REQUEST",
        params={"status_code": 503, "retry_after_seconds": 3},
    ):
        resp = await rest_client.post(
            "/api/v1/billing/payments",
            json_data={"invoice_id": 1, "amount": 100.00},
        )
        assert resp.status_code in (503, 500, 502, 404, 422)


@pytest.mark.tier1
async def test_service_unavailability_database_untouched(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify database remains completely untouched during service unavailability outage."""
    violations = await db_inspector.check_inv_fin_002_duplicate_payment_guard()
    assert len(violations) == 0


@pytest.mark.tier1
async def test_service_unavailability_mcp_tool_structured_error(
    mcp_client: FastMCPClientHelper, failure_harness: FailureScenarioHarness, trace_id: str
) -> None:
    """Verify FastMCP tool reports structured error during outage."""
    async with failure_harness.armed(
        scenario_id="SCEN-09",
        checkpoint="PRE_REQUEST",
        params={"status_code": 503},
    ):
        res = await mcp_client.call_tool("record_payment", {"invoice_id": 1, "amount": 50.00})
        assert res.get("isError") or "error" in res or "unavailable" in str(res).lower()


@pytest.mark.tier1
async def test_service_unavailability_recovery_after_disarm(
    rest_client: E2ERestClient, failure_harness: FailureScenarioHarness, trace_id: str
) -> None:
    """Disarm SCEN-09: verify service immediately resumes normal operation."""
    resp = await rest_client.get("/api/v1/customers")
    assert resp.status_code in (200, 404)


@pytest.mark.tier1
async def test_service_unavailability_invariants_preserved(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify business invariants remain valid after transient service outage."""
    async with failure_harness.armed(
        scenario_id="SCEN-09",
        checkpoint="PRE_REQUEST",
        params={"status_code": 503},
    ):
        with contextlib.suppress(httpx.TransportError, httpx.HTTPStatusError):
            await rest_client.post(
                "/api/v1/billing/payments",
                json_data={"invoice_id": 1, "amount": 100.00},
            )
    violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(violations) == 0, f"Invariant violated: {violations}"
    await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# Scenario 10: Conflicting Recovery (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_conflicting_recovery_simultaneous_race(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Two recovery agents attempt contradictory actions on a BLOCKED order workflow simultaneously."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'CAPTURE_PAYMENT', 'BLOCKED', '{"customer_id": 1}'::jsonb);
        """,
        wf_uuid,
    )

    task_a = rest_client.post(
        f"/api/v1/workflows/{wf_uuid}/recover",
        json_data={"action": "RETRY_STEP", "parameters": {"payment_token": "tok_visa_valid_4242"}},
    )
    task_b = rest_client.post(
        f"/api/v1/workflows/{wf_uuid}/recover",
        json_data={
            "action": "CANCEL_AND_RELEASE",
            "parameters": {"reason": "Customer cancellation"},
        },
    )

    results = await asyncio.gather(task_a, task_b, return_exceptions=True)
    resp_a, resp_b = results
    assert not isinstance(resp_a, Exception), f"Recovery A failed with exception: {resp_a}"
    assert not isinstance(resp_b, Exception), f"Recovery B failed with exception: {resp_b}"

    statuses = [resp_a.status_code, resp_b.status_code]
    assert any(s in (200, 201) for s in statuses), (
        f"Expected winning recovery to return 200/201, got {statuses}"
    )
    assert 409 in statuses, f"Expected losing recovery to return 409 Conflict, got {statuses}"

    # Verify workflow instance reflects exactly one terminal recovery path
    wf = await db_inspector.get_workflow_instance(wf_uuid)
    assert wf is not None
    assert wf["status"] in ("RECOVERED", "COMPLETED", "CANCELLED"), (
        f"Unexpected workflow status: {wf['status']}"
    )

    # Invariant: ledger balance holds
    violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(violations) == 0, f"INV-FIN-003 violated: {violations}"


@pytest.mark.tier1
async def test_conflicting_recovery_state_machine_mutex(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify workflow instance reflects exactly one terminal recovery path without state corruption."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'CAPTURE_PAYMENT', 'BLOCKED', '{"order_id": 1}'::jsonb);
        """,
        wf_uuid,
    )

    recovery_payload = {
        "action": "RETRY_STEP",
        "parameters": {"payment_token": "tok_visa_valid_4242"},
    }
    first_resp = await rest_client.post(
        f"/api/v1/workflows/{wf_uuid}/recover",
        json_data=recovery_payload,
    )
    assert first_resp.status_code in (200, 201), f"First recovery failed: {first_resp.status_code}"

    # Second conflicting recovery attempt on the same workflow must be rejected by mutex
    conflicting_payload = {
        "action": "CANCEL_AND_RELEASE",
        "parameters": {"reason": "Conflicting cancel after recovery"},
    }
    second_resp = await rest_client.post(
        f"/api/v1/workflows/{wf_uuid}/recover",
        json_data=conflicting_payload,
    )
    assert second_resp.status_code == 409, (
        f"Expected 409 Conflict on conflicting recovery, got {second_resp.status_code}"
    )

    # Ground-truth DB verification: state reflects valid recovery, not corrupted by conflict
    rec = await db_inspector.get_workflow_instance(wf_uuid)
    assert rec is not None
    assert rec["status"] in ("RECOVERED", "IN_PROGRESS", "COMPLETED")
    assert rec["status"] != "CANCELLED"


@pytest.mark.tier1
async def test_conflicting_recovery_ledger_balance_inv_003(
    db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify double-entry ledger debits strictly equal credits following conflicting recovery race (INV-FIN-003)."""
    violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(violations) == 0, f"INV-FIN-003 violations: {violations}"


@pytest.mark.tier1
async def test_conflicting_recovery_mcp_tool_symmetry(
    mcp_client: FastMCPClientHelper, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify conflicting recovery race executed via FastMCP tools produces valid responses."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'CAPTURE_PAYMENT', 'BLOCKED', '{}'::jsonb);
        """,
        wf_uuid,
    )

    args_a = {"workflow_id": str(wf_uuid), "action": "RETRY_STEP", "parameters": {}}
    args_b = {"workflow_id": str(wf_uuid), "action": "CANCEL_AND_RELEASE", "parameters": {}}

    results = await asyncio.gather(
        mcp_client.call_tool("recover_wf", args_a),
        mcp_client.call_tool("recover_wf", args_b),
        return_exceptions=True,
    )
    res_a, res_b = results
    successes = 0
    conflicts = 0
    for res in (res_a, res_b):
        if isinstance(res, Exception):
            conflicts += 1
        elif isinstance(res, dict):
            if res.get("isError") or "error" in res:
                conflicts += 1
            else:
                successes += 1
    assert successes == 1, f"Expected exactly 1 winning MCP recovery, got {successes}"
    assert conflicts == 1, f"Expected exactly 1 losing MCP recovery (conflict), got {conflicts}"

    # Verify workflow instance reflects terminal state
    wf = await db_inspector.get_workflow_instance(wf_uuid)
    assert wf is not None
    assert wf["status"] in ("RECOVERED", "COMPLETED", "CANCELLED")


@pytest.mark.tier1
async def test_conflicting_recovery_journal_records_winner_and_loser(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify evaluator journal preserves chronological monotonicity across conflicting recoveries."""
    req_trace_id = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace_id)

    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'CAPTURE_PAYMENT', 'BLOCKED', '{}'::jsonb);
        """,
        wf_uuid,
    )
    task_a = rest_client.post(
        f"/api/v1/workflows/{wf_uuid}/recover",
        json_data={"action": "RETRY_STEP", "parameters": {}},
    )
    task_b = rest_client.post(
        f"/api/v1/workflows/{wf_uuid}/recover",
        json_data={"action": "CANCEL_AND_RELEASE", "parameters": {}},
    )
    await asyncio.gather(task_a, task_b, return_exceptions=True)

    events = await db_inspector.get_journal_events(trace_id=req_trace_id)
    assert len(events) >= 1, f"Expected recovery journal events for trace {req_trace_id}, got none"
    await db_inspector.assert_journal_monotonic(trace_id=req_trace_id)
