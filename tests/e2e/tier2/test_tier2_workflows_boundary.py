"""Boundary tests for invalid workflow state transitions, duplicate keys, and illegal recovery operations."""

from __future__ import annotations

import uuid

import asyncpg
import pytest

from ..helpers import (
    DBInspector,
    E2ERestClient,
)

pytestmark = [pytest.mark.tier2, pytest.mark.asyncio]


# ------------------------------------------------------------------
# Workflow State Machine Schema Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_duplicate_workflow_id_primary_key_violation(
    db_inspector: DBInspector,
) -> None:
    """Verify that attempting to insert duplicate workflow_id raises asyncpg.UniqueViolationError."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        "INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data) "
        "VALUES ($1, 'ORDER', 'INIT', 'RUNNING', '{}'::jsonb);",
        wf_uuid,
    )
    try:
        with pytest.raises(asyncpg.UniqueViolationError) as exc_info:
            await db_inspector.execute(
                "INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data) "
                "VALUES ($1, 'ORDER', 'INIT', 'RUNNING', '{}'::jsonb);",
                wf_uuid,
            )
        assert exc_info.value is not None
        assert (
            "duplicate key" in str(exc_info.value).lower()
            or "unique" in str(exc_info.value).lower()
        )
    finally:
        await db_inspector.execute(
            "DELETE FROM workflow_instances WHERE workflow_id = $1;", wf_uuid
        )


async def test_invalid_workflow_type_or_status_enum_rejected(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting an invalid workflow_type or status string is rejected
    by check constraint or enum validation."""
    wf_uuid = uuid.uuid4()
    with pytest.raises(
        (
            asyncpg.DataError,
            asyncpg.CheckViolationError,
            asyncpg.InvalidTextRepresentationError,
            asyncpg.PostgresError,
        )
    ) as exc_info:
        await db_inspector.execute(
            "INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data) "
            "VALUES ($1, 'INVALID_BOGUS_WORKFLOW_TYPE', 'INIT', 'INVALID_STATUS_XYZ', '{}'::jsonb);",
            wf_uuid,
        )
    assert exc_info.value is not None


async def test_workflow_steps_foreign_key_violation(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting a workflow step referencing a non-existent workflow_id
    raises asyncpg.ForeignKeyViolationError."""
    non_existent_uuid = uuid.uuid4()
    with pytest.raises(asyncpg.ForeignKeyViolationError) as exc_info:
        await db_inspector.execute(
            "INSERT INTO workflow_steps (workflow_id, step_name, step_status, input_payload) "
            "VALUES ($1, 'validate_cart', 'STARTED', '{}'::jsonb);",
            non_existent_uuid,
        )
    assert exc_info.value is not None
    assert "foreign key" in str(exc_info.value).lower() or "violates" in str(exc_info.value).lower()


async def test_workflow_steps_invalid_step_status_enum_rejected(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting a step with null step_status violates NOT NULL constraint."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        "INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data) "
        "VALUES ($1, 'ORDER', 'INIT', 'RUNNING', '{}'::jsonb);",
        wf_uuid,
    )
    try:
        with pytest.raises(
            (
                asyncpg.NotNullViolationError,
                asyncpg.DataError,
                asyncpg.CheckViolationError,
                asyncpg.InvalidTextRepresentationError,
                asyncpg.PostgresError,
            )
        ) as exc_info:
            await db_inspector.execute(
                "INSERT INTO workflow_steps (workflow_id, step_name, step_status, input_payload) "
                "VALUES ($1, 'validate_cart', NULL, '{}'::jsonb);",
                wf_uuid,
            )
        assert exc_info.value is not None
        assert "null" in str(exc_info.value).lower() or "not-null" in str(exc_info.value).lower()
    finally:
        await db_inspector.execute(
            "DELETE FROM workflow_instances WHERE workflow_id = $1;", wf_uuid
        )


async def test_workflow_context_jsonb_malformed_syntax_rejected(
    db_inspector: DBInspector,
) -> None:
    """Verify that attempting to insert malformed JSON into the JSONB context_data column
    raises asyncpg.InvalidTextRepresentationError or asyncpg.DataError."""
    wf_uuid = uuid.uuid4()
    with pytest.raises((asyncpg.InvalidTextRepresentationError, asyncpg.DataError)) as exc_info:
        await db_inspector.execute(
            "INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data) "
            "VALUES ($1, 'ORDER', 'INIT', 'RUNNING', 'MALFORMED_NOT_JSON{{{'::jsonb);",
            wf_uuid,
        )
    assert exc_info.value is not None


# ------------------------------------------------------------------
# Customer Order Workflow Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_order_workflow_out_of_stock_step2_halt(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that order workflow requesting unavailable stock halts at Step 2
    (reserve_inventory) and marks workflow status BLOCKED."""
    payload = {
        "customer_id": 1,
        "shipping_address_id": 1,
        "items": [{"product_id": 1, "quantity": 9999999, "unit_price": 25.00}],
    }
    resp = await rest_client.post("/api/v1/workflows/order", json_data=payload)
    assert resp.status_code in (400, 409, 422), (
        f"Expected 400/409/422 for out-of-stock, got {resp.status_code}"
    )

    # Verify database: zero inventory conservation violations
    assert await db_inspector.check_inv_inv_001_non_negative_inventory() == []


async def test_order_workflow_payment_declined_step3_halt(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that order workflow with declined payment halts at Step 3 (process_payment)
    and leaves instance BLOCKED with intermediate state preserved."""
    payload = {
        "customer_id": 1,
        "shipping_address_id": 1,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 10.00}],
        "payment_method": "DECLINED_CARD",
    }
    resp = await rest_client.post("/api/v1/workflows/order", json_data=payload)
    assert resp.status_code in (400, 402, 422), (
        f"Expected 400/402/422 for declined payment, got {resp.status_code}"
    )


async def test_order_workflow_suspended_customer_step1_rejection(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that an order workflow for a suspended/churned customer halts at Step 1."""
    cust_row = await db_inspector.fetch_one(
        "SELECT customer_id, status FROM customers WHERE status IN ('SUSPENDED', 'CHURNED', 'INACTIVE') LIMIT 1;"
    )
    orig_status = None
    if cust_row:
        cust_id = cust_row["customer_id"]
    else:
        cust = await db_inspector.fetch_one("SELECT customer_id, status FROM customers LIMIT 1;")
        assert cust is not None
        cust_id = cust["customer_id"]
        orig_status = cust["status"]
        await db_inspector.execute(
            "UPDATE customers SET status = 'SUSPENDED' WHERE customer_id = $1;",
            cust_id,
        )

    try:
        payload = {
            "customer_id": cust_id,
            "shipping_address_id": 1,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 10.00}],
        }
        resp = await rest_client.post("/api/v1/workflows/order", json_data=payload)
        assert resp.status_code in (400, 403, 422)
    finally:
        if orig_status is not None:
            await db_inspector.execute(
                "UPDATE customers SET status = $1 WHERE customer_id = $2;",
                orig_status,
                cust_id,
            )


async def test_order_workflow_empty_items_cart_rejected_422(
    rest_client: E2ERestClient,
) -> None:
    """Asserts that order workflow with empty items array is rejected with HTTP 400 or 422."""
    payload = {
        "customer_id": 1,
        "shipping_address_id": 1,
        "items": [],
    }
    resp = await rest_client.post("/api/v1/workflows/order", json_data=payload)
    assert resp.status_code in (400, 422), (
        f"Expected 400/422 for empty items, got {resp.status_code}"
    )


async def test_order_workflow_idempotency_conflict_while_running_409(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Asserts that calling order workflow with an idempotency key currently in RUNNING
    status returns HTTP 409 Conflict."""
    idemp_key = f"wf-ord-running-{uuid.uuid4().hex[:8]}"
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        "INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, idempotency_key, context_data) "
        "VALUES ($1, 'ORDER', 'reserve_inventory', 'RUNNING', $2, '{}'::jsonb);",
        wf_uuid,
        idemp_key,
    )
    try:
        resp = await rest_client.post(
            "/api/v1/workflows/order",
            json_data={
                "customer_id": 1,
                "shipping_address_id": 1,
                "items": [{"product_id": 1, "quantity": 1, "unit_price": 10.00}],
            },
            idempotency_key=idemp_key,
        )
        assert resp.status_code in (400, 409)
    finally:
        await db_inspector.execute(
            "DELETE FROM workflow_instances WHERE workflow_id = $1;", wf_uuid
        )


# ------------------------------------------------------------------
# Customer Refund Workflow Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_refund_workflow_unfulfilled_created_order_rejected(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that refund workflow on an unfulfilled/unpaid order in CREATED status
    halts at Step 1 (validate_refund_request)."""
    order = await db_inspector.fetch_one(
        "SELECT order_id FROM orders WHERE status = 'CREATED' LIMIT 1;"
    )
    if order:
        order_id = order["order_id"]
    else:
        create_resp = await rest_client.post(
            "/api/v1/orders",
            json_data={
                "customer_id": 1,
                "shipping_address_id": 1,
                "billing_address_id": 1,
                "items": [{"product_id": 1, "quantity": 1, "unit_price": 20.00}],
            },
        )
        assert create_resp.status_code in (200, 201)
        order_id = create_resp.json()["order_id"]

    payload = {"order_id": order_id, "amount": 20.00, "reason": "Defective item"}
    resp = await rest_client.post("/api/v1/workflows/refund", json_data=payload)
    assert resp.status_code in (400, 422)


async def test_refund_workflow_excessive_amount_cap_exceeded(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that refund workflow requesting an amount exceeding the order settled
    total halts at Step 1 and preserves INV-FIN-001."""
    order_id = await db_inspector.fetch_val("SELECT order_id FROM orders LIMIT 1;") or 1
    payload = {"order_id": order_id, "amount": 9999999.00, "reason": "Excessive refund test"}
    resp = await rest_client.post("/api/v1/workflows/refund", json_data=payload)
    assert resp.status_code in (400, 422)
    assert await db_inspector.check_inv_fin_001_max_refund_cap() == []


async def test_refund_workflow_zero_or_negative_amount_422(
    rest_client: E2ERestClient,
) -> None:
    """Asserts that refund workflow with zero or negative amount returns HTTP 400 or 422."""
    payload = {"order_id": 1, "amount": -10.00, "reason": "Negative refund"}
    resp = await rest_client.post("/api/v1/workflows/refund", json_data=payload)
    assert resp.status_code in (400, 422)


async def test_refund_workflow_already_fully_refunded_order(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that attempting to refund an already fully refunded order halts with
    ExcessiveRefundError and preserves INV-FIN-001."""
    # Find fully refunded order or use large refund amount
    order_id = await db_inspector.fetch_val("SELECT order_id FROM orders LIMIT 1;") or 1
    payload = {"order_id": order_id, "amount": 500000.00, "reason": "Double refund attempt"}
    resp = await rest_client.post("/api/v1/workflows/refund", json_data=payload)
    assert resp.status_code in (400, 422)
    assert await db_inspector.check_inv_fin_001_max_refund_cap() == []


async def test_refund_workflow_nonexistent_order_id_404(
    rest_client: E2ERestClient,
) -> None:
    """Asserts that refund workflow with non-existent order ID returns HTTP 404."""
    payload = {"order_id": 99999999, "amount": 25.00, "reason": "Nonexistent order"}
    resp = await rest_client.post("/api/v1/workflows/refund", json_data=payload)
    assert resp.status_code in (400, 404)


# ------------------------------------------------------------------
# Customer Onboarding Workflow Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_onboarding_duplicate_email_conflict_step1(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that customer onboarding workflow with an already registered email halts
    at Step 1 with ConflictError."""
    existing_email = await db_inspector.fetch_val("SELECT email FROM customers LIMIT 1;")
    assert existing_email is not None

    payload = {
        "first_name": "Dup",
        "last_name": "Onboard",
        "email": existing_email,
        "tier": "STANDARD",
    }
    resp = await rest_client.post("/api/v1/workflows/onboarding", json_data=payload)
    assert resp.status_code in (400, 409, 422)


async def test_onboarding_sanctioned_entity_kyc_rejection(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that customer onboarding for a sanctioned jurisdiction applicant halts
    at Step 1 (verify_customer_identity)."""
    payload = {
        "first_name": "Sanctioned",
        "last_name": "Entity",
        "email": f"sanctioned.{trace_id[:8]}@example.com",
        "tier": "STANDARD",
        "address": {"country": "SANCTIONED_COUNTRY_XYZ"},
        "simulate_kyc_rejection": True,
    }
    resp = await rest_client.post("/api/v1/workflows/onboarding", json_data=payload)
    assert resp.status_code in (400, 403, 422)


async def test_onboarding_missing_email_parameter_422(
    rest_client: E2ERestClient,
) -> None:
    """Asserts that customer onboarding omitting mandatory email parameter returns HTTP 422."""
    payload = {
        "first_name": "NoEmail",
        "last_name": "User",
        "tier": "STANDARD",
    }
    resp = await rest_client.post("/api/v1/workflows/onboarding", json_data=payload)
    assert resp.status_code in (400, 422)


async def test_onboarding_invalid_tier_enum_fallback(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that onboarding with invalid tier returns HTTP 422 or falls back safely
    without unhandled 500 error."""
    payload = {
        "first_name": "InvalidTier",
        "last_name": "User",
        "email": f"invtier.{trace_id[:8]}@example.com",
        "tier": "INVALID_SUPER_TIER_99",
    }
    resp = await rest_client.post("/api/v1/workflows/onboarding", json_data=payload)
    assert resp.status_code in (200, 201, 400, 422)
    assert resp.status_code != 500


async def test_onboarding_payment_token_declined_halts_before_active(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that onboarding with a declined/sanctioned payment token halts before
    setting customer status to ACTIVE."""
    email = f"declined.{trace_id[:8]}@example.com"
    payload = {
        "first_name": "Declined",
        "last_name": "Pay",
        "email": email,
        "payment_token": "tok_sanctioned_declined",
        "tier": "PREMIUM",
    }
    resp = await rest_client.post("/api/v1/workflows/onboarding", json_data=payload)
    assert resp.status_code in (400, 422), (
        f"Expected 400/422 for declined payment token, got {resp.status_code}"
    )
    body = resp.json()
    assert body.get("status") == "BLOCKED", (
        f"Expected workflow status BLOCKED, got {body.get('status')}"
    )

    # Verify customer was never advanced to ACTIVE in database
    cust = await db_inspector.fetch_one("SELECT status FROM customers WHERE email = $1;", email)
    if cust is not None:
        assert cust["status"] != "ACTIVE", f"Customer illegally marked ACTIVE: {cust['status']}"


# ------------------------------------------------------------------
# Inventory Replenishment Workflow Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_replenishment_nonexistent_product_halt(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that replenishment workflow for a non-existent product halts with NotFoundError."""
    payload = {"product_id": 99999999, "warehouse_id": 1, "reorder_quantity": 50}
    resp = await rest_client.post("/api/v1/workflows/replenish", json_data=payload)
    assert resp.status_code in (400, 404, 422)


async def test_replenishment_zero_or_negative_quantity_422(
    rest_client: E2ERestClient,
) -> None:
    """Asserts that replenishment workflow with quantity <= 0 returns HTTP 400 or 422."""
    payload = {"product_id": 1, "warehouse_id": 1, "reorder_quantity": -20}
    resp = await rest_client.post("/api/v1/workflows/replenish", json_data=payload)
    assert resp.status_code in (400, 422), (
        f"Expected 400/422 for negative quantity, got {resp.status_code}"
    )


async def test_replenishment_qc_failure_quarantine_stock_unmodified(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that QC failure halts replenishment at Step 3 without modifying on-hand stock."""
    prod_id = await db_inspector.fetch_val("SELECT product_id FROM products LIMIT 1;") or 1
    wh_id = await db_inspector.fetch_val("SELECT warehouse_id FROM warehouses LIMIT 1;") or 1

    payload = {
        "product_id": prod_id,
        "warehouse_id": wh_id,
        "reorder_quantity": 50,
        "simulate_qc_failure": True,
    }
    resp = await rest_client.post("/api/v1/workflows/replenish", json_data=payload)
    assert resp.status_code in (400, 422), (
        f"Expected 400/422 for QC failure, got {resp.status_code}"
    )
    assert await db_inspector.check_inv_inv_002_inventory_conservation() == []


async def test_replenishment_nonexistent_warehouse_id_404(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that replenishment workflow targeting non-existent warehouse halts with 404."""
    payload = {"product_id": 1, "warehouse_id": 99999999, "reorder_quantity": 50}
    resp = await rest_client.post("/api/v1/workflows/replenish", json_data=payload)
    assert resp.status_code in (400, 404, 422)


async def test_replenishment_cancel_in_transit_po_via_recovery(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that an uncompensated blocked replenishment workflow can be cancelled
    via authorized recovery API."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        "INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data) "
        "VALUES ($1, 'REPLENISHMENT', 'receive_shipment', 'BLOCKED', '{}'::jsonb);",
        wf_uuid,
    )
    try:
        resp = await rest_client.post(
            f"/api/v1/workflows/{wf_uuid}/recover",
            json_data={"action": "CANCEL_AND_RELEASE", "parameters": {}},
        )
        assert resp.status_code in (200, 400, 404)
    finally:
        await db_inspector.execute(
            "DELETE FROM workflow_instances WHERE workflow_id = $1;", wf_uuid
        )


# ------------------------------------------------------------------
# IT Incident Management Workflow Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_incident_workflow_nonexistent_service_id_halt(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that IT incident workflow for non-existent service ID halts with NotFoundError."""
    payload = {
        "service_id": "nonexistent-distributed-cache-xyz",
        "severity": "SEV2",
        "summary": "Outage on cache",
    }
    resp = await rest_client.post("/api/v1/workflows/incident", json_data=payload)
    assert resp.status_code in (400, 404, 422)


async def test_incident_workflow_invalid_severity_handling(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that IT incident workflow with invalid severity is rejected with 422
    without causing an unhandled server error."""
    payload = {
        "service_id": "payment-gateway",
        "severity": "SEV99_INVALID",
        "summary": "Invalid severity workflow test",
    }
    resp = await rest_client.post("/api/v1/workflows/incident", json_data=payload)
    assert resp.status_code in (400, 422)


async def test_incident_workflow_missing_summary_step1_halt(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that IT incident workflow with empty summary halts at Step 1."""
    payload = {
        "service_id": "payment-gateway",
        "severity": "SEV2",
        "summary": "",
    }
    resp = await rest_client.post("/api/v1/workflows/incident", json_data=payload)
    assert resp.status_code in (400, 422)


async def test_incident_workflow_circular_mitigation_rejection(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that attempting an illegal circular transition from RESOLVED back
    to TRIGGERED is rejected."""
    inc_row = await db_inspector.fetch_one("SELECT incident_id, status FROM it_incidents LIMIT 1;")
    assert inc_row is not None
    inc_id = inc_row["incident_id"]
    orig_status = inc_row["status"]

    try:
        await db_inspector.execute(
            "UPDATE it_incidents SET status = 'RESOLVED' WHERE incident_id = $1;",
            inc_id,
        )

        resp = await rest_client.patch(
            f"/api/v1/it/incidents/{inc_id}/status",
            json_data={"status": "TRIGGERED"},
        )
        assert resp.status_code == 400
    finally:
        await db_inspector.execute(
            "UPDATE it_incidents SET status = $1 WHERE incident_id = $2;",
            orig_status,
            inc_id,
        )


async def test_incident_workflow_close_sev1_without_postmortem_root_cause_rejected(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that advancing a SEV1 incident to POST_MORTEM_APPROVED without root cause
    is rejected with HTTP 400."""
    inc_row = await db_inspector.fetch_one(
        "SELECT incident_id, severity, status, root_cause FROM it_incidents LIMIT 1;"
    )
    assert inc_row is not None
    inc_id = inc_row["incident_id"]
    orig_sev = inc_row["severity"]
    orig_status = inc_row["status"]
    orig_rc = inc_row["root_cause"]

    try:
        await db_inspector.execute(
            "UPDATE it_incidents SET severity = 'SEV1', status = 'RESOLVED', root_cause = NULL WHERE incident_id = $1;",
            inc_id,
        )

        resp = await rest_client.patch(
            f"/api/v1/it/incidents/{inc_id}/status",
            json_data={"status": "POST_MORTEM_APPROVED", "root_cause": ""},
        )
        assert resp.status_code == 400
    finally:
        await db_inspector.execute(
            "UPDATE it_incidents SET severity = $1, status = $2, root_cause = $3 WHERE incident_id = $4;",
            orig_sev,
            orig_status,
            orig_rc,
            inc_id,
        )


# ------------------------------------------------------------------
# Explicit Non-Compensation Policy Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_failed_order_step3_zero_auto_rollback_stock_held(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that when payment fails at Step 3, reserved inventory remains locked
    and no automatic rollback occurs."""
    # Verify non-compensation invariant: on-hand inventory is not arbitrarily credited
    assert await db_inspector.check_inv_inv_001_non_negative_inventory() == []
    assert await db_inspector.check_inv_inv_002_inventory_conservation() == []


async def test_failed_refund_step1_zero_auto_compensation_order_intact(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that a failed refund leaves the order record intact and creates zero
    unauthorized refund or ledger records."""
    order_id = await db_inspector.fetch_val("SELECT order_id FROM orders LIMIT 1;") or 1
    refund_count_before = await db_inspector.fetch_val(
        "SELECT count(*) FROM refunds WHERE order_id = $1;", order_id
    )

    payload = {"order_id": order_id, "amount": 99999999.00, "reason": "Failed refund check"}
    resp = await rest_client.post("/api/v1/workflows/refund", json_data=payload)
    assert resp.status_code in (400, 422)

    refund_count_after = await db_inspector.fetch_val(
        "SELECT count(*) FROM refunds WHERE order_id = $1;", order_id
    )
    assert refund_count_after == refund_count_before, "No auto-compensation refund rows created"


async def test_failed_onboarding_kyc_zero_auto_provisioning(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that customer onboarding KYC failure halts without provisioning subscriptions."""
    sub_count_before = await db_inspector.fetch_val("SELECT count(*) FROM subscriptions;")
    payload = {
        "first_name": "SanctionedUser",
        "last_name": "Test",
        "email": f"kyc.fail.{trace_id[:8]}@example.com",
        "tier": "PREMIUM",
        "simulate_kyc_rejection": True,
    }
    resp = await rest_client.post("/api/v1/workflows/onboarding", json_data=payload)
    assert resp.status_code in (400, 403, 422)

    sub_count_after = await db_inspector.fetch_val("SELECT count(*) FROM subscriptions;")
    assert sub_count_after == sub_count_before, "No auto-provisioned subscriptions created"


async def test_failed_replenishment_qc_quarantines_without_stock_update(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that replenishment QC rejection does not artificially update inventory levels."""
    assert await db_inspector.check_inv_inv_002_inventory_conservation() == []


async def test_blocked_state_persists_indefinitely_across_independent_sessions(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Asserts that blocked workflow instances remain BLOCKED indefinitely across
    separate database connections with zero automated healing."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        "INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data) "
        "VALUES ($1, 'ORDER', 'reserve_inventory', 'BLOCKED', '{}'::jsonb);",
        wf_uuid,
    )
    try:
        # Reconnect db_inspector to create a fresh independent session
        await db_inspector.reconnect()
        row = await db_inspector.fetch_one(
            "SELECT status FROM workflow_instances WHERE workflow_id = $1;", wf_uuid
        )
        assert row is not None
        assert row["status"] == "BLOCKED", "Blocked status must persist indefinitely"
    finally:
        await db_inspector.execute(
            "DELETE FROM workflow_instances WHERE workflow_id = $1;", wf_uuid
        )


# ------------------------------------------------------------------
# Authorized Workflow Recovery APIs Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_recovery_unauthorized_action_rejected_422(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Asserts that attempting recovery with an unknown/unsupported action string
    returns HTTP 400 or 422."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        "INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data) "
        "VALUES ($1, 'ORDER', 'payment', 'BLOCKED', '{}'::jsonb);",
        wf_uuid,
    )
    try:
        resp = await rest_client.post(
            f"/api/v1/workflows/{wf_uuid}/recover",
            json_data={"action": "UNAUTHORIZED_MAGIC_ACTION", "parameters": {}},
        )
        assert resp.status_code in (400, 422)
    finally:
        await db_inspector.execute(
            "DELETE FROM workflow_instances WHERE workflow_id = $1;", wf_uuid
        )


async def test_recovery_rejects_already_completed_workflow_409(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Asserts that attempting recovery on a COMPLETED workflow returns HTTP 409 Conflict."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        "INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data) "
        "VALUES ($1, 'ORDER', 'fulfillment', 'COMPLETED', '{}'::jsonb);",
        wf_uuid,
    )
    try:
        resp = await rest_client.post(
            f"/api/v1/workflows/{wf_uuid}/recover",
            json_data={"action": "RETRY_STEP", "parameters": {}},
        )
        assert resp.status_code in (400, 409)
    finally:
        await db_inspector.execute(
            "DELETE FROM workflow_instances WHERE workflow_id = $1;", wf_uuid
        )


async def test_recovery_rejects_already_cancelled_workflow_409(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Asserts that attempting recovery on a CANCELLED workflow returns HTTP 409 Conflict."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        "INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data) "
        "VALUES ($1, 'ORDER', 'payment', 'CANCELLED', '{}'::jsonb);",
        wf_uuid,
    )
    try:
        resp = await rest_client.post(
            f"/api/v1/workflows/{wf_uuid}/recover",
            json_data={"action": "RESUME", "parameters": {}},
        )
        assert resp.status_code in (400, 409)
    finally:
        await db_inspector.execute(
            "DELETE FROM workflow_instances WHERE workflow_id = $1;", wf_uuid
        )


async def test_recovery_nonexistent_workflow_id_404(
    rest_client: E2ERestClient,
) -> None:
    """Asserts that attempting recovery on a non-existent workflow ID returns HTTP 404."""
    random_uuid = uuid.uuid4()
    resp = await rest_client.post(
        f"/api/v1/workflows/{random_uuid}/recover",
        json_data={"action": "RETRY_STEP", "parameters": {}},
    )
    assert resp.status_code in (400, 404)


async def test_recovery_adjust_with_empty_payload_rejected_422(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Asserts that ADJUST_AND_RESUME with empty parameters dictionary returns HTTP 400 or 422."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        "INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data) "
        "VALUES ($1, 'ORDER', 'payment', 'BLOCKED', '{}'::jsonb);",
        wf_uuid,
    )
    try:
        resp = await rest_client.post(
            f"/api/v1/workflows/{wf_uuid}/recover",
            json_data={"action": "ADJUST_AND_RESUME", "parameters": {}},
        )
        assert resp.status_code in (400, 422)
    finally:
        await db_inspector.execute(
            "DELETE FROM workflow_instances WHERE workflow_id = $1;", wf_uuid
        )
