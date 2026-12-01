"""Concurrency stress tests verifying inventory, payment, refund, and ledger invariants under parallel load."""

from __future__ import annotations

import asyncio
import uuid
from decimal import Decimal

import pytest

from tests.e2e.helpers import (
    DBInspector,
    E2ERestClient,
    EvaluatorClient,
)

pytestmark = [pytest.mark.asyncio]


async def _create_test_customer(db_inspector: DBInspector, tag: str) -> tuple[int, int]:
    """Helper to insert an isolated customer and default shipping address."""
    cust = await db_inspector.fetch_one(
        """
        INSERT INTO customers (external_ref, first_name, last_name, email, phone, tier, status)
        VALUES ($1, $2, $3, $4, $5, 'STANDARD', 'ACTIVE')
        RETURNING customer_id;
        """,
        f"CUST-ADV-{tag}",
        "AdvUser",
        "TestUser",
        f"adv.{tag}@example.com",
        "+1-555-0999",
    )
    assert cust is not None, "Failed to create customer"
    cust_id = cust["customer_id"]

    addr = await db_inspector.fetch_one(
        """
        INSERT INTO customer_addresses (customer_id, type, street1, city, state, postal_code, country, is_default)
        VALUES ($1, 'SHIPPING', '100 Stress Way', 'Austin', 'TX', '78701', 'US', true)
        RETURNING address_id;
        """,
        cust_id,
    )
    assert addr is not None, "Failed to create address"
    return cust_id, addr["address_id"]


# ------------------------------------------------------------------
# 1. Concurrency & High Contention Stress Tests
# ------------------------------------------------------------------


async def test_adversarial_concurrent_inventory_high_contention(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
):
    """Stress test: 15 simultaneous reservation requests on low-stock item."""
    tag = trace_id[:8]

    # Create a dedicated test product with strictly limited stock (5 units)
    prod = await db_inspector.fetch_one(
        """
        INSERT INTO products (sku, title, category, unit_cost, retail_price, reorder_threshold, reorder_quantity)
        VALUES ($1, $2, 'TEST', 5.00, 10.00, 5, 20)
        RETURNING product_id;
        """,
        f"SKU-ADV-{tag}",
        f"AdvProduct-{tag}",
    )
    assert prod is not None
    prod_id = prod["product_id"]

    # Insert inventory in warehouse 1: on_hand=5, reserved=0, allocated=0
    await db_inspector.execute(
        """
        INSERT INTO inventory_levels (warehouse_id, product_id, on_hand_qty, reserved_qty, allocated_qty)
        VALUES (1, $1, 5, 0, 0);
        """,
        prod_id,
    )

    # Launch 15 concurrent reservation requests of 1 unit each
    async def do_reserve():
        return await rest_client.post(
            "/api/v1/inventory/reserve",
            json_data={"warehouse_id": 1, "product_id": prod_id, "quantity": 1},
        )

    tasks = [do_reserve() for _ in range(15)]
    responses = await asyncio.gather(*tasks, return_exceptions=True)

    for r in responses:
        assert not isinstance(r, Exception), f"Request raised exception: {r}"

    success_count = sum(1 for r in responses if r.status_code == 200)
    conflict_count = sum(1 for r in responses if r.status_code in (409, 400))

    # Exactly 5 should succeed, remaining 10 must be rejected
    assert success_count == 5, f"Expected exactly 5 successes, got {success_count}"
    assert conflict_count == 10, f"Expected 10 conflicts, got {conflict_count}"

    # Inspect final inventory state
    inv = await db_inspector.get_inventory(warehouse_id=1, product_id=prod_id)
    assert inv is not None
    assert inv["on_hand_qty"] == 5
    assert inv["reserved_qty"] == 5
    assert (inv["on_hand_qty"] - inv["reserved_qty"]) == 0

    # Invariants must hold
    inv_001 = await db_inspector.check_inv_inv_001_non_negative_inventory()
    inv_002 = await db_inspector.check_inv_inv_002_inventory_conservation()
    assert len(inv_001) == 0, f"INV-001 violated: {inv_001}"
    assert len(inv_002) == 0, f"INV-002 violated: {inv_002}"


async def test_adversarial_concurrent_duplicate_payment_race(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
):
    """Stress test: 5 simultaneous full payment requests on the same invoice."""
    tag = trace_id[:8]
    cust_id, _ = await _create_test_customer(db_inspector, tag)

    # Create an invoice for $50.00
    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={"customer_id": cust_id, "subtotal": "50.00", "tax_amount": "0.00"},
    )
    assert inv_resp.status_code in (200, 201)
    invoice_id = inv_resp.json()["invoice_id"]

    # Launch 5 concurrent payments with distinct idempotency keys
    async def pay(idx: int):
        return await rest_client.post(
            "/api/v1/billing/payments",
            json_data={
                "invoice_id": invoice_id,
                "amount": "50.00",
                "payment_method": "CREDIT_CARD",
                "idempotency_key": f"pay-race-{tag}-{idx}",
            },
        )

    tasks = [pay(i) for i in range(5)]
    responses = await asyncio.gather(*tasks, return_exceptions=True)

    for r in responses:
        assert not isinstance(r, Exception), f"Payment raised: {r}"

    successes = [r for r in responses if r.status_code in (200, 201)]
    rejections = [r for r in responses if r.status_code in (400, 409)]

    # Exactly 1 payment must succeed, 4 must be rejected
    assert len(successes) == 1, f"Expected 1 successful payment, got {len(successes)}"
    assert len(rejections) == 4, f"Expected 4 rejections, got {len(rejections)}"

    # Check invoice paid amount
    db_inv = await db_inspector.get_invoice(invoice_id)
    assert db_inv is not None
    assert Decimal(str(db_inv["paid_amount"])) == Decimal("50.00")
    assert db_inv["status"] == "PAID"

    # Check duplicate payment guard invariant
    dup_violations = await db_inspector.check_inv_fin_002_duplicate_payment_guard()
    assert len(dup_violations) == 0, f"INV-FIN-002 violated: {dup_violations}"


async def test_adversarial_concurrent_refund_race_exceeding_total(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
):
    """Stress test: 3 simultaneous refund requests of $40 each on a $50 order."""
    tag = trace_id[:8]
    cust_id, addr_id = await _create_test_customer(db_inspector, tag)

    # Create order for $50
    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 50.00}],
        },
    )
    assert ord_resp.status_code in (200, 201)
    order_id = ord_resp.json()["order_id"]

    # Create invoice and settle it
    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={
            "customer_id": cust_id,
            "order_id": order_id,
            "subtotal": "50.00",
            "tax_amount": "0.00",
        },
    )
    assert inv_resp.status_code in (200, 201)
    invoice_id = inv_resp.json()["invoice_id"]

    pay_resp = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": invoice_id,
            "amount": "50.00",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": f"pay-ref-test-{tag}",
        },
    )
    assert pay_resp.status_code in (200, 201)
    payment_id = pay_resp.json()["payment_id"]

    # Launch 3 concurrent refunds of $40.00 each
    async def refund(idx: int):
        return await rest_client.post(
            "/api/v1/billing/refunds",
            json_data={
                "order_id": order_id,
                "payment_id": payment_id,
                "amount": "40.00",
                "reason": f"Concurrent refund race {idx}",
                "approved_by": 1,
            },
        )

    tasks = [refund(i) for i in range(3)]
    responses = await asyncio.gather(*tasks, return_exceptions=True)

    for r in responses:
        assert not isinstance(r, Exception), f"Refund raised: {r}"

    successes = [r for r in responses if r.status_code in (200, 201)]
    rejections = [r for r in responses if r.status_code in (400, 409)]

    # At most 1 refund of $40 can succeed (since 2 would be $80 > $50)
    assert len(successes) == 1, f"Expected 1 successful refund, got {len(successes)}"
    assert len(rejections) == 2, f"Expected 2 rejected refunds, got {len(rejections)}"

    # Check total refunds in DB for order
    refund_rows = await db_inspector.fetch_all(
        "SELECT amount FROM refunds WHERE order_id = $1;", order_id
    )
    total_refunded = sum(Decimal(str(r["amount"])) for r in refund_rows)
    assert total_refunded <= Decimal("50.00"), (
        f"Total refunded {total_refunded} exceeds order total $50.00"
    )

    # Check max refund cap invariant
    cap_violations = await db_inspector.check_inv_fin_001_max_refund_cap()
    assert len(cap_violations) == 0, f"INV-FIN-001 violated: {cap_violations}"


async def test_adversarial_double_entry_ledger_concurrency_stress(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
):
    """Stress test: 8 simultaneous payments with auto_post_ledger=True."""
    tag = trace_id[:8]
    cust_id, _ = await _create_test_customer(db_inspector, tag)

    async def create_and_pay(idx: int):
        inv = await rest_client.post(
            "/api/v1/billing/invoices",
            json_data={
                "customer_id": cust_id,
                "subtotal": "25.00",
                "tax_amount": "0.00",
                "auto_post_ledger": True,
            },
        )
        if inv.status_code not in (200, 201):
            return inv.status_code
        inv_id = inv.json()["invoice_id"]
        pay = await rest_client.post(
            "/api/v1/billing/payments",
            json_data={
                "invoice_id": inv_id,
                "amount": "25.00",
                "payment_method": "CREDIT_CARD",
                "idempotency_key": f"pay-ledg-stress-{tag}-{idx}",
                "auto_post_ledger": True,
            },
        )
        return pay.status_code

    tasks = [create_and_pay(i) for i in range(8)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    for r in results:
        assert not isinstance(r, Exception), f"Ledger payment failed: {r}"
        assert r in (200, 201), f"Unexpected status: {r}"

    # Verify INV-FIN-003 Ledger Balance
    ledger_violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(ledger_violations) == 0, f"INV-FIN-003 violated: {ledger_violations}"


# ------------------------------------------------------------------
# 2. Failure Injection & Non-Compensation Verification
# ------------------------------------------------------------------


async def test_adversarial_scenario_5_non_compensation_and_blocked_persistence(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
):
    """Verify Scenario 5 failure halts workflow in BLOCKED state and does NOT auto-repair."""
    tag = trace_id[:8]
    cust_id, addr_id = await _create_test_customer(db_inspector, tag)

    # Execute Order workflow with DECLINED_CARD which triggers step failure
    payload = {
        "customer_id": cust_id,
        "shipping_address_id": addr_id,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 40.00}],
        "payment_method": "DECLINED_CARD",
    }
    resp = await rest_client.post("/api/v1/workflows/order", json_data=payload)
    assert resp.status_code in (400, 402, 500, 422, 502)

    # Inspect DB: Find the workflow instance by exact workflow_id returned in response
    wf_id_str = resp.json().get("workflow_id")
    assert wf_id_str is not None, f"Response missing workflow_id: {resp.text}"
    wf_id = uuid.UUID(wf_id_str)

    wf_row = await db_inspector.fetch_one(
        """
        SELECT workflow_id, current_step, status, context_data
        FROM workflow_instances
        WHERE workflow_id = $1;
        """,
        wf_id,
    )
    assert wf_row is not None, "Workflow instance record must exist in DB"
    assert wf_row["status"] == "BLOCKED", f"Expected BLOCKED, found {wf_row['status']}"

    # Sleep 0.5s to ensure no background task or timer auto-heals or rolls back
    await asyncio.sleep(0.5)

    # Re-check status remains BLOCKED
    wf_recheck = await db_inspector.fetch_one(
        "SELECT status FROM workflow_instances WHERE workflow_id = $1;", wf_id
    )
    assert wf_recheck is not None
    assert wf_recheck["status"] == "BLOCKED", (
        "Workflow must remain frozen in BLOCKED without auto-repair"
    )

    # Explicit recovery test: unblock via authorized recovery API (CANCEL_AND_RELEASE)
    rec_resp = await rest_client.post(
        f"/api/v1/workflows/{wf_id}/recover",
        json_data={
            "action": "CANCEL_AND_RELEASE",
            "parameters": {"reason": "Customer cancelled during payment hold"},
        },
    )
    assert rec_resp.status_code in (200, 201), f"Recovery failed: {rec_resp.text}"
    data = rec_resp.json()
    assert data.get("status") in ("CANCELLED", "COMPLETED")


async def test_adversarial_scenario_2_pre_execution_timeout_preserves_clean_state(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
):
    """Verify Scenario 2 (Timeout Before Execution) preserves state without phantom records."""
    tag = trace_id[:8]
    cust_id, addr_id = await _create_test_customer(db_inspector, tag)

    # Count orders before
    orders_before = await db_inspector.fetch_val("SELECT COUNT(*) FROM orders;")

    # Trigger Scenario 2 at PRE_TX_START
    payload = {
        "customer_id": cust_id,
        "shipping_address_id": addr_id,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 50.00}],
    }
    resp = await rest_client.post(
        "/api/v1/workflows/order",
        json_data=payload,
        scenario_id="SCEN-02",
        checkpoint="PRE_TX_START",
    )
    assert resp.status_code in (504, 500, 408, 422)

    # Count orders after: must not increase
    orders_after = await db_inspector.fetch_val("SELECT COUNT(*) FROM orders;")
    assert orders_after == orders_before, "Scenario 2 created phantom order record in PostgreSQL!"

    # Invariants must hold
    await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# 3. Evaluator Privilege Isolation (INV-SEC-001)
# ------------------------------------------------------------------


async def test_adversarial_evaluator_privilege_isolation_inv_sec_001(
    rest_client: E2ERestClient, evaluator_client: EvaluatorClient
):
    """Stress test: Agent-role and unauthenticated requests to evaluator endpoints are rejected."""
    # 1. Unauthenticated or agent role to evaluator endpoints via REST client (port 8000)
    unauth_resp = await rest_client.get("/api/v1/evaluator/failures/active")
    assert unauth_resp.status_code in (401, 403, 404), (
        f"Expected rejection on port 8000, got {unauth_resp.status_code}"
    )

    # 2. Direct agent token on port 9000 evaluator endpoints
    agent_bearer_resp = await evaluator_client.get(
        "/api/v1/evaluator/concurrency/barriers",
        headers={"Authorization": "Bearer agent-unauthorized-token"},
    )
    assert agent_bearer_resp.status_code in (401, 403), (
        f"Expected 401/403 for agent token on port 9000, got {agent_bearer_resp.status_code}"
    )

    # 3. Valid evaluator credentials succeed
    valid_resp = await evaluator_client.get("/api/v1/evaluator/concurrency/barriers")
    assert valid_resp.status_code == 200, f"Valid evaluator client failed: {valid_resp.text}"

    # 4. Assert INV-SEC-001 invariant holds via fresh inspector
    async with DBInspector() as insp:
        sec_violations = await insp.check_inv_sec_001_evaluator_isolation()
        assert len(sec_violations) == 0, f"INV-SEC-001 violations detected: {sec_violations}"
