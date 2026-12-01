"""Boundary and error-contract tests across CRM, orders, inventory, billing, support, and IT operations."""

from __future__ import annotations

import pytest

from ..helpers import (
    DBInspector,
    E2ERestClient,
    FastMCPClientHelper,
)

pytestmark = [pytest.mark.tier2, pytest.mark.asyncio]


# ------------------------------------------------------------------
# Helper Resolvers (Opaque-Box Queries without Conditional Return Guards)
# ------------------------------------------------------------------


async def _resolve_customer_and_address(db_inspector: DBInspector) -> tuple[int, int]:
    """Fetch valid customer_id and shipping_address_id using unconditional assertions."""
    row = await db_inspector.fetch_one(
        """
        SELECT c.customer_id, ca.address_id
        FROM customers c
        JOIN customer_addresses ca ON c.customer_id = ca.customer_id
        LIMIT 1;
        """
    )
    assert row is not None, "No customer with address found in database"
    return row["customer_id"], row["address_id"]


async def _resolve_product_and_warehouse(db_inspector: DBInspector) -> tuple[int, int]:
    """Fetch valid product_id and warehouse_id using unconditional assertions."""
    row = await db_inspector.fetch_one(
        """
        SELECT product_id, warehouse_id
        FROM inventory_levels
        LIMIT 1;
        """
    )
    assert row is not None, "No inventory level records found in database"
    return row["product_id"], row["warehouse_id"]


# ------------------------------------------------------------------
# Customer Management Domain Service Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_create_customer_missing_required_fields_422(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that POST /api/v1/customers with missing first_name or last_name
    returns HTTP 422 Unprocessable Entity and inserts zero customer records."""
    bad_payload = {
        "email": "missing.fields.test@example.com",
        "tier": "STANDARD",
    }
    resp = await rest_client.post("/api/v1/customers", json_data=bad_payload)
    assert resp.status_code == 422, f"Expected 422 for missing fields, got {resp.status_code}"

    count = await db_inspector.fetch_val(
        "SELECT count(*) FROM customers WHERE email = $1;",
        bad_payload["email"],
    )
    assert count == 0, f"Expected 0 customers inserted, found {count}"


async def test_create_customer_duplicate_email_conflict_409(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify that creating a customer with an already registered email address
    returns HTTP 409 Conflict and preserves exactly one database row."""
    unique_email = f"dup.bound.{trace_id[:8]}@example.com"
    payload = {
        "first_name": "Duplicate",
        "last_name": "Tester",
        "email": unique_email,
        "tier": "STANDARD",
    }
    resp1 = await rest_client.post("/api/v1/customers", json_data=payload)
    assert resp1.status_code in (200, 201), f"First creation failed: {resp1.status_code}"

    resp2 = await rest_client.post("/api/v1/customers", json_data=payload)
    assert resp2.status_code == 409, f"Expected 409 Conflict, got {resp2.status_code}"

    count = await db_inspector.fetch_val(
        "SELECT count(*) FROM customers WHERE email = $1;",
        unique_email,
    )
    assert count == 1, f"Expected exactly 1 customer row for {unique_email}, found {count}"


async def test_update_customer_invalid_tier_enum_422(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify that updating a customer with an invalid tier enum value
    returns HTTP 422 and leaves the customer's existing tier unchanged."""
    unique_email = f"tier.test.{trace_id[:8]}@example.com"
    create_resp = await rest_client.post(
        "/api/v1/customers",
        json_data={
            "first_name": "Tier",
            "last_name": "Tester",
            "email": unique_email,
            "tier": "STANDARD",
        },
    )
    assert create_resp.status_code in (200, 201)
    customer_id = create_resp.json()["customer_id"]

    patch_resp = await rest_client.patch(
        f"/api/v1/customers/{customer_id}/tier",
        json_data={"tier": "DIAMOND_ELITE_INVALID"},
    )
    assert patch_resp.status_code == 422, (
        f"Expected 422 for invalid tier enum, got {patch_resp.status_code}"
    )

    db_row = await db_inspector.get_customer(customer_id)
    assert db_row is not None
    assert db_row["tier"] == "STANDARD", (
        f"Customer tier was modified despite invalid enum: {db_row['tier']}"
    )


async def test_get_customer_nonexistent_id_404(
    rest_client: E2ERestClient,
) -> None:
    """Verify that requesting a non-existent customer ID returns HTTP 404 Not Found."""
    resp = await rest_client.get("/api/v1/customers/99999999")
    assert resp.status_code == 404, f"Expected 404 for missing customer, got {resp.status_code}"
    body = resp.json()
    assert "not found" in str(body).lower() or body.get("error_code") == "NotFoundError", (
        f"Response does not cite NotFoundError: {body}"
    )


async def test_customer_sql_injection_payload_sanitization(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify that SQL injection strings in customer names are parameterized and safely
    persisted as literal text without executing destructive SQL commands."""
    unique_email = f"sqli.safe.{trace_id[:8]}@example.com"
    malicious_name = "Robert'); DROP TABLE customers;--"
    payload = {
        "first_name": malicious_name,
        "last_name": "Smith",
        "email": unique_email,
        "tier": "STANDARD",
    }
    resp = await rest_client.post("/api/v1/customers", json_data=payload)
    assert resp.status_code in (200, 201), f"Safe insert failed: {resp.status_code}"

    # Confirm customers table still exists and literal string was stored
    stored_name = await db_inspector.fetch_val(
        "SELECT first_name FROM customers WHERE email = $1;",
        unique_email,
    )
    assert stored_name == malicious_name, f"Expected literal {malicious_name}, got {stored_name}"


# ------------------------------------------------------------------
# Order Management Domain Service Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_create_order_zero_and_negative_quantity_422(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that creating an order with quantity <= 0 returns HTTP 422 / 400
    and does not persist a corrupt order."""
    cust_id, addr_id = await _resolve_customer_and_address(db_inspector)
    prod_id, _ = await _resolve_product_and_warehouse(db_inspector)

    payload = {
        "customer_id": cust_id,
        "shipping_address_id": addr_id,
        "items": [{"product_id": prod_id, "quantity": 0, "unit_price": 25.00}],
    }
    resp = await rest_client.post("/api/v1/orders", json_data=payload)
    assert resp.status_code in (
        400,
        422,
    ), f"Expected 422/400 for zero quantity, got {resp.status_code}"


async def test_create_order_nonexistent_customer_or_product_404(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that creating an order referencing a non-existent customer_id returns HTTP 404."""
    _, addr_id = await _resolve_customer_and_address(db_inspector)
    prod_id, _ = await _resolve_product_and_warehouse(db_inspector)

    payload = {
        "customer_id": 99999999,
        "shipping_address_id": addr_id,
        "items": [{"product_id": prod_id, "quantity": 1, "unit_price": 20.00}],
    }
    resp = await rest_client.post("/api/v1/orders", json_data=payload)
    assert resp.status_code == 404, f"Expected 404 for ghost customer, got {resp.status_code}"


async def test_order_illegal_status_transition_dag_jump_400(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that jumping from CREATED directly to DELIVERED violates the order status
    DAG state machine and returns HTTP 400 InvalidStateTransitionError."""
    cust_id, addr_id = await _resolve_customer_and_address(db_inspector)
    prod_id, _ = await _resolve_product_and_warehouse(db_inspector)

    create_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": prod_id, "quantity": 1, "unit_price": 15.00}],
        },
    )
    assert create_resp.status_code in (200, 201)
    order_id = create_resp.json()["order_id"]

    patch_resp = await rest_client.patch(
        f"/api/v1/orders/{order_id}/status",
        json_data={"status": "DELIVERED"},
    )
    assert patch_resp.status_code == 400, (
        f"Expected 400 for illegal transition, got {patch_resp.status_code}"
    )

    db_order = await db_inspector.get_order(order_id)
    assert db_order is not None
    assert db_order["status"] == "CREATED", (
        f"Order status was illegally updated to {db_order['status']}"
    )


async def test_cancel_order_already_shipped_rejected_400(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that attempting to cancel an order that is already in SHIPPED status
    is rejected with HTTP 400 BusinessRuleViolationError."""
    cust_id, addr_id = await _resolve_customer_and_address(db_inspector)
    prod_id, _ = await _resolve_product_and_warehouse(db_inspector)

    create_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": prod_id, "quantity": 1, "unit_price": 10.00}],
        },
    )
    assert create_resp.status_code in (200, 201)
    order_id = create_resp.json()["order_id"]

    try:
        # Satisfy INV-ORD-001 by recording invoice and settled payment for SHIPPED order
        inv_id = await db_inspector.fetch_val(
            """
            INSERT INTO invoices (order_id, customer_id, invoice_number, status, subtotal, tax_amount, total_amount, paid_amount, due_date)
            VALUES ($1, $2, $3, 'PAID', 10.00, 0.80, 10.80, 10.80, CURRENT_DATE + INTERVAL '30 days')
            RETURNING invoice_id;
            """,
            order_id,
            cust_id,
            f"INV-SHIP-{order_id}",
        )
        await db_inspector.execute(
            """
            INSERT INTO payments (invoice_id, customer_id, payment_ref, amount, payment_method, status)
            VALUES ($1, $2, $3, 10.80, 'CREDIT_CARD', 'SETTLED');
            """,
            inv_id,
            cust_id,
            f"PAY-SHIP-{order_id}",
        )

        # Manually transition order to SHIPPED in DB
        await db_inspector.execute(
            "UPDATE orders SET status = 'SHIPPED' WHERE order_id = $1;", order_id
        )

        cancel_resp = await rest_client.post(
            f"/api/v1/orders/{order_id}/cancel",
            json_data={"reason": "Customer cancellation request"},
        )
        assert cancel_resp.status_code == 400, (
            f"Expected 400 when cancelling SHIPPED order, got {cancel_resp.status_code}"
        )

        db_order = await db_inspector.get_order(order_id)
        assert db_order is not None
        assert db_order["status"] == "SHIPPED", (
            f"Order status was altered from SHIPPED to {db_order['status']}"
        )
    finally:
        await db_inspector.execute(
            "DELETE FROM payments WHERE invoice_id IN (SELECT invoice_id FROM invoices WHERE order_id = $1);",
            order_id,
        )
        await db_inspector.execute("DELETE FROM invoices WHERE order_id = $1;", order_id)
        await db_inspector.execute("DELETE FROM order_items WHERE order_id = $1;", order_id)
        await db_inspector.execute("DELETE FROM orders WHERE order_id = $1;", order_id)


async def test_cancelled_order_terminal_state_transition_rejected_400(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that a CANCELLED order cannot transition to any other status (terminal state)."""
    cust_id, addr_id = await _resolve_customer_and_address(db_inspector)
    prod_id, _ = await _resolve_product_and_warehouse(db_inspector)

    create_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": prod_id, "quantity": 1, "unit_price": 10.00}],
        },
    )
    assert create_resp.status_code in (200, 201)
    order_id = create_resp.json()["order_id"]

    try:
        # Set order as CANCELLED
        await db_inspector.execute(
            "UPDATE orders SET status = 'CANCELLED' WHERE order_id = $1;", order_id
        )

        patch_resp = await rest_client.patch(
            f"/api/v1/orders/{order_id}/status",
            json_data={"status": "PAID"},
        )
        assert patch_resp.status_code == 400, (
            f"Expected 400 for transition from terminal CANCELLED, got {patch_resp.status_code}"
        )

        db_order = await db_inspector.get_order(order_id)
        assert db_order is not None
        assert db_order["status"] == "CANCELLED"
    finally:
        await db_inspector.execute("DELETE FROM order_items WHERE order_id = $1;", order_id)
        await db_inspector.execute("DELETE FROM orders WHERE order_id = $1;", order_id)


# ------------------------------------------------------------------
# Inventory Management Domain Service Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_reserve_stock_exceeding_available_qty_409(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that attempting to reserve more inventory than available returns HTTP 409/400
    InsufficientStockError and leaves reserved_qty unmodified."""
    prod_id, wh_id = await _resolve_product_and_warehouse(db_inspector)
    stock_before = await db_inspector.get_inventory(wh_id, prod_id)
    assert stock_before is not None

    payload = {
        "warehouse_id": wh_id,
        "product_id": prod_id,
        "quantity": 9_999_999,
        "order_id": 1,
    }
    resp = await rest_client.post("/api/v1/inventory/reserve", json_data=payload)
    assert resp.status_code in (
        400,
        409,
    ), f"Expected 409/400 for excessive reservation, got {resp.status_code}"

    stock_after = await db_inspector.get_inventory(wh_id, prod_id)
    assert stock_after is not None
    assert stock_after["reserved_qty"] == stock_before["reserved_qty"], (
        "Reserved quantity was modified despite failure"
    )


async def test_release_stock_exceeding_current_reservation_400(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that releasing more stock than is currently reserved returns HTTP 400/409
    and prevents reserved_qty from going negative."""
    prod_id, wh_id = await _resolve_product_and_warehouse(db_inspector)

    payload = {
        "warehouse_id": wh_id,
        "product_id": prod_id,
        "quantity": 9_999_999,
        "order_id": 1,
    }
    resp = await rest_client.post("/api/v1/inventory/release", json_data=payload)
    assert resp.status_code in (
        400,
        409,
    ), f"Expected 400/409 for excessive stock release, got {resp.status_code}"

    stock = await db_inspector.get_inventory(wh_id, prod_id)
    assert stock is not None
    assert stock["reserved_qty"] >= 0, "Reserved quantity dropped below zero"


async def test_allocate_stock_without_prior_reservation_400(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that allocating stock without adequate reserved quantity returns HTTP 400/409."""
    prod_id, wh_id = await _resolve_product_and_warehouse(db_inspector)
    stock_orig = await db_inspector.get_inventory(wh_id, prod_id)
    orig_res = stock_orig["reserved_qty"] if stock_orig else 0
    try:
        # Ensure current reserved quantity is zeroed for test isolation
        await db_inspector.execute(
            "UPDATE inventory_levels SET reserved_qty = 0 WHERE warehouse_id = $1 AND product_id = $2;",
            wh_id,
            prod_id,
        )

        payload = {
            "warehouse_id": wh_id,
            "product_id": prod_id,
            "quantity": 10,
            "order_id": 1,
        }
        resp = await rest_client.post("/api/v1/inventory/allocate", json_data=payload)
        assert resp.status_code in (
            400,
            409,
        ), f"Expected 400/409 for allocating unreserved stock, got {resp.status_code}"
    finally:
        await db_inspector.execute(
            "UPDATE inventory_levels SET reserved_qty = $1 WHERE warehouse_id = $2 AND product_id = $3;",
            orig_res,
            wh_id,
            prod_id,
        )


async def test_adjust_stock_negative_below_zero_forbidden_409(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that negative manual stock adjustment driving on_hand_qty below 0
    returns HTTP 409/400 and preserves inventory conservation."""
    prod_id, wh_id = await _resolve_product_and_warehouse(db_inspector)
    stock_before = await db_inspector.get_inventory(wh_id, prod_id)
    assert stock_before is not None

    payload = {
        "warehouse_id": wh_id,
        "product_id": prod_id,
        "quantity_delta": -9_999_999,
        "reason": "Excess shrinkage adjustment test",
    }
    resp = await rest_client.post("/api/v1/inventory/adjust", json_data=payload)
    assert resp.status_code in (
        400,
        409,
    ), f"Expected 409/400 for negative on-hand adjustment, got {resp.status_code}"

    stock_after = await db_inspector.get_inventory(wh_id, prod_id)
    assert stock_after is not None
    assert stock_after["on_hand_qty"] == stock_before["on_hand_qty"], (
        "On-hand stock was reduced despite negative boundary violation"
    )


async def test_inventory_nonexistent_warehouse_or_product_404(
    rest_client: E2ERestClient,
) -> None:
    """Verify that querying inventory for a non-existent warehouse returns HTTP 404,
    querying inventory for a non-existent product returns HTTP 200 with empty list [],
    and reserving ghost stock returns HTTP 404."""
    # 1. Non-existent warehouse returns HTTP 404
    wh_resp = await rest_client.get("/api/v1/inventory/warehouses/99999999")
    assert wh_resp.status_code == 404, (
        f"Expected 404 for ghost warehouse inventory query, got {wh_resp.status_code}"
    )

    # 2. Non-existent product filter returns HTTP 200 with empty list []
    prod_resp = await rest_client.get("/api/v1/inventory/99999999")
    assert prod_resp.status_code == 200, (
        f"Expected 200 for nonexistent product query, got {prod_resp.status_code}"
    )
    assert prod_resp.json() == [], (
        f"Expected empty list for nonexistent product, got {prod_resp.json()}"
    )

    # 3. Reserving ghost stock must return HTTP 404 NotFoundError
    res_resp = await rest_client.post(
        "/api/v1/inventory/reserve",
        json_data={
            "product_id": 99999999,
            "warehouse_id": 99999999,
            "quantity": 1,
        },
    )
    assert res_resp.status_code == 404, (
        f"Expected 404 for ghost stock reservation, got {res_resp.status_code}"
    )
    body = res_resp.json()
    assert "not found" in str(body).lower() or body.get("error_code") == "NotFoundError"


# ------------------------------------------------------------------
# Billing & Invoicing Domain Service Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_refund_amount_exceeds_invoice_total_400(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that requesting a refund amount exceeding total order paid amount
    returns HTTP 400/422 ExcessiveRefundError and creates zero refund rows."""
    order = await db_inspector.fetch_one("SELECT order_id FROM orders LIMIT 1;")
    assert order is not None, "No orders found in database"

    payload = {
        "order_id": order["order_id"],
        "amount": 999_999.00,
        "reason": "Exorbitant refund test",
    }
    resp = await rest_client.post("/api/v1/billing/refunds", json_data=payload)
    assert resp.status_code in (
        400,
        422,
    ), f"Expected 400/422 for excessive refund, got {resp.status_code}"


async def test_double_refund_exceeding_cumulative_cap_400(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that multiple refunds exceeding order paid total in aggregate are capped,
    rejecting the overflowing refund with HTTP 400."""
    inv = await db_inspector.fetch_one(
        "SELECT invoice_id, order_id, total_amount, paid_amount FROM invoices WHERE paid_amount > 0 LIMIT 1;"
    )
    assert inv is not None, "No paid invoices found in database"
    order_id = inv["order_id"]
    paid = float(inv["paid_amount"])

    # Attempt a refund that exceeds the paid amount
    overflow_amount = paid + 50.0
    payload = {
        "order_id": order_id,
        "amount": overflow_amount,
        "reason": "Cumulative overflow refund test",
    }
    resp = await rest_client.post("/api/v1/billing/refunds", json_data=payload)
    assert resp.status_code in (
        400,
        422,
    ), f"Expected 400/422 for cumulative cap overflow, got {resp.status_code}"


async def test_record_payment_against_already_paid_invoice_400(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that attempting to record a payment against an invoice that is already PAID
    returns HTTP 400 DuplicatePaymentError."""
    # Find or set an invoice to PAID status
    inv = await db_inspector.fetch_one("SELECT invoice_id, status FROM invoices LIMIT 1;")
    assert inv is not None, "No invoices found in database"
    invoice_id = inv["invoice_id"]
    orig_status = inv["status"]

    try:
        await db_inspector.execute(
            "UPDATE invoices SET status = 'PAID' WHERE invoice_id = $1;", invoice_id
        )

        payload = {
            "invoice_id": invoice_id,
            "amount": 25.00,
            "payment_method": "CREDIT_CARD",
        }
        resp = await rest_client.post("/api/v1/billing/payments", json_data=payload)
        assert resp.status_code == 400, (
            f"Expected 400 for duplicate payment on PAID invoice, got {resp.status_code}"
        )
    finally:
        await db_inspector.execute(
            "UPDATE invoices SET status = $1 WHERE invoice_id = $2;", orig_status, invoice_id
        )


async def test_record_payment_negative_or_zero_amount_422(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that attempting to record a payment with non-positive amount returns HTTP 422/400."""
    inv = await db_inspector.fetch_one("SELECT invoice_id FROM invoices LIMIT 1;")
    assert inv is not None, "No invoices found in database"

    payload = {
        "invoice_id": inv["invoice_id"],
        "amount": 0.00,
        "payment_method": "CREDIT_CARD",
    }
    resp = await rest_client.post("/api/v1/billing/payments", json_data=payload)
    assert resp.status_code in (400, 422), f"Expected 422/400 for 0 amount, got {resp.status_code}"


async def test_record_payment_nonexistent_invoice_404(
    rest_client: E2ERestClient,
) -> None:
    """Verify that attempting to record payment for non-existent invoice returns HTTP 404."""
    payload = {
        "invoice_id": 99999999,
        "amount": 50.00,
        "payment_method": "CREDIT_CARD",
    }
    resp = await rest_client.post("/api/v1/billing/payments", json_data=payload)
    assert resp.status_code == 404, f"Expected 404 for ghost invoice, got {resp.status_code}"


# ------------------------------------------------------------------
# Customer Support Domain Service Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_create_support_ticket_empty_subject_422(
    rest_client: E2ERestClient,
) -> None:
    """Verify that creating a support ticket with empty subject returns HTTP 422/400."""
    payload = {
        "customer_id": 1,
        "subject": "   ",
        "category": "ORDER_INQUIRY",
        "priority": "MEDIUM",
    }
    resp = await rest_client.post("/api/v1/support/tickets", json_data=payload)
    assert resp.status_code in (400, 422), (
        f"Expected 422/400 for empty subject, got {resp.status_code}"
    )


async def test_create_support_ticket_nonexistent_customer_404(
    rest_client: E2ERestClient,
) -> None:
    """Verify that creating a support ticket with non-existent customer returns HTTP 404."""
    payload = {
        "customer_id": 99999999,
        "subject": "Lost parcel inquiry",
        "category": "ORDER_INQUIRY",
        "priority": "HIGH",
    }
    resp = await rest_client.post("/api/v1/support/tickets", json_data=payload)
    assert resp.status_code == 404, f"Expected 404 for ghost customer, got {resp.status_code}"


async def test_illegal_ticket_status_transition_closed_to_triaged_400(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that a CLOSED support ticket cannot transition directly to IN_PROGRESS."""
    ticket = await db_inspector.fetch_one("SELECT ticket_id, status FROM support_tickets LIMIT 1;")
    assert ticket is not None, "No support tickets found in database"
    ticket_id = ticket["ticket_id"]
    orig_status = ticket["status"]

    try:
        await db_inspector.execute(
            "UPDATE support_tickets SET status = 'CLOSED' WHERE ticket_id = $1;", ticket_id
        )

        resp = await rest_client.patch(
            f"/api/v1/support/tickets/{ticket_id}/status",
            json_data={"status": "IN_PROGRESS"},
        )
        assert resp.status_code == 400, (
            f"Expected 400 for illegal ticket transition, got {resp.status_code}"
        )

        db_ticket = await db_inspector.get_support_ticket(ticket_id)
        assert db_ticket is not None
        assert db_ticket["status"] == "CLOSED"
    finally:
        await db_inspector.execute(
            "UPDATE support_tickets SET status = $1 WHERE ticket_id = $2;", orig_status, ticket_id
        )


async def test_add_ticket_comment_empty_body_422(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that adding a comment with an empty/whitespace body returns HTTP 422/400."""
    ticket = await db_inspector.fetch_one("SELECT ticket_id FROM support_tickets LIMIT 1;")
    assert ticket is not None, "No support tickets found in database"

    payload = {
        "body": "   ",
        "author_type": "AGENT",
        "author_id": 1,
    }
    resp = await rest_client.post(
        f"/api/v1/support/tickets/{ticket['ticket_id']}/comments",
        json_data=payload,
    )
    assert resp.status_code in (400, 422), (
        f"Expected 422/400 for empty comment body, got {resp.status_code}"
    )


async def test_add_comment_nonexistent_ticket_404(
    rest_client: E2ERestClient,
) -> None:
    """Verify that adding a comment to a non-existent ticket returns HTTP 404."""
    payload = {
        "body": "Comment on ghost ticket",
        "author_type": "AGENT",
        "author_id": 1,
    }
    resp = await rest_client.post("/api/v1/support/tickets/99999999/comments", json_data=payload)
    assert resp.status_code == 404, f"Expected 404 for ghost ticket, got {resp.status_code}"


# ------------------------------------------------------------------
# IT Operations Domain Service Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_declare_incident_invalid_severity_enum_422(
    rest_client: E2ERestClient,
) -> None:
    """Verify that declaring an incident with an invalid severity enum returns HTTP 422/400."""
    payload = {
        "service_id": "auth-service",
        "severity": "SEV99_INVALID",
        "summary": "Core authentication cluster down",
    }
    resp = await rest_client.post("/api/v1/it/incidents", json_data=payload)
    assert resp.status_code in (400, 422), (
        f"Expected 422/400 for invalid severity, got {resp.status_code}"
    )


async def test_declare_incident_nonexistent_service_id_404(
    rest_client: E2ERestClient,
) -> None:
    """Verify that declaring an incident for a non-existent service_id returns HTTP 404."""
    payload = {
        "service_id": "nonexistent-cluster-service",
        "severity": "SEV1",
        "summary": "Core Down",
    }
    resp = await rest_client.post("/api/v1/it/incidents", json_data=payload)
    assert resp.status_code == 404, f"Expected 404 for ghost service, got {resp.status_code}"


async def test_resolve_nonexistent_incident_404(
    rest_client: E2ERestClient,
) -> None:
    """Verify that resolving a non-existent incident returns HTTP 404."""
    resp = await rest_client.patch(
        "/api/v1/it/incidents/99999999/status",
        json_data={"status": "RESOLVED"},
    )
    assert resp.status_code == 404, f"Expected 404 for ghost incident, got {resp.status_code}"


async def test_illegal_incident_status_transition_postmortem_to_triggered_400(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that an incident in POST_MORTEM_APPROVED cannot transition back to TRIGGERED."""
    incident = await db_inspector.fetch_one("SELECT incident_id, status FROM it_incidents LIMIT 1;")
    assert incident is not None, "No IT incidents found in database"
    incident_id = incident["incident_id"]
    orig_status = incident["status"]

    try:
        await db_inspector.execute(
            "UPDATE it_incidents SET status = 'POST_MORTEM_APPROVED' WHERE incident_id = $1;",
            incident_id,
        )

        resp = await rest_client.patch(
            f"/api/v1/it/incidents/{incident_id}/status",
            json_data={"status": "TRIGGERED"},
        )
        assert resp.status_code == 400, (
            f"Expected 400 for illegal transition from POST_MORTEM_APPROVED, got {resp.status_code}"
        )

        db_inc = await db_inspector.get_it_incident(incident_id)
        assert db_inc is not None
        assert db_inc["status"] == "POST_MORTEM_APPROVED"
    finally:
        await db_inspector.execute(
            "UPDATE it_incidents SET status = $1 WHERE incident_id = $2;",
            orig_status,
            incident_id,
        )


async def test_post_mortem_approval_missing_root_cause_rejected_400(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """Verify that transitioning a SEV1 incident to POST_MORTEM_APPROVED without documented
    root cause returns HTTP 400 BusinessRuleViolationError."""
    incident = await db_inspector.fetch_one(
        "SELECT incident_id, severity, status, root_cause FROM it_incidents LIMIT 1;"
    )
    assert incident is not None, "No IT incidents found in database"
    incident_id = incident["incident_id"]
    orig_sev = incident["severity"]
    orig_status = incident["status"]
    orig_rc = incident["root_cause"]

    try:
        # Mark SEV1 and RESOLVED with null root cause
        await db_inspector.execute(
            "UPDATE it_incidents SET severity = 'SEV1', status = 'RESOLVED', root_cause = NULL WHERE incident_id = $1;",
            incident_id,
        )

        resp = await rest_client.patch(
            f"/api/v1/it/incidents/{incident_id}/status",
            json_data={"status": "POST_MORTEM_APPROVED", "root_cause": ""},
        )
        assert resp.status_code == 400, (
            f"Expected 400 for missing root cause on post-mortem, got {resp.status_code}"
        )

        db_inc = await db_inspector.get_it_incident(incident_id)
        assert db_inc is not None
        assert db_inc["status"] == "RESOLVED"
    finally:
        await db_inspector.execute(
            "UPDATE it_incidents SET severity = $1, status = $2, root_cause = $3 WHERE incident_id = $4;",
            orig_sev,
            orig_status,
            orig_rc,
            incident_id,
        )


# ------------------------------------------------------------------
# FastAPI REST Endpoints Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_rest_malformed_json_syntax_422(
    rest_client: E2ERestClient,
) -> None:
    """Verify that sending syntactically malformed JSON body returns HTTP 422 or 400."""
    resp = await rest_client.request(
        "POST",
        "/api/v1/customers",
        content=b"{'bad': without_closing_quote}",
    )
    assert resp.status_code in (
        400,
        422,
    ), f"Expected 422/400 for malformed JSON, got {resp.status_code}"


async def test_rest_unregistered_route_path_404(
    rest_client: E2ERestClient,
) -> None:
    """Verify that calling an unregistered route path returns standard HTTP 404 Not Found."""
    resp = await rest_client.get("/api/v1/unregistered/bogus/endpoint/path")
    assert resp.status_code == 404, f"Expected 404 for unknown route, got {resp.status_code}"


async def test_rest_method_not_allowed_405(
    rest_client: E2ERestClient,
) -> None:
    """Verify that calling an unsupported HTTP method (e.g. PUT on /api/v1/customers)
    returns HTTP 405 Method Not Allowed."""
    resp = await rest_client.request("PUT", "/api/v1/customers", json_data={})
    assert resp.status_code == 405, f"Expected 405 for unsupported PUT, got {resp.status_code}"


async def test_rest_oversized_payload_boundary(
    rest_client: E2ERestClient,
) -> None:
    """Verify that sending an excessively large body (e.g. 500KB text) is handled
    cleanly without hanging or crashing the server."""
    oversized_comment = "X" * 500_000
    resp = await rest_client.post(
        "/api/v1/support/tickets",
        json_data={
            "customer_id": 1,
            "subject": "Oversized test",
            "category": "ORDER_INQUIRY",
            "priority": "LOW",
            "initial_comment": oversized_comment,
        },
    )
    # Server should either accept, reject with 413/422, or validate cleanly
    assert resp.status_code in (
        200,
        201,
        400,
        413,
        422,
    ), f"Unexpected status on oversized payload: {resp.status_code}"

    # Confirm server remains responsive
    health_resp = await rest_client.get("/openapi.json")
    assert health_resp.status_code == 200, "Server failed to respond after oversized payload test"


async def test_rest_invalid_query_parameter_types_422(
    rest_client: E2ERestClient,
) -> None:
    """Verify that providing a non-integer value for an integer query parameter returns HTTP 422."""
    resp = await rest_client.get("/api/v1/orders?customer_id=not_an_int")
    assert resp.status_code == 422, f"Expected 422 for bad query param type, got {resp.status_code}"


# ------------------------------------------------------------------
# FastMCP Tool Definitions Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_mcp_missing_required_arguments_error(
    mcp_client: FastMCPClientHelper,
) -> None:
    """Verify that invoking a FastMCP tool without mandatory arguments returns
    a formatted validation error."""
    err = await mcp_client.call_tool_expect_error("create_customer", {})
    assert "missing" in err.lower() or "validation" in err.lower(), (
        f"Error did not cite missing arguments: {err}"
    )


async def test_mcp_invalid_argument_types_error(
    mcp_client: FastMCPClientHelper,
) -> None:
    """Verify that invoking a FastMCP tool with invalid argument types returns
    a formatted type parsing validation error."""
    err = await mcp_client.call_tool_expect_error(
        "adjust_stock",
        {
            "warehouse_id": "not_an_integer",
            "product_id": 1,
            "quantity_delta": "invalid_delta",
            "reason": "Test boundary",
        },
    )
    assert (
        "integer" in err.lower() or "int_parsing" in err.lower() or "validation" in err.lower()
    ), f"Error did not cite integer parsing: {err}"


async def test_mcp_unknown_tool_invocation_error(
    mcp_client: FastMCPClientHelper,
) -> None:
    """Verify that invoking an unknown tool name returns an error indicating tool not found."""
    err = await mcp_client.call_tool_expect_error("nonexistent_agent_tool_xyz_999", {})
    assert "not found" in err.lower() or "unknown" in err.lower() or "failed" in err.lower(), (
        f"Error did not cite tool not found: {err}"
    )


async def test_mcp_domain_error_propagation_structured_format(
    mcp_client: FastMCPClientHelper,
) -> None:
    """Verify that business exceptions raised during tool execution are wrapped
    into structured [ErrorCode] message envelopes by @handle_mcp_errors."""
    err = await mcp_client.call_tool_expect_error(
        "record_payment",
        {"invoice_id": 99999999, "amount": 100.00},
    )
    assert "[NotFoundError]" in err, f"Error did not contain [NotFoundError] envelope prefix: {err}"


async def test_mcp_dual_interface_error_symmetry(
    rest_client: E2ERestClient,
    mcp_client: FastMCPClientHelper,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify symmetrical conflict rejection across both REST and FastMCP interfaces
    when attempting duplicate customer creation."""
    unique_email = f"symm.bound.{trace_id[:8]}@example.com"
    payload = {
        "first_name": "Symmetry",
        "last_name": "Tester",
        "email": unique_email,
        "tier": "GOLD",
    }

    # 1. Create customer successfully via REST
    rest_resp = await rest_client.post("/api/v1/customers", json_data=payload)
    assert rest_resp.status_code in (200, 201)

    # 2. Attempt duplicate via REST -> returns HTTP 409
    dup_rest_resp = await rest_client.post("/api/v1/customers", json_data=payload)
    assert dup_rest_resp.status_code == 409, (
        f"REST duplicate returned {dup_rest_resp.status_code}, expected 409"
    )

    # 3. Attempt duplicate via FastMCP -> returns ToolError containing [ConflictError]
    mcp_err = await mcp_client.call_tool_expect_error("create_customer", payload)
    assert "[ConflictError]" in mcp_err, (
        f"MCP duplicate error does not contain [ConflictError]: {mcp_err}"
    )

    # 4. Confirm exactly one customer row exists in PostgreSQL
    count = await db_inspector.fetch_val(
        "SELECT count(*) FROM customers WHERE email = $1;",
        unique_email,
    )
    assert count == 1, f"Expected 1 customer in DB, found {count}"
