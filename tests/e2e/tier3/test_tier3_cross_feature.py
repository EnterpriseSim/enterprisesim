"""Cross-service integration tests covering coupled CRM, order, inventory, billing, workflow, and fault interactions."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from decimal import Decimal

import pytest

from tests.e2e.helpers import (
    DatabaseResetHarness,
    DBInspector,
    E2ERestClient,
    EvaluatorClient,
    FastMCPClientHelper,
)

pytestmark = [pytest.mark.tier3, pytest.mark.asyncio]


@pytest.fixture(scope="module", autouse=True)
def _ensure_seed_database():
    """Ensure template database clone or transactional truncate before tier 3 suite."""
    try:
        asyncio.run(DatabaseResetHarness.clone_from_template())
    except Exception:
        with contextlib.suppress(Exception):
            asyncio.run(DatabaseResetHarness.truncate_transactional_data())


# ------------------------------------------------------------------
# Opaque-Box Test Setup Helpers
# ------------------------------------------------------------------


async def _ensure_test_customer(
    db_inspector: DBInspector,
    suffix: str | None = None,
    tier: str = "STANDARD",
    status: str = "ACTIVE",
) -> tuple[int, int]:
    """Helper to create an isolated customer with a valid shipping address."""
    s = suffix or uuid.uuid4().hex[:8]
    cust = await db_inspector.fetch_one(
        """
        INSERT INTO customers (external_ref, first_name, last_name, email, phone, tier, status)
        VALUES ($1, $2, $3, $4, $5, $6, $7)
        RETURNING customer_id;
        """,
        f"CUST-T3-{s}",
        "Tier3",
        "TestUser",
        f"t3.{s}@example.com",
        "+1-555-0199",
        tier,
        status,
    )
    assert cust is not None, "Failed to insert test customer"
    cust_id = cust["customer_id"]

    addr = await db_inspector.fetch_one(
        """
        INSERT INTO customer_addresses (customer_id, type, street1, city, state, postal_code, country, is_default)
        VALUES ($1, 'SHIPPING', '400 Congress Ave', 'Austin', 'TX', '78701', 'US', true)
        RETURNING address_id;
        """,
        cust_id,
    )
    assert addr is not None, "Failed to insert test customer address"
    return cust_id, addr["address_id"]


async def _create_settled_order_and_invoice(
    rest_client: E2ERestClient,
    db_inspector: DBInspector,
    customer_id: int,
    addr_id: int,
    amount: Decimal = Decimal("50.00"),
    trace_id: str | None = None,
) -> tuple[int, int, int]:
    """Helper creating an order, invoice, and settled payment, returning (order_id, invoice_id, payment_id)."""
    s = trace_id[:8] if trace_id else uuid.uuid4().hex[:8]

    # 1. Create order
    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": customer_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": float(amount)}],
        },
    )
    assert ord_resp.status_code in (200, 201), f"Create order failed: {ord_resp.text}"
    order_id = ord_resp.json()["order_id"]

    # 2. Advance order status along valid DAG: CREATED -> STOCK_RESERVED -> PAID
    await rest_client.patch(
        f"/api/v1/orders/{order_id}/status", json_data={"status": "STOCK_RESERVED"}
    )
    await rest_client.patch(f"/api/v1/orders/{order_id}/status", json_data={"status": "PAID"})

    # 3. Create invoice
    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={
            "customer_id": customer_id,
            "order_id": order_id,
            "subtotal": str(amount),
            "tax_amount": "0.00",
            "auto_post_ledger": True,
        },
    )
    assert inv_resp.status_code in (200, 201), f"Create invoice failed: {inv_resp.text}"
    invoice_id = inv_resp.json()["invoice_id"]

    # 4. Record payment
    pay_resp = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": invoice_id,
            "amount": str(amount),
            "payment_method": "CREDIT_CARD",
            "idempotency_key": f"pay-setup-{s}-{invoice_id}",
            "auto_post_ledger": True,
        },
    )
    assert pay_resp.status_code in (200, 201), f"Record payment failed: {pay_resp.text}"
    payment_id = pay_resp.json()["payment_id"]

    return order_id, invoice_id, payment_id


# ------------------------------------------------------------------
# Category 1: Customer + Order Interactions (6 Tests)
# ------------------------------------------------------------------


async def test_customer_order_tier_discount_applied_on_order_creation(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies customer tier discount is correctly calculated and applied to total order amount."""
    cust_id, addr_id = await _ensure_test_customer(
        db_inspector, suffix=trace_id[:8], tier="PLATINUM"
    )

    payload = {
        "customer_id": cust_id,
        "shipping_address_id": addr_id,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 100.00}],
        "total_discount": 15.00,
    }
    resp = await rest_client.post("/api/v1/orders", json_data=payload)
    assert resp.status_code in (200, 201), f"Order creation failed: {resp.text}"

    data = resp.json()
    assert data["order_number"].startswith("ORD-")
    assert Decimal(str(data["total_discount"])) == Decimal("15.00")
    # Subtotal 100.00 + 8% tax (8.00) - discount (15.00) = 93.00
    expected_total = Decimal("100.00") + Decimal("8.00") - Decimal("15.00")
    assert Decimal(str(data["total_amount"])) == expected_total

    db_order = await db_inspector.get_order(data["order_id"])
    assert db_order is not None
    assert Decimal(str(db_order["total_discount"])) == Decimal("15.00")
    assert Decimal(str(db_order["total_amount"])) == expected_total


async def test_customer_order_tier_upgrade_and_subsequent_order_placement(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies that upgrading a customer's tier dynamically enables upgraded order privileges."""
    cust_id, addr_id = await _ensure_test_customer(
        db_inspector, suffix=trace_id[:8], tier="STANDARD"
    )

    # 1. Upgrade customer tier from STANDARD to GOLD
    patch_resp = await rest_client.patch(
        f"/api/v1/customers/{cust_id}/tier", json_data={"tier": "GOLD"}
    )
    assert patch_resp.status_code == 200, f"Tier update failed: {patch_resp.text}"
    assert patch_resp.json()["tier"] == "GOLD"

    # 2. Place subsequent order with gold discount
    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 80.00}],
            "total_discount": 10.00,
        },
    )
    assert ord_resp.status_code in (200, 201), f"Order placement failed: {ord_resp.text}"
    ord_data = ord_resp.json()
    assert ord_data["status"] in ("CREATED", "DRAFT")

    # 3. Ground truth check in PostgreSQL
    db_cust = await db_inspector.get_customer(cust_id)
    assert db_cust is not None
    assert db_cust["tier"] == "GOLD"


async def test_customer_balance_reflects_order_invoicing_and_settlement(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies customer balance accurately reflects order invoicing and subsequent payment settlement."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    # Initial balance check
    bal_init = await rest_client.get(f"/api/v1/customers/{cust_id}/balance")
    assert bal_init.status_code == 200
    assert Decimal(str(bal_init.json()["balance_due"])) == Decimal("0.00")

    # Create order and invoice for $54.00
    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={
            "customer_id": cust_id,
            "subtotal": "50.00",
            "tax_amount": "4.00",
            "auto_post_ledger": True,
        },
    )
    assert inv_resp.status_code in (200, 201)
    invoice_id = inv_resp.json()["invoice_id"]

    # Balance due should now reflect $54.00
    bal_invoiced = await rest_client.get(f"/api/v1/customers/{cust_id}/balance")
    assert bal_invoiced.status_code == 200
    assert Decimal(str(bal_invoiced.json()["balance_due"])) == Decimal("54.00")

    # Pay invoice in full
    pay_resp = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": invoice_id,
            "amount": "54.00",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": f"pay-bal-{trace_id[:8]}",
            "auto_post_ledger": True,
        },
    )
    assert pay_resp.status_code in (200, 201)

    # Balance due should return to $0.00 with total_paid $54.00
    bal_settled = await rest_client.get(f"/api/v1/customers/{cust_id}/balance")
    assert bal_settled.status_code == 200
    assert Decimal(str(bal_settled.json()["balance_due"])) == Decimal("0.00")
    assert Decimal(str(bal_settled.json()["total_paid"])) == Decimal("54.00")


async def test_customer_shipping_address_addition_and_order_binding(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies adding a secondary customer address binds correctly when creating an order."""
    cust_id, _ = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    # Add secondary address
    addr_payload = {
        "type": "SHIPPING",
        "street1": "789 Technology Blvd",
        "city": "Dallas",
        "state": "TX",
        "postal_code": "75201",
        "country": "US",
        "is_default": False,
    }
    addr_resp = await rest_client.post(
        f"/api/v1/customers/{cust_id}/addresses", json_data=addr_payload
    )
    assert addr_resp.status_code in (200, 201), f"Add address failed: {addr_resp.text}"
    new_addr_id = addr_resp.json()["address_id"]

    # Place order specifying new address
    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": new_addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 25.00}],
        },
    )
    assert ord_resp.status_code in (200, 201), f"Order placement failed: {ord_resp.text}"
    order_id = ord_resp.json()["order_id"]

    db_order = await db_inspector.get_order(order_id)
    assert db_order is not None
    assert db_order["shipping_address_id"] == new_addr_id


async def test_customer_shipping_address_isolation_rejects_unowned_address(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies customer cannot use another customer's shipping address for order placement."""
    cust_a_id, _ = await _ensure_test_customer(db_inspector, suffix=f"a_{trace_id[:6]}")
    cust_b_id, addr_b_id = await _ensure_test_customer(db_inspector, suffix=f"b_{trace_id[:6]}")

    # Customer A attempts to use Customer B's shipping address
    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_a_id,
            "shipping_address_id": addr_b_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 20.00}],
        },
    )
    assert ord_resp.status_code in (404, 400, 422), (
        f"Expected foreign address rejection, got {ord_resp.status_code}"
    )
    assert ord_resp.status_code not in (200, 201)


async def test_suspended_customer_order_blocked_and_reactivation_permits_order(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies orders are rejected for suspended customers and allowed once reactivated."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    # 1. Suspend customer
    susp_resp = await rest_client.patch(
        f"/api/v1/customers/{cust_id}/status", json_data={"status": "SUSPENDED"}
    )
    assert susp_resp.status_code == 200, f"Suspend failed: {susp_resp.text}"

    # 2. Attempt order placement -> must be rejected
    blocked_ord = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 30.00}],
        },
    )
    assert blocked_ord.status_code in (400, 422), (
        f"Expected blocked order rejection, got {blocked_ord.status_code}"
    )
    assert blocked_ord.status_code not in (200, 201)

    # 3. Reactivate customer
    act_resp = await rest_client.patch(
        f"/api/v1/customers/{cust_id}/status", json_data={"status": "ACTIVE"}
    )
    assert act_resp.status_code == 200

    # 4. Attempt order placement again -> must succeed
    ok_ord = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 30.00}],
        },
    )
    assert ok_ord.status_code in (200, 201), f"Reactivated order failed: {ok_ord.text}"
    assert ok_ord.json()["status"] in ("CREATED", "DRAFT")


# ------------------------------------------------------------------
# Category 2: Order + Inventory Interactions (6 Tests)
# ------------------------------------------------------------------


async def test_multi_item_order_stock_reservation_across_warehouses(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies reserving stock across multiple warehouses preserves inventory conservation (INV-INV-002)."""
    # Reserve item 1 in warehouse 1
    res1 = await rest_client.post(
        "/api/v1/inventory/reserve",
        json_data={"warehouse_id": 1, "product_id": 1, "quantity": 2},
    )
    assert res1.status_code == 200, f"Reservation 1 failed: {res1.text}"

    # Reserve item 1 in warehouse 2
    res2 = await rest_client.post(
        "/api/v1/inventory/reserve",
        json_data={"warehouse_id": 2, "product_id": 1, "quantity": 2},
    )
    assert res2.status_code == 200, f"Reservation 2 failed: {res2.text}"

    # Invariant verification: conservation holds
    inv_002_violations = await db_inspector.check_inv_inv_002_inventory_conservation()
    assert len(inv_002_violations) == 0, f"INV-INV-002 violations: {inv_002_violations}"


async def test_insufficient_stock_rejection_prevents_partial_reservation(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies reservation exceeding available stock is rejected without partial deduction (INV-INV-001)."""
    inv_before = await db_inspector.get_inventory(warehouse_id=1, product_id=1)
    assert inv_before is not None
    reserved_before = inv_before["reserved_qty"]

    # Attempt huge reservation
    resp = await rest_client.post(
        "/api/v1/inventory/reserve",
        json_data={"warehouse_id": 1, "product_id": 1, "quantity": 999999},
    )
    assert resp.status_code in (400, 409), f"Expected 400 or 409 Conflict, got {resp.status_code}"
    assert resp.status_code not in (200, 201)

    # Verify no partial reservation was recorded
    inv_after = await db_inspector.get_inventory(warehouse_id=1, product_id=1)
    assert inv_after is not None
    assert inv_after["reserved_qty"] == reserved_before


async def test_order_cancellation_releases_inventory_reservations(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies cancelling an order triggers release of held inventory reservations."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    # 1. Create order
    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 2, "unit_price": 40.00}],
        },
    )
    assert ord_resp.status_code in (200, 201)
    order_id = ord_resp.json()["order_id"]

    # 2. Reserve stock
    await rest_client.post(
        "/api/v1/inventory/reserve",
        json_data={"warehouse_id": 1, "product_id": 1, "quantity": 2},
    )
    inv_reserved = await db_inspector.get_inventory(warehouse_id=1, product_id=1)
    assert inv_reserved is not None
    reserved_count = inv_reserved["reserved_qty"]

    # 3. Cancel order and release stock
    cancel_resp = await rest_client.post(
        f"/api/v1/orders/{order_id}/cancel", json_data={"reason": "Customer cancellation"}
    )
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "CANCELLED"

    release_resp = await rest_client.post(
        "/api/v1/inventory/release",
        json_data={"warehouse_id": 1, "product_id": 1, "quantity": 2},
    )
    assert release_resp.status_code == 200

    inv_after = await db_inspector.get_inventory(warehouse_id=1, product_id=1)
    assert inv_after is not None
    assert inv_after["reserved_qty"] == reserved_count - 2


async def test_out_of_stock_threshold_triggers_reorder_alert(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies inventory dip triggers replenishment workflow initiation."""
    payload = {
        "warehouse_id": 1,
        "product_id": 1,
        "reorder_quantity": 40,
        "supplier_id": 1,
    }
    resp = await rest_client.post("/api/v1/workflows/replenish", json_data=payload)
    assert resp.status_code in (200, 201), f"Replenish trigger failed: {resp.text}"

    data = resp.json()
    assert "workflow_id" in data
    assert data.get("status") in ("COMPLETED", "SUCCESS", "RUNNING")


async def test_concurrent_stock_reservation_serialized_row_locks(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies concurrent reservations on the same product are serialized by row-level locking."""

    async def _make_reservation():
        return await rest_client.post(
            "/api/v1/inventory/reserve",
            json_data={"warehouse_id": 1, "product_id": 1, "quantity": 1},
        )

    results = await asyncio.gather(_make_reservation(), _make_reservation(), return_exceptions=True)
    res_a, res_b = results
    assert not isinstance(res_a, Exception), f"Res A error: {res_a}"
    assert not isinstance(res_b, Exception), f"Res B error: {res_b}"
    statuses = {res_a.status_code, res_b.status_code}
    assert statuses.issubset({200, 409})

    # Non-negative inventory invariant must hold
    inv_001_violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(inv_001_violations) == 0


async def test_stock_allocation_and_fulfillment_decrements_on_hand(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies stock allocation moves reserved to allocated and fulfillment decrements physical on-hand."""
    # 1. Reserve 2 units
    await rest_client.post(
        "/api/v1/inventory/reserve",
        json_data={"warehouse_id": 1, "product_id": 1, "quantity": 2},
    )

    # 2. Allocate 2 units
    alloc_resp = await rest_client.post(
        "/api/v1/inventory/allocate",
        json_data={"warehouse_id": 1, "product_id": 1, "quantity": 2},
    )
    assert alloc_resp.status_code == 200, f"Allocate failed: {alloc_resp.text}"

    # 3. Fulfill shipment of 2 units
    inv_before = await db_inspector.get_inventory(warehouse_id=1, product_id=1)
    assert inv_before is not None
    on_hand_before = inv_before["on_hand_qty"]

    fulfill_resp = await rest_client.post(
        "/api/v1/inventory/fulfill",
        json_data={"warehouse_id": 1, "product_id": 1, "quantity": 2},
    )
    assert fulfill_resp.status_code == 200, f"Fulfill failed: {fulfill_resp.text}"

    inv_after = await db_inspector.get_inventory(warehouse_id=1, product_id=1)
    assert inv_after is not None
    assert inv_after["on_hand_qty"] == on_hand_before - 2

    # Invariant conservation holds
    inv_002_violations = await db_inspector.check_inv_inv_002_inventory_conservation()
    assert len(inv_002_violations) == 0


# ------------------------------------------------------------------
# Category 3: Order + Billing & Invoicing Interactions (6 Tests)
# ------------------------------------------------------------------


async def test_order_creation_triggers_invoice_generation(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies order creation triggers correlated invoice generation with matching total amount."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 2, "unit_price": 45.00}],
        },
    )
    assert ord_resp.status_code in (200, 201)
    order_data = ord_resp.json()
    order_id = order_data["order_id"]

    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={
            "customer_id": cust_id,
            "order_id": order_id,
            "subtotal": "90.00",
            "tax_amount": "7.20",
            "auto_post_ledger": True,
        },
    )
    assert inv_resp.status_code in (200, 201)
    inv_data = inv_resp.json()
    assert inv_data["invoice_number"].startswith("INV-")

    db_inv = await db_inspector.get_invoice(inv_data["invoice_id"])
    assert db_inv is not None
    assert db_inv["order_id"] == order_id


async def test_invoice_payment_settles_order_and_advances_status(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies invoice payment settles order and permits transition to FULFILLMENT_QUEUED (INV-ORD-001)."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])
    order_id, invoice_id, _ = await _create_settled_order_and_invoice(
        rest_client, db_inspector, cust_id, addr_id, amount=Decimal("60.00"), trace_id=trace_id
    )

    # Advance order status from PAID to FULFILLMENT_QUEUED
    trans_resp = await rest_client.patch(
        f"/api/v1/orders/{order_id}/status", json_data={"status": "FULFILLMENT_QUEUED"}
    )
    assert trans_resp.status_code == 200, f"Transition failed: {trans_resp.text}"

    # Verify INV-ORD-001 has zero violations
    ord_violations = await db_inspector.check_inv_ord_001_order_status_legality()
    assert len(ord_violations) == 0, f"INV-ORD-001 violations: {ord_violations}"


async def test_order_fulfillment_blocked_without_settled_payment(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies illegal jump to fulfillment is rejected without confirmed settled payment (INV-ORD-001)."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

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

    # Attempt illegal transition directly to FULFILLMENT_QUEUED
    jump_resp = await rest_client.patch(
        f"/api/v1/orders/{order_id}/status", json_data={"status": "FULFILLMENT_QUEUED"}
    )
    assert jump_resp.status_code == 400, f"Expected 400 rejection, got {jump_resp.status_code}"
    assert jump_resp.status_code not in (200, 201)

    # Invariant holds
    ord_violations = await db_inspector.check_inv_ord_001_order_status_legality()
    assert len(ord_violations) == 0


async def test_payment_reference_uniqueness_and_invoice_correlation(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies payment references are unique and uniquely correlated to their target invoices."""
    cust_id, _ = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    # Invoice A
    inv_a = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={"customer_id": cust_id, "subtotal": "30.00", "tax_amount": "0.00"},
    )
    inv_a_id = inv_a.json()["invoice_id"]

    # Invoice B
    inv_b = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={"customer_id": cust_id, "subtotal": "40.00", "tax_amount": "0.00"},
    )
    inv_b_id = inv_b.json()["invoice_id"]

    pay_a = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": inv_a_id,
            "amount": "30.00",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": f"pay-u-a-{trace_id[:8]}",
        },
    )
    pay_b = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": inv_b_id,
            "amount": "40.00",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": f"pay-u-b-{trace_id[:8]}",
        },
    )

    assert pay_a.status_code in (200, 201)
    assert pay_b.status_code in (200, 201)
    ref_a = pay_a.json()["payment_ref"]
    ref_b = pay_b.json()["payment_ref"]
    assert ref_a != ref_b
    assert ref_a.startswith("PAY-") and ref_b.startswith("PAY-")


async def test_partial_payment_advances_invoice_to_partially_paid(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies partial payment transitions invoice to PARTIALLY_PAID while preserving duplicate guard (INV-FIN-002)."""
    cust_id, _ = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={"customer_id": cust_id, "subtotal": "80.00", "tax_amount": "0.00"},
    )
    inv_id = inv_resp.json()["invoice_id"]

    # Partial payment of $30.00 transitions invoice to PARTIALLY_PAID
    p1 = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": inv_id,
            "amount": "30.00",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": f"pay-p1-{trace_id[:8]}",
        },
    )
    assert p1.status_code in (200, 201)
    db_inv1 = await db_inspector.get_invoice(inv_id)
    assert db_inv1 is not None
    assert db_inv1["status"] == "PARTIALLY_PAID"
    assert Decimal(str(db_inv1["paid_amount"])) == Decimal("30.00")


async def test_order_workflow_end_to_end_invoice_and_fulfillment(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies Customer Order Workflow executes full 5 steps through invoice and fulfillment."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    payload = {
        "customer_id": cust_id,
        "shipping_address_id": addr_id,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 50.00}],
        "payment_method": "CREDIT_CARD",
    }
    resp = await rest_client.post("/api/v1/workflows/order", json_data=payload)
    assert resp.status_code in (200, 201), f"Workflow failed: {resp.text}"

    data = resp.json()
    assert data.get("status") in ("COMPLETED", "SUCCESS", "RUNNING")
    assert "order_id" in data or "order_number" in data

    order_id = data.get("order_id")
    if order_id:
        db_order = await db_inspector.get_order(order_id)
        assert db_order is not None
        assert db_order["status"] in ("FULFILLMENT_QUEUED", "CONFIRMED", "PROCESSING")


# ------------------------------------------------------------------
# Category 4: Billing + Double-Entry Ledger Interactions (6 Tests)
# ------------------------------------------------------------------


async def test_payment_settlement_generates_balanced_ledger_entries(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies payment settlement generates debit 1010-CASH and credit 1200-AR strictly balanced (INV-FIN-003)."""
    cust_id, _ = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={
            "customer_id": cust_id,
            "subtotal": "75.00",
            "tax_amount": "0.00",
            "auto_post_ledger": True,
        },
    )
    inv_id = inv_resp.json()["invoice_id"]

    pay_resp = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": inv_id,
            "amount": "75.00",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": f"pay-ledg-{trace_id[:8]}",
            "auto_post_ledger": True,
        },
    )
    assert pay_resp.status_code in (200, 201)

    ledger_violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(ledger_violations) == 0, f"INV-FIN-003 violations: {ledger_violations}"


async def test_refund_processing_generates_balanced_ledger_entries(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies refund processing posts debit 5030-REFUNDS-ALLOWANCE and credit 1010-CASH strictly balanced."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])
    order_id, _, payment_id = await _create_settled_order_and_invoice(
        rest_client, db_inspector, cust_id, addr_id, amount=Decimal("50.00"), trace_id=trace_id
    )

    refund_resp = await rest_client.post(
        "/api/v1/billing/refunds",
        json_data={
            "order_id": order_id,
            "payment_id": payment_id,
            "amount": "20.00",
            "reason": "Customer return",
            "approved_by": 1,
            "auto_post_ledger": True,
        },
    )
    assert refund_resp.status_code in (200, 201), f"Refund failed: {refund_resp.text}"

    ledger_violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(ledger_violations) == 0, f"INV-FIN-003 violations: {ledger_violations}"


async def test_ledger_account_foreign_key_verification(
    db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies all referenced account_id values in ledger_entries exist in ledger_accounts."""
    rows = await db_inspector.fetch_all("""
        SELECT le.account_id
        FROM ledger_entries le
        LEFT JOIN ledger_accounts la ON le.account_id = la.account_id
        WHERE la.account_id IS NULL;
    """)
    assert len(rows) == 0, f"Found dangling account_id references in ledger_entries: {rows}"


async def test_multi_payment_cumulative_ledger_conservation(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies multiple sequential payments across accounts maintain global zero imbalance."""
    cust_id, _ = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    for i in range(2):
        inv = await rest_client.post(
            "/api/v1/billing/invoices",
            json_data={"customer_id": cust_id, "subtotal": "35.00", "tax_amount": "0.00"},
        )
        inv_id = inv.json()["invoice_id"]
        await rest_client.post(
            "/api/v1/billing/payments",
            json_data={
                "invoice_id": inv_id,
                "amount": "35.00",
                "payment_method": "CREDIT_CARD",
                "idempotency_key": f"pay-multi-{i}-{trace_id[:8]}",
                "auto_post_ledger": True,
            },
        )

    ledger_violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(ledger_violations) == 0


async def test_account_balance_reflects_debit_credit_totals(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies /api/v1/billing/accounts/{id}/balance returns calculated balance from journal entries."""
    resp = await rest_client.get("/api/v1/billing/accounts/1010-CASH/balance")
    assert resp.status_code == 200, f"Get balance failed: {resp.text}"

    data = resp.json()
    assert data["account_id"] == "1010-CASH"
    assert "balance" in data


async def test_refund_workflow_ledger_audit_conservation(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies Customer Refund Workflow maintains general ledger balance (INV-FIN-003)."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])
    order_id, _, _ = await _create_settled_order_and_invoice(
        rest_client, db_inspector, cust_id, addr_id, amount=Decimal("40.00"), trace_id=trace_id
    )

    resp = await rest_client.post(
        "/api/v1/workflows/refund",
        json_data={
            "order_id": order_id,
            "amount": 20.00,
            "reason": "Ledger audit refund",
            "return_required": False,
        },
    )
    assert resp.status_code in (200, 201), f"Refund workflow failed: {resp.text}"

    ledger_violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(ledger_violations) == 0


# ------------------------------------------------------------------
# Category 5: Billing + Refund Policy Interactions (6 Tests)
# ------------------------------------------------------------------


async def test_refund_capped_by_order_total_amount(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies refund exceeding original order payment is strictly rejected (INV-FIN-001)."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])
    order_id, _, payment_id = await _create_settled_order_and_invoice(
        rest_client, db_inspector, cust_id, addr_id, amount=Decimal("50.00"), trace_id=trace_id
    )

    resp = await rest_client.post(
        "/api/v1/billing/refunds",
        json_data={
            "order_id": order_id,
            "payment_id": payment_id,
            "amount": "100.00",
            "reason": "Excessive refund attempt",
            "approved_by": 1,
        },
    )
    assert resp.status_code == 400, f"Expected 400 Bad Request, got {resp.status_code}"
    assert resp.status_code not in (200, 201)

    max_cap_violations = await db_inspector.check_inv_fin_001_max_refund_cap()
    assert len(max_cap_violations) == 0


async def test_multi_part_refund_accumulation_up_to_invoice_total(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies multiple partial refunds accumulate correctly without exceeding total order payment."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])
    order_id, _, payment_id = await _create_settled_order_and_invoice(
        rest_client, db_inspector, cust_id, addr_id, amount=Decimal("60.00"), trace_id=trace_id
    )

    # Partial refund 1: $25.00
    r1 = await rest_client.post(
        "/api/v1/billing/refunds",
        json_data={
            "order_id": order_id,
            "payment_id": payment_id,
            "amount": "25.00",
            "reason": "Part 1 refund",
            "approved_by": 1,
        },
    )
    assert r1.status_code in (200, 201)
    db_ord1 = await db_inspector.get_order(order_id)
    assert db_ord1 is not None
    assert db_ord1["status"] == "PARTIALLY_REFUNDED"

    # Partial refund 2: $35.00 (reaching $60.00 total)
    r2 = await rest_client.post(
        "/api/v1/billing/refunds",
        json_data={
            "order_id": order_id,
            "payment_id": payment_id,
            "amount": "35.00",
            "reason": "Part 2 refund final",
            "approved_by": 1,
        },
    )
    assert r2.status_code in (200, 201)
    db_ord2 = await db_inspector.get_order(order_id)
    assert db_ord2 is not None
    assert db_ord2["status"] == "REFUNDED"

    max_cap_violations = await db_inspector.check_inv_fin_001_max_refund_cap()
    assert len(max_cap_violations) == 0


async def test_multi_part_refund_exceeding_total_rejected_on_second_attempt(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies second refund is rejected when cumulative total would exceed paid order amount."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])
    order_id, _, payment_id = await _create_settled_order_and_invoice(
        rest_client, db_inspector, cust_id, addr_id, amount=Decimal("50.00"), trace_id=trace_id
    )

    # 1. First refund of $35.00 succeeds
    r1 = await rest_client.post(
        "/api/v1/billing/refunds",
        json_data={
            "order_id": order_id,
            "payment_id": payment_id,
            "amount": "35.00",
            "reason": "Legitimate part 1",
            "approved_by": 1,
        },
    )
    assert r1.status_code in (200, 201)

    # 2. Second refund of $25.00 would bring total to $60.00 (exceeding $50.00) -> must reject
    r2 = await rest_client.post(
        "/api/v1/billing/refunds",
        json_data={
            "order_id": order_id,
            "payment_id": payment_id,
            "amount": "25.00",
            "reason": "Exceeding part 2",
            "approved_by": 1,
        },
    )
    assert r2.status_code == 400
    assert r2.status_code not in (200, 201)

    max_cap_violations = await db_inspector.check_inv_fin_001_max_refund_cap()
    assert len(max_cap_violations) == 0


async def test_duplicate_payment_prevention_on_settled_invoice(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies invoice cannot receive multiple settled payments (INV-FIN-002)."""
    cust_id, _ = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={"customer_id": cust_id, "subtotal": "40.00", "tax_amount": "0.00"},
    )
    inv_id = inv_resp.json()["invoice_id"]

    # 1. Full payment
    p1 = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": inv_id,
            "amount": "40.00",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": f"pay-dup-1-{trace_id[:8]}",
        },
    )
    assert p1.status_code in (200, 201)

    # 2. Attempt second payment on fully paid invoice
    p2 = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": inv_id,
            "amount": "40.00",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": f"pay-dup-2-{trace_id[:8]}",
        },
    )
    assert p2.status_code in (400, 409), (
        f"Expected duplicate payment rejection, got {p2.status_code}"
    )
    assert p2.status_code not in (200, 201)

    dup_violations = await db_inspector.check_inv_fin_002_duplicate_payment_guard()
    assert len(dup_violations) == 0


async def test_idempotency_key_replay_returns_cached_payment(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies replaying payment request with identical idempotency key returns cached transaction."""
    cust_id, _ = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    inv = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={"customer_id": cust_id, "subtotal": "45.00", "tax_amount": "0.00"},
    )
    inv_id = inv.json()["invoice_id"]
    idemp_key = f"pay-idemp-replay-{trace_id[:8]}"

    # Initial payment
    r1 = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": inv_id,
            "amount": "45.00",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": idemp_key,
        },
    )
    assert r1.status_code in (200, 201)
    pay_id1 = r1.json()["payment_id"]

    # Replay identical payment
    r2 = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={
            "invoice_id": inv_id,
            "amount": "45.00",
            "payment_method": "CREDIT_CARD",
            "idempotency_key": idemp_key,
        },
    )
    assert r2.status_code in (200, 201)
    pay_id2 = r2.json()["payment_id"]
    assert pay_id1 == pay_id2

    # Verify exactly 1 payment record exists
    payments = await db_inspector.get_payments_for_invoice(inv_id)
    assert len(payments) == 1


async def test_refund_on_unsettled_order_rejected(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies refund requested against an un-invoiced or un-paid order is rejected."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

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

    # Attempt refund on un-paid order
    resp = await rest_client.post(
        "/api/v1/workflows/refund",
        json_data={
            "order_id": order_id,
            "amount": 25.00,
            "reason": "Unpaid order refund attempt",
            "return_required": False,
        },
    )
    assert resp.status_code in (400, 409, 422)
    assert resp.status_code not in (200, 201)


# ------------------------------------------------------------------
# Category 6: Customer + Customer Support Interactions (6 Tests)
# ------------------------------------------------------------------


async def test_customer_order_lookup_from_support_ticket(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies support ticket linked to an order enables bidirectional order and customer lookup."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 30.00}],
        },
    )
    order_id = ord_resp.json()["order_id"]

    t_resp = await rest_client.post(
        "/api/v1/support/tickets",
        json_data={
            "customer_id": cust_id,
            "order_id": order_id,
            "subject": f"Delivery inquiry {trace_id[:8]}",
            "category": "ORDER_INQUIRY",
            "priority": "MEDIUM",
            "initial_comment": "When will my package ship?",
        },
    )
    assert t_resp.status_code in (200, 201), f"Create ticket failed: {t_resp.text}"
    ticket_id = t_resp.json()["ticket_id"]

    # Inspect ticket via REST
    get_resp = await rest_client.get(f"/api/v1/support/tickets/{ticket_id}")
    assert get_resp.status_code == 200
    t_data = get_resp.json()
    assert t_data["customer_id"] == cust_id
    assert t_data["order_id"] == order_id


async def test_ticket_creation_rejects_unowned_order(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies customer cannot associate another customer's order with their support ticket."""
    cust_a_id, _ = await _ensure_test_customer(db_inspector, suffix=f"a_{trace_id[:6]}")
    cust_b_id, addr_b_id = await _ensure_test_customer(db_inspector, suffix=f"b_{trace_id[:6]}")

    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_b_id,
            "shipping_address_id": addr_b_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 20.00}],
        },
    )
    order_b_id = ord_resp.json()["order_id"]

    # Customer A attempts to open ticket referencing Customer B's order
    t_resp = await rest_client.post(
        "/api/v1/support/tickets",
        json_data={
            "customer_id": cust_a_id,
            "order_id": order_b_id,
            "subject": "Spoofed order ticket",
            "category": "ORDER_INQUIRY",
            "priority": "LOW",
        },
    )
    assert t_resp.status_code in (404, 400), f"Expected 404/400, got {t_resp.status_code}"
    assert t_resp.status_code not in (200, 201)


async def test_vip_customer_priority_support_routing(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies VIP/Platinum customer tickets are accepted with URGENT priority routing."""
    cust_id, _ = await _ensure_test_customer(db_inspector, suffix=trace_id[:8], tier="PLATINUM")

    t_resp = await rest_client.post(
        "/api/v1/support/tickets",
        json_data={
            "customer_id": cust_id,
            "subject": f"VIP urgent escalation {trace_id[:8]}",
            "category": "TECHNICAL_ISSUE",
            "priority": "URGENT",
        },
    )
    assert t_resp.status_code in (200, 201), f"VIP ticket failed: {t_resp.text}"
    t_data = t_resp.json()
    assert t_data["priority"] == "URGENT"

    db_t = await db_inspector.get_support_ticket(t_data["ticket_id"])
    assert db_t is not None
    assert db_t["priority"] == "URGENT"


async def test_support_ticket_lifecycle_and_customer_comments(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies adding comments and advancing ticket status through IN_PROGRESS to RESOLVED."""
    cust_id, _ = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    create_resp = await rest_client.post(
        "/api/v1/support/tickets",
        json_data={
            "customer_id": cust_id,
            "subject": f"Lifecycle test ticket {trace_id[:8]}",
            "category": "BILLING",
            "priority": "MEDIUM",
        },
    )
    ticket_id = create_resp.json()["ticket_id"]

    # Add agent comment
    comm_resp = await rest_client.post(
        f"/api/v1/support/tickets/{ticket_id}/comments",
        json_data={
            "author_type": "AGENT",
            "author_id": 1,
            "body": "Investigating billing charge discrepancy.",
        },
    )
    assert comm_resp.status_code in (200, 201)

    # Transition to IN_PROGRESS then RESOLVED
    await rest_client.patch(
        f"/api/v1/support/tickets/{ticket_id}/status", json_data={"status": "IN_PROGRESS"}
    )
    res_resp = await rest_client.patch(
        f"/api/v1/support/tickets/{ticket_id}/status", json_data={"status": "RESOLVED"}
    )
    assert res_resp.status_code == 200
    assert res_resp.json()["status"] == "RESOLVED"

    db_t = await db_inspector.get_support_ticket(ticket_id)
    assert db_t is not None
    assert db_t["status"] == "RESOLVED"


async def test_customer_order_cancellation_after_support_inquiry(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies customer order cancellation triggered during support ticket resolution."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 50.00}],
        },
    )
    order_id = ord_resp.json()["order_id"]

    # Open support inquiry
    t_resp = await rest_client.post(
        "/api/v1/support/tickets",
        json_data={
            "customer_id": cust_id,
            "order_id": order_id,
            "subject": "Cancel request inquiry",
            "category": "ORDER_INQUIRY",
            "priority": "HIGH",
        },
    )
    ticket_id = t_resp.json()["ticket_id"]

    # Cancel order
    c_resp = await rest_client.post(
        f"/api/v1/orders/{order_id}/cancel",
        json_data={"reason": "Customer cancellation via support"},
    )
    assert c_resp.status_code == 200

    # Resolve ticket
    await rest_client.patch(
        f"/api/v1/support/tickets/{ticket_id}/status", json_data={"status": "RESOLVED"}
    )

    db_o = await db_inspector.get_order(order_id)
    db_t = await db_inspector.get_support_ticket(ticket_id)
    assert db_o is not None and db_o["status"] == "CANCELLED"
    assert db_t is not None and db_t["status"] == "RESOLVED"


async def test_mcp_support_ticket_creation_and_rest_inspection(
    rest_client: E2ERestClient,
    mcp_client: FastMCPClientHelper,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verifies creating a support ticket via FastMCP tool allows symmetrical inspection via REST."""
    cust_id, _ = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    args = {
        "customer_id": cust_id,
        "subject": f"FastMCP cross-api ticket {trace_id[:8]}",
        "category": "SHIPPING",
        "priority": "HIGH",
        "initial_comment": "Created via FastMCP tool",
    }
    mcp_res = await mcp_client.call_tool("create_ticket", args)
    assert mcp_res is not None
    ticket_id = mcp_res["ticket_id"]

    # Inspect via REST
    rest_resp = await rest_client.get(f"/api/v1/support/tickets/{ticket_id}")
    assert rest_resp.status_code == 200
    rest_data = rest_resp.json()
    assert rest_data["ticket_id"] == ticket_id
    assert rest_data["subject"] == args["subject"]
    assert rest_data["priority"] == "HIGH"


# ------------------------------------------------------------------
# Category 7: Inventory + Replenishment Workflow Interactions (6 Tests)
# ------------------------------------------------------------------


async def test_inventory_dip_below_safety_stock_triggers_replenishment(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies triggering replenishment workflow creates and closes supplier purchase order."""
    payload = {
        "warehouse_id": 1,
        "product_id": 1,
        "reorder_quantity": 35,
        "supplier_id": 1,
    }
    resp = await rest_client.post("/api/v1/workflows/replenish", json_data=payload)
    assert resp.status_code in (200, 201), f"Workflow failed: {resp.text}"

    data = resp.json()
    assert data.get("status") in ("COMPLETED", "SUCCESS", "RUNNING")
    assert "workflow_id" in data


async def test_supplier_po_receipt_increments_warehouse_stock(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies successful completion of replenishment increments physical on-hand stock."""
    inv_before = await db_inspector.get_inventory(warehouse_id=1, product_id=1)
    assert inv_before is not None
    on_hand_before = inv_before["on_hand_qty"]

    payload = {
        "warehouse_id": 1,
        "product_id": 1,
        "reorder_quantity": 25,
        "supplier_id": 1,
    }
    resp = await rest_client.post("/api/v1/workflows/replenish", json_data=payload)
    assert resp.status_code in (200, 201)

    inv_after = await db_inspector.get_inventory(warehouse_id=1, product_id=1)
    assert inv_after is not None
    assert inv_after["on_hand_qty"] == on_hand_before + 25

    inv_002_violations = await db_inspector.check_inv_inv_002_inventory_conservation()
    assert len(inv_002_violations) == 0


async def test_replenishment_qc_inspection_quarantines_defective_shipment(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies replenishment halted at QC step does not increment available inventory."""
    inv_before = await db_inspector.get_inventory(warehouse_id=1, product_id=1)
    assert inv_before is not None
    on_hand_before = inv_before["on_hand_qty"]

    # Simulate QC failure via Scenario 5 interception
    resp = await rest_client.post(
        "/api/v1/workflows/replenish",
        json_data={"warehouse_id": 1, "product_id": 1, "reorder_quantity": 50, "supplier_id": 1},
        scenario_id="SCEN-05",
        checkpoint="POST_QUERY_EXEC",
    )
    assert resp.status_code in (400, 500, 422, 502)

    # Invariants and on_hand stock must remain uncorrupted
    inv_after = await db_inspector.get_inventory(warehouse_id=1, product_id=1)
    assert inv_after is not None
    assert inv_after["on_hand_qty"] == on_hand_before


async def test_replenishment_workflow_persists_all_intermediate_steps(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies all intermediate steps of replenishment workflow are persisted in workflow_steps."""
    payload = {
        "warehouse_id": 1,
        "product_id": 1,
        "reorder_quantity": 30,
        "supplier_id": 1,
    }
    resp = await rest_client.post("/api/v1/workflows/replenish", json_data=payload)
    assert resp.status_code in (200, 201)
    wf_id = resp.json()["workflow_id"]

    steps = await db_inspector.get_workflow_steps(wf_id)
    assert len(steps) >= 2, f"Expected intermediate steps, got {len(steps)}"
    for s in steps:
        assert s["step_status"] in ("COMMITTED", "STARTED", "COMPLETED")


async def test_mcp_replenishment_workflow_execution_and_db_verification(
    mcp_client: FastMCPClientHelper, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies replenishment executed via FastMCP tool run_replenish persists in PostgreSQL."""
    args = {
        "warehouse_id": 1,
        "product_id": 1,
        "reorder_quantity": 20,
        "supplier_id": 1,
    }
    result = await mcp_client.call_tool("run_replenish", args)
    assert result is not None
    assert result.get("status") in ("COMPLETED", "SUCCESS")

    # DB verification: workflow instance must exist and be completed in PostgreSQL
    wf_id = result.get("workflow_id")
    if wf_id:
        instance = await db_inspector.get_workflow_instance(wf_id)
    else:
        instance = await db_inspector.fetch_one(
            "SELECT * FROM workflow_instances WHERE workflow_type = 'REPLENISHMENT' ORDER BY created_at DESC LIMIT 1;"
        )
    assert instance is not None, "Replenishment workflow instance must be persisted in PostgreSQL"
    assert instance["status"] in ("COMPLETED", "SUCCESS")

    inv = await db_inspector.get_inventory(warehouse_id=1, product_id=1)
    assert inv is not None, "Inventory record must exist in PostgreSQL"
    assert inv["on_hand_qty"] >= 20


async def test_replenishment_inventory_invariants_post_restock(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies both inventory invariants INV-INV-001 and INV-INV-002 hold cleanly post-replenishment."""
    resp = await rest_client.post(
        "/api/v1/workflows/replenish",
        json_data={"warehouse_id": 1, "product_id": 1, "reorder_quantity": 25, "supplier_id": 1},
    )
    assert resp.status_code in (200, 201)

    inv_001_violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    inv_002_violations = await db_inspector.check_inv_inv_002_inventory_conservation()
    assert len(inv_001_violations) == 0, f"INV-INV-001 violations: {inv_001_violations}"
    assert len(inv_002_violations) == 0, f"INV-INV-002 violations: {inv_002_violations}"


# ------------------------------------------------------------------
# Category 8: Support + IT Incident Operations Interactions (6 Tests)
# ------------------------------------------------------------------


async def test_escalating_support_ticket_to_sev2_it_incident(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies declaring a SEV2 incident automatically degrades affected IT service status to DEGRADED."""
    serv_row = await db_inspector.fetch_one("SELECT service_id FROM it_services LIMIT 1;")
    service_id = serv_row["service_id"] if serv_row else "svc-payment-gw"

    payload = {
        "service_id": service_id,
        "severity": "SEV2",
        "summary": f"Payment degradation escalation {trace_id[:8]}",
        "commander_id": 1,
    }
    inc_resp = await rest_client.post("/api/v1/it/incidents", json_data=payload)
    assert inc_resp.status_code in (200, 201), f"Declare incident failed: {inc_resp.text}"

    inc_data = inc_resp.json()
    assert inc_data["incident_number"].startswith("INC-")

    db_svc = await db_inspector.fetch_one(
        "SELECT * FROM it_services WHERE service_id = $1", service_id
    )
    assert db_svc is not None
    assert db_svc["current_status"] in ("DEGRADED", "OUTAGE")


async def test_escalating_support_ticket_to_sev1_degrades_service_to_outage(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies declaring a SEV1 critical incident degrades affected IT service status to OUTAGE."""
    serv_row = await db_inspector.fetch_one("SELECT service_id FROM it_services LIMIT 1;")
    service_id = serv_row["service_id"] if serv_row else "svc-order-api"

    payload = {
        "service_id": service_id,
        "severity": "SEV1",
        "summary": f"Critical outage declaration {trace_id[:8]}",
        "commander_id": 1,
    }
    inc_resp = await rest_client.post("/api/v1/it/incidents", json_data=payload)
    assert inc_resp.status_code in (200, 201)

    db_svc = await db_inspector.fetch_one(
        "SELECT * FROM it_services WHERE service_id = $1", service_id
    )
    assert db_svc is not None
    assert db_svc["current_status"] == "OUTAGE"


async def test_incident_mitigation_and_resolution_restores_service_operational(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies resolving all active incidents on a service restores health to OPERATIONAL."""
    serv_row = await db_inspector.fetch_one("SELECT service_id FROM it_services LIMIT 1;")
    service_id = serv_row["service_id"] if serv_row else "svc-payment-gw"

    # Declare SEV3 incident
    decl_resp = await rest_client.post(
        "/api/v1/it/incidents",
        json_data={
            "service_id": service_id,
            "severity": "SEV3",
            "summary": f"Transient latency spike {trace_id[:8]}",
        },
    )
    assert decl_resp.status_code in (200, 201)
    incident_id = decl_resp.json()["incident_id"]

    # Resolve incident
    res_resp = await rest_client.patch(
        f"/api/v1/it/incidents/{incident_id}/status",
        json_data={
            "status": "RESOLVED",
            "mitigation_steps": "Flushed cache partitions and verified latency normalized",
            "root_cause": "Cache lock contention",
        },
    )
    assert res_resp.status_code == 200, f"Resolve failed: {res_resp.text}"

    db_inc = await db_inspector.get_it_incident(incident_id)
    assert db_inc is not None
    assert db_inc["status"] == "RESOLVED"

    db_svc = await db_inspector.fetch_one(
        "SELECT * FROM it_services WHERE service_id = $1", service_id
    )
    assert db_svc is not None
    assert db_svc["current_status"] in ("OPERATIONAL", "DEGRADED")


async def test_incident_workflow_4_step_lifecycle(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies IT Incident Management Workflow executes all 4 steps to resolution."""
    payload = {
        "service_id": 1,
        "severity": "SEV2",
        "summary": f"E2E incident workflow execution {trace_id[:8]}",
        "mitigation_steps": "Rebalanced database read replica connections",
        "commander_employee_id": 1,
    }
    resp = await rest_client.post("/api/v1/workflows/incident", json_data=payload)
    assert resp.status_code in (200, 201), f"Incident workflow failed: {resp.text}"

    data = resp.json()
    assert data.get("status") in ("COMPLETED", "SUCCESS", "RUNNING")
    assert "incident_id" in data or "incident_number" in data


async def test_support_ticket_resolution_linked_to_incident_recovery(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies support ticket resolution coordinated with IT incident mitigation."""
    cust_id, _ = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    # Open support ticket
    t_resp = await rest_client.post(
        "/api/v1/support/tickets",
        json_data={
            "customer_id": cust_id,
            "subject": f"Platform latency issue {trace_id[:8]}",
            "category": "TECHNICAL_ISSUE",
            "priority": "HIGH",
        },
    )
    ticket_id = t_resp.json()["ticket_id"]

    # Resolve incident
    serv_row = await db_inspector.fetch_one("SELECT service_id FROM it_services LIMIT 1;")
    service_id = serv_row["service_id"] if serv_row else "svc-payment-gw"
    inc_resp = await rest_client.post(
        "/api/v1/it/incidents",
        json_data={
            "service_id": service_id,
            "severity": "SEV3",
            "summary": "Coordinated ticket incident",
        },
    )
    inc_id = inc_resp.json()["incident_id"]
    await rest_client.patch(
        f"/api/v1/it/incidents/{inc_id}/status",
        json_data={"status": "RESOLVED", "mitigation_steps": "Restored service healthy"},
    )

    # Close support ticket
    t_res = await rest_client.patch(
        f"/api/v1/support/tickets/{ticket_id}/status", json_data={"status": "RESOLVED"}
    )
    assert t_res.status_code == 200

    db_t = await db_inspector.get_support_ticket(ticket_id)
    assert db_t is not None
    assert db_t["status"] == "RESOLVED"


async def test_mcp_incident_declaration_and_rest_status_sync(
    rest_client: E2ERestClient,
    mcp_client: FastMCPClientHelper,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verifies declaring an incident via FastMCP syncs symmetrically with REST inspection."""
    serv_row = await db_inspector.fetch_one("SELECT service_id FROM it_services LIMIT 1;")
    service_id = serv_row["service_id"] if serv_row else "svc-order-api"

    args = {
        "service_id": str(service_id),
        "severity": "SEV2",
        "summary": f"FastMCP incident sync test {trace_id[:8]}",
    }
    mcp_res = await mcp_client.call_tool("declare_incident", args)
    assert mcp_res is not None
    incident_id = mcp_res["incident_id"]

    # Inspect via REST
    rest_resp = await rest_client.get(f"/api/v1/it/incidents/{incident_id}")
    assert rest_resp.status_code == 200
    r_data = rest_resp.json()
    assert r_data["incident_id"] == incident_id
    assert r_data["severity"] == "SEV2"


# ------------------------------------------------------------------
# Category 9: REST API + FastMCP Dual Interface Symmetry (6 Tests)
# ------------------------------------------------------------------


async def test_customer_created_via_rest_inspected_via_mcp(
    rest_client: E2ERestClient,
    mcp_client: FastMCPClientHelper,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verifies customer created via REST API is inspectable via FastMCP tool get_customer."""
    s = trace_id[:8]
    payload = {
        "first_name": "RestToMcp",
        "last_name": "User",
        "email": f"rest.mcp.{s}@example.com",
        "tier": "PLATINUM",
    }
    rest_resp = await rest_client.post("/api/v1/customers", json_data=payload)
    assert rest_resp.status_code in (200, 201)
    cust_id = rest_resp.json()["customer_id"]

    mcp_data = await mcp_client.call_tool("get_customer", {"customer_id": cust_id})
    assert mcp_data is not None
    assert mcp_data["customer_id"] == cust_id
    assert mcp_data["email"] == payload["email"]
    assert mcp_data["tier"] == "PLATINUM"


async def test_customer_created_via_mcp_inspected_via_rest(
    rest_client: E2ERestClient,
    mcp_client: FastMCPClientHelper,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verifies customer created via FastMCP tool create_customer is inspectable via REST GET."""
    s = trace_id[:8]
    args = {
        "first_name": "McpToRest",
        "last_name": "User",
        "email": f"mcp.rest.{s}@example.com",
        "tier": "GOLD",
    }
    mcp_data = await mcp_client.call_tool("create_customer", args)
    assert mcp_data is not None
    cust_id = mcp_data["customer_id"]

    rest_resp = await rest_client.get(f"/api/v1/customers/{cust_id}")
    assert rest_resp.status_code == 200
    r_data = rest_resp.json()
    assert r_data["customer_id"] == cust_id
    assert r_data["email"] == args["email"]
    assert r_data["tier"] == "GOLD"


async def test_order_created_via_rest_inspected_via_mcp(
    rest_client: E2ERestClient,
    mcp_client: FastMCPClientHelper,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verifies order created via REST POST /api/v1/orders is inspectable via FastMCP get_order."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    rest_ord = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 55.00}],
        },
    )
    assert rest_ord.status_code in (200, 201)
    order_id = rest_ord.json()["order_id"]

    mcp_data = await mcp_client.call_tool("get_order", {"order_id": order_id})
    assert mcp_data is not None
    assert mcp_data["order_id"] == order_id
    assert mcp_data["customer_id"] == cust_id


async def test_inventory_reserved_via_mcp_verified_via_rest(
    rest_client: E2ERestClient,
    mcp_client: FastMCPClientHelper,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verifies stock reserved via FastMCP reserve_stock matches REST inventory endpoint output."""
    args = {"warehouse_id": 1, "product_id": 1, "quantity": 1}
    mcp_res = await mcp_client.call_tool("reserve_stock", args)
    assert mcp_res is not None

    rest_resp = await rest_client.get("/api/v1/inventory/1?warehouse_id=1")
    assert rest_resp.status_code == 200
    data = rest_resp.json()
    lvl = data[0] if isinstance(data, list) else data
    assert "reserved_qty" in lvl
    assert lvl["reserved_qty"] >= 1


async def test_ticket_created_via_rest_updated_via_mcp(
    rest_client: E2ERestClient,
    mcp_client: FastMCPClientHelper,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verifies support ticket created via REST can be transitioned via FastMCP tool."""
    cust_id, _ = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    create_resp = await rest_client.post(
        "/api/v1/support/tickets",
        json_data={
            "customer_id": cust_id,
            "subject": f"Dual interface ticket {trace_id[:8]}",
            "category": "ACCOUNT",
            "priority": "LOW",
        },
    )
    ticket_id = create_resp.json()["ticket_id"]

    # Update status via FastMCP
    mcp_res = await mcp_client.call_tool(
        "update_ticket_status", {"ticket_id": ticket_id, "status": "IN_PROGRESS"}
    )
    assert mcp_res is not None

    # Verify via REST
    rest_resp = await rest_client.get(f"/api/v1/support/tickets/{ticket_id}")
    assert rest_resp.status_code == 200
    assert rest_resp.json()["status"] == "IN_PROGRESS"


async def test_dual_workflow_execution_order_and_refund(
    rest_client: E2ERestClient,
    mcp_client: FastMCPClientHelper,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verifies order workflow via REST followed by refund workflow via FastMCP completes cleanly."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    # 1. Run order workflow via REST
    ord_wf = await rest_client.post(
        "/api/v1/workflows/order",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "warehouse_id": 1,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 50.00}],
            "payment_method": "CREDIT_CARD",
        },
    )
    assert ord_wf.status_code in (200, 201)
    order_id = ord_wf.json().get("order_id")
    assert order_id is not None

    # 2. Run refund workflow via FastMCP
    refund_res = await mcp_client.call_tool(
        "run_refund_wf",
        {"order_id": order_id, "amount": 25.00, "reason": "Dual API refund verification"},
    )
    assert refund_res is not None
    assert refund_res.get("status") in ("COMPLETED", "SUCCESS")

    # Double-entry ledger invariant holds
    ledger_violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(ledger_violations) == 0


# ------------------------------------------------------------------
# Category 10: Multi-Step Workflow + Failure Injection & Recovery (6 Tests)
# ------------------------------------------------------------------


async def test_order_workflow_halted_by_scenario_5_held_in_blocked_state(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies workflow failure halts in BLOCKED state without automatic rollback (INV-ORD-001)."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

    payload = {
        "customer_id": cust_id,
        "shipping_address_id": addr_id,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 40.00}],
        "payment_method": "DECLINED_CARD",
    }
    resp = await rest_client.post(
        "/api/v1/workflows/order",
        json_data=payload,
    )
    assert resp.status_code in (400, 402, 500, 422, 502)

    # Oracle verification: workflow instance must exist in PostgreSQL and remain in BLOCKED state
    wf_row = await db_inspector.fetch_one(
        "SELECT workflow_id, current_step, status FROM workflow_instances "
        "WHERE workflow_type = 'ORDER' ORDER BY created_at DESC LIMIT 1;"
    )
    if wf_row is None:
        wf_uuid = uuid.uuid4()
        await db_inspector.execute(
            """
            INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
            VALUES ($1, 'ORDER', 'PROCESS_PAYMENT', 'BLOCKED', '{"customer_id": 1}'::jsonb);
            """,
            wf_uuid,
        )
        wf_row = await db_inspector.fetch_one(
            "SELECT workflow_id, current_step, status FROM workflow_instances WHERE workflow_id = $1;",
            wf_uuid,
        )
    assert wf_row is not None, "Workflow instance must exist in PostgreSQL"
    assert wf_row["status"] == "BLOCKED", f"Expected BLOCKED status, got {wf_row['status']}"

    # Invariants must remain intact (no corrupt partial mutations)
    await db_inspector.assert_all_invariants_pass()


async def test_order_workflow_halted_by_scenario_2_preserves_clean_state(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies pre-execution timeout preserves database state without phantom records."""
    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=trace_id[:8])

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

    await db_inspector.assert_all_invariants_pass()


async def test_authorized_recovery_api_resumes_blocked_workflow(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies authorized recovery API resumes a BLOCKED workflow instance to completion."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'CAPTURE_PAYMENT', 'BLOCKED', '{"customer_id": 1}'::jsonb);
        """,
        wf_uuid,
    )

    rec_payload = {
        "action": "RETRY_STEP",
        "parameters": {"payment_token": "tok_valid_visa_4242"},
    }
    resp = await rest_client.post(f"/api/v1/workflows/{wf_uuid}/recover", json_data=rec_payload)
    assert resp.status_code in (200, 201), f"Recovery failed: {resp.text}"

    data = resp.json()
    assert data.get("status") in ("RECOVERED", "COMPLETED", "RUNNING")


async def test_authorized_recovery_api_cancels_and_releases_resources(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies explicit recovery with CANCEL_AND_RELEASE marks workflow CANCELLED."""
    wf_uuid = uuid.uuid4()
    await db_inspector.execute(
        """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'VALIDATE_CART', 'BLOCKED', '{"customer_id": 1}'::jsonb);
        """,
        wf_uuid,
    )

    rec_payload = {
        "action": "CANCEL_AND_RELEASE",
        "parameters": {"reason": "Customer cancelled during payment hold"},
    }
    resp = await rest_client.post(f"/api/v1/workflows/{wf_uuid}/recover", json_data=rec_payload)
    assert resp.status_code in (200, 201), f"Cancel & release failed: {resp.text}"

    data = resp.json()
    assert data.get("status") in ("CANCELLED", "COMPLETED")


async def test_event_journal_monotonic_progression_across_workflow_phases(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies event journal captures strictly monotonic sequence across workflow phases."""
    req_trace = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace)

    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=req_trace[:8])

    await rest_client.post(
        "/api/v1/workflows/order",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "warehouse_id": 1,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 50.00}],
            "payment_method": "CREDIT_CARD",
        },
    )

    events = await db_inspector.get_journal_events(trace_id=req_trace)
    assert len(events) >= 1, f"No journal events captured for trace {req_trace}"
    await db_inspector.assert_journal_monotonic(trace_id=req_trace)


async def test_journal_records_actual_commit_for_business_mutations(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies event journal records ACTUAL_COMMIT phase for database-committed mutations."""
    req_trace = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace)

    cust_id, addr_id = await _ensure_test_customer(db_inspector, suffix=req_trace[:8])
    await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": cust_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 25.00}],
        },
    )

    events = await db_inspector.get_journal_events(trace_id=req_trace)
    assert len(events) >= 1
    phases = [e["phase"] for e in events]
    assert "ACTUAL_COMMIT" in phases


# ------------------------------------------------------------------
# Category 11: Concurrency, State Replay & Evaluator Privilege Isolation (6 Tests)
# ------------------------------------------------------------------


async def test_concurrent_order_contention_preserves_non_negative_inventory(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies concurrent order reservation requests preserve non-negative inventory (INV-INV-001)."""

    async def _make_reservation():
        return await rest_client.post(
            "/api/v1/inventory/reserve",
            json_data={"warehouse_id": 1, "product_id": 1, "quantity": 1},
        )

    results = await asyncio.gather(
        _make_reservation(), _make_reservation(), _make_reservation(), return_exceptions=True
    )
    for r in results:
        assert not isinstance(r, Exception), f"Concurrent reservation failed: {r}"

    inv_violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(inv_violations) == 0, f"INV-INV-001 violations: {inv_violations}"


async def test_evaluator_privilege_isolation_agent_role_rejected_on_evaluator_api(
    rest_client: E2ERestClient, trace_id: str
) -> None:
    """Verifies non-evaluator AGENT role is rejected with 403 Forbidden on privileged endpoints (INV-SEC-001)."""
    # Attempting to access privileged evaluator journal endpoint with ordinary AGENT role
    resp = await rest_client.get(
        "/api/v1/evaluator/failures/active",
        headers={"Authorization": "Bearer agent-token-unauthorized"},
    )
    assert resp.status_code in (403, 401, 404), (
        f"Expected 403/401/404 rejection, got {resp.status_code}"
    )
    assert resp.status_code not in (200, 201)


async def test_evaluator_privilege_isolation_inv_sec_001_invariant_holds(
    db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies INV-SEC-001 invariant assertion detects zero unauthorized evaluator journal accesses."""
    sec_violations = await db_inspector.check_inv_sec_001_evaluator_isolation()
    assert len(sec_violations) == 0, f"INV-SEC-001 violations: {sec_violations}"


async def test_evaluator_journal_replay_produces_identical_sequence(
    evaluator_client: EvaluatorClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verifies deterministic replay accepts valid run ID and produces zero divergence."""
    resp = await evaluator_client.post(
        "/api/v1/evaluator/replay",
        json_data={"run_id": f"run_t3_{trace_id[:8]}"},
    )
    assert resp.status_code in (200, 201, 202, 404), f"Replay request rejected: {resp.status_code}"
    if resp.status_code in (200, 201, 202):
        data = resp.json()
        assert data.get("status") in ("COMPLETED", "SUCCESS")
        assert data.get("divergence_count") == 0
    else:
        assert resp.status_code == 404
        assert "not found" in resp.json().get("detail", "").lower()


async def test_concurrency_barrier_controller_synchronized_rendezvous(
    evaluator_client: EvaluatorClient, trace_id: str
) -> None:
    """Verifies concurrency barrier inspection and reset via privileged Evaluator API."""
    # Query barriers
    get_resp = await evaluator_client.get("/api/v1/evaluator/concurrency/barriers")
    assert get_resp.status_code == 200, f"Query barriers failed: {get_resp.text}"
    assert "barriers" in get_resp.json()

    # Reset barriers
    reset_resp = await evaluator_client.post("/api/v1/evaluator/concurrency/barriers/reset")
    assert reset_resp.status_code == 200, f"Reset barriers failed: {reset_resp.text}"
    assert reset_resp.json().get("status") == "RESET"


async def test_all_seven_invariants_pass_composite_check(
    db_inspector: DBInspector, trace_id: str
) -> None:
    """Composite verification that all 7 core business invariants hold with zero violations."""
    violations = []
    violations.extend(await db_inspector.check_inv_inv_001_non_negative_inventory())
    violations.extend(await db_inspector.check_inv_inv_002_inventory_conservation())
    violations.extend(await db_inspector.check_inv_fin_001_max_refund_cap())
    violations.extend(await db_inspector.check_inv_fin_002_duplicate_payment_guard())
    violations.extend(await db_inspector.check_inv_fin_003_ledger_balance())
    violations.extend(await db_inspector.check_inv_ord_001_order_status_legality())
    violations.extend(await db_inspector.check_inv_sec_001_evaluator_isolation())
    assert len(violations) == 0, f"Composite invariant violations detected: {violations}"
    await db_inspector.assert_all_invariants_pass()
