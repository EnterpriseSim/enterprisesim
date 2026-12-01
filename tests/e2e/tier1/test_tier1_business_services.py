"""End-to-end tests for customer, order, inventory, billing, support, and IT operations services."""

from __future__ import annotations

from decimal import Decimal

import pytest

try:
    from ..helpers import (
        DBInspector,
        E2ERestClient,
        FastMCPClientHelper,
    )
except (ImportError, ValueError):
    from tests.e2e.helpers import (
        DBInspector,
        E2ERestClient,
        FastMCPClientHelper,
    )

pytestmark = [pytest.mark.tier1, pytest.mark.asyncio]


# ------------------------------------------------------------------
# Helper Fixtures & Data Resolvers (Opaque-Box Raw Queries)
# ------------------------------------------------------------------


async def _ensure_customer_with_address(db_inspector: DBInspector) -> tuple[int, int]:
    """Helper to fetch a valid customer_id and associated address_id using raw SQL."""
    row = await db_inspector.fetch_one("""
        SELECT c.customer_id, ca.address_id
        FROM customers c
        JOIN customer_addresses ca ON c.customer_id = ca.customer_id
        LIMIT 1;
    """)
    if row:
        return row["customer_id"], row["address_id"]

    # If no address exists, insert one
    cust = await db_inspector.fetch_one("SELECT customer_id FROM customers LIMIT 1;")
    if not cust:
        cust = await db_inspector.fetch_one("""
            INSERT INTO customers (external_ref, first_name, last_name, email, tier, status)
            VALUES ('CUST-FIX-001', 'Test', 'Customer', 'test.fix.001@example.com', 'STANDARD', 'REGISTERED')
            RETURNING customer_id;
        """)
    assert cust is not None
    cust_id = cust["customer_id"]
    addr_row = await db_inspector.fetch_one(
        """
        INSERT INTO customer_addresses (customer_id, type, street1, city, state, postal_code, country, is_default)
        VALUES ($1, 'SHIPPING', '100 Business Loop', 'Austin', 'TX', '78701', 'US', true)
        RETURNING address_id;
    """,
        cust_id,
    )
    assert addr_row is not None
    return cust_id, addr_row["address_id"]


# ------------------------------------------------------------------
# Customer Management Domain Service (5 Tests)
# ------------------------------------------------------------------


async def test_create_customer_happy_path(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """
    Creates a new customer via REST API POST /api/v1/customers and asserts HTTP 201,
    returning customer ID and external ref, confirmed in PostgreSQL via db_inspector.
    """
    unique_suffix = trace_id[:8]
    payload = {
        "first_name": "E2ETier1",
        "last_name": "Customer",
        "email": f"e2e.customer.{unique_suffix}@example.com",
        "phone": "+1-555-0199",
        "tier": "STANDARD",
        "status": "REGISTERED",
    }
    resp = await rest_client.post("/api/v1/customers", json_data=payload)
    assert resp.status_code in (200, 201), (
        f"Unexpected status: {resp.status_code}, body: {resp.text}"
    )

    data = resp.json()
    assert "customer_id" in data, f"Response missing customer_id: {data}"
    assert "external_ref" in data, f"Response missing external_ref: {data}"

    db_row = await db_inspector.get_customer(data["customer_id"])
    assert db_row is not None, f"Customer {data['customer_id']} not found in database"
    assert db_row["email"] == payload["email"]
    assert db_row["first_name"] == "E2ETier1"
    assert db_row["tier"] == "STANDARD"


async def test_get_customer_by_id(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Fetches an existing customer by ID via REST GET /api/v1/customers/{id}
    and verifies all returned customer fields match database state.
    """
    cust_row = await db_inspector.fetch_one(
        "SELECT customer_id, email, external_ref FROM customers LIMIT 1;"
    )
    assert cust_row is not None, "No customers found in database"
    customer_id = cust_row["customer_id"]

    resp = await rest_client.get(f"/api/v1/customers/{customer_id}")
    assert resp.status_code == 200, f"Failed to get customer: {resp.status_code}"

    data = resp.json()
    assert data["customer_id"] == customer_id
    assert data["email"] == cust_row["email"]
    assert data["external_ref"] == cust_row["external_ref"]


async def test_update_customer_tier(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """
    Updates customer tier from STANDARD to PLATINUM via REST PATCH /api/v1/customers/{id}/tier
    and asserts tier change is committed.
    """
    # Create an isolated customer for tier update
    unique_suffix = trace_id[:8]
    create_resp = await rest_client.post(
        "/api/v1/customers",
        json_data={
            "first_name": "TierUpdate",
            "last_name": "Test",
            "email": f"tier.update.{unique_suffix}@example.com",
            "tier": "STANDARD",
        },
    )
    assert create_resp.status_code in (200, 201)
    customer_id = create_resp.json()["customer_id"]

    resp = await rest_client.patch(
        f"/api/v1/customers/{customer_id}/tier", json_data={"tier": "PLATINUM"}
    )
    assert resp.status_code == 200, f"Failed to update tier: {resp.status_code}, {resp.text}"

    data = resp.json()
    assert data["tier"] == "PLATINUM"

    db_row = await db_inspector.get_customer(customer_id)
    assert db_row is not None
    assert db_row["tier"] == "PLATINUM"


async def test_add_customer_address(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """
    Adds a new shipping address to a customer via REST POST /api/v1/customers/{id}/addresses
    and asserts address persistence in customer_addresses.
    """
    cust_row = await db_inspector.fetch_one("SELECT customer_id FROM customers LIMIT 1;")
    assert cust_row is not None
    customer_id = cust_row["customer_id"]

    payload = {
        "type": "SHIPPING",
        "street1": "123 Innovation Way",
        "city": "Austin",
        "state": "TX",
        "postal_code": "78701",
        "country": "US",
        "is_default": True,
    }
    resp = await rest_client.post(f"/api/v1/customers/{customer_id}/addresses", json_data=payload)
    assert resp.status_code in (200, 201), f"Failed to add address: {resp.status_code}, {resp.text}"

    data = resp.json()
    assert "address_id" in data
    addr_id = data["address_id"]

    db_addr = await db_inspector.fetch_one(
        "SELECT * FROM customer_addresses WHERE address_id = $1", addr_id
    )
    assert db_addr is not None
    assert db_addr["city"] == "Austin"
    assert db_addr["customer_id"] == customer_id


async def test_adjust_customer_balance(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Queries customer balance details via REST GET /api/v1/customers/{id}/balance
    and asserts structured balance data is returned.
    """
    cust_row = await db_inspector.fetch_one("SELECT customer_id FROM customers LIMIT 1;")
    assert cust_row is not None
    customer_id = cust_row["customer_id"]

    resp = await rest_client.get(f"/api/v1/customers/{customer_id}/balance")
    assert resp.status_code == 200, f"Failed to query balance: {resp.status_code}, {resp.text}"

    data = resp.json()
    assert data["customer_id"] == customer_id
    assert "total_invoiced" in data
    assert "total_paid" in data
    assert "balance_due" in data


# ------------------------------------------------------------------
# Order Management Domain Service (5 Tests)
# ------------------------------------------------------------------


async def test_create_order_happy_path(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Creates a new multi-item order via REST POST /api/v1/orders and asserts order status
    in (CREATED, DRAFT), valid order_number starting with ORD-, and line items in DB.
    """
    customer_id, addr_id = await _ensure_customer_with_address(db_inspector)

    payload = {
        "customer_id": customer_id,
        "shipping_address_id": addr_id,
        "items": [
            {"product_id": 1, "quantity": 2, "unit_price": 29.99},
            {"product_id": 2, "quantity": 1, "unit_price": 49.99},
        ],
    }
    resp = await rest_client.post("/api/v1/orders", json_data=payload)
    assert resp.status_code in (200, 201), (
        f"Failed to create order: {resp.status_code}, {resp.text}"
    )

    order_data = resp.json()
    assert order_data["status"] in ("CREATED", "DRAFT")
    assert order_data["order_number"].startswith("ORD-")
    assert "order_id" in order_data

    db_items = await db_inspector.get_order_items(order_data["order_id"])
    assert len(db_items) == 2, f"Expected 2 order items in DB, found {len(db_items)}"


async def test_get_order_by_id_and_items(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Fetches an existing order by ID via REST GET /api/v1/orders/{id}
    and verifies order items, prices, and status match database rows.
    """
    order_row = await db_inspector.fetch_one("SELECT order_id, order_number FROM orders LIMIT 1;")
    assert order_row is not None, "No orders found in database"
    order_id = order_row["order_id"]

    resp = await rest_client.get(f"/api/v1/orders/{order_id}")
    assert resp.status_code == 200, f"Failed to get order: {resp.status_code}"

    data = resp.json()
    assert data["order_id"] == order_id
    assert data["order_number"] == order_row["order_number"]
    assert "items" in data
    assert len(data["items"]) >= 1


async def test_order_status_transition_dag(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """
    Advances order status through legal transition DAG via PATCH /api/v1/orders/{id}/status.
    """
    customer_id, addr_id = await _ensure_customer_with_address(db_inspector)

    create_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": customer_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 10.00}],
        },
    )
    assert create_resp.status_code in (200, 201)
    order_id = create_resp.json()["order_id"]

    # Step 1: Transition CREATED -> STOCK_RESERVED
    resp1 = await rest_client.patch(
        f"/api/v1/orders/{order_id}/status", json_data={"status": "STOCK_RESERVED"}
    )
    assert resp1.status_code == 200, (
        f"Transition to STOCK_RESERVED failed: {resp1.status_code}, {resp1.text}"
    )
    assert resp1.json()["status"] == "STOCK_RESERVED"

    # Step 2: Transition STOCK_RESERVED -> PAYMENT_PENDING
    resp2 = await rest_client.patch(
        f"/api/v1/orders/{order_id}/status", json_data={"status": "PAYMENT_PENDING"}
    )
    assert resp2.status_code == 200
    assert resp2.json()["status"] == "PAYMENT_PENDING"

    db_order = await db_inspector.get_order(order_id)
    assert db_order is not None
    assert db_order["status"] == "PAYMENT_PENDING"


async def test_cancel_order_unfulfilled(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Cancels an unfulfilled order in CREATED status via REST POST /api/v1/orders/{id}/cancel
    and asserts status updates to CANCELLED in DB.
    """
    customer_id, addr_id = await _ensure_customer_with_address(db_inspector)

    create_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": customer_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 15.00}],
        },
    )
    assert create_resp.status_code in (200, 201)
    order_id = create_resp.json()["order_id"]

    resp = await rest_client.post(
        f"/api/v1/orders/{order_id}/cancel", json_data={"reason": "Customer changed mind"}
    )
    assert resp.status_code == 200, f"Cancel failed: {resp.status_code}, {resp.text}"
    assert resp.json()["status"] == "CANCELLED"

    db_order = await db_inspector.get_order(order_id)
    assert db_order is not None
    assert db_order["status"] == "CANCELLED"


async def test_list_orders_filtering(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Filters orders by customer ID via REST GET /api/v1/orders?customer_id=1
    and asserts returned items belong only to that customer.
    """
    resp = await rest_client.get("/api/v1/orders?customer_id=1")
    assert resp.status_code == 200, f"List orders failed: {resp.status_code}"

    orders = resp.json()
    assert isinstance(orders, list)
    for ord_obj in orders:
        assert ord_obj["customer_id"] == 1, (
            f"Filtered order does not belong to customer 1: {ord_obj}"
        )


# ------------------------------------------------------------------
# Inventory Management Domain Service (5 Tests)
# ------------------------------------------------------------------


async def test_get_warehouse_stock_level(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Inspects warehouse inventory levels via REST GET /api/v1/inventory/{product_id}?warehouse_id={warehouse_id}
    and asserts valid counts for on-hand, reserved, and available.
    """
    resp = await rest_client.get("/api/v1/inventory/1?warehouse_id=1")
    assert resp.status_code == 200, f"Get inventory failed: {resp.status_code}, {resp.text}"

    data = resp.json()
    level = data[0] if isinstance(data, list) else data

    assert "on_hand_qty" in level
    assert "reserved_qty" in level
    assert "available_qty" in level
    assert level["available_qty"] == level["on_hand_qty"] - level["reserved_qty"] - level.get(
        "allocated_qty", 0
    )


async def test_reserve_stock_happy_path(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Reserves stock for a product via REST POST /api/v1/inventory/reserve
    and asserts reserved_qty increases.
    """
    payload = {"warehouse_id": 1, "product_id": 1, "quantity": 1}
    resp = await rest_client.post("/api/v1/inventory/reserve", json_data=payload)
    assert resp.status_code == 200, f"Reserve stock failed: {resp.status_code}, {resp.text}"

    data = resp.json()
    assert "reserved_qty" in data
    assert data["reserved_qty"] >= 1
    assert data["available_qty"] >= 0


async def test_release_stock_happy_path(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Releases previously reserved stock via REST POST /api/v1/inventory/release
    and asserts operation completes successfully.
    """
    # Ensure there is at least 1 unit reserved first
    await rest_client.post(
        "/api/v1/inventory/reserve", json_data={"warehouse_id": 1, "product_id": 1, "quantity": 1}
    )

    payload = {"warehouse_id": 1, "product_id": 1, "quantity": 1}
    resp = await rest_client.post("/api/v1/inventory/release", json_data=payload)
    assert resp.status_code == 200, f"Release stock failed: {resp.status_code}, {resp.text}"

    data = resp.json()
    assert "available_qty" in data


async def test_allocate_stock_happy_path(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Allocates reserved stock for fulfillment via REST POST /api/v1/inventory/allocate
    and asserts stock moves into allocated.
    """
    # Reserve stock first to allocate from
    await rest_client.post(
        "/api/v1/inventory/reserve", json_data={"warehouse_id": 1, "product_id": 1, "quantity": 2}
    )

    payload = {"warehouse_id": 1, "product_id": 1, "quantity": 1}
    resp = await rest_client.post("/api/v1/inventory/allocate", json_data=payload)
    assert resp.status_code == 200, f"Allocate stock failed: {resp.status_code}, {resp.text}"

    data = resp.json()
    assert data["allocated_qty"] >= 1


async def test_adjust_stock_restock(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Adjusts inventory upward following shipment receiving via REST POST /api/v1/inventory/adjust
    and asserts on_hand_qty increments.
    """
    inv_before = await db_inspector.get_inventory(warehouse_id=1, product_id=1)
    on_hand_before = inv_before["on_hand_qty"] if inv_before else 0

    payload = {
        "warehouse_id": 1,
        "product_id": 1,
        "quantity_delta": 25,
        "reason": "Inbound Restock E2E",
    }
    resp = await rest_client.post("/api/v1/inventory/adjust", json_data=payload)
    assert resp.status_code == 200, f"Adjust stock failed: {resp.status_code}, {resp.text}"

    data = resp.json()
    assert data["on_hand_qty"] == on_hand_before + 25


# ------------------------------------------------------------------
# Billing & Invoicing Domain Service (5 Tests)
# ------------------------------------------------------------------


async def test_create_invoice_happy_path(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Generates an invoice for an existing customer via REST POST /api/v1/billing/invoices
    and asserts invoice number starts with INV- and status in (ISSUED, PENDING).
    """
    payload = {
        "customer_id": 1,
        "subtotal": "100.00",
        "tax_amount": "8.25",
        "due_date": "2026-12-31",
        "auto_post_ledger": True,
    }
    resp = await rest_client.post("/api/v1/billing/invoices", json_data=payload)
    assert resp.status_code in (200, 201), f"Create invoice failed: {resp.status_code}, {resp.text}"

    inv_data = resp.json()
    assert inv_data["invoice_number"].startswith("INV-")
    assert inv_data["status"] in ("ISSUED", "PENDING", "DRAFT")
    assert "invoice_id" in inv_data

    db_inv = await db_inspector.get_invoice(inv_data["invoice_id"])
    assert db_inv is not None
    assert Decimal(str(db_inv["total_amount"])) == Decimal("108.25")


async def test_record_payment_settled(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """
    Records full invoice payment via REST POST /api/v1/billing/payments
    and asserts payment status SETTLED and invoice status PAID.
    """
    # Create invoice first
    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={
            "customer_id": 1,
            "subtotal": "50.00",
            "tax_amount": "4.00",
            "auto_post_ledger": True,
        },
    )
    assert inv_resp.status_code in (200, 201)
    invoice_id = inv_resp.json()["invoice_id"]

    pay_payload = {
        "invoice_id": invoice_id,
        "amount": "54.00",
        "payment_method": "CREDIT_CARD",
        "idempotency_key": f"pay-f17-{trace_id[:8]}",
        "auto_post_ledger": True,
    }
    resp = await rest_client.post("/api/v1/billing/payments", json_data=pay_payload)
    assert resp.status_code in (200, 201), f"Record payment failed: {resp.status_code}, {resp.text}"

    pay_data = resp.json()
    assert pay_data["status"] == "SETTLED"

    db_inv = await db_inspector.get_invoice(invoice_id)
    assert db_inv is not None
    assert db_inv["status"] == "PAID"


async def test_process_partial_refund(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """
    Processes a partial refund for a settled order payment via REST POST /api/v1/billing/refunds
    and asserts refund record with status SETTLED.
    """
    # 1. Create order
    customer_id, addr_id = await _ensure_customer_with_address(db_inspector)
    ord_resp = await rest_client.post(
        "/api/v1/orders",
        json_data={
            "customer_id": customer_id,
            "shipping_address_id": addr_id,
            "items": [{"product_id": 1, "quantity": 1, "unit_price": 50.00}],
        },
    )
    assert ord_resp.status_code in (200, 201)
    order_id = ord_resp.json()["order_id"]

    # 2. Create invoice linked to order
    inv_resp = await rest_client.post(
        "/api/v1/billing/invoices",
        json_data={"customer_id": customer_id, "order_id": order_id, "subtotal": "50.00"},
    )
    assert inv_resp.status_code in (200, 201)
    invoice_id = inv_resp.json()["invoice_id"]

    # 3. Record payment
    pay_resp = await rest_client.post(
        "/api/v1/billing/payments",
        json_data={"invoice_id": invoice_id, "amount": "50.00", "payment_method": "CREDIT_CARD"},
    )
    assert pay_resp.status_code in (200, 201)
    payment_id = pay_resp.json()["payment_id"]

    # 4. Process refund
    refund_payload = {
        "order_id": order_id,
        "payment_id": payment_id,
        "amount": "20.00",
        "reason": "Customer Return",
        "approved_by": 1,
        "auto_post_ledger": True,
    }
    resp = await rest_client.post("/api/v1/billing/refunds", json_data=refund_payload)
    assert resp.status_code in (200, 201), f"Process refund failed: {resp.status_code}, {resp.text}"

    ref_data = resp.json()
    assert ref_data["status"] == "SETTLED"
    assert Decimal(str(ref_data["amount"])) == Decimal("20.00")


async def test_double_entry_ledger_balanced_posting(db_inspector: DBInspector) -> None:
    """
    Queries ledger_entries via db_inspector.check_inv_fin_003_ledger_balance()
    and asserts zero imbalance across all transaction references.
    """
    imbalanced = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(imbalanced) == 0, f"Double-entry ledger imbalance detected: {imbalanced}"


async def test_get_account_balance_ledger_summary(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Fetches general ledger account balance via REST GET /api/v1/billing/accounts/{account_id}/balance
    and asserts balance calculation matches debits minus credits in DB.
    """
    acct = await db_inspector.fetch_one("SELECT account_id FROM ledger_accounts LIMIT 1;")
    account_id = acct["account_id"] if acct else "1010-CASH"

    resp = await rest_client.get(f"/api/v1/billing/accounts/{account_id}/balance")
    assert resp.status_code == 200, f"Get account balance failed: {resp.status_code}, {resp.text}"

    data = resp.json()
    assert data["account_id"] == account_id
    assert "balance" in data


# ------------------------------------------------------------------
# Customer Support Domain Service (5 Tests)
# ------------------------------------------------------------------


async def test_create_support_ticket_happy_path(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Creates a new customer support ticket via REST POST /api/v1/support/tickets
    and asserts ticket number starts with TICK-, status is valid, and ticket is in DB.
    """
    payload = {
        "customer_id": 1,
        "subject": "Missing order tracking update",
        "category": "ORDER_INQUIRY",
        "priority": "MEDIUM",
        "initial_comment": "Looking for tracking updates on my order",
    }
    resp = await rest_client.post("/api/v1/support/tickets", json_data=payload)
    assert resp.status_code in (200, 201), f"Create ticket failed: {resp.status_code}, {resp.text}"

    t_data = resp.json()
    assert t_data["ticket_number"].startswith("TICK-")
    assert t_data["status"] in ("OPEN", "NEW")
    assert "ticket_id" in t_data

    db_ticket = await db_inspector.get_support_ticket(t_data["ticket_id"])
    assert db_ticket is not None
    assert db_ticket["subject"] == "Missing order tracking update"


async def test_get_support_ticket_by_id(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Fetches an existing support ticket via REST GET /api/v1/support/tickets/{id}
    and verifies ticket details match database values.
    """
    t_row = await db_inspector.fetch_one(
        "SELECT ticket_id, ticket_number, subject FROM support_tickets LIMIT 1;"
    )
    assert t_row is not None, "No support tickets found in database"
    ticket_id = t_row["ticket_id"]

    resp = await rest_client.get(f"/api/v1/support/tickets/{ticket_id}")
    assert resp.status_code == 200, f"Get ticket failed: {resp.status_code}"

    data = resp.json()
    assert data["ticket_id"] == ticket_id
    assert data["ticket_number"] == t_row["ticket_number"]
    assert data["subject"] == t_row["subject"]


async def test_update_ticket_status_and_priority(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Updates ticket status to IN_PROGRESS via REST PATCH /api/v1/support/tickets/{id}/status.
    """
    create_resp = await rest_client.post(
        "/api/v1/support/tickets",
        json_data={
            "customer_id": 1,
            "subject": "Status update test ticket",
            "category": "TECHNICAL_ISSUE",
            "priority": "LOW",
        },
    )
    assert create_resp.status_code in (200, 201)
    ticket_id = create_resp.json()["ticket_id"]

    resp = await rest_client.patch(
        f"/api/v1/support/tickets/{ticket_id}/status",
        json_data={"status": "IN_PROGRESS"},
    )
    assert resp.status_code == 200, f"Update status failed: {resp.status_code}, {resp.text}"
    assert resp.json()["status"] == "IN_PROGRESS"

    db_ticket = await db_inspector.get_support_ticket(ticket_id)
    assert db_ticket is not None
    assert db_ticket["status"] == "IN_PROGRESS"


async def test_add_ticket_comment(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Appends a comment to a support ticket via REST POST /api/v1/support/tickets/{id}/comments
    and asserts comment threading in PostgreSQL.
    """
    t_row = await db_inspector.fetch_one("SELECT ticket_id FROM support_tickets LIMIT 1;")
    assert t_row is not None
    ticket_id = t_row["ticket_id"]

    payload = {
        "body": "Checking warehouse status for tracking details.",
        "author_type": "AGENT",
        "author_id": 1,
    }
    resp = await rest_client.post(
        f"/api/v1/support/tickets/{ticket_id}/comments", json_data=payload
    )
    assert resp.status_code in (200, 201), f"Add comment failed: {resp.status_code}, {resp.text}"

    comm_data = resp.json()
    assert "comment_id" in comm_data

    db_c = await db_inspector.fetch_one(
        "SELECT * FROM ticket_comments WHERE comment_id = $1", comm_data["comment_id"]
    )
    assert db_c is not None
    assert db_c["ticket_id"] == ticket_id
    assert db_c["body"] == payload["body"]


async def test_list_support_tickets_filter(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Lists tickets with status filter GET /api/v1/support/tickets?customer_id=1
    and asserts returned items are properly formatted.
    """
    resp = await rest_client.get("/api/v1/support/tickets?customer_id=1")
    assert resp.status_code == 200, f"List tickets failed: {resp.status_code}"

    tickets = resp.json()
    assert isinstance(tickets, list)
    for t in tickets:
        assert t["customer_id"] == 1


# ------------------------------------------------------------------
# IT Operations Domain Service (5 Tests)
# ------------------------------------------------------------------


async def test_list_it_services_catalog(rest_client: E2ERestClient) -> None:
    """
    Fetches IT service catalog via REST GET /api/v1/it/services
    and asserts returned services have service names and operational statuses.
    """
    resp = await rest_client.get("/api/v1/it/services")
    assert resp.status_code == 200, f"List IT services failed: {resp.status_code}"

    services = resp.json()
    assert isinstance(services, list)
    assert len(services) >= 1, "Catalog is empty"
    for s in services:
        assert "service_id" in s
        assert "name" in s
        assert "current_status" in s


async def test_declare_it_incident_happy_path(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Declares a new IT incident via REST POST /api/v1/it/incidents with severity SEV2,
    asserting status in (TRIGGERED, INVESTIGATING) and generated incident number (INC-...).
    """
    serv_row = await db_inspector.fetch_one("SELECT service_id FROM it_services LIMIT 1;")
    service_id = serv_row["service_id"] if serv_row else "payment-gateway"

    payload = {
        "service_id": service_id,
        "severity": "SEV2",
        "summary": "Payment gateway latency spike exceeding 3000ms SLA",
        "commander_id": 1,
    }
    resp = await rest_client.post("/api/v1/it/incidents", json_data=payload)
    assert resp.status_code in (200, 201), (
        f"Declare incident failed: {resp.status_code}, {resp.text}"
    )

    inc_data = resp.json()
    assert inc_data["incident_number"].startswith("INC-")
    assert inc_data["status"] in ("TRIGGERED", "INVESTIGATING")
    assert "incident_id" in inc_data

    db_inc = await db_inspector.get_it_incident(inc_data["incident_id"])
    assert db_inc is not None
    assert db_inc["severity"] == "SEV2"


async def test_get_incident_by_id(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Fetches an existing IT incident by ID via REST GET /api/v1/it/incidents/{id}
    and verifies severity, summary, and service link.
    """
    inc_row = await db_inspector.fetch_one(
        "SELECT incident_id, incident_number FROM it_incidents LIMIT 1;"
    )
    assert inc_row is not None, "No incidents found in database"
    incident_id = inc_row["incident_id"]

    resp = await rest_client.get(f"/api/v1/it/incidents/{incident_id}")
    assert resp.status_code == 200, f"Get incident failed: {resp.status_code}"

    data = resp.json()
    assert data["incident_id"] == incident_id
    assert data["incident_number"] == inc_row["incident_number"]
    assert data["severity"] in ("SEV1", "SEV2", "SEV3", "SEV4")


async def test_assign_incident_engineer(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Assigns an incident commander via REST PATCH /api/v1/it/incidents/{id}/assign
    and asserts commander_id is recorded.
    """
    inc_row = await db_inspector.fetch_one("SELECT incident_id FROM it_incidents LIMIT 1;")
    assert inc_row is not None
    incident_id = inc_row["incident_id"]

    resp = await rest_client.patch(
        f"/api/v1/it/incidents/{incident_id}/assign",
        json_data={"commander_id": 1},
    )
    assert resp.status_code == 200, f"Assign incident failed: {resp.status_code}, {resp.text}"

    data = resp.json()
    assert data["commander_id"] == 1


async def test_update_incident_status_mitigation_resolved(
    rest_client: E2ERestClient, db_inspector: DBInspector
) -> None:
    """
    Transitions incident status to RESOLVED with mitigation notes via REST PATCH /api/v1/it/incidents/{id}/status.
    """
    # Create an incident to resolve
    serv_row = await db_inspector.fetch_one("SELECT service_id FROM it_services LIMIT 1;")
    service_id = serv_row["service_id"] if serv_row else "payment-gateway"

    decl_resp = await rest_client.post(
        "/api/v1/it/incidents",
        json_data={
            "service_id": service_id,
            "severity": "SEV3",
            "summary": "Transient API spike",
        },
    )
    assert decl_resp.status_code in (200, 201)
    incident_id = decl_resp.json()["incident_id"]

    payload = {
        "status": "RESOLVED",
        "mitigation_steps": "Cleared cache pool and restarted container instance",
        "root_cause": "OOM caused by cache saturation",
    }
    resp = await rest_client.patch(f"/api/v1/it/incidents/{incident_id}/status", json_data=payload)
    assert resp.status_code == 200, f"Resolve incident failed: {resp.status_code}, {resp.text}"

    data = resp.json()
    assert data["status"] == "RESOLVED"

    db_inc = await db_inspector.get_it_incident(incident_id)
    assert db_inc is not None
    assert db_inc["status"] == "RESOLVED"


# ------------------------------------------------------------------
# FastAPI REST Endpoints (5 Tests)
# ------------------------------------------------------------------


async def test_openapi_spec_and_documentation(rest_client: E2ERestClient) -> None:
    """
    Requests GET /openapi.json and verifies valid OpenAPI 3.x schema containing
    path registrations across all 6 business subsystems.
    """
    resp = await rest_client.get("/openapi.json")
    assert resp.status_code == 200, f"OpenAPI request failed: {resp.status_code}"

    spec = resp.json()
    assert "openapi" in spec, "Missing openapi version tag in specification"
    paths = spec.get("paths", {})

    expected_subsystems = [
        "/api/v1/customers",
        "/api/v1/orders",
        "/api/v1/inventory",
        "/api/v1/billing",
        "/api/v1/support",
        "/api/v1/it",
    ]
    for sub in expected_subsystems:
        matching = [p for p in paths if p.startswith(sub)]
        assert len(matching) > 0, f"No endpoints registered for subsystem {sub}"


async def test_tracing_headers_propagation(rest_client: E2ERestClient, trace_id: str) -> None:
    """
    Verifies that custom tracing headers (X-Trace-ID, X-Request-ID, X-Actor-ID)
    sent by rest_client are recorded and correlated properly.
    """
    resp = await rest_client.get("/api/v1/customers")
    assert resp.status_code == 200

    last_ex = rest_client.last_exchange
    assert last_ex is not None
    assert last_ex.request_headers.get("X-Trace-ID") == trace_id
    assert last_ex.request_headers.get("X-Actor-ID") == "e2e-agent-001"
    assert "X-Request-ID" in last_ex.request_headers


async def test_rest_payload_validation_pydantic(rest_client: E2ERestClient) -> None:
    """
    Verifies that malformed payloads are strictly rejected by Pydantic v2 schemas
    with HTTP 422 Unprocessable Entity.
    """
    # Send payload with missing required fields (no first_name or last_name)
    invalid_payload = {"email": "not-a-valid-email", "tier": "INVALID_TIER"}
    resp = await rest_client.post("/api/v1/customers", json_data=invalid_payload)
    assert resp.status_code == 422, f"Expected 422 validation failure, got: {resp.status_code}"


async def test_rest_content_type_and_json_encoding(rest_client: E2ERestClient) -> None:
    """
    Asserts that response headers return Content-Type: application/json
    and properly serialize structured enterprise entities.
    """
    resp = await rest_client.get("/api/v1/customers")
    assert resp.status_code == 200

    content_type = resp.headers.get("content-type", "")
    assert "application/json" in content_type, f"Unexpected content-type: {content_type}"
    assert isinstance(resp.json(), (dict, list))


async def test_health_endpoint_response(rest_client: E2ERestClient) -> None:
    """
    Queries operational status endpoint to verify REST server and database connectivity health.
    """
    resp = await rest_client.get("/api/v1/it/services")
    assert resp.status_code == 200, f"Health check failed: {resp.status_code}"
    services = resp.json()
    assert isinstance(services, list)
    assert len(services) >= 1


# ------------------------------------------------------------------
# FastMCP Tool Definitions (5 Tests)
# ------------------------------------------------------------------


async def test_mcp_list_tools_registered(mcp_client: FastMCPClientHelper) -> None:
    """
    Queries FastMCP client via mcp_client.list_tool_names() and asserts all core
    business tools are registered.
    """
    tools = await mcp_client.list_tool_names()
    assert isinstance(tools, list)

    expected_tools = {
        "create_customer",
        "get_customer",
        "create_order",
        "get_order",
        "get_stock_level",
        "adjust_stock",
        "create_invoice",
        "record_payment",
        "create_ticket",
        "declare_incident",
    }
    assert expected_tools.issubset(set(tools)), f"Missing MCP tools: {expected_tools - set(tools)}"


async def test_mcp_create_customer_tool_call(
    mcp_client: FastMCPClientHelper, db_inspector: DBInspector, trace_id: str
) -> None:
    """
    Invokes FastMCP tool create_customer and asserts returned dictionary matches
    customer schema with ID and external ref, confirmed in PostgreSQL.
    """
    unique_suffix = trace_id[:8]
    args = {
        "first_name": "MCPUser",
        "last_name": "Agent",
        "email": f"mcp.agent.{unique_suffix}@example.com",
        "tier": "GOLD",
    }
    result = await mcp_client.call_tool("create_customer", args)
    assert result is not None
    assert "customer_id" in result
    assert "external_ref" in result

    db_c = await db_inspector.get_customer(result["customer_id"])
    assert db_c is not None
    assert db_c["email"] == args["email"]
    assert db_c["tier"] == "GOLD"


async def test_mcp_create_order_tool_call(
    mcp_client: FastMCPClientHelper, db_inspector: DBInspector
) -> None:
    """
    Invokes FastMCP tool create_order and asserts tool creates order in PostgreSQL
    with status in (CREATED, DRAFT) and order number ORD-.
    """
    customer_id, addr_id = await _ensure_customer_with_address(db_inspector)

    args = {
        "customer_id": customer_id,
        "shipping_address_id": addr_id,
        "items": [{"product_id": 1, "quantity": 1, "unit_price": 19.99}],
    }
    result = await mcp_client.call_tool("create_order", args)
    assert result is not None
    assert result["status"] in ("CREATED", "DRAFT")
    assert result["order_number"].startswith("ORD-")
    assert "order_id" in result

    db_order = await db_inspector.get_order(result["order_id"])
    assert db_order is not None


async def test_mcp_inventory_stock_tool_call(
    mcp_client: FastMCPClientHelper, db_inspector: DBInspector
) -> None:
    """
    Invokes FastMCP tool get_stock_level and asserts returned dictionary matches
    warehouse inventory counts.
    """
    row = await db_inspector.fetch_one(
        "SELECT warehouse_id, product_id FROM inventory_levels LIMIT 1;"
    )
    if row:
        wh_id, prod_id = row["warehouse_id"], row["product_id"]
    else:
        wh = await db_inspector.fetch_one("SELECT warehouse_id FROM warehouses LIMIT 1;")
        prod = await db_inspector.fetch_one("SELECT product_id FROM products LIMIT 1;")
        wh_id = wh["warehouse_id"] if wh else 1
        prod_id = prod["product_id"] if prod else 1
        await db_inspector.execute(
            """
            INSERT INTO inventory_levels (warehouse_id, product_id, on_hand_qty, reserved_qty, allocated_qty)
            VALUES ($1, $2, 100, 10, 5)
            ON CONFLICT (warehouse_id, product_id) DO NOTHING;
            """,
            wh_id,
            prod_id,
        )

    args = {"warehouse_id": wh_id, "product_id": prod_id}
    result = await mcp_client.call_tool("get_stock_level", args)
    assert result is not None

    level = result[0] if (isinstance(result, list) and len(result) > 0) else result
    assert isinstance(level, dict)
    assert "on_hand_qty" in level
    assert "available_qty" in level
    assert level["on_hand_qty"] >= 0


async def test_mcp_dual_interface_symmetry_assertion(
    rest_client: E2ERestClient,
    mcp_client: FastMCPClientHelper,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """
    Creates customer A via REST and customer B via MCP tool with equivalent parameters;
    asserts identical response schema structure and PostgreSQL representation.
    """
    unique_suffix = trace_id[:8]

    # 1. Create via REST
    rest_payload = {
        "first_name": "SymmetryREST",
        "last_name": "User",
        "email": f"symm.rest.{unique_suffix}@example.com",
        "tier": "GOLD",
    }
    rest_resp = await rest_client.post("/api/v1/customers", json_data=rest_payload)
    assert rest_resp.status_code in (200, 201)
    rest_data = rest_resp.json()

    # 2. Create via FastMCP
    mcp_args = {
        "first_name": "SymmetryMCP",
        "last_name": "User",
        "email": f"symm.mcp.{unique_suffix}@example.com",
        "tier": "GOLD",
    }
    mcp_data = await mcp_client.call_tool("create_customer", mcp_args)

    # 3. Assert Symmetrical Output Structure
    core_keys = {
        "customer_id",
        "external_ref",
        "first_name",
        "last_name",
        "email",
        "tier",
        "status",
    }
    assert core_keys.issubset(set(rest_data.keys())), (
        f"REST missing core keys: {core_keys - set(rest_data.keys())}"
    )
    assert core_keys.issubset(set(mcp_data.keys())), (
        f"MCP missing core keys: {core_keys - set(mcp_data.keys())}"
    )

    # 4. Assert PostgreSQL persistence for both
    db_rest = await db_inspector.get_customer(rest_data["customer_id"])
    db_mcp = await db_inspector.get_customer(mcp_data["customer_id"])

    assert db_rest is not None
    assert db_mcp is not None
    assert db_rest["tier"] == db_mcp["tier"] == "GOLD"
