"""
Dual API Symmetrical Test Suite.
Verifies 1:1 symmetry, cross-interface interoperability, error parity,
and idempotency between FastAPI REST routers (Port 8000) and FastMCP tools (Port 8001 / stdio).
"""

from __future__ import annotations

from decimal import Decimal

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from httpx import AsyncClient

from tests.e2e.helpers.db_inspector import DBInspector

# ------------------------------------------------------------------
# 1. Customer Subsystem Dual Interface Tests
# ------------------------------------------------------------------


class TestDualCustomerInterface:
    """Verifies strict symmetry and error parity between REST and FastMCP for Customers."""

    async def test_create_customer_symmetry(
        self, clean_db, rest_client: AsyncClient, mcp_client: Client
    ):
        # 1. Create via REST
        rest_resp = await rest_client.post(
            "/api/v1/customers",
            json={
                "first_name": "Alice",
                "last_name": "Smith",
                "email": "alice.smith@example.com",
                "phone": "+1-555-0101",
                "tier": "GOLD",
                "status": "REGISTERED",
            },
        )
        assert rest_resp.status_code == 201
        rest_data = rest_resp.json()
        assert rest_data["customer_id"] is not None
        assert rest_data["email"] == "alice.smith@example.com"
        assert rest_data["tier"] == "GOLD"

        # 2. Create via MCP
        mcp_res = await mcp_client.call_tool(
            "create_customer",
            {
                "first_name": "Bob",
                "last_name": "Jones",
                "email": "bob.jones@example.com",
                "phone": "+1-555-0102",
                "tier": "PLATINUM",
                "status": "REGISTERED",
            },
        )
        mcp_data = mcp_res.data
        assert mcp_data["customer_id"] is not None
        assert mcp_data["email"] == "bob.jones@example.com"
        assert mcp_data["tier"] == "PLATINUM"

        # Symmetrical keys assertion
        assert set(rest_data.keys()) == set(mcp_data.keys())

    async def test_get_customer_cross_interface_symmetry(
        self, clean_db, rest_client: AsyncClient, mcp_client: Client
    ):
        # Create customer via REST
        create_resp = await rest_client.post(
            "/api/v1/customers",
            json={
                "first_name": "Charlie",
                "last_name": "Brown",
                "email": "charlie@example.com",
            },
        )
        cust_id = create_resp.json()["customer_id"]

        # Read back via FastMCP
        mcp_res = await mcp_client.call_tool("get_customer", {"customer_id": cust_id})
        mcp_data = mcp_res.data
        assert mcp_data["customer_id"] == cust_id
        assert mcp_data["email"] == "charlie@example.com"
        assert mcp_data["first_name"] == "Charlie"

        # Read back via REST
        rest_get = await rest_client.get(f"/api/v1/customers/{cust_id}")
        assert rest_get.status_code == 200
        assert rest_get.json()["customer_id"] == cust_id
        assert rest_get.json()["email"] == mcp_data["email"]

    async def test_duplicate_email_error_symmetry(
        self, clean_db, rest_client: AsyncClient, mcp_client: Client
    ):
        # Create initial customer via REST
        await rest_client.post(
            "/api/v1/customers",
            json={
                "first_name": "Duplicate",
                "last_name": "Test",
                "email": "duplicate@example.com",
            },
        )

        # Attempt duplicate via REST -> HTTP 409 Conflict
        rest_dup = await rest_client.post(
            "/api/v1/customers",
            json={
                "first_name": "Duplicate2",
                "last_name": "Test2",
                "email": "duplicate@example.com",
            },
        )
        assert rest_dup.status_code == 409
        assert rest_dup.json()["error_code"] == "ConflictError"
        assert "already exists" in rest_dup.json()["detail"]

        # Attempt duplicate via FastMCP -> ToolError [ConflictError]
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "create_customer",
                {
                    "first_name": "Duplicate3",
                    "last_name": "Test3",
                    "email": "duplicate@example.com",
                },
            )
        assert "[ConflictError]" in str(exc_info.value)
        assert "already exists" in str(exc_info.value)

    async def test_update_status_and_tier_symmetry(
        self, clean_db, rest_client: AsyncClient, mcp_client: Client
    ):
        # Create customer
        create_resp = await rest_client.post(
            "/api/v1/customers",
            json={"first_name": "Status", "last_name": "Tier", "email": "statustier@example.com"},
        )
        cid = create_resp.json()["customer_id"]

        # REST update status
        patch_status = await rest_client.patch(
            f"/api/v1/customers/{cid}/status", json={"status": "KYC_VERIFIED"}
        )
        assert patch_status.status_code == 200
        assert patch_status.json()["status"] == "KYC_VERIFIED"

        # MCP update tier
        mcp_tier = await mcp_client.call_tool(
            "update_customer_tier", {"customer_id": cid, "tier": "GOLD"}
        )
        assert mcp_tier.data["tier"] == "GOLD"

        # Cross-read via REST
        get_resp = await rest_client.get(f"/api/v1/customers/{cid}")
        assert get_resp.json()["status"] == "KYC_VERIFIED"
        assert get_resp.json()["tier"] == "GOLD"

    async def test_customer_address_and_subscription_symmetry(
        self, clean_db, rest_client: AsyncClient, mcp_client: Client
    ):
        create_resp = await rest_client.post(
            "/api/v1/customers",
            json={"first_name": "Addrs", "last_name": "Sub", "email": "addrsub@example.com"},
        )
        cid = create_resp.json()["customer_id"]

        # REST add address
        rest_addr = await rest_client.post(
            f"/api/v1/customers/{cid}/addresses",
            json={
                "type": "SHIPPING",
                "street1": "100 Tech Way",
                "city": "Chicago",
                "state": "IL",
                "postal_code": "60601",
                "is_default": True,
            },
        )
        assert rest_addr.status_code == 201

        # MCP add address
        mcp_addr = await mcp_client.call_tool(
            "add_customer_address",
            {
                "customer_id": cid,
                "street1": "200 Cloud Blvd",
                "city": "Chicago",
                "state": "IL",
                "postal_code": "60602",
                "is_default": False,
            },
        )
        assert mcp_addr.data["address_id"] is not None

        # MCP create subscription
        mcp_sub = await mcp_client.call_tool(
            "create_subscription",
            {
                "customer_id": cid,
                "plan_name": "BASIC_MONTHLY",
                "billing_interval": "MONTHLY",
                "unit_price": "299.00",
            },
        )
        sub_id = mcp_sub.data["subscription_id"]
        assert mcp_sub.data["status"] == "PENDING"

        # REST update subscription status
        rest_sub_up = await rest_client.patch(
            f"/api/v1/customers/subscriptions/{sub_id}/status",
            json={"status": "ACTIVE"},
        )
        assert rest_sub_up.status_code == 200
        assert rest_sub_up.json()["status"] == "ACTIVE"


# ------------------------------------------------------------------
# 2. Order Subsystem Dual Interface Tests
# ------------------------------------------------------------------


class TestDualOrderInterface:
    """Verifies strict symmetry and error parity between REST and FastMCP for Orders."""

    async def test_create_order_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        # Create customer and address
        cust = (
            await rest_client.post(
                "/api/v1/customers",
                json={"first_name": "Order", "last_name": "User", "email": "orderuser@example.com"},
            )
        ).json()
        addr = (
            await rest_client.post(
                f"/api/v1/customers/{cust['customer_id']}/addresses",
                json={
                    "street1": "123 Market St",
                    "city": "Chicago",
                    "state": "IL",
                    "postal_code": "60601",
                },
            )
        ).json()

        # 1. Create order via REST
        rest_order_resp = await rest_client.post(
            "/api/v1/orders",
            json={
                "customer_id": cust["customer_id"],
                "shipping_address_id": addr["address_id"],
                "items": [{"product_id": seeded_catalog["product_id"], "quantity": 2}],
                "total_discount": "50.00",
            },
        )
        assert rest_order_resp.status_code == 201
        rest_order = rest_order_resp.json()
        assert Decimal(str(rest_order["total_subtotal"])) == Decimal("1998.00")
        assert Decimal(str(rest_order["total_tax"])) == Decimal("159.84")
        assert Decimal(str(rest_order["total_amount"])) == Decimal("2107.84")
        assert rest_order["status"] == "CREATED"

        # 2. Create order via FastMCP
        mcp_order_res = await mcp_client.call_tool(
            "create_order",
            {
                "customer_id": cust["customer_id"],
                "shipping_address_id": addr["address_id"],
                "items": [{"product_id": seeded_catalog["product_id"], "quantity": 2}],
                "total_discount": "50.00",
            },
        )
        mcp_order = mcp_order_res.data
        assert Decimal(str(mcp_order["total_subtotal"])) == Decimal("1998.00")
        assert Decimal(str(mcp_order["total_tax"])) == Decimal("159.84")
        assert Decimal(str(mcp_order["total_amount"])) == Decimal("2107.84")
        assert mcp_order["status"] == "CREATED"

        # Symmetry of keys
        assert set(rest_order.keys()) == set(mcp_order.keys())

    async def test_order_status_dag_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        cust = (
            await rest_client.post(
                "/api/v1/customers",
                json={"first_name": "DAG", "last_name": "Order", "email": "dagorder@example.com"},
            )
        ).json()
        addr = (
            await rest_client.post(
                f"/api/v1/customers/{cust['customer_id']}/addresses",
                json={
                    "street1": "123 Market St",
                    "city": "Chicago",
                    "state": "IL",
                    "postal_code": "60601",
                },
            )
        ).json()

        order_rest = (
            await rest_client.post(
                "/api/v1/orders",
                json={
                    "customer_id": cust["customer_id"],
                    "shipping_address_id": addr["address_id"],
                    "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
                },
            )
        ).json()

        # Advance via REST: CREATED -> STOCK_RESERVED
        patch1 = await rest_client.patch(
            f"/api/v1/orders/{order_rest['order_id']}/status",
            json={"status": "STOCK_RESERVED"},
        )
        assert patch1.status_code == 200
        assert patch1.json()["status"] == "STOCK_RESERVED"

        # Advance via MCP: STOCK_RESERVED -> PAYMENT_PENDING
        mcp_patch = await mcp_client.call_tool(
            "update_order_status",
            {"order_id": order_rest["order_id"], "new_status": "PAYMENT_PENDING"},
        )
        assert mcp_patch.data["status"] == "PAYMENT_PENDING"

        # Advance via REST: PAYMENT_PENDING -> PAID
        patch2 = await rest_client.patch(
            f"/api/v1/orders/{order_rest['order_id']}/status",
            json={"status": "PAID"},
        )
        assert patch2.status_code == 200
        assert patch2.json()["status"] == "PAID"

    async def test_illegal_order_transition_error_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        cust = (
            await rest_client.post(
                "/api/v1/customers",
                json={"first_name": "Illegal", "last_name": "Jump", "email": "illegal@example.com"},
            )
        ).json()
        addr = (
            await rest_client.post(
                f"/api/v1/customers/{cust['customer_id']}/addresses",
                json={
                    "street1": "123 Market St",
                    "city": "Chicago",
                    "state": "IL",
                    "postal_code": "60601",
                },
            )
        ).json()
        order = (
            await rest_client.post(
                "/api/v1/orders",
                json={
                    "customer_id": cust["customer_id"],
                    "shipping_address_id": addr["address_id"],
                    "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
                },
            )
        ).json()

        # Illegal jump via REST: CREATED -> SHIPPED -> HTTP 400
        rest_err = await rest_client.patch(
            f"/api/v1/orders/{order['order_id']}/status",
            json={"status": "SHIPPED"},
        )
        assert rest_err.status_code == 400
        assert rest_err.json()["error_code"] == "InvalidStateTransitionError"

        # Illegal jump via MCP: CREATED -> DELIVERED -> ToolError [InvalidStateTransitionError]
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "update_order_status",
                {"order_id": order["order_id"], "new_status": "DELIVERED"},
            )
        assert "[InvalidStateTransitionError]" in str(exc_info.value)

    async def test_cancel_order_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        cust = (
            await rest_client.post(
                "/api/v1/customers",
                json={
                    "first_name": "Cancel",
                    "last_name": "Order",
                    "email": "cancelord@example.com",
                },
            )
        ).json()
        addr = (
            await rest_client.post(
                f"/api/v1/customers/{cust['customer_id']}/addresses",
                json={
                    "street1": "123 Market St",
                    "city": "Chicago",
                    "state": "IL",
                    "postal_code": "60601",
                },
            )
        ).json()

        order1 = (
            await rest_client.post(
                "/api/v1/orders",
                json={
                    "customer_id": cust["customer_id"],
                    "shipping_address_id": addr["address_id"],
                    "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
                },
            )
        ).json()

        # Cancel order1 via REST
        cancel_resp = await rest_client.post(
            f"/api/v1/orders/{order1['order_id']}/cancel",
            json={"reason": "Customer request"},
        )
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "CANCELLED"

        # Cancel order2 via FastMCP
        order2 = (
            await rest_client.post(
                "/api/v1/orders",
                json={
                    "customer_id": cust["customer_id"],
                    "shipping_address_id": addr["address_id"],
                    "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
                },
            )
        ).json()
        mcp_cancel = await mcp_client.call_tool(
            "cancel_order",
            {"order_id": order2["order_id"], "reason": "MCP cancel request"},
        )
        assert mcp_cancel.data["status"] == "CANCELLED"


# ------------------------------------------------------------------
# 3. Inventory Subsystem Dual Interface Tests
# ------------------------------------------------------------------


class TestDualInventoryInterface:
    """Verifies strict symmetry and error parity between REST and FastMCP for Inventory."""

    async def test_stock_level_lookup_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        pid = seeded_catalog["product_id"]
        wid = seeded_catalog["warehouse_id"]

        # REST lookup (returns list of levels)
        rest_resp = await rest_client.get(f"/api/v1/inventory/{pid}?warehouse_id={wid}")
        assert rest_resp.status_code == 200
        rest_data = rest_resp.json()[0]
        assert rest_data["on_hand_qty"] == 100
        assert rest_data["available_qty"] == 100

        # MCP lookup (returns list of levels)
        mcp_res = await mcp_client.call_tool(
            "get_stock_level", {"product_id": pid, "warehouse_id": wid}
        )
        mcp_data = mcp_res.data[0]
        assert mcp_data["on_hand_qty"] == 100
        assert mcp_data["available_qty"] == 100
        assert set(rest_data.keys()) == set(mcp_data.keys())

    async def test_reserve_and_release_stock_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        pid = seeded_catalog["product_id"]
        wid = seeded_catalog["warehouse_id"]

        # 1. Reserve 15 via REST
        res1 = await rest_client.post(
            "/api/v1/inventory/reserve",
            json={"product_id": pid, "warehouse_id": wid, "quantity": 15},
        )
        assert res1.status_code == 200
        assert res1.json()["reserved_qty"] == 15
        assert res1.json()["available_qty"] == 85

        # 2. Reserve 20 via FastMCP
        res2 = await mcp_client.call_tool(
            "reserve_stock",
            {"product_id": pid, "warehouse_id": wid, "quantity": 20},
        )
        assert res2.data["reserved_qty"] == 35
        assert res2.data["available_qty"] == 65

        # 3. Release 10 via REST
        rel1 = await rest_client.post(
            "/api/v1/inventory/release",
            json={"product_id": pid, "warehouse_id": wid, "quantity": 10},
        )
        assert rel1.status_code == 200
        assert rel1.json()["reserved_qty"] == 25
        assert rel1.json()["available_qty"] == 75

        # 4. Release 10 via FastMCP
        rel2 = await mcp_client.call_tool(
            "release_stock",
            {"product_id": pid, "warehouse_id": wid, "quantity": 10},
        )
        assert rel2.data["reserved_qty"] == 15
        assert rel2.data["available_qty"] == 85

    async def test_insufficient_stock_error_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        pid = seeded_catalog["product_id"]
        wid = seeded_catalog["warehouse_id"]

        # Attempt to reserve 150 (available=100) via REST -> HTTP 400 InsufficientStockError
        rest_err = await rest_client.post(
            "/api/v1/inventory/reserve",
            json={"product_id": pid, "warehouse_id": wid, "quantity": 150},
        )
        assert rest_err.status_code == 400
        assert rest_err.json()["error_code"] == "InsufficientStockError"
        assert "Insufficient" in rest_err.json()["detail"]

        # Attempt to reserve 150 via FastMCP -> ToolError [InsufficientStockError]
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "reserve_stock",
                {"product_id": pid, "warehouse_id": wid, "quantity": 150},
            )
        assert "[InsufficientStockError]" in str(exc_info.value)
        assert "Insufficient" in str(exc_info.value)

    async def test_adjust_and_allocate_stock_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        pid = seeded_catalog["product_id"]
        wid = seeded_catalog["warehouse_id"]

        # Adjust +50 via REST
        adj_rest = await rest_client.post(
            "/api/v1/inventory/adjust",
            json={
                "product_id": pid,
                "warehouse_id": wid,
                "quantity_delta": 50,
                "reason": "Restock shipment",
            },
        )
        assert adj_rest.status_code == 200
        assert adj_rest.json()["on_hand_qty"] == 150

        # Reserve 30 via MCP
        await mcp_client.call_tool(
            "reserve_stock", {"product_id": pid, "warehouse_id": wid, "quantity": 30}
        )

        # Allocate 20 via MCP
        alloc_mcp = await mcp_client.call_tool(
            "allocate_stock", {"product_id": pid, "warehouse_id": wid, "quantity": 20}
        )
        assert alloc_mcp.data["reserved_qty"] == 10
        assert alloc_mcp.data["allocated_qty"] == 20


# ------------------------------------------------------------------
# 4. Billing Subsystem Dual Interface Tests
# ------------------------------------------------------------------


class TestDualBillingInterface:
    """Verifies strict symmetry, error parity, and idempotency between REST and FastMCP for Billing."""

    async def test_invoice_creation_and_ledger_posting_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        cust = (
            await rest_client.post(
                "/api/v1/customers",
                json={"first_name": "Bill", "last_name": "User", "email": "billuser@example.com"},
            )
        ).json()
        addr = (
            await rest_client.post(
                f"/api/v1/customers/{cust['customer_id']}/addresses",
                json={
                    "street1": "123 Market St",
                    "city": "Chicago",
                    "state": "IL",
                    "postal_code": "60601",
                },
            )
        ).json()
        order = (
            await rest_client.post(
                "/api/v1/orders",
                json={
                    "customer_id": cust["customer_id"],
                    "shipping_address_id": addr["address_id"],
                    "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
                },
            )
        ).json()

        # 1. REST create invoice
        rest_inv = await rest_client.post(
            "/api/v1/billing/invoices",
            json={
                "customer_id": cust["customer_id"],
                "order_id": order["order_id"],
                "subtotal": "1000.00",
                "tax_amount": "80.00",
            },
        )
        assert rest_inv.status_code == 201
        inv1 = rest_inv.json()
        assert inv1["status"] == "ISSUED"
        assert Decimal(str(inv1["total_amount"])) == Decimal("1080.00")

        # 2. FastMCP create invoice
        mcp_inv = await mcp_client.call_tool(
            "create_invoice",
            {
                "customer_id": cust["customer_id"],
                "order_id": order["order_id"],
                "subtotal": "500.00",
                "tax_amount": "40.00",
            },
        )
        inv2 = mcp_inv.data
        assert inv2["status"] == "ISSUED"
        assert Decimal(str(inv2["total_amount"])) == Decimal("540.00")

        assert set(inv1.keys()) == set(inv2.keys())

    async def test_payment_idempotency_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        cust = (
            await rest_client.post(
                "/api/v1/customers",
                json={"first_name": "Idemp", "last_name": "Pay", "email": "idemppay@example.com"},
            )
        ).json()
        inv = (
            await rest_client.post(
                "/api/v1/billing/invoices",
                json={
                    "customer_id": cust["customer_id"],
                    "subtotal": "1000.00",
                    "tax_amount": "80.00",
                },
            )
        ).json()
        inv_id = inv["invoice_id"]

        # REST Payment with Idempotency-Key Header
        headers = {"Idempotency-Key": "REST-IDEMP-KEY-001"}
        pay_resp1 = await rest_client.post(
            "/api/v1/billing/payments",
            headers=headers,
            json={
                "invoice_id": inv_id,
                "amount": "500.00",
                "payment_method": "CREDIT_CARD",
            },
        )
        assert pay_resp1.status_code == 201
        pay_data1 = pay_resp1.json()

        # Replay identical payment via REST with same header
        pay_resp2 = await rest_client.post(
            "/api/v1/billing/payments",
            headers=headers,
            json={
                "invoice_id": inv_id,
                "amount": "500.00",
                "payment_method": "CREDIT_CARD",
            },
        )
        assert pay_resp2.status_code == 200 or pay_resp2.status_code == 201
        assert pay_resp2.json()["payment_id"] == pay_data1["payment_id"]

        # FastMCP Payment with idempotency_key parameter
        mcp_pay1 = await mcp_client.call_tool(
            "record_payment",
            {
                "invoice_id": inv_id,
                "amount": "580.00",
                "payment_method": "CREDIT_CARD",
                "idempotency_key": "MCP-IDEMP-KEY-002",
            },
        )
        mcp_data1 = mcp_pay1.data

        # Replay identical payment via FastMCP
        mcp_pay2 = await mcp_client.call_tool(
            "record_payment",
            {
                "invoice_id": inv_id,
                "amount": "580.00",
                "payment_method": "CREDIT_CARD",
                "idempotency_key": "MCP-IDEMP-KEY-002",
            },
        )
        assert mcp_pay2.data["payment_id"] == mcp_data1["payment_id"]

    async def test_duplicate_payment_error_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        cust = (
            await rest_client.post(
                "/api/v1/customers",
                json={"first_name": "Dup", "last_name": "Pay", "email": "duppay@example.com"},
            )
        ).json()
        inv = (
            await rest_client.post(
                "/api/v1/billing/invoices",
                json={
                    "customer_id": cust["customer_id"],
                    "subtotal": "500.00",
                    "tax_amount": "0.00",
                },
            )
        ).json()
        inv_id = inv["invoice_id"]

        # Fully pay invoice
        await rest_client.post(
            "/api/v1/billing/payments",
            json={"invoice_id": inv_id, "amount": "500.00", "payment_method": "CREDIT_CARD"},
        )

        # Attempt second payment via REST -> HTTP 400 DuplicatePaymentError
        dup_rest = await rest_client.post(
            "/api/v1/billing/payments",
            json={"invoice_id": inv_id, "amount": "100.00", "payment_method": "CREDIT_CARD"},
        )
        assert dup_rest.status_code == 400
        assert dup_rest.json()["error_code"] == "DuplicatePaymentError"

        # Attempt second payment via FastMCP -> ToolError [DuplicatePaymentError]
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "record_payment",
                {
                    "invoice_id": inv_id,
                    "amount": "100.00",
                    "payment_method": "CREDIT_CARD",
                },
            )
        assert "[DuplicatePaymentError]" in str(exc_info.value)

    async def test_max_refund_cap_error_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        cust = (
            await rest_client.post(
                "/api/v1/customers",
                json={"first_name": "Refund", "last_name": "Cap", "email": "refundcap@example.com"},
            )
        ).json()
        addr = (
            await rest_client.post(
                f"/api/v1/customers/{cust['customer_id']}/addresses",
                json={
                    "street1": "123 Market St",
                    "city": "Chicago",
                    "state": "IL",
                    "postal_code": "60601",
                },
            )
        ).json()
        order = (
            await rest_client.post(
                "/api/v1/orders",
                json={
                    "customer_id": cust["customer_id"],
                    "shipping_address_id": addr["address_id"],
                    "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
                },
            )
        ).json()
        inv = (
            await rest_client.post(
                "/api/v1/billing/invoices",
                json={
                    "customer_id": cust["customer_id"],
                    "order_id": order["order_id"],
                    "subtotal": "500.00",
                    "tax_amount": "0.00",
                },
            )
        ).json()
        pay = (
            await rest_client.post(
                "/api/v1/billing/payments",
                json={
                    "invoice_id": inv["invoice_id"],
                    "amount": "500.00",
                    "payment_method": "CREDIT_CARD",
                },
            )
        ).json()

        # Attempt excessive refund (600 > 500) via REST -> HTTP 400 ExcessiveRefundError
        rest_ref_err = await rest_client.post(
            "/api/v1/billing/refunds",
            json={
                "order_id": order["order_id"],
                "payment_id": pay["payment_id"],
                "amount": "600.00",
                "reason": "Excessive refund attempt",
                "approved_by": seeded_catalog["employee_id"],
            },
        )
        assert rest_ref_err.status_code == 400
        assert rest_ref_err.json()["error_code"] == "ExcessiveRefundError"

        # Attempt excessive refund via FastMCP -> ToolError [ExcessiveRefundError]
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "process_refund",
                {
                    "order_id": order["order_id"],
                    "payment_id": pay["payment_id"],
                    "amount": "600.00",
                    "reason": "Excessive refund attempt",
                    "approved_by": seeded_catalog["employee_id"],
                },
            )
        assert "[ExcessiveRefundError]" in str(exc_info.value)


# ------------------------------------------------------------------
# 5. Support Subsystem Dual Interface Tests
# ------------------------------------------------------------------


class TestDualSupportInterface:
    """Verifies strict symmetry and reactive state transitions for Support Subsystem."""

    async def test_create_and_get_ticket_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        cust = (
            await rest_client.post(
                "/api/v1/customers",
                json={"first_name": "Supp", "last_name": "User", "email": "suppuser@example.com"},
            )
        ).json()

        # REST create ticket
        rest_tck = await rest_client.post(
            "/api/v1/support/tickets",
            json={
                "customer_id": cust["customer_id"],
                "subject": "Need invoice copy",
                "category": "BILLING",
                "priority": "HIGH",
                "initial_comment": "Please send my March invoice.",
            },
        )
        assert rest_tck.status_code == 201
        tck_data = rest_tck.json()
        assert tck_data["status"] == "OPEN"
        assert tck_data["priority"] == "HIGH"

        # MCP create ticket
        mcp_tck = await mcp_client.call_tool(
            "create_ticket",
            {
                "customer_id": cust["customer_id"],
                "subject": "Delivery delay",
                "category": "SHIPPING",
                "priority": "MEDIUM",
                "initial_comment": "Package is delayed.",
            },
        )
        mcp_data = mcp_tck.data
        assert mcp_data["status"] == "OPEN"
        assert mcp_data["priority"] == "MEDIUM"

        assert set(tck_data.keys()) == set(mcp_data.keys())

    async def test_assign_and_reactive_comment_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        cust = (
            await rest_client.post(
                "/api/v1/customers",
                json={"first_name": "React", "last_name": "User", "email": "react@example.com"},
            )
        ).json()
        tck = (
            await rest_client.post(
                "/api/v1/support/tickets",
                json={
                    "customer_id": cust["customer_id"],
                    "subject": "Order tracking",
                    "category": "SHIPPING",
                },
            )
        ).json()
        tck_id = tck["ticket_id"]

        # REST assign -> auto ASSIGNED
        assign_resp = await rest_client.post(
            f"/api/v1/support/tickets/{tck_id}/assign",
            json={"employee_id": seeded_catalog["employee_id"]},
        )
        assert assign_resp.status_code == 200
        assert assign_resp.json()["status"] == "ASSIGNED"

        # Update to WAITING_ON_CUSTOMER via MCP
        await mcp_client.call_tool(
            "update_ticket_status",
            {"ticket_id": tck_id, "status": "WAITING_ON_CUSTOMER"},
        )

        # Reactive customer comment via MCP -> auto IN_PROGRESS
        mcp_comment = await mcp_client.call_tool(
            "add_comment",
            {
                "ticket_id": tck_id,
                "author_type": "CUSTOMER",
                "author_id": cust["customer_id"],
                "body": "Here is the extra info requested.",
            },
        )
        assert mcp_comment.data["comment_id"] is not None

        # Verify ticket status automatically transitioned to IN_PROGRESS
        get_tck = await rest_client.get(f"/api/v1/support/tickets/{tck_id}")
        assert get_tck.json()["status"] == "IN_PROGRESS"


# ------------------------------------------------------------------
# 6. IT Operations Subsystem Dual Interface Tests
# ------------------------------------------------------------------


class TestDualITOpsInterface:
    """Verifies strict symmetry and reactive degradation/restoration for ITOps Subsystem."""

    async def test_list_and_get_services_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        # REST list
        rest_svcs = await rest_client.get("/api/v1/it/services")
        assert rest_svcs.status_code == 200
        assert len(rest_svcs.json()) >= 1

        # MCP list
        mcp_svcs = await mcp_client.call_tool("list_services")
        assert len(mcp_svcs.data) >= 1

        # REST get
        sid = seeded_catalog["service_id"]
        rest_svc = await rest_client.get(f"/api/v1/it/services/{sid}")
        assert rest_svc.status_code == 200
        assert rest_svc.json()["service_id"] == sid

        # MCP get
        mcp_svc = await mcp_client.call_tool("get_service", {"service_id": sid})
        assert mcp_svc.data["service_id"] == sid
        assert set(rest_svc.json().keys()) == set(mcp_svc.data.keys())

    async def test_declare_incident_reactive_lifecycle_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        sid = seeded_catalog["service_id"]

        # Declare SEV1 incident via REST -> Service automatically degraded to OUTAGE
        inc_resp = await rest_client.post(
            "/api/v1/it/incidents",
            json={
                "service_id": sid,
                "severity": "SEV1",
                "summary": "Gateway response latency > 5s",
            },
        )
        assert inc_resp.status_code == 201
        inc_data = inc_resp.json()
        assert inc_data["status"] == "TRIGGERED"

        # Check service status via MCP
        svc_mcp = await mcp_client.call_tool("get_service", {"service_id": sid})
        assert svc_mcp.data["current_status"] == "OUTAGE"

        # Assign incident via FastMCP -> auto ACKNOWLEDGED
        mcp_assign = await mcp_client.call_tool(
            "assign_incident",
            {
                "incident_id": inc_data["incident_id"],
                "commander_id": seeded_catalog["employee_id"],
            },
        )
        assert mcp_assign.data["status"] == "ACKNOWLEDGED"

        # Resolve incident via REST -> Service automatically restored to OPERATIONAL
        await rest_client.patch(
            f"/api/v1/it/incidents/{inc_data['incident_id']}/status",
            json={"status": "INVESTIGATING"},
        )
        await rest_client.patch(
            f"/api/v1/it/incidents/{inc_data['incident_id']}/status",
            json={"status": "MITIGATED", "mitigation_steps": "Scaled up ECS tasks."},
        )
        resolve_resp = await rest_client.patch(
            f"/api/v1/it/incidents/{inc_data['incident_id']}/status",
            json={"status": "RESOLVED"},
        )
        assert resolve_resp.status_code == 200
        assert resolve_resp.json()["status"] == "RESOLVED"

        # Verify service status restored to OPERATIONAL via MCP
        svc_restored = await mcp_client.call_tool("get_service", {"service_id": sid})
        assert svc_restored.data["current_status"] == "OPERATIONAL"


# ------------------------------------------------------------------
# 7. Cross-Interface Interoperability & Invariant Conservation Test
# ------------------------------------------------------------------


class TestDualCrossInteroperability:
    """
    Exhaustive 10-step end-to-end operational scenario alternating between
    FastAPI REST and FastMCP at every single step, concluding with 100%
    ground-truth invariant verification via DBInspector.
    """

    async def test_complete_cross_interface_lifecycle(
        self,
        clean_db,
        seeded_catalog,
        rest_client: AsyncClient,
        mcp_client: Client,
        db_inspector: DBInspector,
    ):
        # Step 1: Create customer via REST
        c_resp = await rest_client.post(
            "/api/v1/customers",
            json={
                "first_name": "Omni",
                "last_name": "Channel",
                "email": "omni.channel@example.com",
                "tier": "PLATINUM",
            },
        )
        assert c_resp.status_code == 201
        customer_id = c_resp.json()["customer_id"]

        # Step 2: Add shipping address via FastMCP
        addr_res = await mcp_client.call_tool(
            "add_customer_address",
            {
                "customer_id": customer_id,
                "street1": "500 Dual API Ave",
                "city": "Chicago",
                "state": "IL",
                "postal_code": "60601",
                "is_default": True,
            },
        )
        address_id = addr_res.data["address_id"]

        # Step 3: Create order via REST
        order_resp = await rest_client.post(
            "/api/v1/orders",
            json={
                "customer_id": customer_id,
                "shipping_address_id": address_id,
                "items": [{"product_id": seeded_catalog["product_id"], "quantity": 5}],
            },
        )
        assert order_resp.status_code == 201
        order = order_resp.json()
        order_id = order["order_id"]
        assert order["status"] == "CREATED"

        # Step 4: Reserve inventory via FastMCP
        reserve_res = await mcp_client.call_tool(
            "reserve_stock",
            {
                "product_id": seeded_catalog["product_id"],
                "warehouse_id": seeded_catalog["warehouse_id"],
                "quantity": 5,
            },
        )
        assert reserve_res.data["reserved_qty"] == 5

        # Update order status to STOCK_RESERVED via REST
        await rest_client.patch(
            f"/api/v1/orders/{order_id}/status",
            json={"status": "STOCK_RESERVED"},
        )

        # Step 5: Create invoice via REST
        inv_resp = await rest_client.post(
            "/api/v1/billing/invoices",
            json={
                "customer_id": customer_id,
                "order_id": order_id,
                "subtotal": str(order["total_subtotal"]),
                "tax_amount": str(order["total_tax"]),
            },
        )
        assert inv_resp.status_code == 201
        invoice = inv_resp.json()
        invoice_id = invoice["invoice_id"]

        # Step 6: Record settled payment via FastMCP
        pay_res = await mcp_client.call_tool(
            "record_payment",
            {
                "invoice_id": invoice_id,
                "amount": str(invoice["total_amount"]),
                "payment_method": "CREDIT_CARD",
                "idempotency_key": f"IDEMP-CROSS-{order_id}",
            },
        )
        payment_id = pay_res.data["payment_id"]
        assert pay_res.data["status"] == "SETTLED"

        # Step 7: Transition order status to PAYMENT_PENDING -> PAID -> FULFILLMENT_QUEUED via REST
        await rest_client.patch(
            f"/api/v1/orders/{order_id}/status",
            json={"status": "PAYMENT_PENDING"},
        )
        await rest_client.patch(
            f"/api/v1/orders/{order_id}/status",
            json={"status": "PAID"},
        )
        await rest_client.patch(
            f"/api/v1/orders/{order_id}/status",
            json={"status": "FULFILLMENT_QUEUED"},
        )

        # Step 8: Allocate stock via FastMCP
        alloc_res = await mcp_client.call_tool(
            "allocate_stock",
            {
                "product_id": seeded_catalog["product_id"],
                "warehouse_id": seeded_catalog["warehouse_id"],
                "quantity": 5,
            },
        )
        assert alloc_res.data["allocated_qty"] == 5
        assert alloc_res.data["reserved_qty"] == 0

        # Step 9: Ship order via REST and fulfill shipment via FastMCP
        await rest_client.patch(
            f"/api/v1/orders/{order_id}/status",
            json={"status": "SHIPPED"},
        )
        fulfill_res = await mcp_client.call_tool(
            "fulfill_shipment",
            {
                "product_id": seeded_catalog["product_id"],
                "warehouse_id": seeded_catalog["warehouse_id"],
                "quantity": 5,
            },
        )
        assert fulfill_res.data["on_hand_qty"] == 95
        assert fulfill_res.data["allocated_qty"] == 0

        # Step 10: Process partial refund via FastMCP
        refund_res = await mcp_client.call_tool(
            "process_refund",
            {
                "order_id": order_id,
                "payment_id": payment_id,
                "amount": "500.00",
                "reason": "Promotional discount adjustment post-fulfillment",
                "approved_by": seeded_catalog["employee_id"],
            },
        )
        assert refund_res.data["status"] == "SETTLED"

        # Step 11: Assert all 7 core business invariants pass in PostgreSQL
        inv_check = await db_inspector.assert_all_invariants_pass()
        assert inv_check is None
