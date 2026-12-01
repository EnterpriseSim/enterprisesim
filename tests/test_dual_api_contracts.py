"""
Dual API Symmetry & Error Semantics stress Test Suite.
Adversarially stress-tests 1:1 symmetry, cross-interface execution chains,
error semantics parity across domain boundary violations, and ground-truth PostgreSQL 16 invariants.
"""

from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from httpx import AsyncClient

from tests.e2e.helpers.db_inspector import DBInspector

# ------------------------------------------------------------------
# Suite 1: Empirical Symmetry & Parallel Pipeline Verification
# ------------------------------------------------------------------


class TestBoundaryParallelPipelineSymmetry:
    """Parallel execution pipelines asserting model-for-model data equivalence."""

    async def test_parallel_complete_order_and_fulfillment_lifecycle(
        self,
        clean_db,
        seeded_catalog,
        rest_client: AsyncClient,
        mcp_client: Client,
        db_inspector: DBInspector,
    ):
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        # --------------------------------------------------------------------
        # Pipeline 1: 100% REST Lifecycle
        # --------------------------------------------------------------------
        # 1. Customer
        r_cust = await rest_client.post(
            "/api/v1/customers",
            json={
                "first_name": "Pipeline",
                "last_name": "REST",
                "email": "pipeline.rest@example.com",
                "phone": "+1-555-1111",
                "tier": "STANDARD",
                "status": "ACTIVE",
            },
        )
        assert r_cust.status_code == 201
        rest_cust = r_cust.json()
        rest_cid = rest_cust["customer_id"]

        # 2. Address
        r_addr = await rest_client.post(
            f"/api/v1/customers/{rest_cid}/addresses",
            json={
                "type": "SHIPPING",
                "street1": "100 Rest Ave",
                "city": "Chicago",
                "state": "IL",
                "postal_code": "60601",
                "country": "US",
                "is_default": True,
            },
        )
        assert r_addr.status_code == 201
        rest_addr_id = r_addr.json()["address_id"]

        # 3. Order (2 units)
        r_ord = await rest_client.post(
            "/api/v1/orders",
            json={
                "customer_id": rest_cid,
                "shipping_address_id": rest_addr_id,
                "items": [{"product_id": prod_id, "quantity": 2, "unit_price": "999.00"}],
                "total_discount": "50.00",
            },
        )
        assert r_ord.status_code == 201
        rest_order = r_ord.json()
        rest_oid = rest_order["order_id"]

        # 4. Inventory Reserve -> Allocate -> Fulfill
        r_res = await rest_client.post(
            "/api/v1/inventory/reserve",
            json={"product_id": prod_id, "warehouse_id": wh_id, "quantity": 2},
        )
        assert r_res.status_code == 200

        r_alloc = await rest_client.post(
            "/api/v1/inventory/allocate",
            json={"product_id": prod_id, "warehouse_id": wh_id, "quantity": 2},
        )
        assert r_alloc.status_code == 200

        r_ful = await rest_client.post(
            "/api/v1/inventory/fulfill",
            json={"product_id": prod_id, "warehouse_id": wh_id, "quantity": 2},
        )
        assert r_ful.status_code == 200

        # 5. Order status progression
        r_st1 = await rest_client.patch(
            f"/api/v1/orders/{rest_oid}/status", json={"status": "STOCK_RESERVED"}
        )
        assert r_st1.status_code == 200
        r_st2 = await rest_client.patch(
            f"/api/v1/orders/{rest_oid}/status", json={"status": "PAYMENT_PENDING"}
        )
        assert r_st2.status_code == 200

        # 6. Invoice
        r_inv = await rest_client.post(
            "/api/v1/billing/invoices",
            json={
                "customer_id": rest_cid,
                "order_id": rest_oid,
                "subtotal": "1998.00",
                "tax_amount": "155.84",
                "auto_post_ledger": True,
            },
        )
        assert r_inv.status_code == 201
        rest_inv = r_inv.json()
        rest_invid = rest_inv["invoice_id"]

        # 7. Payment
        r_pay = await rest_client.post(
            "/api/v1/billing/payments",
            headers={"Idempotency-Key": f"REST-PAY-{rest_invid}"},
            json={
                "invoice_id": rest_invid,
                "amount": rest_inv["total_amount"],
                "payment_method": "CREDIT_CARD",
                "auto_post_ledger": True,
            },
        )
        assert r_pay.status_code == 201
        rest_pay = r_pay.json()

        # Advance order to PAID -> FULFILLMENT_QUEUED -> SHIPPED -> DELIVERED
        for st in ["PAID", "FULFILLMENT_QUEUED", "SHIPPED", "DELIVERED"]:
            r_adv = await rest_client.patch(
                f"/api/v1/orders/{rest_oid}/status", json={"status": st}
            )
            assert r_adv.status_code == 200

        # --------------------------------------------------------------------
        # Pipeline 2: 100% FastMCP Lifecycle (Identical operations)
        # --------------------------------------------------------------------
        # 1. Customer
        m_cust_res = await mcp_client.call_tool(
            "create_customer",
            {
                "first_name": "Pipeline",
                "last_name": "MCP",
                "email": "pipeline.mcp@example.com",
                "phone": "+1-555-1111",
                "tier": "STANDARD",
                "status": "ACTIVE",
            },
        )
        mcp_cust = m_cust_res.data
        mcp_cid = mcp_cust["customer_id"]

        # 2. Address
        m_addr_res = await mcp_client.call_tool(
            "add_customer_address",
            {
                "customer_id": mcp_cid,
                "type": "SHIPPING",
                "street1": "100 Rest Ave",
                "city": "Chicago",
                "state": "IL",
                "postal_code": "60601",
                "country": "US",
                "is_default": True,
            },
        )
        mcp_addr_id = m_addr_res.data["address_id"]

        # 3. Order (2 units)
        m_ord_res = await mcp_client.call_tool(
            "create_order",
            {
                "customer_id": mcp_cid,
                "shipping_address_id": mcp_addr_id,
                "items": [{"product_id": prod_id, "quantity": 2, "unit_price": 999.00}],
                "total_discount": 50.00,
            },
        )
        mcp_order = m_ord_res.data
        mcp_oid = mcp_order["order_id"]

        # 4. Inventory Reserve -> Allocate -> Fulfill
        await mcp_client.call_tool(
            "reserve_stock", {"product_id": prod_id, "warehouse_id": wh_id, "quantity": 2}
        )
        await mcp_client.call_tool(
            "allocate_stock", {"product_id": prod_id, "warehouse_id": wh_id, "quantity": 2}
        )
        await mcp_client.call_tool(
            "fulfill_shipment", {"product_id": prod_id, "warehouse_id": wh_id, "quantity": 2}
        )

        # 5. Order status progression
        await mcp_client.call_tool(
            "update_order_status", {"order_id": mcp_oid, "new_status": "STOCK_RESERVED"}
        )
        await mcp_client.call_tool(
            "update_order_status", {"order_id": mcp_oid, "new_status": "PAYMENT_PENDING"}
        )

        # 6. Invoice
        m_inv_res = await mcp_client.call_tool(
            "create_invoice",
            {
                "customer_id": mcp_cid,
                "order_id": mcp_oid,
                "subtotal": 1998.00,
                "tax_amount": 155.84,
                "auto_post_ledger": True,
            },
        )
        mcp_inv = m_inv_res.data
        mcp_invid = mcp_inv["invoice_id"]

        # 7. Payment
        m_pay_res = await mcp_client.call_tool(
            "record_payment",
            {
                "invoice_id": mcp_invid,
                "amount": float(mcp_inv["total_amount"]),
                "payment_method": "CREDIT_CARD",
                "idempotency_key": f"MCP-PAY-{mcp_invid}",
                "auto_post_ledger": True,
            },
        )
        mcp_pay = m_pay_res.data

        # Advance order to PAID -> FULFILLMENT_QUEUED -> SHIPPED -> DELIVERED
        for st in ["PAID", "FULFILLMENT_QUEUED", "SHIPPED", "DELIVERED"]:
            await mcp_client.call_tool(
                "update_order_status", {"order_id": mcp_oid, "new_status": st}
            )

        # --------------------------------------------------------------------
        # Empirical Verification & Equivalence Assertions
        # --------------------------------------------------------------------
        # Keys symmetry
        assert set(rest_cust.keys()) == set(mcp_cust.keys())
        assert set(rest_order.keys()) == set(mcp_order.keys())
        assert set(rest_inv.keys()) == set(mcp_inv.keys())
        assert set(rest_pay.keys()) == set(mcp_pay.keys())

        # Payload model parity
        assert Decimal(str(rest_order["total_subtotal"])) == Decimal(
            str(mcp_order["total_subtotal"])
        )
        assert Decimal(str(rest_order["total_tax"])) == Decimal(str(mcp_order["total_tax"]))
        assert Decimal(str(rest_order["total_discount"])) == Decimal(
            str(mcp_order["total_discount"])
        )
        assert Decimal(str(rest_order["total_amount"])) == Decimal(str(mcp_order["total_amount"]))
        assert Decimal(str(rest_inv["total_amount"])) == Decimal(str(mcp_inv["total_amount"]))
        assert Decimal(str(rest_pay["amount"])) == Decimal(str(mcp_pay["amount"]))

        # Check Ground-Truth database state via raw asyncpg DBInspector
        db_rest_order = await db_inspector.get_order(rest_oid)
        db_mcp_order = await db_inspector.get_order(mcp_oid)
        assert db_rest_order["status"] == "DELIVERED"
        assert db_mcp_order["status"] == "DELIVERED"
        assert db_rest_order["total_amount"] == db_mcp_order["total_amount"]

        db_rest_inv = await db_inspector.get_invoice(rest_invid)
        db_mcp_inv = await db_inspector.get_invoice(mcp_invid)
        assert db_rest_inv["status"] == "PAID"
        assert db_mcp_inv["status"] == "PAID"
        assert db_rest_inv["paid_amount"] == db_mcp_inv["paid_amount"]

        # Ensure all 7 invariants strictly pass in PostgreSQL
        await db_inspector.assert_all_invariants_pass()


class TestBoundaryCrossInterfaceInteroperability:
    """Multi-step cross-interface execution chain alternating REST and FastMCP at every turn."""

    async def test_full_cross_interleaved_execution_pipeline(
        self,
        clean_db,
        seeded_catalog,
        rest_client: AsyncClient,
        mcp_client: Client,
        db_inspector: DBInspector,
    ):
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]
        emp_id = seeded_catalog["employee_id"]

        # Step 1 (REST): Create customer
        r_cust = await rest_client.post(
            "/api/v1/customers",
            json={
                "first_name": "Eleanor",
                "last_name": "Vance",
                "email": "eleanor.vance@hillhouse.org",
                "tier": "GOLD",
                "status": "ACTIVE",
            },
        )
        assert r_cust.status_code == 201
        cust_id = r_cust.json()["customer_id"]

        # Step 2 (FastMCP): Add shipping address
        m_addr1 = await mcp_client.call_tool(
            "add_customer_address",
            {
                "customer_id": cust_id,
                "type": "SHIPPING",
                "street1": "456 Hilltop Rd",
                "city": "Boston",
                "state": "MA",
                "postal_code": "02108",
                "country": "US",
                "is_default": True,
            },
        )
        shipping_addr_id = m_addr1.data["address_id"]

        # Step 3 (REST): Add billing address
        r_addr2 = await rest_client.post(
            f"/api/v1/customers/{cust_id}/addresses",
            json={
                "type": "BILLING",
                "street1": "789 Beacon St",
                "city": "Boston",
                "state": "MA",
                "postal_code": "02115",
                "country": "US",
                "is_default": False,
            },
        )
        assert r_addr2.status_code == 201
        assert r_addr2.json()["address_id"] > 0

        # Step 4 (FastMCP): Get addresses and assert both present
        m_addrs = await mcp_client.call_tool("get_customer_addresses", {"customer_id": cust_id})
        assert len(m_addrs.data) == 2

        # Step 5 (REST): Create subscription
        r_sub = await rest_client.post(
            f"/api/v1/customers/{cust_id}/subscriptions",
            json={
                "plan_name": "ENTERPRISE_VIP",
                "billing_interval": "MONTHLY",
                "unit_price": "999.99",
            },
        )
        assert r_sub.status_code == 201
        sub_id = r_sub.json()["subscription_id"]

        # Step 6 (FastMCP): Update subscription status PENDING -> ACTIVE then ACTIVE -> PAUSED
        m_sub_act = await mcp_client.call_tool(
            "update_subscription_status", {"subscription_id": sub_id, "status": "ACTIVE"}
        )
        assert m_sub_act.data["status"] == "ACTIVE"

        m_sub_up = await mcp_client.call_tool(
            "update_subscription_status", {"subscription_id": sub_id, "status": "PAUSED"}
        )
        assert m_sub_up.data["status"] == "PAUSED"

        # Step 7 (REST): Create order
        r_ord = await rest_client.post(
            "/api/v1/orders",
            json={
                "customer_id": cust_id,
                "shipping_address_id": shipping_addr_id,
                "items": [{"product_id": prod_id, "quantity": 1, "unit_price": "999.00"}],
                "total_discount": "0.00",
            },
        )
        assert r_ord.status_code == 201
        order_id = r_ord.json()["order_id"]

        # Step 8 (FastMCP): Reserve stock
        m_res = await mcp_client.call_tool(
            "reserve_stock", {"product_id": prod_id, "warehouse_id": wh_id, "quantity": 1}
        )
        assert m_res.data["reserved_qty"] >= 1

        # Step 9 (REST): Allocate stock
        r_alloc = await rest_client.post(
            "/api/v1/inventory/allocate",
            json={"product_id": prod_id, "warehouse_id": wh_id, "quantity": 1},
        )
        assert r_alloc.status_code == 200

        # Step 10 (FastMCP): Fulfill stock
        m_ful = await mcp_client.call_tool(
            "fulfill_shipment", {"product_id": prod_id, "warehouse_id": wh_id, "quantity": 1}
        )
        assert m_ful.data["allocated_qty"] >= 0

        # Step 11 (REST): Update order status to FULFILLMENT_QUEUED then SHIPPED
        await rest_client.patch(
            f"/api/v1/orders/{order_id}/status", json={"status": "STOCK_RESERVED"}
        )
        await rest_client.patch(
            f"/api/v1/orders/{order_id}/status", json={"status": "PAYMENT_PENDING"}
        )

        # Step 12 (FastMCP): Create invoice
        m_inv = await mcp_client.call_tool(
            "create_invoice",
            {
                "customer_id": cust_id,
                "order_id": order_id,
                "subtotal": 999.00,
                "tax_amount": 79.92,
                "auto_post_ledger": True,
            },
        )
        invoice_id = m_inv.data["invoice_id"]
        inv_total = m_inv.data["total_amount"]

        # Step 13 (REST): Record payment with idempotency key
        idemp_key = f"IDEMP-CROSS-{invoice_id}"
        r_pay = await rest_client.post(
            "/api/v1/billing/payments",
            headers={"Idempotency-Key": idemp_key},
            json={
                "invoice_id": invoice_id,
                "amount": inv_total,
                "payment_method": "CREDIT_CARD",
                "auto_post_ledger": True,
            },
        )
        assert r_pay.status_code == 201
        payment_id = r_pay.json()["payment_id"]

        # Step 14 (REST): Idempotency check via REST Header
        r_pay_dup = await rest_client.post(
            "/api/v1/billing/payments",
            headers={"Idempotency-Key": idemp_key},
            json={
                "invoice_id": invoice_id,
                "amount": inv_total,
                "payment_method": "CREDIT_CARD",
                "auto_post_ledger": True,
            },
        )
        assert r_pay_dup.status_code == 201
        assert r_pay_dup.json()["payment_id"] == payment_id

        # Update order status to PAID -> FULFILLMENT_QUEUED -> SHIPPED
        await rest_client.patch(f"/api/v1/orders/{order_id}/status", json={"status": "PAID"})
        await rest_client.patch(
            f"/api/v1/orders/{order_id}/status", json={"status": "FULFILLMENT_QUEUED"}
        )
        await rest_client.patch(f"/api/v1/orders/{order_id}/status", json={"status": "SHIPPED"})

        # Step 15 (FastMCP): Partial refund
        m_ref = await mcp_client.call_tool(
            "process_refund",
            {
                "order_id": order_id,
                "payment_id": payment_id,
                "amount": 100.00,
                "reason": "Customer satisfaction discount adjustment",
                "approved_by": emp_id,
                "auto_post_ledger": True,
            },
        )
        assert m_ref.data["status"] == "SETTLED"

        # Step 16 (REST): Check order status became PARTIALLY_REFUNDED
        r_get_ord = await rest_client.get(f"/api/v1/orders/{order_id}")
        assert r_get_ord.status_code == 200
        assert r_get_ord.json()["status"] == "PARTIALLY_REFUNDED"

        # Step 17 (FastMCP): Create support ticket
        m_tkt = await mcp_client.call_tool(
            "create_ticket",
            {
                "customer_id": cust_id,
                "subject": "Inquiry regarding tracking info",
                "category": "ORDER_INQUIRY",
                "priority": "HIGH",
                "order_id": order_id,
                "initial_comment": "Tracking number is not yet updating.",
            },
        )
        ticket_id = m_tkt.data["ticket_id"]
        assert m_tkt.data["status"] == "OPEN"

        # Step 18 (REST): Assign ticket to employee
        r_assign = await rest_client.post(
            f"/api/v1/support/tickets/{ticket_id}/assign",
            json={"employee_id": emp_id},
        )
        assert r_assign.status_code == 200
        assert r_assign.json()["status"] == "ASSIGNED"

        # Step 19 (FastMCP): Advance ticket to WAITING_ON_CUSTOMER
        await mcp_client.call_tool(
            "update_ticket_status", {"ticket_id": ticket_id, "status": "WAITING_ON_CUSTOMER"}
        )

        # Step 20 (REST): Customer responds -> reactive comment moves status back to IN_PROGRESS
        r_comm = await rest_client.post(
            f"/api/v1/support/tickets/{ticket_id}/comments",
            json={
                "body": "Thank you, package was received today!",
                "author_type": "CUSTOMER",
                "author_id": cust_id,
            },
        )
        assert r_comm.status_code == 201

        # Verify ticket reactive status via FastMCP
        m_chk_tkt = await mcp_client.call_tool("get_ticket", {"ticket_id": ticket_id})
        assert m_chk_tkt.data["status"] == "IN_PROGRESS"

        # Step 21 (REST): Declare IT Incident (SEV1)
        r_inc = await rest_client.post(
            "/api/v1/it/incidents",
            json={
                "service_id": "svc-checkout-api",
                "severity": "SEV1",
                "summary": "Elevated error rate across checkout gateway",
            },
        )
        assert r_inc.status_code == 201
        incident_id = r_inc.json()["incident_id"]

        # Verify service degraded to OUTAGE via FastMCP
        m_svc = await mcp_client.call_tool("get_service", {"service_id": "svc-checkout-api"})
        assert m_svc.data["current_status"] == "OUTAGE"

        # Step 22 (FastMCP): Assign incident commander
        m_inc_ass = await mcp_client.call_tool(
            "assign_incident", {"incident_id": incident_id, "commander_id": emp_id}
        )
        assert m_inc_ass.data["status"] == "ACKNOWLEDGED"

        # Step 23 (REST): Update incident to INVESTIGATING and then MITIGATED
        await rest_client.patch(
            f"/api/v1/it/incidents/{incident_id}/status", json={"status": "INVESTIGATING"}
        )
        await rest_client.patch(
            f"/api/v1/it/incidents/{incident_id}/status",
            json={
                "status": "MITIGATED",
                "mitigation_steps": "Rerouted traffic to backup gateway pool",
            },
        )

        # Step 24 (FastMCP): Resolve incident with root cause
        m_res_inc = await mcp_client.call_tool(
            "update_incident_status",
            {
                "incident_id": incident_id,
                "status": "RESOLVED",
                "root_cause": "Upstream TLS certificate renewal misconfiguration",
            },
        )
        assert m_res_inc.data["status"] == "RESOLVED"

        # Verify service restored to OPERATIONAL via REST
        r_svc_chk = await rest_client.get("/api/v1/it/services/svc-checkout-api")
        assert r_svc_chk.status_code == 200
        assert r_svc_chk.json()["current_status"] == "OPERATIONAL"

        # Raw SQL Database Invariants Assertion
        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# Suite 2: Error Semantics & Boundary Stress Parity
# ------------------------------------------------------------------


class TestBoundaryErrorSemanticsParity:
    """Stress tests domain boundary violations and asserts exact error semantics parity."""

    async def test_invalid_order_status_jump_error_parity(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        prod_id = seeded_catalog["product_id"]
        # Create customer and order via REST
        c_resp = await rest_client.post(
            "/api/v1/customers",
            json={"first_name": "DAG", "last_name": "Test", "email": "dag.test@example.com"},
        )
        cid = c_resp.json()["customer_id"]
        a_resp = await rest_client.post(
            f"/api/v1/customers/{cid}/addresses",
            json={
                "type": "SHIPPING",
                "street1": "1 DAG Way",
                "city": "Boston",
                "state": "MA",
                "postal_code": "02108",
            },
        )
        aid = a_resp.json()["address_id"]
        o_resp = await rest_client.post(
            "/api/v1/orders",
            json={
                "customer_id": cid,
                "shipping_address_id": aid,
                "items": [{"product_id": prod_id, "quantity": 1}],
            },
        )
        oid = o_resp.json()["order_id"]

        # Attempt illegal jump CREATED -> DELIVERED via REST (HTTP 400, InvalidStateTransitionError)
        r_err = await rest_client.patch(
            f"/api/v1/orders/{oid}/status", json={"status": "DELIVERED"}
        )
        assert r_err.status_code == 400
        assert r_err.json()["error_code"] == "InvalidStateTransitionError"
        assert "Illegal order status transition" in r_err.json()["detail"]

        # Attempt illegal jump CREATED -> DELIVERED via FastMCP (ToolError [InvalidStateTransitionError])
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "update_order_status", {"order_id": oid, "new_status": "DELIVERED"}
            )
        assert "[InvalidStateTransitionError]" in str(exc_info.value)
        assert "Illegal order status transition" in str(exc_info.value)

    async def test_insufficient_stock_error_parity(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        # Attempt to reserve 999999 units (only 100 available) via REST -> HTTP 400 InsufficientStockError
        r_err = await rest_client.post(
            "/api/v1/inventory/reserve",
            json={"product_id": prod_id, "warehouse_id": wh_id, "quantity": 999999},
        )
        assert r_err.status_code == 400
        assert r_err.json()["error_code"] == "InsufficientStockError"
        assert "Insufficient inventory" in r_err.json()["detail"]

        # Attempt to reserve 999999 units via FastMCP -> ToolError [InsufficientStockError]
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "reserve_stock",
                {"product_id": prod_id, "warehouse_id": wh_id, "quantity": 999999},
            )
        assert "[InsufficientStockError]" in str(exc_info.value)
        assert "Insufficient inventory" in str(exc_info.value)

    async def test_stock_adjustment_negative_available_parity(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        # Attempt stock adjustment of -500 (on-hand is 100) via REST -> HTTP 400 InsufficientStockError
        r_err = await rest_client.post(
            "/api/v1/inventory/adjust",
            json={
                "product_id": prod_id,
                "warehouse_id": wh_id,
                "quantity_delta": -500,
                "reason": "Shrinkage",
            },
        )
        assert r_err.status_code == 400
        assert r_err.json()["error_code"] == "InsufficientStockError"

        # Attempt stock adjustment of -500 via FastMCP -> ToolError [InsufficientStockError]
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "adjust_stock",
                {
                    "product_id": prod_id,
                    "warehouse_id": wh_id,
                    "quantity_delta": -500,
                    "reason": "Shrinkage",
                },
            )
        assert "[InsufficientStockError]" in str(exc_info.value)

    async def test_excessive_refund_error_parity(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        prod_id = seeded_catalog["product_id"]
        emp_id = seeded_catalog["employee_id"]

        # Create customer, order, invoice, payment of $100.00
        c_resp = await rest_client.post(
            "/api/v1/customers",
            json={"first_name": "Refund", "last_name": "Test", "email": "refund.test@example.com"},
        )
        cid = c_resp.json()["customer_id"]
        a_resp = await rest_client.post(
            f"/api/v1/customers/{cid}/addresses",
            json={"street1": "1 Ref St", "city": "City", "state": "IL", "postal_code": "60601"},
        )
        aid = a_resp.json()["address_id"]
        o_resp = await rest_client.post(
            "/api/v1/orders",
            json={
                "customer_id": cid,
                "shipping_address_id": aid,
                "items": [{"product_id": prod_id, "quantity": 1, "unit_price": "100.00"}],
            },
        )
        oid = o_resp.json()["order_id"]
        i_resp = await rest_client.post(
            "/api/v1/billing/invoices",
            json={"customer_id": cid, "order_id": oid, "subtotal": "100.00", "tax_amount": "0.00"},
        )
        invid = i_resp.json()["invoice_id"]
        p_resp = await rest_client.post(
            "/api/v1/billing/payments",
            json={"invoice_id": invid, "amount": "100.00", "payment_method": "CREDIT_CARD"},
        )
        payid = p_resp.json()["payment_id"]

        # Attempt refund of $500.00 (paid is $100.00) via REST -> HTTP 400 ExcessiveRefundError
        r_err = await rest_client.post(
            "/api/v1/billing/refunds",
            json={
                "order_id": oid,
                "payment_id": payid,
                "amount": "500.00",
                "reason": "Defective item",
                "approved_by": emp_id,
            },
        )
        assert r_err.status_code == 400
        assert r_err.json()["error_code"] == "ExcessiveRefundError"
        assert "exceeds net refundable total" in r_err.json()["detail"]

        # Attempt refund of $500.00 via FastMCP -> ToolError [ExcessiveRefundError]
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "process_refund",
                {
                    "order_id": oid,
                    "payment_id": payid,
                    "amount": 500.00,
                    "reason": "Defective item",
                    "approved_by": emp_id,
                },
            )
        assert "[ExcessiveRefundError]" in str(exc_info.value)
        assert "exceeds net refundable total" in str(exc_info.value)

    async def test_duplicate_payment_error_parity(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        # Create customer and invoice for $50.00
        c_resp = await rest_client.post(
            "/api/v1/customers",
            json={"first_name": "Pay", "last_name": "Test", "email": "pay.test@example.com"},
        )
        cid = c_resp.json()["customer_id"]
        i_resp = await rest_client.post(
            "/api/v1/billing/invoices",
            json={"customer_id": cid, "subtotal": "50.00", "tax_amount": "0.00"},
        )
        invid = i_resp.json()["invoice_id"]

        # Settle invoice fully
        p_resp = await rest_client.post(
            "/api/v1/billing/payments",
            json={"invoice_id": invid, "amount": "50.00", "payment_method": "CREDIT_CARD"},
        )
        assert p_resp.status_code == 201

        # Attempt duplicate payment on settled invoice without idempotency key via REST -> HTTP 400 DuplicatePaymentError
        r_err = await rest_client.post(
            "/api/v1/billing/payments",
            json={"invoice_id": invid, "amount": "10.00", "payment_method": "CREDIT_CARD"},
        )
        assert r_err.status_code == 400
        assert r_err.json()["error_code"] == "DuplicatePaymentError"
        assert "already fully paid" in r_err.json()["detail"]

        # Attempt duplicate payment via FastMCP -> ToolError [DuplicatePaymentError]
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "record_payment",
                {"invoice_id": invid, "amount": 10.00, "payment_method": "CREDIT_CARD"},
            )
        assert "[DuplicatePaymentError]" in str(exc_info.value)
        assert "already fully paid" in str(exc_info.value)

    async def test_cancel_shipped_order_error_parity(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        prod_id = seeded_catalog["product_id"]

        # Create customer and order
        c_resp = await rest_client.post(
            "/api/v1/customers",
            json={"first_name": "Cancel", "last_name": "Test", "email": "cancel.test@example.com"},
        )
        cid = c_resp.json()["customer_id"]
        a_resp = await rest_client.post(
            f"/api/v1/customers/{cid}/addresses",
            json={"street1": "1 St", "city": "City", "state": "IL", "postal_code": "60601"},
        )
        aid = a_resp.json()["address_id"]
        o_resp = await rest_client.post(
            "/api/v1/orders",
            json={
                "customer_id": cid,
                "shipping_address_id": aid,
                "items": [{"product_id": prod_id, "quantity": 1}],
            },
        )
        oid = o_resp.json()["order_id"]

        # Advance to SHIPPED
        for st in ["STOCK_RESERVED", "PAYMENT_PENDING", "PAID", "FULFILLMENT_QUEUED", "SHIPPED"]:
            await rest_client.patch(f"/api/v1/orders/{oid}/status", json={"status": st})

        # Attempt cancel order after SHIPPED via REST -> HTTP 400 BusinessRuleViolationError
        r_err = await rest_client.post(
            f"/api/v1/orders/{oid}/cancel", json={"reason": "Customer changed mind"}
        )
        assert r_err.status_code == 400
        assert r_err.json()["error_code"] == "BusinessRuleViolationError"
        assert "Cannot cancel an order that has already shipped" in r_err.json()["detail"]

        # Attempt cancel order after SHIPPED via FastMCP -> ToolError [BusinessRuleViolationError]
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "cancel_order", {"order_id": oid, "reason": "Customer changed mind"}
            )
        assert "[BusinessRuleViolationError]" in str(exc_info.value)
        assert "Cannot cancel an order that has already shipped" in str(exc_info.value)

    async def test_not_found_error_parity_across_subsystems(
        self, clean_db, rest_client: AsyncClient, mcp_client: Client
    ):
        non_existent_id = 99999999

        # Customer
        r_cust = await rest_client.get(f"/api/v1/customers/{non_existent_id}")
        assert r_cust.status_code == 404
        assert r_cust.json()["error_code"] == "NotFoundError"
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool("get_customer", {"customer_id": non_existent_id})
        assert "[NotFoundError]" in str(exc_info.value)

        # Order
        r_ord = await rest_client.get(f"/api/v1/orders/{non_existent_id}")
        assert r_ord.status_code == 404
        assert r_ord.json()["error_code"] == "NotFoundError"
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool("get_order", {"order_id": non_existent_id})
        assert "[NotFoundError]" in str(exc_info.value)

        # Invoice
        r_inv = await rest_client.get(f"/api/v1/billing/invoices/{non_existent_id}")
        assert r_inv.status_code == 404
        assert r_inv.json()["error_code"] == "NotFoundError"
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool("get_invoice", {"invoice_id": non_existent_id})
        assert "[NotFoundError]" in str(exc_info.value)

        # Ticket
        r_tkt = await rest_client.get(f"/api/v1/support/tickets/{non_existent_id}")
        assert r_tkt.status_code == 404
        assert r_tkt.json()["error_code"] == "NotFoundError"
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool("get_ticket", {"ticket_id": non_existent_id})
        assert "[NotFoundError]" in str(exc_info.value)

        # Incident
        r_inc = await rest_client.get(f"/api/v1/it/incidents/{non_existent_id}")
        assert r_inc.status_code == 404
        assert r_inc.json()["error_code"] == "NotFoundError"
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool("get_incident", {"incident_id": non_existent_id})
        assert "[NotFoundError]" in str(exc_info.value)

    async def test_sev1_incident_resolution_requires_root_cause_parity(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        emp_id = seeded_catalog["employee_id"]

        # Declare SEV1 incident
        r_inc = await rest_client.post(
            "/api/v1/it/incidents",
            json={
                "service_id": "svc-checkout-api",
                "severity": "SEV1",
                "summary": "Database connectivity loss",
            },
        )
        inc_id = r_inc.json()["incident_id"]

        # Assign and advance to MITIGATED then RESOLVED
        await rest_client.post(
            f"/api/v1/it/incidents/{inc_id}/assign", json={"commander_id": emp_id}
        )
        await rest_client.patch(
            f"/api/v1/it/incidents/{inc_id}/status", json={"status": "INVESTIGATING"}
        )
        await rest_client.patch(
            f"/api/v1/it/incidents/{inc_id}/status",
            json={"status": "MITIGATED", "mitigation_steps": "Failover completed"},
        )
        await rest_client.patch(
            f"/api/v1/it/incidents/{inc_id}/status", json={"status": "RESOLVED"}
        )

        # Attempt to POST_MORTEM_APPROVED without root_cause via REST -> HTTP 400 BusinessRuleViolationError
        r_err = await rest_client.patch(
            f"/api/v1/it/incidents/{inc_id}/status", json={"status": "POST_MORTEM_APPROVED"}
        )
        assert r_err.status_code == 400
        assert r_err.json()["error_code"] == "BusinessRuleViolationError"
        assert "requires documented root cause" in r_err.json()["detail"]

        # Attempt to POST_MORTEM_APPROVED without root_cause via FastMCP -> ToolError [BusinessRuleViolationError]
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "update_incident_status", {"incident_id": inc_id, "status": "POST_MORTEM_APPROVED"}
            )
        assert "[BusinessRuleViolationError]" in str(exc_info.value)
        assert "requires documented root cause" in str(exc_info.value)

    async def test_order_cancellation_reservation_rollback_symmetry(
        self,
        clean_db,
        seeded_catalog,
        rest_client: AsyncClient,
        mcp_client: Client,
        db_inspector: DBInspector,
    ):
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        # Pipeline A: Order created & reserved via REST, cancelled via FastMCP
        c1 = await rest_client.post(
            "/api/v1/customers",
            json={"first_name": "Rollback1", "last_name": "Test", "email": "rb1@example.com"},
        )
        cid1 = c1.json()["customer_id"]
        a1 = await rest_client.post(
            f"/api/v1/customers/{cid1}/addresses",
            json={"street1": "1 St", "city": "City", "state": "IL", "postal_code": "60601"},
        )
        aid1 = a1.json()["address_id"]
        o1 = await rest_client.post(
            "/api/v1/orders",
            json={
                "customer_id": cid1,
                "shipping_address_id": aid1,
                "items": [{"product_id": prod_id, "quantity": 10}],
            },
        )
        oid1 = o1.json()["order_id"]

        # Reserve 10 via REST
        await rest_client.post(
            "/api/v1/inventory/reserve",
            json={"product_id": prod_id, "warehouse_id": wh_id, "quantity": 10},
        )
        await rest_client.patch(f"/api/v1/orders/{oid1}/status", json={"status": "STOCK_RESERVED"})

        inv_before = await db_inspector.get_inventory(wh_id, prod_id)
        assert inv_before["reserved_qty"] == 10

        # Cancel order via FastMCP
        m_can = await mcp_client.call_tool(
            "cancel_order", {"order_id": oid1, "reason": "Customer cancellation"}
        )
        assert m_can.data["status"] == "CANCELLED"

        # Verify reserved_qty is rolled back to 0
        inv_after = await db_inspector.get_inventory(wh_id, prod_id)
        assert inv_after["reserved_qty"] == 0

        # Pipeline B: Order created & reserved via FastMCP, cancelled via REST
        c2 = await mcp_client.call_tool(
            "create_customer",
            {"first_name": "Rollback2", "last_name": "Test", "email": "rb2@example.com"},
        )
        cid2 = c2.data["customer_id"]
        a2 = await mcp_client.call_tool(
            "add_customer_address",
            {
                "customer_id": cid2,
                "street1": "2 St",
                "city": "City",
                "state": "IL",
                "postal_code": "60601",
            },
        )
        aid2 = a2.data["address_id"]
        o2 = await mcp_client.call_tool(
            "create_order",
            {
                "customer_id": cid2,
                "shipping_address_id": aid2,
                "items": [{"product_id": prod_id, "quantity": 15}],
            },
        )
        oid2 = o2.data["order_id"]

        # Reserve 15 via FastMCP
        await mcp_client.call_tool(
            "reserve_stock", {"product_id": prod_id, "warehouse_id": wh_id, "quantity": 15}
        )
        await mcp_client.call_tool(
            "update_order_status", {"order_id": oid2, "new_status": "STOCK_RESERVED"}
        )

        inv_b2 = await db_inspector.get_inventory(wh_id, prod_id)
        assert inv_b2["reserved_qty"] == 15

        # Cancel order via REST
        r_can2 = await rest_client.post(
            f"/api/v1/orders/{oid2}/cancel", json={"reason": "REST cancellation"}
        )
        assert r_can2.status_code == 200
        assert r_can2.json()["status"] == "CANCELLED"

        # Verify reserved_qty is rolled back to 0
        inv_a2 = await db_inspector.get_inventory(wh_id, prod_id)
        assert inv_a2["reserved_qty"] == 0

    async def test_churned_customer_terminal_state_symmetry(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        # Create customer
        c_resp = await rest_client.post(
            "/api/v1/customers",
            json={"first_name": "Churn", "last_name": "Test", "email": "churn@example.com"},
        )
        cid = c_resp.json()["customer_id"]

        # Transition customer to CHURNED via REST
        await rest_client.patch(f"/api/v1/customers/{cid}/status", json={"status": "CHURNED"})

        # Attempt to reactivate to ACTIVE via REST -> HTTP 400 InvalidStateTransitionError
        r_err = await rest_client.patch(
            f"/api/v1/customers/{cid}/status", json={"status": "ACTIVE"}
        )
        assert r_err.status_code == 400
        assert r_err.json()["error_code"] == "InvalidStateTransitionError"
        assert "Cannot reactivate a churned customer" in r_err.json()["detail"]

        # Attempt to reactivate to ACTIVE via FastMCP -> ToolError [InvalidStateTransitionError]
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "update_customer_status", {"customer_id": cid, "status": "ACTIVE"}
            )
        assert "[InvalidStateTransitionError]" in str(exc_info.value)
        assert "Cannot reactivate a churned customer" in str(exc_info.value)

    async def test_idempotency_key_payload_conflict_parity(
        self, clean_db, seeded_catalog, rest_client: AsyncClient, mcp_client: Client
    ):
        # Create customer and invoice for $100.00
        c_resp = await rest_client.post(
            "/api/v1/customers",
            json={"first_name": "Idemp", "last_name": "Conflict", "email": "idemp@example.com"},
        )
        cid = c_resp.json()["customer_id"]
        i_resp = await rest_client.post(
            "/api/v1/billing/invoices",
            json={"customer_id": cid, "subtotal": "100.00", "tax_amount": "0.00"},
        )
        invid = i_resp.json()["invoice_id"]

        # First payment: $50.00 with key KEY-123
        p1 = await rest_client.post(
            "/api/v1/billing/payments",
            headers={"Idempotency-Key": "KEY-123"},
            json={"invoice_id": invid, "amount": "50.00", "payment_method": "CREDIT_CARD"},
        )
        assert p1.status_code == 201

        # Re-use KEY-123 with different amount ($25.00) via REST -> HTTP 409 ConflictError
        r_err = await rest_client.post(
            "/api/v1/billing/payments",
            headers={"Idempotency-Key": "KEY-123"},
            json={"invoice_id": invid, "amount": "25.00", "payment_method": "CREDIT_CARD"},
        )
        assert r_err.status_code == 409
        assert r_err.json()["error_code"] == "ConflictError"
        assert "reused with mismatched parameters" in r_err.json()["detail"]

        # Re-use KEY-123 with different amount via FastMCP -> ToolError [ConflictError]
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "record_payment",
                {
                    "invoice_id": invid,
                    "amount": 25.00,
                    "idempotency_key": "KEY-123",
                },
            )
        assert "[ConflictError]" in str(exc_info.value)
        assert "reused with mismatched parameters" in str(exc_info.value)

    async def test_support_ticket_empty_comment_validation_parity(
        self, clean_db, rest_client: AsyncClient, mcp_client: Client
    ):
        c_resp = await rest_client.post(
            "/api/v1/customers",
            json={"first_name": "Ticket", "last_name": "Val", "email": "ticketval@example.com"},
        )
        cid = c_resp.json()["customer_id"]
        t_resp = await rest_client.post(
            "/api/v1/support/tickets",
            json={"customer_id": cid, "subject": "Test", "category": "BILLING"},
        )
        tid = t_resp.json()["ticket_id"]

        # Attempt empty comment body via REST -> HTTP 422 or 400
        r_err = await rest_client.post(
            f"/api/v1/support/tickets/{tid}/comments",
            json={"body": "   ", "author_type": "AGENT"},
        )
        assert r_err.status_code in (400, 422)

        # Attempt empty comment body via FastMCP -> ToolError
        with pytest.raises(ToolError):
            await mcp_client.call_tool("add_ticket_comment", {"ticket_id": tid, "body": "   "})


# ------------------------------------------------------------------
# Suite 3: Invariant Persistence & Direct SQL Inspection
# ------------------------------------------------------------------


class TestBoundaryInvariantPersistence:
    """Verifies that all mutations adhere strictly to PostgreSQL 16 invariants."""

    async def test_ledger_balance_conservation_post_mutations(
        self,
        clean_db,
        seeded_catalog,
        rest_client: AsyncClient,
        mcp_client: Client,
        db_inspector: DBInspector,
    ):
        # Issue multiple invoices and payments via both interfaces
        c_resp = await rest_client.post(
            "/api/v1/customers",
            json={"first_name": "Ledger", "last_name": "Check", "email": "ledger@example.com"},
        )
        cid = c_resp.json()["customer_id"]

        # Invoice 1 via REST
        inv1_resp = await rest_client.post(
            "/api/v1/billing/invoices",
            json={
                "customer_id": cid,
                "subtotal": "500.00",
                "tax_amount": "40.00",
                "auto_post_ledger": True,
            },
        )
        inv1_id = inv1_resp.json()["invoice_id"]

        # Payment 1 via FastMCP
        await mcp_client.call_tool(
            "record_payment",
            {"invoice_id": inv1_id, "amount": 540.00, "auto_post_ledger": True},
        )

        # Invoice 2 via FastMCP
        inv2_mcp = await mcp_client.call_tool(
            "create_invoice",
            {
                "customer_id": cid,
                "subtotal": 1250.00,
                "tax_amount": 100.00,
                "auto_post_ledger": True,
            },
        )
        inv2_id = inv2_mcp.data["invoice_id"]

        # Payment 2 via REST
        await rest_client.post(
            "/api/v1/billing/payments",
            json={"invoice_id": inv2_id, "amount": "1350.00", "auto_post_ledger": True},
        )

        # Inspect raw ledger table via asyncpg
        ledger_imbalance = await db_inspector.check_inv_fin_003_ledger_balance()
        assert len(ledger_imbalance) == 0, f"Unbalanced ledger transactions: {ledger_imbalance}"

        # Assert all invariants pass
        await db_inspector.assert_all_invariants_pass()

    async def test_concurrent_inventory_reservations_race_condition(
        self,
        clean_db,
        seeded_catalog,
        rest_client: AsyncClient,
        mcp_client: Client,
        db_inspector: DBInspector,
    ):
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        # Initial available: 100
        inv_init = await db_inspector.get_inventory(wh_id, prod_id)
        assert inv_init["available_qty"] == 100

        # Run concurrent reservations of 60 units each (60 + 60 = 120 > 100)
        async def call_rest():
            return await rest_client.post(
                "/api/v1/inventory/reserve",
                json={"product_id": prod_id, "warehouse_id": wh_id, "quantity": 60},
            )

        async def call_mcp():
            return await mcp_client.call_tool(
                "reserve_stock",
                {"product_id": prod_id, "warehouse_id": wh_id, "quantity": 60},
            )

        res_rest, res_mcp = await asyncio.gather(
            call_rest(),
            call_mcp(),
            return_exceptions=True,
        )

        # Exactly one must succeed and one must fail
        rest_succeeded = not isinstance(res_rest, Exception) and res_rest.status_code == 200
        mcp_succeeded = not isinstance(res_mcp, Exception) and hasattr(res_mcp, "data")

        assert (rest_succeeded and not mcp_succeeded) or (mcp_succeeded and not rest_succeeded), (
            f"Expected exactly one reservation to succeed. REST: {res_rest}, MCP: {res_mcp}"
        )

        if rest_succeeded:
            assert isinstance(res_mcp, ToolError)
            assert "[InsufficientStockError]" in str(res_mcp)
        else:
            assert res_rest.status_code == 400
            assert res_rest.json()["error_code"] == "InsufficientStockError"

        # Check ground-truth PostgreSQL state
        inv_final = await db_inspector.get_inventory(wh_id, prod_id)
        assert inv_final["reserved_qty"] == 60
        assert inv_final["available_qty"] == 40
        assert inv_final["on_hand_qty"] == 100

        # Assert no invariant violations
        await db_inspector.assert_all_invariants_pass()
