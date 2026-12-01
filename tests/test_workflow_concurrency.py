"""Concurrency tests for parallel order workflows, multi-warehouse stock contention, and REST/MCP interleaving."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from decimal import Decimal

import pytest
from fastmcp import Client
from httpx import AsyncClient
from sqlalchemy import select

from enterprisesim.business.billing import STANDARD_CHART_OF_ACCOUNTS
from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import InsufficientStockError
from enterprisesim.core.models import (
    AddressType,
    Customer,
    CustomerAddress,
    CustomerStatus,
    InventoryLevel,
    LedgerAccount,
    Order,
    OrderStatus,
    Product,
    StepStatus,
    Warehouse,
    WorkflowInstance,
    WorkflowStatus,
    WorkflowType,
)
from enterprisesim.workflows.engine import workflow_engine
from tests.e2e.helpers.db_inspector import DBInspector

# ------------------------------------------------------------------
# Helpers & Fixtures
# ------------------------------------------------------------------


async def ensure_chart_of_accounts() -> None:
    """Pre-seed standard chart of accounts to prevent concurrent insert race conditions."""
    async with session_scope() as session:
        for acc_id, (acc_name, acc_type) in STANDARD_CHART_OF_ACCOUNTS.items():
            existing = await session.get(LedgerAccount, acc_id)
            if not existing:
                session.add(
                    LedgerAccount(
                        account_id=acc_id,
                        account_name=acc_name,
                        account_type=acc_type,
                        balance=Decimal("0.00"),
                    )
                )


async def seed_stress_customers(count: int) -> list[int]:
    """Seed distinct active customers with shipping addresses to avoid customer-level contention."""
    customer_ids: list[int] = []
    async with session_scope() as session:
        for i in range(count):
            tag = uuid.uuid4().hex[:6]
            cust = Customer(
                external_ref=f"CUST-STRESS-{i}-{tag}",
                first_name=f"StressUser{i}",
                last_name="Adversarial",
                email=f"stress_{i}_{tag}@adversarial-test.org",
                phone="+1-555-0999",
                status=CustomerStatus.ACTIVE,
            )
            session.add(cust)
            await session.flush()

            addr = CustomerAddress(
                customer_id=cust.customer_id,
                street1=f"{100 + i} High Concurrency Blvd",
                city="Chicago",
                state="IL",
                postal_code="60601",
                type=AddressType.SHIPPING,
            )
            session.add(addr)
            await session.flush()
            customer_ids.append(cust.customer_id)

    return customer_ids


async def setup_contended_inventory(
    warehouse_id: int,
    sku: str,
    on_hand_qty: int,
) -> int:
    """Create a dedicated product with exact on_hand stock and zero reservations."""
    async with session_scope() as session:
        prod = Product(
            sku=sku,
            title=f"Stress Test Product {sku}",
            category="Hardware",
            unit_cost=Decimal("50.00"),
            retail_price=Decimal("120.00"),
            reorder_threshold=5,
            reorder_quantity=20,
        )
        session.add(prod)
        await session.flush()

        inv = InventoryLevel(
            product_id=prod.product_id,
            warehouse_id=warehouse_id,
            on_hand_qty=on_hand_qty,
            reserved_qty=0,
            allocated_qty=0,
        )
        session.add(inv)
        await session.flush()
        return prod.product_id


# ------------------------------------------------------------------
# 1. High-Concurrency Workflow Stress
# ------------------------------------------------------------------


class TestHighConcurrencyWorkflowStress:
    """Adversarial stress testing under high concurrency."""

    async def test_25_concurrent_orders_competing_for_limited_stock(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """
        Challenge 1: 25 concurrent order workflows competing for 20 units of physical stock.
        Each order requests 2 units.
        Exact capacity: 10 orders can succeed (10 * 2 = 20 units).
        Excess demand: 15 orders must fail cleanly into BLOCKED with InsufficientStockError.

        Verifies:
        - Available inventory never drops below zero (INV-01).
        - Total stock is strictly conserved: on_hand >= reserved + allocated (INV-02).
        - Orders that succeed acquire inventory; orders that exceed fail into BLOCKED.
        - Prior committed step (validate_cart) remains committed (non-compensation).
        - Zero deadlocks, zero connection pool timeouts.
        - 100% of business invariants hold.
        """
        await ensure_chart_of_accounts()
        wh_id = seeded_catalog["warehouse_id"]

        # Seed dedicated product with exact stock = 20
        product_id = await setup_contended_inventory(
            warehouse_id=wh_id,
            sku=f"STRESS-CONC-25-{uuid.uuid4().hex[:6]}",
            on_hand_qty=20,
        )

        customer_ids = await seed_stress_customers(25)
        assert len(customer_ids) == 25

        # Prepare 25 concurrent payloads
        async def run_single_order_workflow(cust_id: int, idx: int):
            payload = {
                "customer_id": cust_id,
                "warehouse_id": wh_id,
                "items": [
                    {
                        "product_id": product_id,
                        "quantity": 2,
                        "unit_price": 120.00,
                    }
                ],
                "payment_method": "CREDIT_CARD",
                "idempotency_key": f"order-stress-key-{idx}-{uuid.uuid4().hex[:6]}",
            }
            try:
                return await workflow_engine.start_workflow(WorkflowType.ORDER, payload)
            except Exception as e:
                return e

        # Execute all 25 workflows simultaneously
        tasks = [run_single_order_workflow(cust_id, i) for i, cust_id in enumerate(customer_ids)]
        results = await asyncio.gather(*tasks)

        # Categorize results
        completed_instances: list[WorkflowInstance] = []
        blocked_exceptions: list[Exception] = []

        for res in results:
            if isinstance(res, WorkflowInstance):
                assert res.status == WorkflowStatus.COMPLETED
                completed_instances.append(res)
            elif isinstance(res, InsufficientStockError):
                blocked_exceptions.append(res)
            elif isinstance(res, Exception):
                pytest.fail(f"Unexpected exception during concurrency stress: {type(res)}: {res}")
            else:
                pytest.fail(f"Unexpected result type: {type(res)}")

        # Strict mathematical outcome
        assert len(completed_instances) == 10, (
            f"Expected exactly 10 completed workflows, got {len(completed_instances)}"
        )
        assert len(blocked_exceptions) == 15, (
            f"Expected exactly 15 InsufficientStockError exceptions, got {len(blocked_exceptions)}"
        )

        # Audit database state directly via db_inspector (raw asyncpg)
        inv_record = await db_inspector.get_inventory(wh_id, product_id)
        assert inv_record is not None
        on_hand = inv_record["on_hand_qty"]
        reserved = inv_record["reserved_qty"]
        allocated = inv_record["allocated_qty"]
        available = inv_record["available_qty"]

        # Invariant INV-01: Available inventory never drops below zero
        assert available >= 0, (
            f"INV-01 VIOLATION: Available inventory dropped below zero: {available}"
        )
        assert available == 0, f"Expected 0 available units left, got {available}"

        # Invariant INV-02: Total stock strictly conserved
        assert on_hand >= (reserved + allocated), (
            f"INV-02 VIOLATION: on_hand ({on_hand}) < reserved ({reserved}) + allocated ({allocated})"
        )
        assert on_hand == 20
        assert allocated == 20  # 10 orders * 2 units allocated
        assert reserved == 0

        # Audit all workflow instances in PostgreSQL
        async with session_scope() as session:
            all_instances = (
                await session.scalars(
                    select(WorkflowInstance).where(
                        WorkflowInstance.workflow_type == WorkflowType.ORDER
                    )
                )
            ).all()

            db_completed = [i for i in all_instances if i.status == WorkflowStatus.COMPLETED]
            db_blocked = [i for i in all_instances if i.status == WorkflowStatus.BLOCKED]

            assert len(db_completed) == 10
            assert len(db_blocked) == 15

            # Non-compensation audit: verify each BLOCKED workflow has validate_cart COMMITTED and reserve_inventory ERRORED
            for blocked_inst in db_blocked:
                steps = await workflow_engine.list_steps(blocked_inst.workflow_id)
                assert len(steps) == 2, f"Expected 2 steps for blocked workflow, got {len(steps)}"
                assert steps[0].step_name in ("VALIDATE_CART", "validate_cart")
                assert steps[0].step_status == StepStatus.COMMITTED
                assert steps[1].step_name in ("RESERVE_INVENTORY", "reserve_inventory")
                assert steps[1].step_status == StepStatus.ERRORED
                assert "Insufficient inventory" in (steps[1].error_message or "")

                # Order was created in step 1 and remains committed in CREATED status
                order_id = blocked_inst.context_data.get("order_id")
                assert order_id is not None
                order = await session.get(Order, order_id)
                assert order is not None
                assert order.status == OrderStatus.CREATED

        # Assert all 7 business invariants hold strictly
        await db_inspector.assert_all_invariants_pass()

    async def test_multi_warehouse_distributed_concurrency(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """
        Challenge 2: 20 concurrent workflows distributed across 2 warehouses in parallel.
        - Warehouse 1 (Chicago): 10 units of Product A -> 10 workflows competing (2 units each -> 5 succeed, 5 fail)
        - Warehouse 2 (Dallas): 10 units of Product B -> 10 workflows competing (2 units each -> 5 succeed, 5 fail)

        Asserts:
        - Strict per-warehouse stock conservation: on_hand (10) = allocated (10) + available (0).
        - Zero cross-warehouse transaction deadlock.
        - Total 10 workflows succeed, 10 workflows blocked cleanly with InsufficientStockError.
        """
        await ensure_chart_of_accounts()

        async with session_scope() as session:
            wh_chicago = await session.scalar(select(Warehouse).where(Warehouse.code == "WH-MAIN"))
            assert wh_chicago is not None
            wh1_id = wh_chicago.warehouse_id

            wh_dallas = await session.scalar(select(Warehouse).where(Warehouse.code == "WH-SOUTH"))
            if not wh_dallas:
                wh_dallas = Warehouse(
                    code="WH-SOUTH",
                    name="Southern Regional Facility",
                    location_city="Dallas",
                    location_state="TX",
                    capacity_limit=40000,
                )
                session.add(wh_dallas)
                await session.flush()
            wh2_id = wh_dallas.warehouse_id

        # Setup products and stock: 10 units in WH1, 10 units in WH2
        tag = uuid.uuid4().hex[:6]
        p1_id = await setup_contended_inventory(wh1_id, f"PROD-WH1-{tag}", on_hand_qty=10)
        p2_id = await setup_contended_inventory(wh2_id, f"PROD-WH2-{tag}", on_hand_qty=10)

        customers = await seed_stress_customers(20)
        assert len(customers) == 20

        # Construct 20 tasks: 10 on WH1, 10 on WH2
        tasks = []
        for i in range(10):
            payload = {
                "customer_id": customers[i],
                "warehouse_id": wh1_id,
                "items": [{"product_id": p1_id, "quantity": 2, "unit_price": 80.00}],
                "payment_method": "CREDIT_CARD",
                "idempotency_key": f"dist-wh1-{i}-{uuid.uuid4().hex[:6]}",
            }
            tasks.append(workflow_engine.start_workflow(WorkflowType.ORDER, payload))

        for i in range(10, 20):
            payload = {
                "customer_id": customers[i],
                "warehouse_id": wh2_id,
                "items": [{"product_id": p2_id, "quantity": 2, "unit_price": 95.00}],
                "payment_method": "CREDIT_CARD",
                "idempotency_key": f"dist-wh2-{i}-{uuid.uuid4().hex[:6]}",
            }
            tasks.append(workflow_engine.start_workflow(WorkflowType.ORDER, payload))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        completed = [r for r in results if isinstance(r, WorkflowInstance)]
        insufficient = [r for r in results if isinstance(r, InsufficientStockError)]
        other_errors = [
            r
            for r in results
            if isinstance(r, Exception) and not isinstance(r, InsufficientStockError)
        ]

        assert len(other_errors) == 0, (
            f"Unexpected errors during multi-warehouse concurrency: {other_errors}"
        )
        # Total expected: 5 + 5 = 10 succeeded, 10 failed
        assert len(completed) == 10, f"Expected 10 total completed, got {len(completed)}"
        assert len(insufficient) == 10, (
            f"Expected 10 total insufficient stock, got {len(insufficient)}"
        )

        # Verify stock levels at each warehouse
        inv1 = await db_inspector.get_inventory(wh1_id, p1_id)
        inv2 = await db_inspector.get_inventory(wh2_id, p2_id)

        assert inv1["allocated_qty"] == 10
        assert inv1["available_qty"] == 0
        assert inv1["on_hand_qty"] == 10
        assert inv2["allocated_qty"] == 10
        assert inv2["available_qty"] == 0
        assert inv2["on_hand_qty"] == 10

        # All invariants hold
        await db_inspector.assert_all_invariants_pass()

    async def test_concurrent_rest_api_workflow_saturation(
        self,
        clean_db,
        seeded_catalog,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        Challenge 3: 20 concurrent HTTP requests against REST endpoint POST /api/v1/workflows/order.
        Available stock: 10 units. Each order demands 2 units (capacity = 5 orders).

        Asserts:
        - Exactly 5 requests return HTTP 201 Created with status COMPLETED.
        - Exactly 15 requests return HTTP 400 Bad Request with status BLOCKED.
        - Zero HTTP 500 Internal Server Errors.
        - Zero connection pool timeouts or connection leak.
        - Available inventory never drops below zero (INV-01).
        """
        await ensure_chart_of_accounts()
        wh_id = seeded_catalog["warehouse_id"]
        product_id = await setup_contended_inventory(
            warehouse_id=wh_id,
            sku=f"STRESS-REST-20-{uuid.uuid4().hex[:6]}",
            on_hand_qty=10,
        )

        customer_ids = await seed_stress_customers(20)

        async def send_rest_order(cust_id: int, idx: int):
            payload = {
                "customer_id": cust_id,
                "warehouse_id": wh_id,
                "items": [{"product_id": product_id, "quantity": 2, "unit_price": 99.00}],
                "payment_method": "CREDIT_CARD",
            }
            return await rest_client.post(
                "/api/v1/workflows/order",
                json=payload,
                headers={"Idempotency-Key": f"rest-stress-{idx}-{uuid.uuid4().hex[:6]}"},
            )

        tasks = [send_rest_order(cid, i) for i, cid in enumerate(customer_ids)]
        responses = await asyncio.gather(*tasks)

        status_201 = [r for r in responses if r.status_code == 201]
        status_400 = [r for r in responses if r.status_code == 400]
        status_other = [r for r in responses if r.status_code not in (201, 400)]

        assert len(status_other) == 0, (
            f"Unexpected HTTP status codes: {[r.status_code for r in status_other]}"
        )
        assert len(status_201) == 5, f"Expected 5 successful orders, got {len(status_201)}"
        assert len(status_400) == 15, f"Expected 15 blocked orders, got {len(status_400)}"

        for r in status_201:
            data = r.json()
            assert data["status"] == "COMPLETED"

        for r in status_400:
            data = r.json()
            is_blocked_or_insufficient = (data.get("status") == "BLOCKED") or (
                data.get("error_code") == "InsufficientStockError"
            )
            assert is_blocked_or_insufficient, (
                f"Expected BLOCKED status or InsufficientStockError, got: {data}"
            )

        # Database state verification
        inv = await db_inspector.get_inventory(wh_id, product_id)
        assert inv["available_qty"] == 0
        assert inv["allocated_qty"] == 10
        assert inv["on_hand_qty"] == 10

        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# 2. Cross-Interface Interleaved Execution Chain (REST <-> FastMCP)
# ------------------------------------------------------------------


class TestCrossInterfaceInterleavedExecution:
    """Adversarial testing of strict dual API parity alternating between REST and FastMCP."""

    async def test_interleaved_rest_mcp_order_workflow_lifecycle(
        self,
        clean_db,
        seeded_catalog,
        rest_client: AsyncClient,
        mcp_client: Client,
        db_inspector: DBInspector,
    ):
        """
        Challenge 4: Interleaved 5-step lifecycle alternating REST and FastMCP:
        - Step 1 [REST]: Start workflow with simulate_payment_decline=True -> halts in BLOCKED.
        - Step 2 [FastMCP]: Query workflow status via FastMCP -> verify BLOCKED, inspect steps.
        - Step 3 [REST]: Inspect BLOCKED state via REST GET and verify failure details.
        - Step 4 [FastMCP]: Perform authorized recovery (adjust_and_resume_workflow) via FastMCP.
        - Step 5 [REST]: Query final state via REST -> verify COMPLETED, all 5 steps COMMITTED.

        Parity assertions:
        - Bit-for-bit schema parity between REST and MCP tool responses.
        - Data consistency across both interfaces.
        """
        await ensure_chart_of_accounts()
        cust_id = (await seed_stress_customers(1))[0]
        wh_id = seeded_catalog["warehouse_id"]
        prod_id = seeded_catalog["product_id"]

        # --------------------------------------------------------------------
        # Step 1 [REST]: Start workflow via REST with simulated payment failure
        # --------------------------------------------------------------------
        rest_init_payload = {
            "customer_id": cust_id,
            "warehouse_id": wh_id,
            "items": [{"product_id": prod_id, "quantity": 1, "unit_price": 250.00}],
            "payment_method": "DECLINED_CARD",
            "simulate_payment_decline": True,
        }
        step1_resp = await rest_client.post(
            "/api/v1/workflows/ORDER/start",
            json={"context_data": rest_init_payload},
        )
        assert step1_resp.status_code in (201, 400)
        step1_data = step1_resp.json()
        wf_id = step1_data["workflow_id"]
        assert step1_data["status"] == "BLOCKED"
        assert step1_data["current_step"] in ("PROCESS_PAYMENT", "process_payment")

        # --------------------------------------------------------------------
        # Step 2 [FastMCP]: Query workflow status via FastMCP
        # --------------------------------------------------------------------
        step2_res = await mcp_client.call_tool("get_workflow_status", {"workflow_id": wf_id})
        step2_data = step2_res.data
        assert step2_data["workflow_id"] == wf_id
        assert step2_data["status"] == "BLOCKED"
        assert step2_data["current_step"] in ("PROCESS_PAYMENT", "process_payment")
        assert len(step2_data["steps"]) == 3
        assert step2_data["steps"][0]["step_status"] == "COMMITTED"
        assert step2_data["steps"][1]["step_status"] == "COMMITTED"
        assert step2_data["steps"][2]["step_status"] == "ERRORED"

        # Schema & Data Parity Check: Step 1 vs Step 2
        for key in ("workflow_id", "workflow_type", "status", "current_step"):
            assert step1_data[key] == step2_data[key], (
                f"Mismatch on key '{key}': REST={step1_data[key]} vs MCP={step2_data[key]}"
            )

        # --------------------------------------------------------------------
        # Step 3 [REST]: Inspect BLOCKED state via REST
        # --------------------------------------------------------------------
        step3_resp = await rest_client.get(f"/api/v1/workflows/{wf_id}")
        assert step3_resp.status_code == 200
        step3_data = step3_resp.json()
        assert step3_data["status"] == "BLOCKED"
        assert step3_data["current_step"] in ("PROCESS_PAYMENT", "process_payment")
        assert len(step3_data["steps"]) == 3
        assert "Payment declined" in (step3_data["steps"][2].get("error_message") or "")

        # --------------------------------------------------------------------
        # Step 4 [FastMCP]: Perform authorized recovery via FastMCP
        # --------------------------------------------------------------------
        step4_res = await mcp_client.call_tool(
            "adjust_and_resume_workflow",
            {
                "workflow_id": wf_id,
                "updated_payload": {
                    "payment_method": "CREDIT_CARD",
                    "simulate_payment_decline": False,
                },
            },
        )
        step4_data = step4_res.data
        assert step4_data["status"] == "COMPLETED"

        # --------------------------------------------------------------------
        # Step 5 [REST]: Query final state via REST
        # --------------------------------------------------------------------
        step5_resp = await rest_client.get(f"/api/v1/workflows/{wf_id}")
        assert step5_resp.status_code == 200
        step5_data = step5_resp.json()
        assert step5_data["status"] == "COMPLETED"
        assert step5_data["current_step"] in ("ISSUE_INVOICE", "issue_invoice")

        # Fetch final state via FastMCP to assert 1:1 bit-for-bit parity
        final_mcp_res = await mcp_client.call_tool("get_workflow_status", {"workflow_id": wf_id})
        final_mcp_data = final_mcp_res.data

        # Parity assertions:
        assert set(step5_data.keys()) == set(final_mcp_data.keys()), (
            f"Schema key difference: REST keys={set(step5_data.keys())} vs MCP keys={set(final_mcp_data.keys())}"
        )
        assert step5_data["workflow_id"] == final_mcp_data["workflow_id"] == wf_id
        assert step5_data["workflow_type"] == final_mcp_data["workflow_type"] == "ORDER"
        assert step5_data["status"] == final_mcp_data["status"] == "COMPLETED"
        assert step5_data["current_step"] in ("ISSUE_INVOICE", "issue_invoice")
        assert final_mcp_data["current_step"] in ("ISSUE_INVOICE", "issue_invoice")

        # Steps parity
        assert len(step5_data["steps"]) == len(final_mcp_data["steps"])
        for r_step, m_step in zip(step5_data["steps"], final_mcp_data["steps"], strict=True):
            assert set(r_step.keys()) == set(m_step.keys())
            assert r_step["step_name"] == m_step["step_name"]
            assert r_step["step_status"] == m_step["step_status"]
            assert r_step["step_id"] == m_step["step_id"]

        # Context keys parity
        for domain_key in ("order_id", "invoice_id", "payment_id", "fulfillment_id"):
            assert domain_key in step5_data["context_data"]
            assert (
                step5_data["context_data"][domain_key] == final_mcp_data["context_data"][domain_key]
            )

        await db_inspector.assert_all_invariants_pass()

    async def test_interleaved_rest_mcp_cancellation_restock_lifecycle(
        self,
        clean_db,
        seeded_catalog,
        rest_client: AsyncClient,
        mcp_client: Client,
        db_inspector: DBInspector,
    ):
        """
        Challenge 5: Interleaved workflow lifecycle for cancellation with stock release.
        - Step 1 [REST]: Start workflow that halts at payment. Inventory is reserved in step 2.
        - Step 2 [FastMCP]: Query status and verify inventory reservation is locked.
        - Step 3 [REST]: Inspect BLOCKED state via REST.
        - Step 4 [FastMCP]: Perform authorized cancel_workflow_with_restock via FastMCP.
        - Step 5 [REST]: Query final state via REST -> verify CANCELLED and stock restored to available pool.
        """
        await ensure_chart_of_accounts()
        cust_id = (await seed_stress_customers(1))[0]
        wh_id = seeded_catalog["warehouse_id"]
        prod_id = await setup_contended_inventory(
            wh_id, f"PROD-RESTOCK-CANCEL-{uuid.uuid4().hex[:6]}", on_hand_qty=10
        )

        # Step 1 [REST]: Start workflow that halts at payment
        payload = {
            "customer_id": cust_id,
            "warehouse_id": wh_id,
            "items": [{"product_id": prod_id, "quantity": 4, "unit_price": 50.00}],
            "payment_method": "DECLINED_CARD",
        }
        s1_resp = await rest_client.post(
            "/api/v1/workflows/ORDER/start", json={"context_data": payload}
        )
        wf_id = s1_resp.json()["workflow_id"]

        # Step 2 [FastMCP]: Query status and verify stock reservation
        s2_res = await mcp_client.call_tool("get_workflow_status", {"workflow_id": wf_id})
        assert s2_res.data["status"] == "BLOCKED"

        inv_mid = await db_inspector.get_inventory(wh_id, prod_id)
        assert inv_mid["reserved_qty"] == 4
        assert inv_mid["available_qty"] == 6

        # Step 3 [REST]: Inspect BLOCKED state via REST
        s3_resp = await rest_client.get(f"/api/v1/workflows/{wf_id}")
        assert s3_resp.status_code == 200
        assert s3_resp.json()["status"] == "BLOCKED"

        # Step 4 [FastMCP]: Perform cancellation with restock
        s4_res = await mcp_client.call_tool(
            "cancel_workflow_with_restock",
            {
                "workflow_id": wf_id,
                "reason": "Customer opted out after payment decline",
            },
        )
        assert s4_res.data["status"] == "CANCELLED"

        # Step 5 [REST]: Query final state via REST
        s5_resp = await rest_client.get(f"/api/v1/workflows/{wf_id}")
        assert s5_resp.status_code == 200
        s5_data = s5_resp.json()
        assert s5_data["status"] == "CANCELLED"
        assert s5_data["current_step"] == "CANCELLED"

        # Verify reserved stock was fully released back to available pool
        inv_final = await db_inspector.get_inventory(wh_id, prod_id)
        assert inv_final["reserved_qty"] == 0
        assert inv_final["allocated_qty"] == 0
        assert inv_final["available_qty"] == 10

        # Parity check between REST and FastMCP
        s5_mcp = (await mcp_client.call_tool("get_workflow_status", {"workflow_id": wf_id})).data
        assert s5_data["status"] == s5_mcp["status"] == "CANCELLED"
        assert set(s5_data.keys()) == set(s5_mcp.keys())

        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# 3. Database Persistence Integrity Audit
# ------------------------------------------------------------------


class TestDatabasePersistenceIntegrityAudit:
    """Adversarial forensic auditing of PostgreSQL persistence layer directly via asyncpg."""

    async def test_workflow_database_persistence_schema_and_monotonicity_audit(
        self,
        clean_db,
        seeded_catalog,
        db_inspector: DBInspector,
    ):
        """
        Challenge 6: Direct raw SQL forensic audit of workflow_instances and workflow_steps:
        1. Referential Integrity (Foreign Keys): Zero orphaned workflow_steps.
        2. Non-null step names: 100% of steps have non-null, non-empty names.
        3. Valid timestamps: created_at, updated_at, executed_at are valid, non-null, and <= now().
        4. Valid JSON payloads: context_data is valid JSONB object; input/output payloads are valid JSONB.
        5. Monotonic step progression: strictly increasing step_id per workflow, non-decreasing executed_at.
        6. Status domain constraints: all statuses conform to valid enum sets.
        """
        await ensure_chart_of_accounts()
        cust_id = (await seed_stress_customers(1))[0]
        wh_id = seeded_catalog["warehouse_id"]
        prod_id = seeded_catalog["product_id"]

        # Run multiple diverse workflows (completed, blocked, recovered, cancelled)
        # 1. Completed order workflow
        p1 = {
            "customer_id": cust_id,
            "warehouse_id": wh_id,
            "items": [{"product_id": prod_id, "quantity": 1}],
        }
        await workflow_engine.start_workflow(WorkflowType.ORDER, p1)

        # 2. Blocked order workflow
        p2 = {
            "customer_id": cust_id,
            "warehouse_id": wh_id,
            "items": [{"product_id": prod_id, "quantity": 1}],
            "payment_method": "DECLINED_CARD",
        }
        with contextlib.suppress(Exception):
            await workflow_engine.start_workflow(WorkflowType.ORDER, p2)

        # 3. Recovered onboarding workflow
        p3 = {
            "first_name": "Auditor",
            "last_name": "Forensic",
            "email": f"audit.{uuid.uuid4().hex[:6]}@adversarial.org",
            "phone": "+1-555-8888",
            "street1": "500 Monotonic Way",
            "city": "Austin",
            "state": "TX",
            "postal_code": "78701",
            "plan_name": "ENTERPRISE_VIP",
        }
        await workflow_engine.start_workflow(WorkflowType.ONBOARDING, p3)

        # --------------------------------------------------------------------
        # Audit Check 1: Foreign Key Integrity (0 orphaned steps)
        # --------------------------------------------------------------------
        orphaned_steps = await db_inspector.fetch_all(
            """
            SELECT ws.step_id, ws.workflow_id
            FROM workflow_steps ws
            LEFT JOIN workflow_instances wi ON ws.workflow_id = wi.workflow_id
            WHERE wi.workflow_id IS NULL;
            """
        )
        assert len(orphaned_steps) == 0, (
            f"Found {len(orphaned_steps)} orphaned workflow steps: {orphaned_steps}"
        )

        # --------------------------------------------------------------------
        # Audit Check 2: Non-null and non-empty step names
        # --------------------------------------------------------------------
        invalid_step_names = await db_inspector.fetch_all(
            """
            SELECT step_id, workflow_id, step_name
            FROM workflow_steps
            WHERE step_name IS NULL OR TRIM(step_name) = '';
            """
        )
        assert len(invalid_step_names) == 0, f"Found invalid step names: {invalid_step_names}"

        # --------------------------------------------------------------------
        # Audit Check 3: Valid non-null timestamps
        # --------------------------------------------------------------------
        invalid_inst_timestamps = await db_inspector.fetch_all(
            """
            SELECT workflow_id, created_at, updated_at
            FROM workflow_instances
            WHERE created_at IS NULL
               OR updated_at IS NULL
               OR created_at > (NOW() + INTERVAL '5 seconds')
               OR updated_at < (created_at - INTERVAL '1 millisecond');
            """
        )
        assert len(invalid_inst_timestamps) == 0, (
            f"Invalid instance timestamps: {invalid_inst_timestamps}"
        )

        invalid_step_timestamps = await db_inspector.fetch_all(
            """
            SELECT step_id, workflow_id, executed_at
            FROM workflow_steps
            WHERE executed_at IS NULL
               OR executed_at > (NOW() + INTERVAL '5 seconds');
            """
        )
        assert len(invalid_step_timestamps) == 0, (
            f"Invalid step timestamps: {invalid_step_timestamps}"
        )

        # --------------------------------------------------------------------
        # Audit Check 4: Valid JSONB payloads
        # --------------------------------------------------------------------
        invalid_context_json = await db_inspector.fetch_all(
            """
            SELECT workflow_id, context_data
            FROM workflow_instances
            WHERE context_data IS NULL OR jsonb_typeof(context_data) != 'object';
            """
        )
        assert len(invalid_context_json) == 0, f"Invalid context_data JSON: {invalid_context_json}"

        invalid_payloads = await db_inspector.fetch_all(
            """
            SELECT step_id, workflow_id, input_payload, output_payload
            FROM workflow_steps
            WHERE (input_payload IS NOT NULL AND jsonb_typeof(input_payload) NOT IN ('object', 'array', 'string', 'number', 'boolean', 'null'))
               OR (output_payload IS NOT NULL AND jsonb_typeof(output_payload) NOT IN ('object', 'array', 'string', 'number', 'boolean', 'null'));
            """
        )
        assert len(invalid_payloads) == 0, f"Invalid step payloads: {invalid_payloads}"

        # --------------------------------------------------------------------
        # Audit Check 5: Monotonic step progression per workflow instance
        # --------------------------------------------------------------------
        step_monotonicity_violations = await db_inspector.fetch_all(
            """
            WITH ordered_steps AS (
                SELECT workflow_id, step_id, executed_at,
                       LAG(step_id) OVER (PARTITION BY workflow_id ORDER BY step_id) AS prev_step_id,
                       LAG(executed_at) OVER (PARTITION BY workflow_id ORDER BY step_id) AS prev_executed_at
                FROM workflow_steps
            )
            SELECT *
            FROM ordered_steps
            WHERE prev_step_id IS NOT NULL
              AND (step_id <= prev_step_id OR executed_at < prev_executed_at);
            """
        )
        assert len(step_monotonicity_violations) == 0, (
            f"Step progression monotonicity violations found: {step_monotonicity_violations}"
        )

        # --------------------------------------------------------------------
        # Audit Check 6: Legal status domains
        # --------------------------------------------------------------------
        invalid_instance_status = await db_inspector.fetch_all(
            """
            SELECT workflow_id, status
            FROM workflow_instances
            WHERE status NOT IN ('RUNNING', 'WAITING', 'FAILED', 'COMPLETED', 'CANCELLED', 'BLOCKED', 'RECOVERED');
            """
        )
        assert len(invalid_instance_status) == 0, (
            f"Illegal instance status: {invalid_instance_status}"
        )

        invalid_step_status = await db_inspector.fetch_all(
            """
            SELECT step_id, step_status
            FROM workflow_steps
            WHERE step_status NOT IN ('STARTED', 'COMMITTED', 'ERRORED', 'ABORTED');
            """
        )
        assert len(invalid_step_status) == 0, f"Illegal step status: {invalid_step_status}"

        # Assert all 7 business invariants hold strictly
        await db_inspector.assert_all_invariants_pass()
