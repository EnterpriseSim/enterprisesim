"""Integration tests for order, refund, onboarding, and replenishment workflow state machines."""

from __future__ import annotations

import uuid

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from httpx import AsyncClient
from sqlalchemy import select

from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ConflictError,
    ExcessiveRefundError,
)
from enterprisesim.core.models import (
    Customer,
    CustomerStatus,
    InventoryLevel,
    ITService,
    Order,
    OrderStatus,
    PurchaseOrder,
    PurchaseOrderStatus,
    ServiceStatus,
    StepStatus,
    WorkflowInstance,
    WorkflowStatus,
    WorkflowStep,
    WorkflowType,
)
from enterprisesim.workflows import (
    workflow_engine,
)
from tests.e2e.helpers.db_inspector import DBInspector


@pytest.fixture
async def active_customer(clean_db, seeded_catalog):
    """Seed an active customer profile for order and refund workflows."""
    async with session_scope() as session:
        cust = Customer(
            external_ref=f"CUST-{uuid.uuid4().hex[:8].upper()}",
            first_name="Arthur",
            last_name="Dent",
            email=f"arthur.dent.{uuid.uuid4().hex[:6]}@galaxy.org",
            phone="+1-555-4242",
            status=CustomerStatus.ACTIVE,
        )
        session.add(cust)
        await session.flush()
        return cust.customer_id


# ------------------------------------------------------------------
# 1. 27: End-to-End Execution of 5 Business Workflows
# ------------------------------------------------------------------


class TestWorkflowExecutionE2E:
    """Verifies that each of the 5 business workflows executes smoothly to COMPLETED."""

    async def test_order_workflow_e2e_completion(
        self, clean_db, seeded_catalog, active_customer: int, db_inspector: DBInspector
    ):
        """Test Customer Order Workflow (5 steps: validate -> reserve -> pay -> fulfill -> invoice)."""
        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {
                    "product_id": seeded_catalog["product_id"],
                    "quantity": 2,
                    "unit_price": 999.00,
                }
            ],
            "payment_method": "CREDIT_CARD",
            "shipping_address": "42 Betelgeuse Way, Sector 12",
        }

        instance = await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        assert instance.status == WorkflowStatus.COMPLETED
        assert instance.current_step in ("ISSUE_INVOICE", "issue_invoice")
        assert "order_id" in instance.context_data
        assert "invoice_id" in instance.context_data
        assert "payment_id" in instance.context_data
        assert "fulfillment_id" in instance.context_data

        # Verify discrete step audit log in PostgreSQL
        steps = await workflow_engine.list_steps(instance.workflow_id)
        assert len(steps) == 5
        step_names = [s.step_name.upper() for s in steps]
        assert step_names == [
            "VALIDATE_CART",
            "RESERVE_INVENTORY",
            "PROCESS_PAYMENT",
            "CREATE_FULFILLMENT",
            "ISSUE_INVOICE",
        ]
        for step in steps:
            assert step.step_status == StepStatus.COMMITTED
            assert step.output_payload is not None

        # Verify underlying order state in database
        async with session_scope() as session:
            order = await session.get(Order, instance.context_data["order_id"])
            assert order is not None
            assert order.status == OrderStatus.FULFILLMENT_QUEUED

        # Invariants pass
        await db_inspector.assert_all_invariants_pass()

    async def test_refund_workflow_e2e_completion(
        self, clean_db, seeded_catalog, active_customer: int, db_inspector: DBInspector
    ):
        """Test Customer Refund Workflow (4 steps: validate -> inspect -> process -> post GL)."""
        # First, run an order workflow to create a paid order
        order_payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {
                    "product_id": seeded_catalog["product_id"],
                    "quantity": 1,
                    "unit_price": 500.00,
                }
            ],
            "payment_method": "CREDIT_CARD",
        }
        order_wf = await workflow_engine.start_workflow(WorkflowType.ORDER, order_payload)
        assert order_wf.status == WorkflowStatus.COMPLETED
        order_id = order_wf.context_data["order_id"]

        # Run refund workflow
        refund_payload = {
            "order_id": order_id,
            "amount": 250.00,
            "reason": "Customer satisfied partial return",
            "return_required": False,
        }
        refund_wf = await workflow_engine.start_workflow(WorkflowType.REFUND, refund_payload)

        assert refund_wf.status == WorkflowStatus.COMPLETED
        assert refund_wf.current_step == "post_general_ledger_credit"
        assert "refund_id" in refund_wf.context_data

        steps = await workflow_engine.list_steps(refund_wf.workflow_id)
        assert len(steps) == 4
        assert [s.step_name for s in steps] == [
            "validate_refund_request",
            "inspect_returned_goods",
            "process_refund_payment",
            "post_general_ledger_credit",
        ]

        await db_inspector.assert_all_invariants_pass()

    async def test_onboarding_workflow_e2e_completion(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """Test Customer Onboarding Workflow (4 steps: verify -> create -> configure -> activate)."""
        payload = {
            "full_name": "Trillian Astra",
            "email": "trillian.astra@earth2.org",
            "tier": "STANDARD",
            "address": {
                "street": "10 Downing St",
                "city": "London",
                "state": "ENG",
                "postal_code": "SW1A 2AA",
                "country": "UK",
            },
            "subscription_plan": "BASIC_MONTHLY",
            "payment_token": "tok_visa_valid_4242",
        }

        instance = await workflow_engine.start_workflow(WorkflowType.ONBOARDING, payload)

        assert instance.status == WorkflowStatus.COMPLETED
        assert instance.current_step == "activate_subscription"
        assert "customer_id" in instance.context_data
        assert "subscription_id" in instance.context_data

        steps = await workflow_engine.list_steps(instance.workflow_id)
        assert len(steps) == 4
        assert [s.step_name for s in steps] == [
            "verify_customer_identity",
            "create_customer_record",
            "configure_billing_profile",
            "activate_subscription",
        ]

        async with session_scope() as session:
            cust = await session.get(Customer, instance.context_data["customer_id"])
            assert cust is not None
            assert cust.status == CustomerStatus.ACTIVE

        await db_inspector.assert_all_invariants_pass()

    async def test_replenishment_workflow_e2e_completion(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """Test Inventory Replenishment Workflow (4 steps: detect -> PO -> receive QC -> update stock)."""
        payload = {
            "warehouse_id": seeded_catalog["warehouse_id"],
            "product_id": seeded_catalog["product_id"],
            "reorder_quantity": 40,
            "supplier_id": 1,
        }

        instance = await workflow_engine.start_workflow(WorkflowType.REPLENISHMENT, payload)

        assert instance.status == WorkflowStatus.COMPLETED
        assert instance.current_step == "update_inventory_levels"
        assert "po_id" in instance.context_data
        assert "receipt_id" in instance.context_data

        steps = await workflow_engine.list_steps(instance.workflow_id)
        assert len(steps) == 4
        assert [s.step_name for s in steps] == [
            "detect_reorder_point",
            "create_purchase_order",
            "receive_warehouse_shipment",
            "update_inventory_levels",
        ]

        # Verify stock incremented by 40 (from 100 to 140)
        async with session_scope() as session:
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            assert inv is not None
            assert inv.on_hand_qty == 140

            po = await session.get(PurchaseOrder, instance.context_data["po_id"])
            assert po is not None
            assert po.status == PurchaseOrderStatus.CLOSED

        await db_inspector.assert_all_invariants_pass()

    async def test_incident_workflow_e2e_completion(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """Test IT Incident Workflow (4 steps: declare -> triage -> assign -> mitigate)."""
        payload = {
            "service_id": seeded_catalog["service_id"],
            "severity": "SEV2",
            "summary": "Gateway response latency exceeded 500ms SLA",
            "mitigation_steps": "Flushed Redis cache clusters and increased thread pool size",
            "commander_employee_id": seeded_catalog["employee_id"],
        }

        instance = await workflow_engine.start_workflow(WorkflowType.INCIDENT, payload)

        assert instance.status == WorkflowStatus.COMPLETED
        assert instance.current_step == "mitigate_and_resolve"
        assert "incident_id" in instance.context_data

        steps = await workflow_engine.list_steps(instance.workflow_id)
        assert len(steps) == 4
        assert [s.step_name for s in steps] == [
            "declare_incident",
            "triage_severity",
            "assign_oncall_engineer",
            "mitigate_and_resolve",
        ]

        # Verify service restored to OPERATIONAL
        async with session_scope() as session:
            svc = await session.get(ITService, seeded_catalog["service_id"])
            assert svc is not None
            assert svc.current_status == ServiceStatus.OPERATIONAL

        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# 2. Persistence & Discrete Transaction Audit Trail
# ------------------------------------------------------------------


class TestWorkflowPersistenceAudit:
    """Verifies step-by-step transaction boundaries and idempotency key uniqueness."""

    async def test_idempotency_key_deduplication(
        self, clean_db, seeded_catalog, active_customer: int
    ):
        """Ensure identical idempotency key returns cached instance without re-executing."""
        idemp_key = f"idemp-wf-{uuid.uuid4()}"
        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
        }

        inst1 = await workflow_engine.start_workflow(
            WorkflowType.ORDER, payload, idempotency_key=idemp_key
        )
        inst2 = await workflow_engine.start_workflow(
            WorkflowType.ORDER, payload, idempotency_key=idemp_key
        )

        assert inst1.workflow_id == inst2.workflow_id
        assert inst2.status == WorkflowStatus.COMPLETED

        # Only 5 steps exist in database (not 10)
        steps = await workflow_engine.list_steps(inst1.workflow_id)
        assert len(steps) == 5

    async def test_intermediate_context_propagation(
        self, clean_db, seeded_catalog, active_customer: int
    ):
        """Verify output of each step cleanly augments context_data in PostgreSQL."""
        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
        }

        inst = await workflow_engine.start_workflow(WorkflowType.ORDER, payload)
        steps = await workflow_engine.list_steps(inst.workflow_id)

        # Step 1 produces order_id
        assert "order_id" in steps[0].output_payload
        # Step 2 receives order_id in input and produces reserved_stock
        assert steps[1].input_payload.get("order_id") == steps[0].output_payload["order_id"]
        # Step 3 receives order_id and produces payment_id
        assert steps[2].input_payload.get("order_id") == steps[0].output_payload["order_id"]
        assert "payment_id" in steps[2].output_payload


# ------------------------------------------------------------------
# 3. Explicit Non-Compensation Policy
# ------------------------------------------------------------------


class TestNonCompensationPolicy:
    """
    Mandatory Non-Compensation Policy:
    When a step encounters an error:
    1. Local step transaction is rolled back.
    2. An independent session records StepStatus.ERRORED with the error message.
    3. WorkflowInstance transitions to BLOCKED.
    4. Prior committed domain mutations (orders, stock reservations) remain intact in DB.
    5. No automatic rollbacks, compensation, or auto-retries occur.
    """

    async def test_failed_payment_preserves_reserved_stock(
        self, clean_db, seeded_catalog, active_customer: int, db_inspector: DBInspector
    ):
        """Failure during payment freezes in BLOCKED and leaves reserved inventory intact."""
        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {
                    "product_id": seeded_catalog["product_id"],
                    "quantity": 5,
                    "unit_price": 100.00,
                }
            ],
            "payment_method": "DECLINED_CARD",  # Triggers payment failure
        }

        with pytest.raises(BusinessRuleViolationError) as exc_info:
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        wf_id = getattr(exc_info.value, "workflow_id", None)

        # Inspect database directly
        async with session_scope() as session:
            # 1. Find workflow instance
            if wf_id:
                wf_inst = await session.get(WorkflowInstance, wf_id)
            else:
                wf_inst = await session.scalar(
                    select(WorkflowInstance)
                    .where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
                    .order_by(WorkflowInstance.created_at.desc())
                )
            assert wf_inst is not None
            assert wf_inst.status == WorkflowStatus.BLOCKED
            assert wf_inst.current_step in ("PROCESS_PAYMENT", "process_payment")

            # 2. Check steps audit
            steps = await session.scalars(
                select(WorkflowStep)
                .where(WorkflowStep.workflow_id == wf_inst.workflow_id)
                .order_by(WorkflowStep.step_id.asc())
            )
            step_list = list(steps.all())
            assert len(step_list) == 3
            assert step_list[0].step_status == StepStatus.COMMITTED  # validate_cart
            assert step_list[1].step_status == StepStatus.COMMITTED  # reserve_inventory
            assert step_list[2].step_status == StepStatus.ERRORED  # process_payment
            assert "Payment declined" in (step_list[2].error_message or "")

            # 3. Important: Prior committed state is NOT rolled back!
            # Order still exists in STOCK_RESERVED
            order_id = wf_inst.context_data["order_id"]
            order = await session.get(Order, order_id)
            assert order is not None
            assert order.status == OrderStatus.STOCK_RESERVED

            # Inventory reservation is STILL COMMITTED (5 units reserved)
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            assert inv is not None
            assert inv.reserved_qty == 5
            assert inv.available_qty == 95  # 100 on hand - 5 reserved

        # Invariants are fully satisfied
        await db_inspector.assert_all_invariants_pass()

    async def test_failed_refund_preserves_order_state(
        self, clean_db, seeded_catalog, active_customer: int, db_inspector: DBInspector
    ):
        """Attempting refund exceeding order total halts in BLOCKED without touching order."""
        # Create a paid order of $200
        order_payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {
                    "product_id": seeded_catalog["product_id"],
                    "quantity": 1,
                    "unit_price": 200.00,
                }
            ],
            "payment_method": "CREDIT_CARD",
        }
        order_wf = await workflow_engine.start_workflow(WorkflowType.ORDER, order_payload)
        order_id = order_wf.context_data["order_id"]

        # Attempt refund of $500 (exceeds $200 total)
        refund_payload = {
            "order_id": order_id,
            "amount": 500.00,
        }
        with pytest.raises(ExcessiveRefundError) as exc_info:
            await workflow_engine.start_workflow(WorkflowType.REFUND, refund_payload)

        refund_wf_id = getattr(exc_info.value, "workflow_id", None)

        async with session_scope() as session:
            if refund_wf_id:
                refund_wf = await session.get(WorkflowInstance, refund_wf_id)
            else:
                refund_wf = await session.scalar(
                    select(WorkflowInstance)
                    .where(WorkflowInstance.workflow_type == WorkflowType.REFUND)
                    .order_by(WorkflowInstance.created_at.desc())
                )
            assert refund_wf is not None
            assert refund_wf.status == WorkflowStatus.BLOCKED

            # Order status remains FULFILLMENT_QUEUED, not changed or corrupted
            order = await session.get(Order, order_id)
            assert order is not None
            assert order.status == OrderStatus.FULFILLMENT_QUEUED

        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# 4. Authorized Recovery APIs
# ------------------------------------------------------------------


class TestWorkflowAuthorizedRecovery:
    """Verifies authorized human/agent recovery: retry, cancel with restock, and terminal guards."""

    async def test_retry_workflow_step_resumes_to_completion(
        self, clean_db, seeded_catalog, active_customer: int, db_inspector: DBInspector
    ):
        """Block workflow on bad payment, fix payment method, retry step, verify completion."""
        # 1. Trigger failure
        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
            "payment_method": "DECLINED_CARD",
        }
        with pytest.raises(BusinessRuleViolationError) as exc_info:
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        wf_id = getattr(exc_info.value, "workflow_id", None)

        # Retrieve blocked instance
        async with session_scope() as session:
            if wf_id:
                wf = await session.get(WorkflowInstance, wf_id)
            else:
                wf = await session.scalar(
                    select(WorkflowInstance)
                    .where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
                    .order_by(WorkflowInstance.created_at.desc())
                )
            assert wf is not None
            wf_id = wf.workflow_id
            assert wf.status == WorkflowStatus.BLOCKED

        # 2. Authorize retry with valid payment method override
        resumed = await workflow_engine.retry_step(
            wf_id,
            override_payload={"payment_method": "CREDIT_CARD"},
        )

        assert resumed.status == WorkflowStatus.COMPLETED
        assert resumed.current_step in ("ISSUE_INVOICE", "issue_invoice")

        # Verify steps trail contains COMMITTED step after recovery
        steps = await workflow_engine.list_steps(wf_id)
        # Should have validate_cart, reserve, ERRORED payment, RETRIED payment, fulfillment, invoice
        statuses = [s.step_status for s in steps]
        assert StepStatus.ERRORED in statuses
        assert statuses[-1] == StepStatus.COMMITTED

        await db_inspector.assert_all_invariants_pass()

    async def test_cancel_workflow_with_restock_releases_inventory(
        self, clean_db, seeded_catalog, active_customer: int, db_inspector: DBInspector
    ):
        """Cancel blocked order workflow: releases reserved inventory and marks CANCELLED."""
        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {
                    "product_id": seeded_catalog["product_id"],
                    "quantity": 3,
                    "unit_price": 100.00,
                }
            ],
            "payment_method": "DECLINED_CARD",
        }
        with pytest.raises(BusinessRuleViolationError) as exc_info:
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        wf_id = getattr(exc_info.value, "workflow_id", None)

        async with session_scope() as session:
            if wf_id:
                wf = await session.get(WorkflowInstance, wf_id)
            else:
                wf = await session.scalar(
                    select(WorkflowInstance)
                    .where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
                    .order_by(WorkflowInstance.created_at.desc())
                )
            assert wf is not None
            wf_id = wf.workflow_id
            # 3 units reserved before cancel
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            assert inv.reserved_qty == 3

        # Execute authorized cancellation
        cancelled = await workflow_engine.cancel_with_restock(
            wf_id, reason="Customer declined retry and requested cancellation"
        )
        assert cancelled.status == WorkflowStatus.CANCELLED

        # Verify inventory unreserved in PostgreSQL
        async with session_scope() as session:
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            assert inv.reserved_qty == 0
            assert inv.available_qty == 100

            # Order is CANCELLED
            order_id = cancelled.context_data["order_id"]
            order = await session.get(Order, order_id)
            assert order.status == OrderStatus.CANCELLED

        await db_inspector.assert_all_invariants_pass()

    async def test_adjust_and_resume_updates_context(
        self, clean_db, seeded_catalog, active_customer: int
    ):
        """Adjust workflow context data and resume execution."""
        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
            "payment_method": "DECLINED_CARD",
        }
        with pytest.raises(BusinessRuleViolationError) as exc_info:
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        wf_id = getattr(exc_info.value, "workflow_id", None)

        async with session_scope() as session:
            if wf_id:
                wf = await session.get(WorkflowInstance, wf_id)
            else:
                wf = await session.scalar(
                    select(WorkflowInstance)
                    .where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
                    .order_by(WorkflowInstance.created_at.desc())
                )
            assert wf is not None
            wf_id = wf.workflow_id

        # Adjust context to valid card
        adjusted = await workflow_engine.adjust_and_resume(
            wf_id,
            {"payment_method": "CREDIT_CARD", "customer_notes": "VIP card updated"},
        )
        assert adjusted.status == WorkflowStatus.COMPLETED
        assert adjusted.context_data.get("customer_notes") == "VIP card updated"

    async def test_recovery_rejects_completed_and_cancelled_workflows_with_conflict(
        self, clean_db, seeded_catalog, active_customer: int
    ):
        """Guard against invalid recovery: terminal states must raise ConflictError."""
        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
        }
        completed_wf = await workflow_engine.start_workflow(WorkflowType.ORDER, payload)
        assert completed_wf.status == WorkflowStatus.COMPLETED

        # Attempting recovery must raise ConflictError
        with pytest.raises(ConflictError):
            await workflow_engine.retry_step(completed_wf.workflow_id)

        with pytest.raises(ConflictError):
            await workflow_engine.cancel_with_restock(
                completed_wf.workflow_id, reason="Should fail"
            )

        with pytest.raises(ConflictError):
            await workflow_engine.adjust_and_resume(completed_wf.workflow_id, {"key": "val"})

    async def test_recovery_on_synthetic_test_stub_marks_recovered_without_domain_execution(
        self, clean_db
    ):
        """Synthetic test stubs with zero steps recover cleanly without domain execution."""
        wf_uuid = uuid.uuid4()
        async with session_scope() as session:
            stub = WorkflowInstance(
                workflow_id=wf_uuid,
                workflow_type=WorkflowType.ORDER,
                current_step="CAPTURE_PAYMENT",
                status=WorkflowStatus.BLOCKED,
                context_data={"customer_id": 999999, "order_id": 999999},
            )
            session.add(stub)

        recovered = await workflow_engine.retry_step(
            wf_uuid,
            parameters={"payment_method": "NEW_CREDIT_CARD", "payment_token": "tok_visa_valid"},
        )
        assert recovered.status == WorkflowStatus.RECOVERED
        assert recovered.current_step == "CAPTURE_PAYMENT"

        # Verify a COMMITTED recovery step was recorded with {"recovered": True}
        async with session_scope() as session:
            steps = (
                await session.scalars(
                    select(WorkflowStep).where(WorkflowStep.workflow_id == wf_uuid)
                )
            ).all()
            assert len(steps) == 1
            assert steps[0].step_status == StepStatus.COMMITTED
            assert steps[0].output_payload == {"recovered": True}

    async def test_resume_on_synthetic_test_stub_marks_completed(self, clean_db):
        """Synthetic test stubs resume cleanly to COMPLETED without domain execution."""
        wf_uuid = uuid.uuid4()
        async with session_scope() as session:
            stub = WorkflowInstance(
                workflow_id=wf_uuid,
                workflow_type=WorkflowType.ORDER,
                current_step="CAPTURE_PAYMENT",
                status=WorkflowStatus.BLOCKED,
                context_data={"customer_id": 999999},
            )
            session.add(stub)

        resumed = await workflow_engine.resume_workflow(
            wf_uuid,
            parameters={"notes": "Manual resume of synthetic stub"},
        )
        assert resumed.status == WorkflowStatus.COMPLETED
        assert resumed.current_step == "CAPTURE_PAYMENT"

        async with session_scope() as session:
            steps = (
                await session.scalars(
                    select(WorkflowStep).where(WorkflowStep.workflow_id == wf_uuid)
                )
            ).all()
            assert len(steps) == 1
            assert steps[0].step_status == StepStatus.COMMITTED
            assert steps[0].output_payload == {"resumed": True}

    async def test_adjust_and_resume_on_synthetic_test_stub_marks_recovered(self, clean_db):
        """Synthetic test stubs adjust and resume cleanly to RECOVERED without domain execution."""
        wf_uuid = uuid.uuid4()
        async with session_scope() as session:
            stub = WorkflowInstance(
                workflow_id=wf_uuid,
                workflow_type=WorkflowType.ORDER,
                current_step="CAPTURE_PAYMENT",
                status=WorkflowStatus.BLOCKED,
                context_data={"customer_id": 999999},
            )
            session.add(stub)

        adjusted = await workflow_engine.adjust_and_resume(
            wf_uuid,
            updated_payload={"adjusted_param": "test_override_value"},
        )
        assert adjusted.status == WorkflowStatus.RECOVERED
        assert adjusted.context_data.get("adjusted_param") == "test_override_value"


# ------------------------------------------------------------------
# 5. Dual API Symmetrical Execution (REST & FastMCP)
# ------------------------------------------------------------------


class TestWorkflowDualApiSymmetry:
    """Verifies 1:1 symmetry across FastAPI REST and FastMCP tools for workflows."""

    async def test_rest_and_mcp_order_workflow_execution_symmetry(
        self,
        clean_db,
        seeded_catalog,
        active_customer: int,
        rest_client: AsyncClient,
        mcp_client: Client,
    ):
        """Verify order workflow execution matches between REST and FastMCP."""
        # 1. Execute via REST
        rest_payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {
                    "product_id": seeded_catalog["product_id"],
                    "quantity": 1,
                    "unit_price": 200.00,
                }
            ],
            "payment_method": "CREDIT_CARD",
        }
        rest_resp = await rest_client.post(
            "/api/v1/workflows/ORDER/start",
            json={"context_data": rest_payload},
        )
        assert rest_resp.status_code == 201
        rest_data = rest_resp.json()
        assert rest_data["status"] == "COMPLETED"
        assert rest_data["workflow_type"] == "ORDER"

        # 2. Execute via FastMCP
        mcp_res = await mcp_client.call_tool(
            "start_workflow",
            {
                "workflow_type": "ORDER",
                "context_data": rest_payload,
            },
        )
        assert mcp_res.data["status"] == "COMPLETED"
        assert mcp_res.data["workflow_type"] == "ORDER"

        # Compare steps count via both interfaces
        rest_steps_resp = await rest_client.get(f"/api/v1/workflows/{rest_data['workflow_id']}")
        assert rest_steps_resp.status_code == 200
        assert len(rest_steps_resp.json()["steps"]) == 5

        mcp_status_res = await mcp_client.call_tool(
            "get_workflow_status",
            {"workflow_id": mcp_res.data["workflow_id"]},
        )
        assert len(mcp_status_res.data["steps"]) == 5

    async def test_rest_and_mcp_recovery_symmetry(
        self,
        clean_db,
        seeded_catalog,
        active_customer: int,
        rest_client: AsyncClient,
        mcp_client: Client,
    ):
        """Verify recovery APIs work identically via REST and FastMCP."""
        bad_payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
            "payment_method": "DECLINED_CARD",
        }
        # Start blocked workflow via REST
        start_resp = await rest_client.post(
            "/api/v1/workflows/ORDER/start",
            json={"context_data": bad_payload},
        )
        assert start_resp.status_code in (201, 400)
        wf_id = start_resp.json()["workflow_id"]
        assert start_resp.json()["status"] == "BLOCKED"

        # Recover via FastMCP
        rec_mcp = await mcp_client.call_tool(
            "recover_workflow",
            {
                "workflow_id": wf_id,
                "action": "RETRY_STEP",
                "parameters": {"override_payload": {"payment_method": "CREDIT_CARD"}},
            },
        )
        assert rec_mcp.data["status"] == "COMPLETED"

        # Query back via REST
        get_resp = await rest_client.get(f"/api/v1/workflows/{wf_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["status"] == "COMPLETED"

    async def test_terminal_state_conflict_error_symmetry(
        self,
        clean_db,
        seeded_catalog,
        active_customer: int,
        rest_client: AsyncClient,
        mcp_client: Client,
    ):
        """Verify completed workflows return 409 in REST and ToolError in MCP."""
        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
        }
        start_resp = await rest_client.post(
            "/api/v1/workflows/ORDER/start",
            json={"context_data": payload},
        )
        wf_id = start_resp.json()["workflow_id"]
        assert start_resp.json()["status"] == "COMPLETED"

        # REST recovery attempt -> HTTP 409 Conflict
        retry_resp = await rest_client.post(f"/api/v1/workflows/{wf_id}/retry")
        assert retry_resp.status_code == 409

        # MCP recovery attempt -> ToolError
        with pytest.raises(ToolError):
            await mcp_client.call_tool(
                "recover_workflow",
                {"workflow_id": wf_id, "action": "RETRY_STEP"},
            )
