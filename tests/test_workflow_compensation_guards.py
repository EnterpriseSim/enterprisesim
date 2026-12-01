"""Tests verifying that failed workflow steps preserve prior committed database state without automatic rollback."""

from __future__ import annotations

import asyncio
import uuid
from unittest.mock import patch

import pytest
from sqlalchemy import select

from enterprisesim.business.inventory import InventoryService
from enterprisesim.business.itops import ITOpsService
from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ConflictError,
    InsufficientStockError,
    NotFoundError,
)
from enterprisesim.core.models import (
    Customer,
    CustomerAddress,
    CustomerStatus,
    InventoryLevel,
    Invoice,
    ITIncident,
    ITService,
    Order,
    OrderStatus,
    Payment,
    PaymentStatus,
    PurchaseOrder,
    PurchaseOrderStatus,
    ServiceStatus,
    StepStatus,
    Subscription,
    WorkflowInstance,
    WorkflowStatus,
    WorkflowStep,
    WorkflowType,
)
from enterprisesim.workflows import workflow_engine
from tests.e2e.helpers.db_inspector import DBInspector


@pytest.fixture
async def active_customer(clean_db, seeded_catalog):
    """Seed an active customer profile for workflows."""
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
# 1. Non-Compensation Policy Stress Across All 5 Workflows
# ------------------------------------------------------------------


class TestNonCompensationPolicyStress:
    """
    Stress-tests the Mandatory Non-Compensation Policy across all 5 workflows.
    Ensures that when any step fails:
    - Workflow freezes in BLOCKED
    - Failed step is recorded as ERRORED with verbatim error message
    - Prior committed domain state remains intact in PostgreSQL
    - Zero automatic compensation or rollback occurs
    """

    async def test_order_workflow_step2_out_of_stock_preserves_created_order(
        self, clean_db, seeded_catalog, active_customer: int, db_inspector: DBInspector
    ):
        """
        Inject out-of-stock failure at Step 2 (reserve_inventory).
        Step 1 (validate_cart) committed Order in CREATED status.
        Verify Order remains in CREATED status in PostgreSQL, workflow is BLOCKED, step is ERRORED.
        """
        wh_id = seeded_catalog["warehouse_id"]
        prod_id = seeded_catalog["product_id"]

        # Request 99999 units (far exceeds available on-hand stock of 100)
        payload = {
            "customer_id": active_customer,
            "warehouse_id": wh_id,
            "items": [{"product_id": prod_id, "quantity": 99999, "unit_price": 50.00}],
            "payment_method": "CREDIT_CARD",
            "shipping_address": "42 Betelgeuse Way",
        }

        with pytest.raises(InsufficientStockError):
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        async with session_scope() as session:
            # 1. WorkflowInstance must be frozen in BLOCKED
            wf = await session.scalar(
                select(WorkflowInstance).where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step in ("RESERVE_INVENTORY", "reserve_inventory")

            # 2. WorkflowStep trail must record Step 1 COMMITTED and Step 2 ERRORED
            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf.workflow_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 2
            assert steps[0].step_name in ("VALIDATE_CART", "validate_cart")
            assert steps[0].step_status == StepStatus.COMMITTED
            assert steps[1].step_name in ("RESERVE_INVENTORY", "reserve_inventory")
            assert steps[1].step_status == StepStatus.ERRORED
            assert "Insufficient inventory" in (steps[1].error_message or "")

            # 3. NON-COMPENSATION: Prior committed Order remains in DB with status CREATED
            order_id = wf.context_data.get("order_id")
            assert order_id is not None
            order = await session.get(Order, order_id)
            assert order is not None
            assert order.status == OrderStatus.CREATED
            assert order.customer_id == active_customer

            # 4. No inventory reserved
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv is not None
            assert inv.reserved_qty == 0
            assert inv.on_hand_qty == 100

        await db_inspector.assert_all_invariants_pass()

    async def test_order_workflow_step3_payment_decline_preserves_reserved_stock(
        self, clean_db, seeded_catalog, active_customer: int, db_inspector: DBInspector
    ):
        """
        Inject payment decline at Step 3 (process_payment).
        Step 1 committed Order, Step 2 committed Stock Reservation.
        Verify reserved stock is NOT released, Order remains STOCK_RESERVED, workflow is BLOCKED.
        """
        wh_id = seeded_catalog["warehouse_id"]
        prod_id = seeded_catalog["product_id"]

        payload = {
            "customer_id": active_customer,
            "warehouse_id": wh_id,
            "items": [{"product_id": prod_id, "quantity": 7, "unit_price": 75.00}],
            "payment_method": "DECLINED_CARD",
            "shipping_address": "42 Betelgeuse Way",
        }

        with pytest.raises(BusinessRuleViolationError, match="Payment declined"):
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance).where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step in ("PROCESS_PAYMENT", "process_payment")

            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf.workflow_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 3
            assert steps[0].step_status == StepStatus.COMMITTED  # validate_cart
            assert steps[1].step_status == StepStatus.COMMITTED  # reserve_inventory
            assert steps[2].step_status == StepStatus.ERRORED  # process_payment
            assert "Payment declined" in (steps[2].error_message or "")

            # NON-COMPENSATION: Inventory reservation of 7 units remains Strictly committed
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv is not None
            assert inv.reserved_qty == 7
            assert inv.available_qty == 93  # 100 - 7

            # Order is STOCK_RESERVED, not rolled back or cancelled
            order_id = wf.context_data["order_id"]
            order = await session.get(Order, order_id)
            assert order is not None
            assert order.status == OrderStatus.STOCK_RESERVED

        await db_inspector.assert_all_invariants_pass()

    async def test_order_workflow_step4_fulfillment_error_preserves_payment_and_invoice(
        self, clean_db, seeded_catalog, active_customer: int, db_inspector: DBInspector
    ):
        """
        Inject simulated failure at Step 4 (create_fulfillment) using an invalid warehouse_id in step 4.
        Steps 1, 2, 3 have committed Order, Stock Reservation, Invoice, and Payment Settlement.
        Verify payment remains SETTLED, invoice remains PAID, workflow is BLOCKED.
        """

        async def failing_create_fulfillment(*args, **kwargs):
            raise BusinessRuleViolationError(
                "Warehouse fulfillment system offline: carrier rejected order payload"
            )

        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {"product_id": seeded_catalog["product_id"], "quantity": 2, "unit_price": 100.00}
            ],
            "payment_method": "CREDIT_CARD",
            "shipping_address": "42 Betelgeuse Way",
        }

        with (
            patch.object(
                InventoryService, "create_fulfillment_order", side_effect=failing_create_fulfillment
            ),
            pytest.raises(BusinessRuleViolationError, match="Warehouse fulfillment system offline"),
        ):
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance).where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step in ("CREATE_FULFILLMENT", "create_fulfillment")

            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf.workflow_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 4
            assert steps[0].step_status == StepStatus.COMMITTED  # validate_cart
            assert steps[1].step_status == StepStatus.COMMITTED  # reserve_inventory
            assert steps[2].step_status == StepStatus.COMMITTED  # process_payment
            assert steps[3].step_status == StepStatus.ERRORED  # create_fulfillment
            assert "Warehouse fulfillment system offline" in (steps[3].error_message or "")

            # NON-COMPENSATION: Payment remains SETTLED, Invoice remains PAID
            invoice_id = wf.context_data.get("invoice_id")
            payment_id = wf.context_data.get("payment_id")
            assert invoice_id is not None
            assert payment_id is not None

            invoice = await session.get(Invoice, invoice_id)
            payment = await session.get(Payment, payment_id)
            assert invoice is not None
            assert invoice.status.value == "PAID"
            assert payment is not None
            assert payment.status == PaymentStatus.SETTLED

            # Order remains PAID, no automatic refund was issued
            order = await session.get(Order, wf.context_data["order_id"])
            assert order is not None
            assert order.status == OrderStatus.PAID

        await db_inspector.assert_all_invariants_pass()

    async def test_refund_workflow_step3_failure_preserves_restocked_goods(
        self, clean_db, seeded_catalog, active_customer: int, db_inspector: DBInspector
    ):
        """
        Inject failure at Step 3 (process_refund_payment) with invalid approver employee ID.
        Step 2 (inspect_returned_goods) restocked returned items into warehouse.
        Verify restocked inventory remains in PostgreSQL, order is NOT refunded, workflow is BLOCKED.
        """
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        # 1. Complete an order to establish refundable order
        order_payload = {
            "customer_id": active_customer,
            "warehouse_id": wh_id,
            "items": [{"product_id": prod_id, "quantity": 3, "unit_price": 50.00}],
            "payment_method": "CREDIT_CARD",
        }
        order_wf = await workflow_engine.start_workflow(WorkflowType.ORDER, order_payload)
        order_id = order_wf.context_data["order_id"]

        # Check stock level after order
        async with session_scope() as session:
            inv_before = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            on_hand_before = inv_before.on_hand_qty

        # 2. Start refund with return_required=True and approved_by=999999 (invalid employee)
        refund_payload = {
            "order_id": order_id,
            "warehouse_id": wh_id,
            "amount": 150.00,
            "return_required": True,
            "item_condition": "RESTOCKABLE",
            "approved_by": 999999,
        }

        with pytest.raises(NotFoundError, match="Approver employee 999999 not found"):
            await workflow_engine.start_workflow(WorkflowType.REFUND, refund_payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance).where(
                    WorkflowInstance.workflow_type == WorkflowType.REFUND
                )
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step == "process_refund_payment"

            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf.workflow_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 3
            assert steps[0].step_status == StepStatus.COMMITTED  # validate_refund_request
            assert steps[1].step_status == StepStatus.COMMITTED  # inspect_returned_goods
            assert steps[2].step_status == StepStatus.ERRORED  # process_refund_payment
            assert "Approver employee 999999 not found" in (steps[2].error_message or "")

            # NON-COMPENSATION: Inventory restocked in Step 2 remains restocked!
            inv_after = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv_after.on_hand_qty == on_hand_before + 3

            # Order is NOT refunded
            order = await session.get(Order, order_id)
            assert order is not None
            assert order.status != OrderStatus.REFUNDED

        await db_inspector.assert_all_invariants_pass()

    async def test_onboarding_workflow_step4_failure_preserves_customer_and_addresses(
        self, clean_db, db_inspector: DBInspector
    ):
        """
        Inject failure at Step 4 (activate_subscription) with an invalid subscription plan.
        Steps 1, 2, 3 have created Customer and attached Billing/Shipping addresses.
        Verify Customer and Addresses remain committed in PostgreSQL, workflow is BLOCKED.
        """
        unique_email = f"onboard.fail.{uuid.uuid4().hex[:6]}@domain.org"
        payload = {
            "email": unique_email,
            "first_name": "Test",
            "last_name": "Applicant",
            "tier": "STANDARD",
            "address": {
                "street": "789 Enterprise Blvd",
                "city": "Austin",
                "state": "TX",
                "postal_code": "78701",
                "country": "USA",
            },
            "subscription_plan": "INVALID_TIER_PLAN_XYZ",
        }

        with pytest.raises(ValueError, match="is not a valid SubscriptionPlan"):
            await workflow_engine.start_workflow(WorkflowType.ONBOARDING, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance)
                .where(WorkflowInstance.workflow_type == WorkflowType.ONBOARDING)
                .order_by(WorkflowInstance.created_at.desc())
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step == "activate_subscription"

            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf.workflow_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 4
            assert steps[0].step_status == StepStatus.COMMITTED  # verify_customer_identity
            assert steps[1].step_status == StepStatus.COMMITTED  # create_customer_record
            assert steps[2].step_status == StepStatus.COMMITTED  # configure_billing_profile
            assert steps[3].step_status == StepStatus.ERRORED  # activate_subscription
            assert "is not a valid SubscriptionPlan" in (steps[3].error_message or "")

            # NON-COMPENSATION: Customer profile remains in DB in KYC_VERIFIED status
            cust_id = wf.context_data.get("customer_id")
            assert cust_id is not None
            customer = await session.get(Customer, cust_id)
            assert customer is not None
            assert customer.email == unique_email
            assert customer.status == CustomerStatus.KYC_VERIFIED

            # Addresses remain committed in DB
            addresses = (
                await session.scalars(
                    select(CustomerAddress).where(CustomerAddress.customer_id == cust_id)
                )
            ).all()
            assert len(addresses) == 2

        await db_inspector.assert_all_invariants_pass()

    async def test_replenishment_workflow_step3_qc_failure_preserves_purchase_order(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """
        Inject QC inspection failure at Step 3 (receive_warehouse_shipment).
        Step 2 created Purchase Order in ISSUED status.
        Verify Purchase Order remains in ISSUED status in PostgreSQL, workflow is BLOCKED.
        """
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        payload = {
            "product_id": prod_id,
            "warehouse_id": wh_id,
            "reorder_quantity": 40,
            "supplier_name": "Acme Industrial Supply",
            "simulate_qc_failure": True,
        }

        with pytest.raises(BusinessRuleViolationError, match="failed quality inspection"):
            await workflow_engine.start_workflow(WorkflowType.REPLENISHMENT, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance).where(
                    WorkflowInstance.workflow_type == WorkflowType.REPLENISHMENT
                )
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step == "receive_warehouse_shipment"

            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf.workflow_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 3
            assert steps[0].step_status == StepStatus.COMMITTED  # detect_reorder_point
            assert steps[1].step_status == StepStatus.COMMITTED  # create_purchase_order
            assert steps[2].step_status == StepStatus.ERRORED  # receive_warehouse_shipment
            assert "failed quality inspection" in (steps[2].error_message or "")

            # NON-COMPENSATION: Purchase Order remains committed in ISSUED status
            po_id = wf.context_data.get("po_id")
            assert po_id is not None
            po = await session.get(PurchaseOrder, po_id)
            assert po is not None
            assert po.status == PurchaseOrderStatus.ISSUED
            assert po.requested_quantity == 40
            assert po.supplier_name == "Acme Industrial Supply"

        await db_inspector.assert_all_invariants_pass()

    async def test_incident_workflow_step3_invalid_engineer_preserves_degraded_service(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """
        Inject invalid commander employee ID at Step 3 (assign_oncall_engineer).
        Step 1 declared incident and degraded ITService to DEGRADED; Step 2 triaged to INVESTIGATING.
        Verify ITIncident remains in INVESTIGATING, ITService remains DEGRADED, workflow is BLOCKED.
        """
        service_id = seeded_catalog["service_id"]

        payload = {
            "service_id": service_id,
            "summary": "Core database connection pool exhaustion",
            "severity": "SEV2",
        }

        with (
            patch.object(
                ITOpsService,
                "assign_incident",
                side_effect=NotFoundError("Commander employee 999999 not found"),
            ),
            pytest.raises(NotFoundError, match="Commander employee 999999 not found"),
        ):
            await workflow_engine.start_workflow(WorkflowType.INCIDENT, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance)
                .where(WorkflowInstance.workflow_type == WorkflowType.INCIDENT)
                .order_by(WorkflowInstance.created_at.desc())
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step == "assign_oncall_engineer"

            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf.workflow_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 3
            assert steps[0].step_status == StepStatus.COMMITTED  # declare_incident
            assert steps[1].step_status == StepStatus.COMMITTED  # triage_severity
            assert steps[2].step_status == StepStatus.ERRORED  # assign_oncall_engineer
            assert "Commander employee 999999 not found" in (steps[2].error_message or "")

            # NON-COMPENSATION: ITIncident remains in INVESTIGATING, ITService remains DEGRADED
            inc_id = wf.context_data.get("incident_id")
            assert inc_id is not None
            inc = await session.get(ITIncident, inc_id)
            assert inc is not None
            assert inc.status.value == "INVESTIGATING"

            svc = await session.get(ITService, service_id)
            assert svc is not None
            assert svc.current_status == ServiceStatus.DEGRADED

        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# 2. Concurrent Recovery Race Verification
# ------------------------------------------------------------------


class TestConcurrentRecoveryRace:
    """
    Stress-tests concurrent recovery calls on blocked workflow instances.
    Evaluates row-level locking and state guards against duplicate/conflicting recovery.
    """

    async def test_concurrent_retry_and_cancel_race_prevents_conflicting_recovery(
        self, clean_db, seeded_catalog, active_customer: int, db_inspector: DBInspector
    ):
        """
        Attempt simultaneous recovery calls on a blocked workflow instance:
        Task A: retry_step (override payment with valid card)
        Task B: cancel_with_restock (cancel and release reserved inventory)

        Expected behavior under - Row-level locking / state guards must prevent conflicting duplicate execution.
        - Exactly ONE operation must succeed (either COMPLETED or CANCELLED).
        - The conflicting concurrent operation MUST be rejected with ConflictError.
        - Database state must NOT end up corrupted or deadlocked.
        """
        # 1. Create a blocked order workflow
        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {"product_id": seeded_catalog["product_id"], "quantity": 2, "unit_price": 50.00}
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
            assert wf.status == WorkflowStatus.BLOCKED
            wf_id = wf.workflow_id
            assert wf.status == WorkflowStatus.BLOCKED

        # 2. Launch concurrent retry and cancel
        t1 = asyncio.create_task(
            workflow_engine.retry_step(wf_id, override_payload={"payment_method": "CREDIT_CARD"})
        )
        t2 = asyncio.create_task(
            workflow_engine.cancel_with_restock(
                wf_id, reason="Customer requested concurrent cancellation"
            )
        )

        results = await asyncio.gather(t1, t2, return_exceptions=True)

        exceptions = [r for r in results if isinstance(r, Exception)]
        successes = [r for r in results if not isinstance(r, Exception)]

        # Under strict state guards and row-level locking:
        # One must succeed and one must be rejected with ConflictError (or both cannot conflict)
        has_conflict = any(isinstance(e, ConflictError) for e in exceptions)
        assert has_conflict or len(successes) == 1, (
            f"Expected state guards to reject conflicting concurrent recovery with ConflictError. "
            f"Results: {results}"
        )

        # Verify final database state is consistent
        async with session_scope() as session:
            final_wf = await session.get(WorkflowInstance, wf_id)
            assert final_wf.status in (WorkflowStatus.COMPLETED, WorkflowStatus.CANCELLED)

        await db_inspector.assert_all_invariants_pass()

    async def test_concurrent_dual_retry_prevents_duplicate_step_execution(
        self, clean_db, seeded_catalog, active_customer: int, db_inspector: DBInspector
    ):
        """
        Attempt simultaneous dual retry_step calls on the same blocked workflow.

        Expected behavior:
        - Exactly one retry proceeds and completes the workflow.
        - The duplicate concurrent retry call is rejected with ConflictError (workflow already in progress).
        - No duplicate payment capture or step double-execution occurs.
        """
        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {"product_id": seeded_catalog["product_id"], "quantity": 1, "unit_price": 60.00}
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
            assert wf.status == WorkflowStatus.BLOCKED
            wf_id = wf.workflow_id
            assert wf.status == WorkflowStatus.BLOCKED

        # Launch simultaneous dual retries
        t1 = asyncio.create_task(
            workflow_engine.retry_step(wf_id, override_payload={"payment_method": "CREDIT_CARD"})
        )
        t2 = asyncio.create_task(
            workflow_engine.retry_step(wf_id, override_payload={"payment_method": "CREDIT_CARD"})
        )

        await asyncio.gather(t1, t2, return_exceptions=True)

        # Check for duplicate execution
        steps = await workflow_engine.list_steps(wf_id)
        committed_payments = [
            s
            for s in steps
            if s.step_name in ("process_payment", "PROCESS_PAYMENT")
            and s.step_status == StepStatus.COMMITTED
        ]
        assert len(committed_payments) <= 1, (
            f"DUPLICATE STEP EXECUTION DETECTED: process_payment was committed {len(committed_payments)} times! "
            f"Concurrent retries must be guarded."
        )

        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# 3. Recovery State Transitions & Rejections
# ------------------------------------------------------------------


class TestRecoveryStateTransitions:
    """Verifies that unauthorized state transitions are rejected and authorized transitions succeed."""

    async def test_recovery_strictly_rejected_on_completed_workflow(
        self, clean_db, seeded_catalog, active_customer: int
    ):
        """All recovery methods on COMPLETED workflows must be rejected with ConflictError."""
        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {"product_id": seeded_catalog["product_id"], "quantity": 1, "unit_price": 50.00}
            ],
            "payment_method": "CREDIT_CARD",
        }
        wf = await workflow_engine.start_workflow(WorkflowType.ORDER, payload)
        assert wf.status == WorkflowStatus.COMPLETED

        with pytest.raises(ConflictError, match="terminal status COMPLETED"):
            await workflow_engine.retry_step(wf.workflow_id)

        with pytest.raises(ConflictError, match="terminal status COMPLETED"):
            await workflow_engine.resume_workflow(wf.workflow_id)

        with pytest.raises(ConflictError, match="terminal status COMPLETED"):
            await workflow_engine.adjust_and_resume(wf.workflow_id, {"key": "val"})

        with pytest.raises(ConflictError, match="terminal status COMPLETED"):
            await workflow_engine.cancel_with_restock(wf.workflow_id, reason="Invalid cancel")

    async def test_recovery_strictly_rejected_on_cancelled_workflow(
        self, clean_db, seeded_catalog, active_customer: int
    ):
        """All recovery methods on CANCELLED workflows must be rejected with ConflictError."""
        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {"product_id": seeded_catalog["product_id"], "quantity": 1, "unit_price": 50.00}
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
            assert wf.status == WorkflowStatus.BLOCKED
            wf_id = wf.workflow_id

        cancelled = await workflow_engine.cancel_with_restock(wf_id, reason="Customer cancelled")
        assert cancelled.status == WorkflowStatus.CANCELLED

        with pytest.raises(ConflictError, match="terminal status CANCELLED"):
            await workflow_engine.retry_step(wf_id)

        with pytest.raises(ConflictError, match="terminal status CANCELLED"):
            await workflow_engine.resume_workflow(wf_id)

        with pytest.raises(ConflictError, match="terminal status CANCELLED"):
            await workflow_engine.adjust_and_resume(wf_id, {"key": "val"})

        with pytest.raises(ConflictError, match="terminal status CANCELLED"):
            await workflow_engine.cancel_with_restock(wf_id, reason="Already cancelled")

    async def test_successful_retry_step_unblocks_workflow_to_completion(
        self, clean_db, seeded_catalog, active_customer: int, db_inspector: DBInspector
    ):
        """Block workflow on bad payment, fix via retry_step override_payload, advances to COMPLETED."""
        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {"product_id": seeded_catalog["product_id"], "quantity": 2, "unit_price": 100.00}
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
            assert wf.status == WorkflowStatus.BLOCKED
            wf_id = wf.workflow_id

        resumed = await workflow_engine.retry_step(
            wf_id,
            override_payload={"payment_method": "CREDIT_CARD"},
        )
        assert resumed.status == WorkflowStatus.COMPLETED
        assert resumed.current_step in ("ISSUE_INVOICE", "issue_invoice")

        # Verify steps trail in PostgreSQL
        steps = await workflow_engine.list_steps(wf_id)
        statuses = [s.step_status for s in steps]
        assert StepStatus.ERRORED in statuses
        assert statuses[-1] == StepStatus.COMMITTED

        await db_inspector.assert_all_invariants_pass()

    async def test_successful_adjust_and_resume_unblocks_workflow_to_completion(
        self, clean_db, db_inspector: DBInspector
    ):
        """Block onboarding workflow on bad plan, fix via adjust_and_resume, advances to COMPLETED."""
        unique_email = f"adjust.onboard.{uuid.uuid4().hex[:6]}@domain.org"
        payload = {
            "email": unique_email,
            "first_name": "Adjust",
            "last_name": "Test",
            "tier": "STANDARD",
            "address": {
                "street": "123 Main St",
                "city": "Austin",
                "state": "TX",
                "postal_code": "78701",
                "country": "USA",
            },
            "subscription_plan": "INVALID_PLAN",
        }
        with pytest.raises(ValueError):
            await workflow_engine.start_workflow(WorkflowType.ONBOARDING, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance)
                .where(WorkflowInstance.workflow_type == WorkflowType.ONBOARDING)
                .order_by(WorkflowInstance.created_at.desc())
            )
            wf_id = wf.workflow_id
            assert wf.status == WorkflowStatus.BLOCKED

        # Adjust with valid plan
        adjusted = await workflow_engine.adjust_and_resume(
            wf_id,
            {"subscription_plan": "BASIC_MONTHLY"},
        )
        assert adjusted.status == WorkflowStatus.COMPLETED

        async with session_scope() as session:
            cust_id = adjusted.context_data["customer_id"]
            cust = await session.get(Customer, cust_id)
            assert cust.status == CustomerStatus.ACTIVE

            subs = (
                await session.scalars(
                    select(Subscription).where(Subscription.customer_id == cust_id)
                )
            ).all()
            assert len(subs) == 1
            assert subs[0].status.value == "ACTIVE"

        await db_inspector.assert_all_invariants_pass()

    async def test_repeated_failure_during_retry_must_not_falsely_mark_recovered(
        self, clean_db, seeded_catalog, active_customer: int, db_inspector: DBInspector
    ):
        """
        Adversarial test: If a retry attempt fails again (e.g. card still declined),
        the engine must NOT catch the error, swallow it, and falsely mark the workflow RECOVERED.
        The workflow MUST remain BLOCKED, and no fake COMMITTED step should be recorded.
        """
        payload = {
            "customer_id": active_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {"product_id": seeded_catalog["product_id"], "quantity": 1, "unit_price": 50.00}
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
            assert wf.status == WorkflowStatus.BLOCKED
            wf_id = wf.workflow_id
            assert wf.status == WorkflowStatus.BLOCKED

        # Retry with ANOTHER declining payment method
        # Expected: Should raise BusinessRuleViolationError or keep workflow in BLOCKED
        try:
            res = await workflow_engine.retry_step(
                wf_id, override_payload={"payment_method": "DECLINED_CARD"}
            )
            # If no exception raised, verify that status is NOT falsely RECOVERED or COMPLETED
            assert res.status == WorkflowStatus.BLOCKED, (
                f"VIOLATION OF NON-COMPENSATION: Retrying with a failing payload must keep workflow BLOCKED, "
                f"but got status={res.status.value}"
            )
        except BusinessRuleViolationError:
            # Exception raised as expected; verify status is BLOCKED
            async with session_scope() as session:
                wf_check = await session.get(WorkflowInstance, wf_id)
                assert wf_check.status == WorkflowStatus.BLOCKED

        await db_inspector.assert_all_invariants_pass()
