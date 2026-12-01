"""Stress tests for repeated failing workflow retries and inventory conservation across cancellations."""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import func, select

from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ConflictError,
    NotFoundError,
)
from enterprisesim.core.models import (
    Customer,
    CustomerAddress,
    CustomerStatus,
    IncidentStatus,
    InventoryLevel,
    ITIncident,
    ITService,
    Order,
    OrderStatus,
    Payment,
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
async def isolated_customer(clean_db, seeded_catalog):
    """Seed an isolated active customer for workflow retry tests."""
    async with session_scope() as session:
        cust = Customer(
            external_ref=f"CUST-CHAL-{uuid.uuid4().hex[:8].upper()}",
            first_name="TestUser",
            last_name="Tester",
            email=f"chal.{uuid.uuid4().hex[:6]}@adversarial.org",
            phone="+1-555-0199",
            status=CustomerStatus.ACTIVE,
        )
        session.add(cust)
        await session.flush()
        return cust.customer_id


class TestWorkflowFailingRetryStress:
    """Deep adversarial verification of failed retry and non-compensation semantics across workflows."""

    async def test_repeated_failing_retries_preserve_blocked_status_and_stock(
        self, clean_db, seeded_catalog, isolated_customer: int, db_inspector: DBInspector
    ):
        """
        Adversarial test:
        1. Start order workflow requesting 7 items with DECLINED_CARD.
        2. Verify failure at step 3 (process_payment), status=BLOCKED.
        3. Verify in PostgreSQL:
           - reserved_qty == 7
           - available_qty == 100 - 7 == 93
           - order.status == STOCK_RESERVED
           - exactly 3 workflow steps (2 COMMITTED, 1 ERRORED)
        4. Attempt Retry 1 with DECLINED_CARD:
           - verify BusinessRuleViolationError raised
           - verify status remains BLOCKED in DB
           - verify reserved_qty is STILL 7 in DB (zero auto-compensation)
           - verify available_qty is STILL 93 in DB
           - verify order.status is STILL STOCK_RESERVED
           - verify workflow_steps has 4 steps (3rd is ERRORED, 4th is ERRORED)
           - verify 0 payment records
        5. Attempt Retry 2 with DECLINED_CARD (attempt 2):
           - verify BusinessRuleViolationError raised
           - verify status remains BLOCKED in DB
           - verify reserved_qty is STILL 7 in DB
           - verify workflow_steps has 5 steps (3 ERRORED)
        6. Attempt Retry 3 with adjust_and_resume using failing card:
           - verify BusinessRuleViolationError raised
           - verify status remains BLOCKED in DB
           - verify reserved_qty is STILL 7 in DB
        7. Now Retry with VALID payment method CREDIT_CARD:
           - verify success, status transitions to COMPLETED
           - verify order.status transitions to FULFILLMENT_QUEUED
           - verify 1 payment record with status SETTLED
        8. Assert all DB invariants pass.
        """
        requested_qty = 7
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        payload = {
            "customer_id": isolated_customer,
            "warehouse_id": wh_id,
            "items": [
                {
                    "product_id": prod_id,
                    "quantity": requested_qty,
                    "unit_price": 45.00,
                }
            ],
            "payment_method": "DECLINED_CARD",
        }

        # Step 1: Initial start fails at process_payment
        with pytest.raises(BusinessRuleViolationError) as exc_info:
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        wf_id = getattr(exc_info.value, "workflow_id", None)
        assert wf_id is not None, "Workflow ID should be attached to exception"

        # Step 2: Direct PostgreSQL Verification after initial failure
        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED, f"Expected BLOCKED, got {wf.status}"
            assert wf.current_step in ("PROCESS_PAYMENT", "process_payment")
            order_id = wf.context_data["order_id"]

            # Check inventory in PostgreSQL
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv is not None
            assert inv.reserved_qty == requested_qty, (
                f"Expected reserved_qty={requested_qty}, got {inv.reserved_qty}"
            )
            assert inv.available_qty == 100 - requested_qty

            # Check order
            order = await session.get(Order, order_id)
            assert order is not None
            assert order.status == OrderStatus.STOCK_RESERVED

            # Check steps
            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 3
            assert steps[0].step_status == StepStatus.COMMITTED
            assert steps[1].step_status == StepStatus.COMMITTED
            assert steps[2].step_status == StepStatus.ERRORED

        # Step 3: Retry Attempt 1 with DECLINED_CARD
        with pytest.raises(BusinessRuleViolationError):
            await workflow_engine.retry_step(
                wf_id,
                override_payload={"payment_method": "DECLINED_CARD"},
            )

        # Direct PostgreSQL Verification after Retry 1
        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status == WorkflowStatus.BLOCKED, (
                f"FAILED: After failing retry 1, status must be BLOCKED, got {wf.status}"
            )

            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv.reserved_qty == requested_qty, (
                f"FAILED: Reserved stock was altered! Expected {requested_qty}, got {inv.reserved_qty}"
            )
            assert inv.available_qty == 100 - requested_qty

            order = await session.get(Order, order_id)
            assert order.status == OrderStatus.STOCK_RESERVED

            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 4, f"Expected 4 step records, got {len(steps)}"
            assert steps[2].step_status == StepStatus.ERRORED
            assert steps[3].step_status == StepStatus.ERRORED

            # Check payments table has 0 rows for this customer
            payments_count = await session.scalar(
                select(func.count())
                .select_from(Payment)
                .where(Payment.customer_id == isolated_customer)
            )
            assert payments_count == 0

        # Step 4: Retry Attempt 2 with another failing card (DECLINED_CARD)
        with pytest.raises(BusinessRuleViolationError):
            await workflow_engine.retry_step(
                wf_id,
                override_payload={"payment_method": "DECLINED_CARD", "attempt": 2},
            )

        # Direct PostgreSQL Verification after Retry 2
        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status == WorkflowStatus.BLOCKED, (
                f"FAILED: After failing retry 2, status must be BLOCKED, got {wf.status}"
            )

            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv.reserved_qty == requested_qty, (
                f"FAILED: Reserved stock was altered! Expected {requested_qty}, got {inv.reserved_qty}"
            )

            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 5
            assert steps[4].step_status == StepStatus.ERRORED

        # Step 5: Retry Attempt 3 with adjust_and_resume using failing card
        with pytest.raises(BusinessRuleViolationError):
            await workflow_engine.adjust_and_resume(
                wf_id,
                updated_payload={"payment_method": "DECLINED_CARD"},
            )

        # Direct PostgreSQL Verification after adjust_and_resume failure
        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status == WorkflowStatus.BLOCKED, (
                f"FAILED: After adjust_and_resume failure, status must be BLOCKED, got {wf.status}"
            )

            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv.reserved_qty == requested_qty, (
                f"FAILED: Reserved stock altered after adjust_and_resume! Expected {requested_qty}, got {inv.reserved_qty}"
            )

        # Step 6: Finally retry with VALID payment method CREDIT_CARD
        res = await workflow_engine.retry_step(
            wf_id,
            override_payload={"payment_method": "CREDIT_CARD"},
        )
        assert res.status == WorkflowStatus.COMPLETED

        # Direct PostgreSQL Verification after successful recovery
        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status == WorkflowStatus.COMPLETED

            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            # After full fulfillment, reserved stock is converted to allocated_qty
            assert inv.reserved_qty == 0
            assert inv.allocated_qty == requested_qty
            assert inv.available_qty == 100 - requested_qty

            order = await session.get(Order, order_id)
            assert order.status == OrderStatus.FULFILLMENT_QUEUED

            payments = (
                await session.scalars(
                    select(Payment).where(Payment.customer_id == isolated_customer)
                )
            ).all()
            assert len(payments) == 1
            assert payments[0].status == "SETTLED"

        # Step 7: Verify all database invariants pass
        await db_inspector.assert_all_invariants_pass()

    async def test_cancelled_workflow_with_restock_releases_inventory(
        self, clean_db, seeded_catalog, isolated_customer: int, db_inspector: DBInspector
    ):
        """
        Adversarial test:
        Verify that ONLY an explicit cancel_with_restock releases the reserved stock.
        Attempting to retry after cancel must fail with ConflictError.
        """
        requested_qty = 10
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        payload = {
            "customer_id": isolated_customer,
            "warehouse_id": wh_id,
            "items": [{"product_id": prod_id, "quantity": requested_qty, "unit_price": 50.00}],
            "payment_method": "DECLINED_CARD",
        }

        with pytest.raises(BusinessRuleViolationError) as exc_info:
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        wf_id = getattr(exc_info.value, "workflow_id", None)
        assert wf_id is not None

        # Verify stock is held
        async with session_scope() as session:
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv.reserved_qty == requested_qty
            assert inv.available_qty == 90

        # Now explicit authorized cancellation with restock
        cancelled_wf = await workflow_engine.cancel_with_restock(
            wf_id, reason="Customer decided not to provide alternative payment"
        )
        assert cancelled_wf.status == WorkflowStatus.CANCELLED

        # Verify in DB: stock is released back to available
        async with session_scope() as session:
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv.reserved_qty == 0
            assert inv.available_qty == 100

        # Attempting retry on CANCELLED workflow must be rejected with ConflictError
        with pytest.raises(ConflictError):
            await workflow_engine.retry_step(
                wf_id, override_payload={"payment_method": "CREDIT_CARD"}
            )

        await db_inspector.assert_all_invariants_pass()

    async def test_resume_workflow_with_failing_payment_preserves_blocked_and_stock(
        self, clean_db, seeded_catalog, isolated_customer: int, db_inspector: DBInspector
    ):
        """
        Adversarial test:
        resume_workflow called on a BLOCKED order workflow where payment still fails:
        1. Must raise BusinessRuleViolationError.
        2. Must leave workflow status as BLOCKED.
        3. Must preserve reserved stock intact in PostgreSQL.
        4. Must NOT create fake COMMITTED step.
        """
        requested_qty = 4
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        payload = {
            "customer_id": isolated_customer,
            "warehouse_id": wh_id,
            "items": [{"product_id": prod_id, "quantity": requested_qty, "unit_price": 50.00}],
            "payment_method": "DECLINED_CARD",
        }

        with pytest.raises(BusinessRuleViolationError) as exc_info:
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        wf_id = getattr(exc_info.value, "workflow_id", None)
        assert wf_id is not None

        # Verify initial failure
        async with session_scope() as session:
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv.reserved_qty == requested_qty
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status == WorkflowStatus.BLOCKED

        # Calling resume_workflow without fixing payment must fail and preserve state
        with pytest.raises(BusinessRuleViolationError):
            await workflow_engine.resume_workflow(wf_id)

        # Direct PostgreSQL check
        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status == WorkflowStatus.BLOCKED, f"Expected BLOCKED, got {wf.status}"

            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv.reserved_qty == requested_qty, (
                f"Reserved stock must remain intact after failed resume, got {inv.reserved_qty}"
            )
            assert inv.available_qty == 100 - requested_qty

            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            # Must NOT have any COMMITTED step for process_payment
            committed_payment_steps = [
                s
                for s in steps
                if s.step_name in ("PROCESS_PAYMENT", "process_payment")
                and s.step_status == StepStatus.COMMITTED
            ]
            assert len(committed_payment_steps) == 0

        # Now resume with valid payment method
        await workflow_engine.resume_workflow(
            wf_id, parameters={"payment_method": "CREDIT_CARD", "simulate_payment_decline": False}
        )

        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status == WorkflowStatus.COMPLETED

        await db_inspector.assert_all_invariants_pass()

    async def test_repeated_failing_retries_on_onboarding_preserves_customer_in_kyc_verified(
        self, clean_db, db_inspector: DBInspector
    ):
        """
        Adversarial test on Onboarding Workflow:
        1. Start onboarding with invalid subscription plan -> fails at activate_subscription.
        2. Verify intermediate customer record and addresses are created and preserved in KYC_VERIFIED.
        3. Attempt Retry 1 with another invalid plan -> raises error, status remains BLOCKED.
        4. Attempt Retry 2 with adjust_and_resume using invalid plan -> raises error, remains BLOCKED.
        5. Verify customer is still in KYC_VERIFIED and no subscriptions exist.
        6. Finally adjust_and_resume with valid plan -> transitions to COMPLETED, customer ACTIVE.
        """
        unique_email = f"customer.onboard.{uuid.uuid4().hex[:6]}@domain.org"
        payload = {
            "email": unique_email,
            "first_name": "Empirical",
            "last_name": "TestUser",
            "tier": "STANDARD",
            "address": {
                "street": "777 Verification Way",
                "city": "Austin",
                "state": "TX",
                "postal_code": "78701",
                "country": "USA",
            },
            "subscription_plan": "INVALID_PLAN_X",
        }
        with pytest.raises(ValueError):
            await workflow_engine.start_workflow(WorkflowType.ONBOARDING, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance)
                .where(WorkflowInstance.workflow_type == WorkflowType.ONBOARDING)
                .order_by(WorkflowInstance.created_at.desc())
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            wf_id = wf.workflow_id
            customer_id = wf.context_data["customer_id"]

            # Intermediate state: Customer created in Step 2 MUST be preserved
            cust = await session.get(Customer, customer_id)
            assert cust is not None
            assert cust.status == CustomerStatus.KYC_VERIFIED

            # Addresses created in Step 3 MUST be preserved
            addrs = (
                await session.scalars(
                    select(CustomerAddress).where(CustomerAddress.customer_id == customer_id)
                )
            ).all()
            assert len(addrs) == 2

            # Zero subscriptions
            subs = (
                await session.scalars(
                    select(Subscription).where(Subscription.customer_id == customer_id)
                )
            ).all()
            assert len(subs) == 0

        # Attempt Failing Retry 1
        with pytest.raises(ValueError):
            await workflow_engine.retry_step(
                wf_id, override_payload={"subscription_plan": "INVALID_PLAN_Y"}
            )

        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status == WorkflowStatus.BLOCKED
            cust = await session.get(Customer, customer_id)
            assert cust.status == CustomerStatus.KYC_VERIFIED

        # Attempt Failing Retry 2 via adjust_and_resume
        with pytest.raises(ValueError):
            await workflow_engine.adjust_and_resume(
                wf_id, updated_payload={"subscription_plan": "INVALID_PLAN_Z"}
            )

        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status == WorkflowStatus.BLOCKED
            cust = await session.get(Customer, customer_id)
            assert cust.status == CustomerStatus.KYC_VERIFIED

        # Successful unblocking via adjust_and_resume with valid plan
        adjusted = await workflow_engine.adjust_and_resume(
            wf_id, updated_payload={"subscription_plan": "BASIC_MONTHLY"}
        )
        assert adjusted.status == WorkflowStatus.COMPLETED

        async with session_scope() as session:
            cust = await session.get(Customer, customer_id)
            assert cust.status == CustomerStatus.ACTIVE
            subs = (
                await session.scalars(
                    select(Subscription).where(Subscription.customer_id == customer_id)
                )
            ).all()
            assert len(subs) == 1
            assert subs[0].status.value == "ACTIVE"

        await db_inspector.assert_all_invariants_pass()

    async def test_repeated_failing_retries_on_replenishment_preserves_po_in_issued(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """
        Adversarial test on Replenishment Workflow:
        1. Start replenishment with simulated QC failure -> fails at receive_warehouse_shipment.
        2. Verify intermediate Purchase Order is created in ISSUED status and stock not updated.
        3. Attempt Retry 1 with failing QC -> raises error, remains BLOCKED, PO remains ISSUED.
        4. Attempt Retry 2 via resume_workflow with failing QC -> raises error, remains BLOCKED.
        5. Finally retry_step without QC failure -> transitions to COMPLETED, PO CLOSED, stock added.
        """
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        payload = {
            "product_id": prod_id,
            "warehouse_id": wh_id,
            "reorder_quantity": 40,
            "simulate_qc_failure": True,
        }

        with pytest.raises(BusinessRuleViolationError):
            await workflow_engine.start_workflow(WorkflowType.REPLENISHMENT, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance)
                .where(WorkflowInstance.workflow_type == WorkflowType.REPLENISHMENT)
                .order_by(WorkflowInstance.created_at.desc())
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            wf_id = wf.workflow_id
            po_id = wf.context_data["po_id"]

            # Intermediate state: PO created in Step 2 MUST be preserved in ISSUED status
            po = await session.get(PurchaseOrder, po_id)
            assert po is not None
            assert po.status == PurchaseOrderStatus.ISSUED

            # Inventory must NOT be incremented
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv.on_hand_qty == 100

        # Attempt Failing Retry 1
        with pytest.raises(BusinessRuleViolationError):
            await workflow_engine.retry_step(wf_id, override_payload={"simulate_qc_failure": True})

        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status == WorkflowStatus.BLOCKED
            po = await session.get(PurchaseOrder, po_id)
            assert po.status == PurchaseOrderStatus.ISSUED

        # Attempt Failing Retry 2 via resume_workflow
        with pytest.raises(BusinessRuleViolationError):
            await workflow_engine.resume_workflow(wf_id, parameters={"simulate_qc_failure": True})

        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status == WorkflowStatus.BLOCKED
            po = await session.get(PurchaseOrder, po_id)
            assert po.status == PurchaseOrderStatus.ISSUED

        # Successful unblocking via retry_step without QC failure
        recovered = await workflow_engine.retry_step(
            wf_id, override_payload={"simulate_qc_failure": False}
        )
        assert recovered.status == WorkflowStatus.COMPLETED

        async with session_scope() as session:
            po = await session.get(PurchaseOrder, po_id)
            assert po.status == PurchaseOrderStatus.CLOSED

            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv.on_hand_qty == 140

        await db_inspector.assert_all_invariants_pass()

    async def test_repeated_failing_retries_on_incident_preserves_blocked_state(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """
        Adversarial test on Incident Workflow:
        1. Start incident workflow with invalid commander_id=999999 -> fails at declare_incident.
        2. Verify workflow freezes strictly in BLOCKED with ERRORED step.
        3. Attempt Retry 1 with invalid commander_id=999998 -> raises NotFoundError, remains BLOCKED.
        4. Attempt Retry 2 via resume_workflow with invalid commander_id=999997 -> raises NotFoundError, remains BLOCKED.
        5. Verify repeated failures append ERRORED steps to workflow_steps audit trail without faking completion.
        6. Finally retry_step with valid commander -> transitions to COMPLETED, incident created and resolved.
        """
        svc_id = seeded_catalog["service_id"]
        valid_emp_id = seeded_catalog["employee_id"]

        payload = {
            "service_id": svc_id,
            "summary": "Core database latency spike",
            "severity": "SEV1",
            "commander_id": 999999,
        }

        with pytest.raises(NotFoundError):
            await workflow_engine.start_workflow(WorkflowType.INCIDENT, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance)
                .where(WorkflowInstance.workflow_type == WorkflowType.INCIDENT)
                .order_by(WorkflowInstance.created_at.desc())
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            wf_id = wf.workflow_id
            assert wf.current_step in ("declare_incident", "DECLARE_INCIDENT")

            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 1
            assert steps[0].step_status == StepStatus.ERRORED

        # Attempt Failing Retry 1
        with pytest.raises(NotFoundError):
            await workflow_engine.retry_step(wf_id, override_payload={"commander_id": 999998})

        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status == WorkflowStatus.BLOCKED

            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 2
            assert steps[1].step_status == StepStatus.ERRORED

        # Attempt Failing Retry 2 via resume_workflow
        with pytest.raises(NotFoundError):
            await workflow_engine.resume_workflow(wf_id, parameters={"commander_id": 999997})

        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status == WorkflowStatus.BLOCKED

            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 3
            assert steps[2].step_status == StepStatus.ERRORED

        # Successful unblocking with valid commander
        resumed = await workflow_engine.retry_step(
            wf_id, override_payload={"commander_id": valid_emp_id}
        )
        assert resumed.status == WorkflowStatus.COMPLETED

        async with session_scope() as session:
            svc = await session.scalar(select(ITService).where(ITService.service_id == svc_id))
            assert svc.current_status == ServiceStatus.OPERATIONAL

            incident_id = resumed.context_data["incident_id"]
            inc = await session.get(ITIncident, incident_id)
            assert inc.status == IncidentStatus.RESOLVED

        await db_inspector.assert_all_invariants_pass()
