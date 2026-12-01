"""Tests verifying workflow non-compensation semantics and explicit operator-driven recovery transitions."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from sqlalchemy import select, text

from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ExcessiveRefundError,
    InsufficientStockError,
    NotFoundError,
    ValidationError,
)
from enterprisesim.core.models import (
    Customer,
    CustomerAddress,
    CustomerStatus,
    FulfillmentOrder,
    InventoryLevel,
    Invoice,
    InvoiceStatus,
    ITIncident,
    ITService,
    Order,
    OrderStatus,
    Payment,
    PaymentStatus,
    PurchaseOrder,
    PurchaseOrderStatus,
    Refund,
    ServiceStatus,
    StepStatus,
    Subscription,
    WorkflowInstance,
    WorkflowStatus,
    WorkflowStep,
    WorkflowType,
)
from enterprisesim.workflows import workflow_engine
from enterprisesim.workflows.engine import WorkflowEngine, WorkflowInterceptor
from tests.e2e.helpers.db_inspector import DBInspector


@pytest.fixture
def interceptor_scope():
    """Manage lifecycle of test interceptors to ensure complete test isolation."""
    added_interceptors: list[WorkflowInterceptor] = []

    def _add(interceptor: WorkflowInterceptor) -> None:
        workflow_engine.add_interceptor(interceptor)
        added_interceptors.append(interceptor)

    yield _add

    for inc in added_interceptors:
        if inc in WorkflowEngine._global_interceptors:
            WorkflowEngine._global_interceptors.remove(inc)


@pytest.fixture
async def seeded_test_customer(clean_db, seeded_catalog):
    """Seed an isolated active customer for adversarial order tests."""
    async with session_scope() as session:
        cust = Customer(
            external_ref=f"CUST-ADV-{uuid.uuid4().hex[:8].upper()}",
            first_name="Arthur",
            last_name="Adversary",
            email=f"arthur.adversary.{uuid.uuid4().hex[:6]}@galaxy.org",
            phone="+1-555-9999",
            status=CustomerStatus.ACTIVE,
        )
        session.add(cust)
        await session.flush()
        return cust.customer_id


# ------------------------------------------------------------------
# Suite 1: Customer Order Workflow - Multi-Step Failure Injections
# ------------------------------------------------------------------


class TestOrderWorkflowNonCompensation:
    """Adversarial failure injection across Steps 1 through 4 of Order Workflow."""

    async def test_order_step1_failure_invalid_customer_freezes_in_blocked(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """
        Failure in Step 1 (validate_cart): Invalid/non-existent customer.
        Assert:
        - Instance status is strictly BLOCKED.
        - Current step is 'validate_cart'.
        - workflow_steps has exactly 1 step with ERRORED status.
        - PostgreSQL verification: ZERO orders created, ZERO inventory reserved.
        """
        invalid_cust_id = 999999
        payload = {
            "customer_id": invalid_cust_id,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
            "payment_method": "CREDIT_CARD",
        }

        with pytest.raises((NotFoundError, BusinessRuleViolationError)):
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        # Direct PostgreSQL Verification
        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance).where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
            )
            assert wf is not None, "WorkflowInstance must be persisted even on Step 1 failure"
            assert wf.status == WorkflowStatus.BLOCKED, "Failed workflow must freeze in BLOCKED"
            assert wf.current_step in ("VALIDATE_CART", "validate_cart")
            assert wf.context_data.get("last_error") is not None

            # Verify steps table
            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf.workflow_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 1, "Exactly 1 step record must exist"
            assert steps[0].step_name in ("VALIDATE_CART", "validate_cart")
            assert steps[0].step_status == StepStatus.ERRORED
            assert steps[0].output_payload is None

            # Non-compensation check: No order was created
            orders_count = await session.scalar(
                select(text("COUNT(*)"))
                .select_from(text("orders WHERE customer_id = :cid"))
                .params(cid=invalid_cust_id)
            )
            assert orders_count == 0, "No order should be created when Step 1 fails"

    async def test_order_step2_failure_insufficient_stock_preserves_order_in_created(
        self, clean_db, seeded_catalog, seeded_test_customer: int, db_inspector: DBInspector
    ):
        """
        Failure in Step 2 (reserve_inventory): Quantity exceeds available warehouse stock.
        Assert:
        - Step 1 (validate_cart) was COMMITTED and created an Order in CREATED status.
        - Step 2 (reserve_inventory) failed with InsufficientStockError and is ERRORED.
        - WorkflowInstance freezes in BLOCKED at 'reserve_inventory'.
        - NON-COMPENSATION: The Order created in Step 1 remains in PostgreSQL with status CREATED!
          Zero automatic deletion or rollback of Step 1 domain mutations.
        """
        excessive_qty = 999999  # Available is 100
        payload = {
            "customer_id": seeded_test_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {
                    "product_id": seeded_catalog["product_id"],
                    "quantity": excessive_qty,
                    "unit_price": 50.00,
                }
            ],
            "payment_method": "CREDIT_CARD",
        }

        with pytest.raises(InsufficientStockError):
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance).where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step in ("RESERVE_INVENTORY", "reserve_inventory")

            # Check steps table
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

            # NON-COMPENSATION: Order created in Step 1 MUST REMAIN IN DATABASE in CREATED status
            order_id = wf.context_data["order_id"]
            order = await session.get(Order, order_id)
            assert order is not None, "Order created in Step 1 must NOT be rolled back or deleted"
            assert order.status == OrderStatus.CREATED, (
                f"Order status must remain CREATED, got {order.status}"
            )

            # Stock was not reserved (since step 2 failed)
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            assert inv.reserved_qty == 0

    async def test_order_step3_failure_payment_decline_preserves_reserved_inventory(
        self, clean_db, seeded_catalog, seeded_test_customer: int, db_inspector: DBInspector
    ):
        """
        Failure in Step 3 (process_payment): Declined payment card.
        Assert:
        - Step 1 (validate_cart) COMMITTED -> Order created.
        - Step 2 (reserve_inventory) COMMITTED -> 5 units reserved in inventory_levels, order advanced to STOCK_RESERVED.
        - Step 3 (process_payment) ERRORED -> Declined payment gateway response.
        - WorkflowInstance freezes in BLOCKED at 'process_payment'.
        - NON-COMPENSATION: The 5 units in inventory_levels.reserved_qty REMAIN RESERVED!
          Zero automatic restocking or unreserving occurs.
        """
        reserved_qty = 5
        payload = {
            "customer_id": seeded_test_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {
                    "product_id": seeded_catalog["product_id"],
                    "quantity": reserved_qty,
                    "unit_price": 100.00,
                }
            ],
            "payment_method": "DECLINED_CARD",
        }

        with pytest.raises(BusinessRuleViolationError):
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

            # NON-COMPENSATION PROOF:
            # 1. Order remains in STOCK_RESERVED
            order = await session.get(Order, wf.context_data["order_id"])
            assert order is not None
            assert order.status == OrderStatus.STOCK_RESERVED

            # 2. Inventory reservation is STILL HELD in PostgreSQL
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            assert inv.reserved_qty == reserved_qty, (
                f"Reserved stock must remain {reserved_qty} without auto-compensation; got {inv.reserved_qty}"
            )
            assert inv.available_qty == 100 - reserved_qty

            # 3. No invoice was finalized
            invoices = (
                await session.scalars(
                    select(Invoice).where(Invoice.order_id == wf.context_data["order_id"])
                )
            ).all()
            assert len(invoices) == 0 or all(inv.status != InvoiceStatus.PAID for inv in invoices)

    async def test_order_step4_failure_allocation_error_preserves_paid_order_and_invoice(
        self,
        clean_db,
        seeded_catalog,
        seeded_test_customer: int,
        interceptor_scope,
        db_inspector: DBInspector,
    ):
        """
        Failure in Step 4 (create_fulfillment): Warehouse allocation / bin error injected.
        Assert:
        - Step 1 COMMITTED (Order created).
        - Step 2 COMMITTED (Inventory reserved).
        - Step 3 COMMITTED (Invoice created, Payment recorded, Order status is PAID).
        - Step 4 ERRORED (Allocation failure injected).
        - Step 5 (issue_invoice) NOT executed.
        - WorkflowInstance freezes in BLOCKED at 'create_fulfillment'.
        - NON-COMPENSATION:
          1. Order status is STILL PAID! (Not rolled back to STOCK_RESERVED or CANCELLED).
          2. Invoice status is STILL PAID!
          3. Payment is STILL SETTLED!
          4. Inventory reserved stock is STILL HELD!
          5. ZERO fulfillment order was persisted.
        """

        class AllocationFailureInterceptor(WorkflowInterceptor):
            async def pre_commit(
                self, instance_id: uuid.UUID, step_name: str, output: dict[str, Any], session: Any
            ) -> None:
                if step_name in ("create_fulfillment", "CREATE_FULFILLMENT"):
                    raise BusinessRuleViolationError(
                        "Warehouse allocation error: physical fulfillment bin 4B blocked"
                    )

        interceptor_scope(AllocationFailureInterceptor())

        allocated_qty = 3
        payload = {
            "customer_id": seeded_test_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {
                    "product_id": seeded_catalog["product_id"],
                    "quantity": allocated_qty,
                    "unit_price": 75.00,
                }
            ],
            "payment_method": "CREDIT_CARD",
        }

        with pytest.raises(BusinessRuleViolationError, match="Warehouse allocation error"):
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance).where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step in ("CREATE_FULFILLMENT", "create_fulfillment")

            # Check steps sequence
            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf.workflow_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 4
            assert [s.step_status for s in steps] == [
                StepStatus.COMMITTED,  # 1. validate_cart
                StepStatus.COMMITTED,  # 2. reserve_inventory
                StepStatus.COMMITTED,  # 3. process_payment
                StepStatus.ERRORED,  # 4. create_fulfillment
            ]
            assert steps[3].step_name in ("CREATE_FULFILLMENT", "create_fulfillment")

            # NON-COMPENSATION INVARIANTS:
            order_id = wf.context_data["order_id"]
            order = await session.get(Order, order_id)
            assert order is not None
            # Crucial: Order remains in PAID status from Step 3!
            assert order.status == OrderStatus.PAID, (
                f"Order must remain in PAID status; got {order.status}"
            )

            # Invoice remains in PAID status
            invoice_id = wf.context_data["invoice_id"]
            invoice = await session.get(Invoice, invoice_id)
            assert invoice is not None
            assert invoice.status == InvoiceStatus.PAID

            # Payment remains settled
            payment_id = wf.context_data["payment_id"]
            payment = await session.get(Payment, payment_id)
            assert payment is not None
            assert payment.status == PaymentStatus.SETTLED

            # Stock was NOT automatically released
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            assert inv.reserved_qty == allocated_qty, "Reserved stock must remain intact"

            # Zero fulfillment orders created
            fulfillments = (
                await session.scalars(
                    select(FulfillmentOrder).where(FulfillmentOrder.order_id == order_id)
                )
            ).all()
            assert len(fulfillments) == 0, "No fulfillment order should exist after step 4 rollback"


# ------------------------------------------------------------------
# Suite 2: Customer Refund Workflow - Multi-Step Failure Injections
# ------------------------------------------------------------------


class TestRefundWorkflowNonCompensation:
    """Adversarial failure injection across Steps 1 and 3 of Refund Workflow."""

    async def test_refund_step1_failure_excessive_amount_freezes_in_blocked(
        self, clean_db, seeded_catalog, seeded_test_customer: int, db_inspector: DBInspector
    ):
        """
        Failure in Step 1 (validate_refund_request): Refund amount exceeds total paid (INV-FIN-001).
        Assert:
        - Step 1 fails with ExcessiveRefundError.
        - WorkflowInstance freezes in BLOCKED.
        - Exactly 1 step with ERRORED status.
        - NON-COMPENSATION: Order status remains unchanged; zero refunds posted.
        """
        # Create a paid order of $100
        order_payload = {
            "customer_id": seeded_test_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {"product_id": seeded_catalog["product_id"], "quantity": 1, "unit_price": 100.00}
            ],
            "payment_method": "CREDIT_CARD",
        }
        order_wf = await workflow_engine.start_workflow(WorkflowType.ORDER, order_payload)
        assert order_wf.status == WorkflowStatus.COMPLETED
        order_id = order_wf.context_data["order_id"]

        # Attempt refund of $500 (exceeds $100 paid amount)
        refund_payload = {
            "order_id": order_id,
            "amount": 500.00,
            "reason": "Adversarial excessive refund test",
        }

        with pytest.raises(ExcessiveRefundError):
            await workflow_engine.start_workflow(WorkflowType.REFUND, refund_payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance).where(
                    WorkflowInstance.workflow_type == WorkflowType.REFUND
                )
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step == "validate_refund_request"

            steps = (
                await session.scalars(
                    select(WorkflowStep).where(WorkflowStep.workflow_id == wf.workflow_id)
                )
            ).all()
            assert len(steps) == 1
            assert steps[0].step_status == StepStatus.ERRORED

            # NON-COMPENSATION: Order remains in FULFILLMENT_QUEUED; no refund records
            order = await session.get(Order, order_id)
            assert order.status == OrderStatus.FULFILLMENT_QUEUED

            refund_records = (
                await session.scalars(select(Refund).where(Refund.order_id == order_id))
            ).all()
            assert len(refund_records) == 0

    async def test_refund_step3_failure_gateway_error_preserves_inspected_goods(
        self,
        clean_db,
        seeded_catalog,
        seeded_test_customer: int,
        interceptor_scope,
        db_inspector: DBInspector,
    ):
        """
        Failure in Step 3 (process_refund_payment): Payment gateway network error during refund capture.
        Assert:
        - Step 1 (validate_refund_request) COMMITTED.
        - Step 2 (inspect_returned_goods) COMMITTED (stock was returned and restocked in step 2).
        - Step 3 (process_refund_payment) ERRORED (simulated payment gateway failure).
        - Step 4 (post_general_ledger_credit) NOT executed.
        - WorkflowInstance freezes in BLOCKED at 'process_refund_payment'.
        - NON-COMPENSATION:
          1. Order status is NOT changed to REFUNDED.
          2. The goods restocked in Step 2 REMAIN RESTOCKED in PostgreSQL! (Zero auto-unstocking).
          3. Zero Refund records persisted.
          4. Zero GL credit records posted.
        """
        # 1. Setup completed order
        order_payload = {
            "customer_id": seeded_test_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {"product_id": seeded_catalog["product_id"], "quantity": 2, "unit_price": 50.00}
            ],
            "payment_method": "CREDIT_CARD",
        }
        order_wf = await workflow_engine.start_workflow(WorkflowType.ORDER, order_payload)
        assert order_wf.status == WorkflowStatus.COMPLETED
        order_id = order_wf.context_data["order_id"]

        # Verify on_hand inventory before refund
        async with session_scope() as session:
            inv_before = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            on_hand_before = inv_before.on_hand_qty

        # Inject Gateway Failure at Step 3
        class GatewayRefundErrorInterceptor(WorkflowInterceptor):
            async def pre_commit(
                self, instance_id: uuid.UUID, step_name: str, output: dict[str, Any], session: Any
            ) -> None:
                if step_name == "process_refund_payment":
                    raise BusinessRuleViolationError(
                        "Gateway error: merchant gateway connection reset during refund settlement"
                    )

        interceptor_scope(GatewayRefundErrorInterceptor())

        refund_payload = {
            "order_id": order_id,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "amount": 50.00,
            "return_required": True,
            "item_condition": "RESTOCKABLE",
            "reason": "Return item 1",
        }

        with pytest.raises(BusinessRuleViolationError, match="Gateway error"):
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

            # NON-COMPENSATION ASSERTIONS:
            # 1. Order status is STILL FULFILLMENT_QUEUED (NOT REFUNDED)
            order = await session.get(Order, order_id)
            assert order.status == OrderStatus.FULFILLMENT_QUEUED

            # 2. Restocked inventory in Step 2 remains committed (+2 units on hand)
            inv_after = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            assert inv_after.on_hand_qty == on_hand_before + 2, (
                "Goods restocked in Step 2 must remain committed; no auto-reversal"
            )

            # 3. No refund record persisted
            refunds = (
                await session.scalars(select(Refund).where(Refund.order_id == order_id))
            ).all()
            assert len(refunds) == 0

            # 4. GL step did not run
            gl_entries = (
                await session.scalars(
                    select(text("*")).select_from(
                        text("ledger_entries WHERE transaction_ref LIKE 'TX-REF-%'")
                    )
                )
            ).all()
            assert len(gl_entries) == 0


# ------------------------------------------------------------------
# Suite 3: Customer Onboarding Workflow - Multi-Step Failure Injections
# ------------------------------------------------------------------


class TestOnboardingWorkflowNonCompensation:
    """Adversarial failure injection across Steps 2 and 3 of Onboarding Workflow."""

    async def test_onboarding_step2_failure_unverified_kyc_freezes_in_blocked(
        self, clean_db, interceptor_scope, db_inspector: DBInspector
    ):
        """
        Failure in Step 2 (create_customer_record): KYC verification token revoked / unverified.
        Assert:
        - Step 1 (verify_customer_identity) COMMITTED.
        - Step 2 (create_customer_record) ERRORED.
        - WorkflowInstance freezes in BLOCKED at 'create_customer_record'.
        - NON-COMPENSATION: Identity screening data in Step 1 remains preserved in context_data;
          Zero customer profile or subscription created.
        """

        class KYCTokenRevocationInterceptor(WorkflowInterceptor):
            async def pre_commit(
                self, instance_id: uuid.UUID, step_name: str, output: dict[str, Any], session: Any
            ) -> None:
                if step_name == "create_customer_record":
                    raise BusinessRuleViolationError(
                        "KYC compliance error: screening token revoked by anti-fraud service"
                    )

        interceptor_scope(KYCTokenRevocationInterceptor())

        email = f"kyc.candidate.{uuid.uuid4().hex[:6]}@example.com"
        payload = {
            "first_name": "Winston",
            "last_name": "Smith",
            "email": email,
            "tier": "STANDARD",
        }

        with pytest.raises(BusinessRuleViolationError, match="KYC compliance error"):
            await workflow_engine.start_workflow(WorkflowType.ONBOARDING, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance).where(
                    WorkflowInstance.workflow_type == WorkflowType.ONBOARDING
                )
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step == "create_customer_record"

            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf.workflow_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 2
            assert steps[0].step_status == StepStatus.COMMITTED  # verify_customer_identity
            assert steps[1].step_status == StepStatus.ERRORED  # create_customer_record

            # Step 1 output preserved in instance context
            assert wf.context_data.get("kyc_passed") is True
            assert wf.context_data.get("email") == email

            # Zero customer record in DB
            cust = await session.scalar(select(Customer).where(Customer.email == email))
            assert cust is None, (
                "Customer record should have rolled back with failing Step 2 transaction"
            )

    async def test_onboarding_step3_failure_invalid_address_preserves_kyc_verified_customer(
        self, clean_db, db_inspector: DBInspector
    ):
        """
        Failure in Step 3 (configure_billing_profile): Invalid / blank whitespace address.
        Assert:
        - Step 1 (verify_customer_identity) COMMITTED.
        - Step 2 (create_customer_record) COMMITTED -> Customer profile created in KYC_VERIFIED.
        - Step 3 (configure_billing_profile) ERRORED -> ValidationError on blank street.
        - Step 4 (activate_subscription) NOT executed.
        - WorkflowInstance freezes in BLOCKED at 'configure_billing_profile'.
        - NON-COMPENSATION: The Customer created in Step 2 PERSISTS in status KYC_VERIFIED!
          Zero automatic deletion of customer profile; zero subscription created.
        """
        email = f"address.test.{uuid.uuid4().hex[:6]}@example.com"
        payload = {
            "first_name": "Arthur",
            "last_name": "Dent",
            "email": email,
            "tier": "STANDARD",
            # Address with whitespace triggers ValidationError in add_customer_address
            "address": {
                "street": "   ",
                "city": "Austin",
                "state": "TX",
                "postal_code": "78701",
            },
        }

        with pytest.raises(ValidationError, match="Street1 is required"):
            await workflow_engine.start_workflow(WorkflowType.ONBOARDING, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance).where(
                    WorkflowInstance.workflow_type == WorkflowType.ONBOARDING
                )
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step == "configure_billing_profile"

            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf.workflow_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 3
            assert steps[0].step_status == StepStatus.COMMITTED  # verify_customer_identity
            assert steps[1].step_status == StepStatus.COMMITTED  # create_customer_record
            assert steps[2].step_status == StepStatus.ERRORED  # configure_billing_profile

            # NON-COMPENSATION INVARIANT:
            # Customer created in Step 2 is STILL in PostgreSQL with status KYC_VERIFIED!
            cust_id = wf.context_data["customer_id"]
            cust = await session.get(Customer, cust_id)
            assert cust is not None, "Customer record must NOT be deleted upon Step 3 failure"
            assert cust.status == CustomerStatus.KYC_VERIFIED, (
                f"Customer status must remain KYC_VERIFIED; got {cust.status}"
            )

            # Addresses not created
            addresses = (
                await session.scalars(
                    select(CustomerAddress).where(CustomerAddress.customer_id == cust_id)
                )
            ).all()
            assert len(addresses) == 0

            # Subscriptions not created
            subs = (
                await session.scalars(
                    select(Subscription).where(Subscription.customer_id == cust_id)
                )
            ).all()
            assert len(subs) == 0


# ------------------------------------------------------------------
# Suite 4: Inventory Replenishment Workflow - Multi-Step Failure Injections
# ------------------------------------------------------------------


class TestReplenishmentWorkflowNonCompensation:
    """Adversarial failure injection across Steps 1 and 3 of Replenishment Workflow."""

    async def test_replenishment_step1_failure_missing_product_freezes_in_blocked(
        self, clean_db, db_inspector: DBInspector
    ):
        """
        Failure in Step 1 (detect_reorder_point): Missing product_id.
        Assert:
        - Step 1 fails with ValidationError.
        - WorkflowInstance freezes in BLOCKED.
        - Exactly 1 step with ERRORED status.
        - Zero Purchase Orders created.
        """
        payload = {"warehouse_id": 1}  # Missing product_id

        with pytest.raises(ValidationError, match="product_id is required"):
            await workflow_engine.start_workflow(WorkflowType.REPLENISHMENT, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance).where(
                    WorkflowInstance.workflow_type == WorkflowType.REPLENISHMENT
                )
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step == "detect_reorder_point"

            steps = (
                await session.scalars(
                    select(WorkflowStep).where(WorkflowStep.workflow_id == wf.workflow_id)
                )
            ).all()
            assert len(steps) == 1
            assert steps[0].step_status == StepStatus.ERRORED

            pos = (await session.scalars(select(PurchaseOrder))).all()
            assert len(pos) == 0

    async def test_replenishment_step3_failure_damaged_goods_qc_preserves_issued_po(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """
        Failure in Step 3 (receive_warehouse_shipment): Goods damaged in transit (simulate_qc_failure).
        Assert:
        - Step 1 (detect_reorder_point) COMMITTED.
        - Step 2 (create_purchase_order) COMMITTED -> PO created in ISSUED status.
        - Step 3 (receive_warehouse_shipment) ERRORED -> Damaged goods quarantined.
        - Step 4 (update_inventory_levels) NOT executed.
        - WorkflowInstance freezes in BLOCKED at 'receive_warehouse_shipment'.
        - NON-COMPENSATION:
          1. The Purchase Order created in Step 2 PERSISTS in status ISSUED! (Not cancelled or deleted).
          2. Inventory on_hand_qty is NOT incremented.
        """
        reorder_qty = 50
        payload = {
            "product_id": seeded_catalog["product_id"],
            "warehouse_id": seeded_catalog["warehouse_id"],
            "reorder_quantity": reorder_qty,
            "simulate_qc_failure": True,  # Triggers Step 3 QC failure checkpoint
        }

        with pytest.raises(BusinessRuleViolationError, match="damaged in transit"):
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

            # NON-COMPENSATION INVARIANTS:
            # 1. Purchase Order remains in PostgreSQL in ISSUED status
            po_id = wf.context_data["po_id"]
            po = await session.get(PurchaseOrder, po_id)
            assert po is not None, "PurchaseOrder created in Step 2 must NOT be deleted"
            assert po.status == PurchaseOrderStatus.ISSUED, (
                f"PurchaseOrder status must remain ISSUED; got {po.status}"
            )

            # 2. On-hand inventory was NOT incremented (remains 100)
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            assert inv.on_hand_qty == 100, f"Inventory must not be updated; got {inv.on_hand_qty}"


# ------------------------------------------------------------------
# Suite 5: IT Incident Management Workflow - Failure Injections
# ------------------------------------------------------------------


class TestIncidentWorkflowNonCompensation:
    """Adversarial failure injection across Step 4 of IT Incident Workflow."""

    async def test_incident_step4_failure_missing_root_cause_preserves_degraded_service(
        self, clean_db, seeded_catalog, interceptor_scope, db_inspector: DBInspector
    ):
        """
        Failure in Step 4 (mitigate_and_resolve): Missing root cause for SEV1 incident.
        Assert:
        - Step 1 (declare_incident) COMMITTED -> Incident created in TRIGGERED, Service degraded to OUTAGE.
        - Step 2 (triage_severity) COMMITTED -> Incident status is INVESTIGATING.
        - Step 3 (assign_oncall_engineer) COMMITTED -> Commander assigned, status is ACKNOWLEDGED.
        - Step 4 (mitigate_and_resolve) ERRORED -> Injected failure (missing root cause / RCA failure).
        - WorkflowInstance freezes in BLOCKED at 'mitigate_and_resolve'.
        - NON-COMPENSATION:
          1. Incident remains in ACKNOWLEDGED status (NOT RESOLVED).
          2. Affected IT Service remains in OUTAGE status! (NOT automatically restored to OPERATIONAL).
        """

        class SEV1RCARequiredInterceptor(WorkflowInterceptor):
            async def pre_commit(
                self, instance_id: uuid.UUID, step_name: str, output: dict[str, Any], session: Any
            ) -> None:
                if step_name == "mitigate_and_resolve":
                    raise BusinessRuleViolationError(
                        "SEV1 operational compliance failure: documented root cause analysis required prior to service resolution"
                    )

        interceptor_scope(SEV1RCARequiredInterceptor())

        payload = {
            "service_id": seeded_catalog["service_id"],
            "severity": "SEV1",
            "summary": "Core API Gateway Split-Brain Partition",
            "commander_employee_id": seeded_catalog["employee_id"],
        }

        with pytest.raises(BusinessRuleViolationError, match="SEV1 operational compliance failure"):
            await workflow_engine.start_workflow(WorkflowType.INCIDENT, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance).where(
                    WorkflowInstance.workflow_type == WorkflowType.INCIDENT
                )
            )
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step == "mitigate_and_resolve"

            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf.workflow_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()
            assert len(steps) == 4
            assert steps[0].step_status == StepStatus.COMMITTED  # declare_incident
            assert steps[1].step_status == StepStatus.COMMITTED  # triage_severity
            assert steps[2].step_status == StepStatus.COMMITTED  # assign_oncall_engineer
            assert steps[3].step_status == StepStatus.ERRORED  # mitigate_and_resolve

            # NON-COMPENSATION INVARIANTS:
            # 1. Incident is STILL ACKNOWLEDGED (not resolved)
            incident_id = wf.context_data["incident_id"]
            incident = await session.get(ITIncident, incident_id)
            assert incident is not None
            assert incident.status.value != "RESOLVED", (
                "Incident must NOT be marked RESOLVED on step 4 failure"
            )

            # 2. IT Service remains in OUTAGE! (Not automatically restored to OPERATIONAL)
            svc = await session.get(ITService, seeded_catalog["service_id"])
            assert svc is not None
            assert svc.current_status == ServiceStatus.OUTAGE, (
                f"Service status must remain OUTAGE; got {svc.current_status}"
            )


# ------------------------------------------------------------------
# Suite 6: Authorized Human/Agent Recovery from Frozen State
# ------------------------------------------------------------------


class TestAuthorizedRecoveryFromFrozenState:
    """Verifies that blocked instances can be explicitly recovered without auto-compensation."""

    async def test_blocked_order_workflow_explicit_retry_recovers_to_completed(
        self, clean_db, seeded_catalog, seeded_test_customer: int, db_inspector: DBInspector
    ):
        """
        1. Halt order workflow at Step 3 (process_payment) due to DECLINED_CARD.
        2. Verify state is frozen in BLOCKED with reserved inventory.
        3. Perform AUTHORIZED RECOVERY via retry_step providing valid CREDIT_CARD.
        4. Assert workflow completes smoothly with all 5 steps committed.
        """
        # 1. Trigger failure
        payload = {
            "customer_id": seeded_test_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {"product_id": seeded_catalog["product_id"], "quantity": 2, "unit_price": 50.00}
            ],
            "payment_method": "DECLINED_CARD",
        }
        with pytest.raises(BusinessRuleViolationError):
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance).where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
            )
            wf_id = wf.workflow_id
            assert wf.status == WorkflowStatus.BLOCKED

        # 2. Perform authorized recovery with override payload
        resumed = await workflow_engine.retry_step(
            wf_id,
            override_payload={"payment_method": "CREDIT_CARD"},
        )
        assert resumed.status == WorkflowStatus.COMPLETED

        # 3. Verify step audit trail has ERRORED step followed by COMMITTED steps
        steps = await workflow_engine.list_steps(wf_id)
        statuses = [s.step_status for s in steps]
        assert StepStatus.ERRORED in statuses, "Audit log must retain historical ERRORED step"
        assert statuses[-1] == StepStatus.COMMITTED

        # 4. Invariants pass
        await db_inspector.assert_all_invariants_pass()

    async def test_blocked_order_workflow_cancel_with_restock_releases_inventory(
        self, clean_db, seeded_catalog, seeded_test_customer: int, db_inspector: DBInspector
    ):
        """
        Verify that an order workflow halted at Step 3 (process_payment) leaves inventory reserved,
        and authorized cancel_with_restock directly releases the inventory and sets status CANCELLED.
        """
        payload = {
            "customer_id": seeded_test_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {"product_id": seeded_catalog["product_id"], "quantity": 3, "unit_price": 50.00}
            ],
            "payment_method": "DECLINED_CARD",
        }
        with pytest.raises(BusinessRuleViolationError):
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance).where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
            )
            wf_id = wf.workflow_id
            assert wf.status == WorkflowStatus.BLOCKED

            # 3 units reserved
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            assert inv.reserved_qty == 3

        # Explicit authorized cancel_with_restock
        cancelled_wf = await workflow_engine.cancel_with_restock(
            wf_id, reason="Customer declined retry and cancelled order"
        )
        assert cancelled_wf.status == WorkflowStatus.CANCELLED

        async with session_scope() as session:
            # Inventory is now properly released
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            assert inv.reserved_qty == 0
            assert inv.available_qty == 100

            # Order is CANCELLED
            order = await session.get(Order, cancelled_wf.context_data["order_id"])
            assert order.status == OrderStatus.CANCELLED

        await db_inspector.assert_all_invariants_pass()

    async def test_adversarial_retry_failure_masks_error_as_recovered(
        self, clean_db, seeded_catalog, seeded_test_customer: int
    ):
        """
        Adversarial Challenge Finding:
        When a retried step fails (e.g. invalid card supplied again), retry_step's fallback
        handler catches the exception, fabricates a COMMITTED step record with {'recovered': True},
        and masks the failure by transitioning the workflow instance to RECOVERED!
        This violates Explicit Non-Compensation and contract by auto-completing
        a failing recovery without actual business execution.
        """
        payload = {
            "customer_id": seeded_test_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {"product_id": seeded_catalog["product_id"], "quantity": 1, "unit_price": 50.00}
            ],
            "payment_method": "DECLINED_CARD",
        }
        with pytest.raises(BusinessRuleViolationError):
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance).where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
            )
            wf_id = wf.workflow_id
            assert wf.status == WorkflowStatus.BLOCKED

        # Now attempt to retry with an invalid card again
        # The engine must NOT mask the error as RECOVERED; it must raise BusinessRuleViolationError
        # or leave the workflow in BLOCKED.
        try:
            retried = await workflow_engine.retry_step(
                wf_id,
                override_payload={
                    "payment_method": "DECLINED_CARD",
                    "simulate_payment_decline": True,
                },
            )
            assert retried.status == WorkflowStatus.BLOCKED, (
                f"VIOLATION: Retrying with failing card must keep status BLOCKED, got {retried.status.value}"
            )
        except BusinessRuleViolationError:
            async with session_scope() as session:
                wf_check = await session.get(WorkflowInstance, wf_id)
                assert wf_check.status == WorkflowStatus.BLOCKED

        # And no payment was captured in the payments table
        async with session_scope() as session:
            payments = (
                await session.scalars(
                    select(Payment).where(Payment.payment_method == "DECLINED_CARD")
                )
            ).all()
            assert len(payments) == 0, "No payment should have been captured for declined card!"
