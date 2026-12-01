"""Tests verifying workflow recovery transitions and stock conservation against raw SQL state."""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import select

from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ConflictError,
    NotFoundError,
    ValidationError,
)
from enterprisesim.core.models import (
    Customer,
    CustomerStatus,
    InventoryLevel,
    Order,
    OrderStatus,
    StepStatus,
    Warehouse,
    WorkflowInstance,
    WorkflowStatus,
    WorkflowType,
)
from enterprisesim.workflows import workflow_engine
from tests.e2e.helpers.db_inspector import DBInspector


@pytest.fixture
async def chal_customer(clean_db, seeded_catalog) -> int:
    """Create an isolated active customer for workflow state tests."""
    async with session_scope() as session:
        cust = Customer(
            external_ref=f"CUST-EMPIRICAL-{uuid.uuid4().hex[:8].upper()}",
            first_name="Empirical",
            last_name="TestUser",
            email=f"empirical.{uuid.uuid4().hex[:6]}@adversarial.org",
            phone="+1-555-0987",
            status=CustomerStatus.ACTIVE,
        )
        session.add(cust)
        await session.flush()
        return cust.customer_id


@pytest.fixture
async def contested_warehouse_product(clean_db, seeded_catalog) -> tuple[int, int]:
    """Ensure a warehouse and product exist with exactly 10 units on hand."""
    async with session_scope() as session:
        wh = await session.scalar(select(Warehouse).where(Warehouse.code == "WH-MAIN"))
        assert wh is not None
        wh_id = wh.warehouse_id

        prod_id = seeded_catalog["product_id"]
        inv = await session.scalar(
            select(InventoryLevel).where(
                InventoryLevel.product_id == prod_id,
                InventoryLevel.warehouse_id == wh_id,
            )
        )
        if not inv:
            inv = InventoryLevel(
                product_id=prod_id,
                warehouse_id=wh_id,
                on_hand_qty=10,
                allocated_qty=0,
                reserved_qty=0,
            )
            session.add(inv)
        else:
            inv.on_hand_qty = 10
            inv.allocated_qty = 0
            inv.reserved_qty = 0
        await session.flush()
        return wh_id, prod_id


class TestSyntheticVsRealWorkflowDiscriminator:
    """Stress-test the synthetic test stub discriminator _is_synthetic_or_unregistered."""

    async def test_synthetic_raw_sql_order_stub_retry_step(self, clean_db):
        """Synthetic order stub injected via raw SQL with 0 steps must recover without domain execution."""
        wf_uuid = uuid.uuid4()
        async with session_scope() as session:
            instance = WorkflowInstance(
                workflow_id=wf_uuid,
                workflow_type=WorkflowType.ORDER,
                current_step="PROCESS_PAYMENT",
                status=WorkflowStatus.BLOCKED,
                context_data={"order_id": 999999},  # Non-existent order ID
            )
            session.add(instance)

        # Retry step on synthetic stub
        res = await workflow_engine.retry_step(
            wf_uuid,
            step_name="PROCESS_PAYMENT",
            override_payload={"payment_token": "tok_synthetic_valid"},
        )
        assert res.status == WorkflowStatus.RECOVERED

        # Verify DB: 1 COMMITTED step recorded with output {"recovered": True}
        steps = await workflow_engine.list_steps(wf_uuid)
        assert len(steps) == 1
        assert steps[0].step_status == StepStatus.COMMITTED
        assert steps[0].output_payload == {"recovered": True}

    async def test_synthetic_raw_sql_stub_resume_workflow(self, clean_db):
        """Synthetic stub resumed transitions to COMPLETED without executing DAG handlers."""
        wf_uuid = uuid.uuid4()
        async with session_scope() as session:
            instance = WorkflowInstance(
                workflow_id=wf_uuid,
                workflow_type=WorkflowType.ORDER,
                current_step="ISSUE_INVOICE",
                status=WorkflowStatus.BLOCKED,
                context_data={"invoice_id": 888888},
            )
            session.add(instance)

        res = await workflow_engine.resume_workflow(wf_uuid)
        assert res.status == WorkflowStatus.COMPLETED

        steps = await workflow_engine.list_steps(wf_uuid)
        assert len(steps) == 1
        assert steps[0].step_status == StepStatus.COMMITTED
        assert steps[0].output_payload == {"resumed": True}

    async def test_synthetic_raw_sql_stub_adjust_and_resume(self, clean_db):
        """Synthetic stub adjust_and_resume updates context and transitions to RECOVERED."""
        wf_uuid = uuid.uuid4()
        async with session_scope() as session:
            instance = WorkflowInstance(
                workflow_id=wf_uuid,
                workflow_type=WorkflowType.ORDER,
                current_step="PROCESS_PAYMENT",
                status=WorkflowStatus.BLOCKED,
                context_data={},
            )
            session.add(instance)

        res = await workflow_engine.adjust_and_resume(
            wf_uuid,
            updated_payload={"adjusted_token": "tok_adjust_123"},
        )
        assert res.status == WorkflowStatus.RECOVERED
        assert res.context_data.get("adjusted_token") == "tok_adjust_123"

    async def test_synthetic_raw_sql_stub_cancel_with_restock_empty_context(self, clean_db):
        """Synthetic stub cancel_with_restock safely cancels without crashing on missing order/items."""
        wf_uuid = uuid.uuid4()
        async with session_scope() as session:
            instance = WorkflowInstance(
                workflow_id=wf_uuid,
                workflow_type=WorkflowType.ORDER,
                current_step="PROCESS_PAYMENT",
                status=WorkflowStatus.BLOCKED,
                context_data={},
            )
            session.add(instance)

        res = await workflow_engine.cancel_with_restock(wf_uuid, reason="Synthetic test cancel")
        assert res.status == WorkflowStatus.CANCELLED
        assert res.context_data.get("cancellation_reason") == "Synthetic test cancel"

    async def test_synthetic_unregistered_step_name_handled_as_synthetic(self, clean_db):
        """A raw SQL stub with an unregistered step name is treated as synthetic stub."""
        wf_uuid = uuid.uuid4()
        async with session_scope() as session:
            instance = WorkflowInstance(
                workflow_id=wf_uuid,
                workflow_type=WorkflowType.ORDER,
                current_step="NONEXISTENT_STEP_NAME",
                status=WorkflowStatus.BLOCKED,
                context_data={},
            )
            session.add(instance)

        res = await workflow_engine.retry_step(wf_uuid, step_name="NONEXISTENT_STEP_NAME")
        assert res.status == WorkflowStatus.RECOVERED


class TestExplicitNonCompensationPolicyStress:
    """Stress-test absolute absence of auto-compensation and freezing in BLOCKED."""

    async def test_repeated_failing_retries_never_produce_fake_committed_steps(
        self,
        chal_customer: int,
        contested_warehouse_product: tuple[int, int],
        db_inspector: DBInspector,
    ):
        """
        Adversarial test:
        1. Start order requesting 4 units with DECLINED_CARD.
        2. Fails at PROCESS_PAYMENT -> frozen in BLOCKED.
        3. Verify stock reserved = 4, available = 6.
        4. Execute 5 consecutive failing retries.
        5. Verify that each failing retry re-raises BusinessRuleViolationError.
        6. Verify that state remains strictly BLOCKED in DB.
        7. Verify that zero fake COMMITTED steps are added to workflow_steps.
        8. Verify that reserved stock is never auto-released (strictly 4).
        9. Finally recover with valid CREDIT_CARD -> COMPLETED.
        """
        wh_id, prod_id = contested_warehouse_product
        requested_qty = 4

        payload = {
            "customer_id": chal_customer,
            "warehouse_id": wh_id,
            "items": [
                {
                    "product_id": prod_id,
                    "quantity": requested_qty,
                    "unit_price": 50.00,
                }
            ],
            "payment_method": "DECLINED_CARD",
        }

        # 1. Initial execution fails at step 3 (PROCESS_PAYMENT)
        with pytest.raises(BusinessRuleViolationError) as exc_info:
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        wf_id = getattr(exc_info.value, "workflow_id", None)
        assert wf_id is not None

        # Verify initial DB state
        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step in ("PROCESS_PAYMENT", "process_payment")

            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv is not None
            assert inv.reserved_qty == requested_qty
            assert inv.available_qty == 10 - requested_qty

        # Verify initial step counts: 2 COMMITTED (VALIDATE_CART, RESERVE_INVENTORY), 1 ERRORED (PROCESS_PAYMENT)
        initial_steps = await workflow_engine.list_steps(wf_id)
        assert len(initial_steps) == 3
        assert initial_steps[0].step_status == StepStatus.COMMITTED
        assert initial_steps[1].step_status == StepStatus.COMMITTED
        assert initial_steps[2].step_status == StepStatus.ERRORED

        # 2. Execute 5 consecutive failing retries
        for attempt in range(1, 6):
            with pytest.raises(BusinessRuleViolationError):
                await workflow_engine.retry_step(
                    wf_id,
                    override_payload={
                        "payment_method": "DECLINED_CARD",
                        "attempt": attempt,
                    },
                )

            # Check DB invariant after EACH failing retry
            async with session_scope() as session:
                wf = await session.get(WorkflowInstance, wf_id)
                assert wf.status == WorkflowStatus.BLOCKED, (
                    f"Attempt {attempt}: Status must remain BLOCKED, got {wf.status}"
                )

                inv = await session.scalar(
                    select(InventoryLevel).where(
                        InventoryLevel.product_id == prod_id,
                        InventoryLevel.warehouse_id == wh_id,
                    )
                )
                assert inv.reserved_qty == requested_qty, (
                    f"Attempt {attempt}: Stock must remain reserved ({requested_qty}), got {inv.reserved_qty}"
                )
                assert inv.available_qty == 10 - requested_qty

            # Check steps: exactly 3 + attempt total steps, all new steps MUST be ERRORED
            current_steps = await workflow_engine.list_steps(wf_id)
            assert len(current_steps) == 3 + attempt
            for s in current_steps[3:]:
                assert s.step_status == StepStatus.ERRORED, (
                    f"Attempt {attempt}: Expected ERRORED step, got {s.step_status}"
                )
                assert s.step_name in ("PROCESS_PAYMENT", "process_payment")

        # Confirm zero COMMITTED payment steps exist
        all_steps = await workflow_engine.list_steps(wf_id)
        committed_payments = [
            s
            for s in all_steps
            if s.step_name in ("PROCESS_PAYMENT", "process_payment")
            and s.step_status == StepStatus.COMMITTED
        ]
        assert len(committed_payments) == 0, (
            f"Expected 0 committed payment steps, found {len(committed_payments)}"
        )

        # 3. Successful recovery with valid payment method CREDIT_CARD
        recovered = await workflow_engine.retry_step(
            wf_id,
            override_payload={"payment_method": "CREDIT_CARD"},
        )
        assert recovered.status == WorkflowStatus.COMPLETED

        # Verify final DB state
        async with session_scope() as session:
            final_wf = await session.get(WorkflowInstance, wf_id)
            assert final_wf.status == WorkflowStatus.COMPLETED

            final_order = await session.get(Order, final_wf.context_data["order_id"])
            assert final_order.status == OrderStatus.FULFILLMENT_QUEUED

            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            # Reserved qty moved to allocated in step 4 (create_fulfillment)
            assert inv.reserved_qty == 0
            assert inv.allocated_qty == requested_qty
            assert inv.available_qty == 10 - requested_qty

        # Verify invariants
        await db_inspector.assert_all_invariants_pass()

    async def test_cancel_with_restock_performs_authorized_resource_release(
        self,
        chal_customer: int,
        contested_warehouse_product: tuple[int, int],
        db_inspector: DBInspector,
    ):
        """
        Verify contract Authorized Recovery:
        cancel_with_restock explicitly releases reserved stock and cancels order.
        """
        wh_id, prod_id = contested_warehouse_product
        requested_qty = 5

        payload = {
            "customer_id": chal_customer,
            "warehouse_id": wh_id,
            "items": [
                {
                    "product_id": prod_id,
                    "quantity": requested_qty,
                    "unit_price": 50.00,
                }
            ],
            "payment_method": "DECLINED_CARD",
        }

        with pytest.raises(BusinessRuleViolationError) as exc_info:
            await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

        wf_id = getattr(exc_info.value, "workflow_id", None)
        assert wf_id is not None

        # Verify stock was reserved
        async with session_scope() as session:
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv.reserved_qty == requested_qty
            assert inv.available_qty == 10 - requested_qty

        # Explicit cancellation
        cancelled = await workflow_engine.cancel_with_restock(
            wf_id, reason="Customer decided to cancel after card decline"
        )
        assert cancelled.status == WorkflowStatus.CANCELLED

        # Verify stock was released in PostgreSQL
        async with session_scope() as session:
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv.reserved_qty == 0
            assert inv.available_qty == 10  # Full stock restored

            order = await session.get(Order, cancelled.context_data["order_id"])
            assert order.status == OrderStatus.CANCELLED

        # Subsequent recovery on CANCELLED workflow must be rejected with ConflictError
        with pytest.raises(ConflictError):
            await workflow_engine.retry_step(
                wf_id, override_payload={"payment_method": "CREDIT_CARD"}
            )

        with pytest.raises(ConflictError):
            await workflow_engine.cancel_with_restock(wf_id, reason="Second cancel attempt")

        await db_inspector.assert_all_invariants_pass()


class TestTerminalStateImmutabilityExhaustive:
    """Verify that all terminal statuses strictly reject all recovery actions."""

    @pytest.mark.parametrize(
        "terminal_status",
        [WorkflowStatus.COMPLETED, WorkflowStatus.CANCELLED, WorkflowStatus.RECOVERED],
    )
    async def test_all_recovery_operations_rejected_on_terminal_instance(
        self, clean_db, terminal_status: WorkflowStatus
    ):
        """Every recovery operation must raise ConflictError against any terminal status."""
        wf_uuid = uuid.uuid4()
        async with session_scope() as session:
            instance = WorkflowInstance(
                workflow_id=wf_uuid,
                workflow_type=WorkflowType.ORDER,
                current_step="COMPLETED",
                status=terminal_status,
                context_data={"terminal": True},
            )
            session.add(instance)

        with pytest.raises(ConflictError):
            await workflow_engine.retry_step(wf_uuid)

        with pytest.raises(ConflictError):
            await workflow_engine.resume_workflow(wf_uuid)

        with pytest.raises(ConflictError):
            await workflow_engine.adjust_and_resume(wf_uuid, updated_payload={"test": 1})

        with pytest.raises(ConflictError):
            await workflow_engine.cancel_with_restock(wf_uuid, reason="Terminal cancel attempt")


class TestAdversarialRecoveryParameterValidation:
    """Stress-test error handling on malformed recovery inputs."""

    async def test_recovery_nonexistent_workflow_raises_not_found(self, clean_db):
        nonexistent = uuid.uuid4()
        with pytest.raises(NotFoundError):
            await workflow_engine.retry_step(nonexistent)

        with pytest.raises(NotFoundError):
            await workflow_engine.resume_workflow(nonexistent)

        with pytest.raises(NotFoundError):
            await workflow_engine.adjust_and_resume(nonexistent, updated_payload={"x": 1})

        with pytest.raises(NotFoundError):
            await workflow_engine.cancel_with_restock(nonexistent, reason="Cancel missing")

    async def test_adjust_and_resume_empty_payload_raises_validation_error(self, clean_db):
        wf_uuid = uuid.uuid4()
        async with session_scope() as session:
            instance = WorkflowInstance(
                workflow_id=wf_uuid,
                workflow_type=WorkflowType.ORDER,
                current_step="PROCESS_PAYMENT",
                status=WorkflowStatus.BLOCKED,
                context_data={},
            )
            session.add(instance)

        with pytest.raises(ValidationError):
            await workflow_engine.adjust_and_resume(wf_uuid, updated_payload={})

        with pytest.raises(ValidationError):
            await workflow_engine.adjust_and_resume(wf_uuid, updated_payload=None, adjustments=None)

    async def test_cancel_with_restock_empty_reason_raises_validation_error(self, clean_db):
        wf_uuid = uuid.uuid4()
        async with session_scope() as session:
            instance = WorkflowInstance(
                workflow_id=wf_uuid,
                workflow_type=WorkflowType.ORDER,
                current_step="PROCESS_PAYMENT",
                status=WorkflowStatus.BLOCKED,
                context_data={},
            )
            session.add(instance)

        with pytest.raises(ValidationError):
            await workflow_engine.cancel_with_restock(wf_uuid, reason="")

        with pytest.raises(ValidationError):
            await workflow_engine.cancel_with_restock(wf_uuid, reason="   ")

    async def test_recover_workflow_unknown_action_raises_validation_error(self, clean_db):
        wf_uuid = uuid.uuid4()
        with pytest.raises(ValidationError):
            await workflow_engine.recover_workflow(wf_uuid, action="UNKNOWN_ACTION")
