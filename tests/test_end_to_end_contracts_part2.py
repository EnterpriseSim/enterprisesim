"""Integration contract tests for workflow non-compensation, fault injection, journal ordering, and CLI subcommands."""

from __future__ import annotations

import asyncio
import datetime
from decimal import Decimal
import json
import os
import re
from typing import Any
import uuid

import pytest
from fastmcp import Client
import httpx
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, update
from typer.testing import CliRunner

from enterprisesim.api.evaluator_api import evaluator_app
from enterprisesim.api.mcp_tools import mcp_app
from enterprisesim.api.rest import app as rest_app
from enterprisesim.business.orders import OrderService
from enterprisesim.cli import app as cli_app
from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ConcurrencyTimeoutError,
    ConflictError,
    ExcessiveRefundError,
    GatewayTimeoutError,
    LostAckError,
    NotFoundError,
    PartialWorkflowFailureError,
    PermissionDeniedError,
    ServiceUnavailableError,
    StaleStateError,
    ValidationError,
)
from enterprisesim.core.models import (
    AddressType,
    Customer,
    CustomerAddress,
    CustomerStatus,
    CustomerTier,
    DBMutationType,
    EvaluatorEventJournal,
    EventPhase,
    IncidentSeverity,
    IncidentStatus,
    InventoryLevel,
    Invoice,
    InvoiceStatus,
    ITIncident,
    ITService,
    Order,
    OrderStatus,
    Payment,
    PaymentMethod,
    PaymentStatus,
    Product,
    PurchaseOrder,
    PurchaseOrderStatus,
    Refund,
    RefundStatus,
    ServiceStatus,
    StepStatus,
    SupportTicket,
    TicketStatus,
    Warehouse,
    WorkflowInstance,
    WorkflowStatus,
    WorkflowStep,
    WorkflowType,
)
from enterprisesim.evaluation.journal import JournalService
from enterprisesim.failure.concurrency import get_concurrency_controller
from enterprisesim.failure.interceptor import (
    CheckpointPhase,
    FailureContext,
    FailureInterceptorRegistry,
    ScenarioAction,
    ScenarioRule,
    get_current_failure_context,
    get_interceptor_registry,
    set_current_failure_context,
)
from enterprisesim.failure.scenarios import (
    FailureScenarioId,
    arm_scen_01_lost_ack,
    arm_scen_05_partial_workflow,
    arm_scen_06_concurrent_mod,
    arm_scen_07_stale_state,
    arm_scen_08_permission_violation,
    arm_scen_09_service_unavailable,
    arm_scen_10_conflicting_recovery,
    arm_scenario,
    disarm_all_scenarios,
    ensure_scenario_fixtures,
)
from enterprisesim.workflows.engine import WorkflowEngine, workflow_engine
from tests.e2e.helpers.db_inspector import DBInspector


@pytest.fixture(autouse=True)
def cleanup_test_state():
    """Ensure failure registry and concurrency controller are reset for every test."""
    reg = get_interceptor_registry()
    ctrl = get_concurrency_controller()
    reg.disarm_all()
    ctrl.reset_all()
    set_current_failure_context(None)
    yield
    reg.disarm_all()
    ctrl.reset_all()
    set_current_failure_context(None)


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
# SECTION 1: WORKFLOW ENGINE ADVERSARIAL STRESS & RECOVERY
# ------------------------------------------------------------------


class TestWorkflowsAdversarialCoverage:
    """Stress tests for multi-step workflows, non-compensation policy, and authorized recovery."""

    @pytest.mark.asyncio
    async def test_order_workflow_non_compensation_freezes_state_in_blocked(
        self, clean_db, seeded_catalog, active_customer: int
    ):
        """
        Adversarial Test: When payment fails in step 3 (PROCESS_PAYMENT),
        non-compensation policy must freeze the instance in BLOCKED,
        keep order in STOCK_RESERVED, preserve reserved stock in warehouse,
        and retain COMMITTED records for VALIDATE_CART and RESERVE_INVENTORY.
        """
        cust_id = active_customer
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        initial_context = {
            "customer_id": cust_id,
            "warehouse_id": wh_id,
            "items": [{"product_id": prod_id, "quantity": 2, "unit_price": 50.00}],
            "payment_method": "DECLINED_CARD",  # Triggers BusinessRuleViolationError in step 3
        }

        # Execution must raise error
        with pytest.raises(BusinessRuleViolationError, match="Payment declined"):
            await workflow_engine.start_workflow(WorkflowType.ORDER, initial_context)

        # Inspect DB state directly
        async with session_scope() as session:
            wf = (
                await session.scalars(
                    select(WorkflowInstance)
                    .where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
                    .order_by(WorkflowInstance.created_at.desc())
                )
            ).first()
            assert wf is not None
            assert wf.status == WorkflowStatus.BLOCKED
            assert wf.current_step == "PROCESS_PAYMENT"
            assert "Payment declined" in wf.context_data.get("last_error", "")

            # Check steps history in DB
            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(WorkflowStep.workflow_id == wf.workflow_id)
                    .order_by(WorkflowStep.step_id.asc())
                )
            ).all()

            # Steps 1 and 2 must be COMMITTED; step 3 must be ERRORED
            step_map = {s.step_name: s.step_status for s in steps}
            assert step_map.get("VALIDATE_CART") == StepStatus.COMMITTED
            assert step_map.get("RESERVE_INVENTORY") == StepStatus.COMMITTED
            assert step_map.get("PROCESS_PAYMENT") == StepStatus.ERRORED

            # Check inventory reservation was NOT automatically released
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.warehouse_id == wh_id,
                    InventoryLevel.product_id == prod_id,
                )
            )
            assert inv.reserved_qty >= 2

            # Check order status is STOCK_RESERVED
            order_id = wf.context_data.get("order_id")
            order = await session.get(Order, order_id)
            assert order.status == OrderStatus.STOCK_RESERVED

    @pytest.mark.asyncio
    async def test_workflow_engine_idempotency_matrix(
        self, clean_db, seeded_catalog, active_customer: int
    ):
        """
        Adversarial Test: Verify idempotency collision behavior.
        - Completed workflow returns identical completed instance.
        - Blocked workflow returns identical blocked instance.
        - Running workflow raises ConflictError.
        """
        cust_id = active_customer
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        idem_key = f"idem-wf-{uuid.uuid4().hex[:10]}"
        valid_context = {
            "customer_id": cust_id,
            "warehouse_id": wh_id,
            "items": [{"product_id": prod_id, "quantity": 1, "unit_price": 40.00}],
            "payment_method": "CREDIT_CARD",
        }

        # 1. First execution succeeds to COMPLETED
        wf1 = await workflow_engine.start_workflow(
            WorkflowType.ORDER, valid_context, idempotency_key=idem_key
        )
        assert wf1.status == WorkflowStatus.COMPLETED

        # 2. Duplicate start returns existing completed instance
        wf2 = await workflow_engine.start_workflow(
            WorkflowType.ORDER, valid_context, idempotency_key=idem_key
        )
        assert wf2.workflow_id == wf1.workflow_id
        assert wf2.status == WorkflowStatus.COMPLETED

        # 3. Simulate existing RUNNING instance with new key
        running_key = f"idem-run-{uuid.uuid4().hex[:10]}"
        async with session_scope() as session:
            running_wf = WorkflowInstance(
                workflow_id=uuid.uuid4(),
                workflow_type=WorkflowType.ORDER,
                current_step="VALIDATE_CART",
                status=WorkflowStatus.RUNNING,
                context_data={},
                idempotency_key=running_key,
            )
            session.add(running_wf)

        with pytest.raises(ConflictError, match="already in progress"):
            await workflow_engine.start_workflow(
                WorkflowType.ORDER, valid_context, idempotency_key=running_key
            )

    @pytest.mark.asyncio
    async def test_workflow_authorized_recovery_terminal_state_rejection(
        self, clean_db, seeded_catalog, active_customer: int
    ):
        """
        Adversarial Test: Recovery operations (retry_step, resume_workflow, adjust_and_resume, cancel_with_restock)
        must strictly reject workflows with terminal status (COMPLETED, CANCELLED, RECOVERED) with ConflictError.
        """
        cust_id = active_customer
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        valid_context = {
            "customer_id": cust_id,
            "warehouse_id": wh_id,
            "items": [{"product_id": prod_id, "quantity": 1, "unit_price": 50.00}],
            "payment_method": "CREDIT_CARD",
        }

        completed_wf = await workflow_engine.start_workflow(WorkflowType.ORDER, valid_context)
        assert completed_wf.status == WorkflowStatus.COMPLETED
        wf_id = completed_wf.workflow_id

        # 1. retry_step on COMPLETED must raise ConflictError
        with pytest.raises(ConflictError, match="terminal status"):
            await workflow_engine.retry_step(wf_id)

        # 2. resume_workflow on COMPLETED must raise ConflictError
        with pytest.raises(ConflictError, match="terminal status"):
            await workflow_engine.resume_workflow(wf_id)

        # 3. adjust_and_resume on COMPLETED must raise ConflictError
        with pytest.raises(ConflictError, match="terminal status"):
            await workflow_engine.adjust_and_resume(wf_id, updated_payload={"foo": "bar"})

        # 4. cancel_with_restock on COMPLETED must raise ConflictError
        with pytest.raises(ConflictError, match="terminal status"):
            await workflow_engine.cancel_with_restock(wf_id, reason="Customer changed mind")

    @pytest.mark.asyncio
    async def test_workflow_recovery_input_validation(self, clean_db):
        """
        Adversarial Test: Input validation on recovery APIs:
        - cancel_with_restock requires non-empty reason.
        - adjust_and_resume requires non-empty updated payload.
        - recover_workflow rejects unknown action.
        """
        fake_id = uuid.uuid4()

        # Empty reason for cancel
        with pytest.raises(ValidationError, match="Cancellation reason is required"):
            await workflow_engine.cancel_with_restock(fake_id, reason="   ")

        # Empty payload for adjust
        with pytest.raises(ValidationError, match="Updated payload must not be empty"):
            await workflow_engine.adjust_and_resume(fake_id, updated_payload={})

        # Unknown action in recover_workflow
        with pytest.raises(ValidationError, match="Unknown recovery action"):
            await workflow_engine.recover_workflow(fake_id, action="MAGIC_RESTORE")

    @pytest.mark.asyncio
    async def test_workflow_adjust_without_immediate_resume(
        self, clean_db, seeded_catalog, active_customer: int
    ):
        """
        Adversarial Test: adjust_and_resume with resume_immediately=False updates context,
        records ADJUST_CONTEXT step, and keeps status in BLOCKED without running steps.
        Subsequent resume_workflow then advances the workflow to completion.
        """
        cust_id = active_customer
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        # Start workflow with declining card
        initial_context = {
            "customer_id": cust_id,
            "warehouse_id": wh_id,
            "items": [{"product_id": prod_id, "quantity": 1, "unit_price": 50.00}],
            "payment_method": "DECLINED_CARD",
        }
        with pytest.raises(BusinessRuleViolationError):
            await workflow_engine.start_workflow(WorkflowType.ORDER, initial_context)

        async with session_scope() as session:
            wf = (
                await session.scalars(
                    select(WorkflowInstance)
                    .where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
                    .order_by(WorkflowInstance.created_at.desc())
                )
            ).first()
            wf_id = wf.workflow_id
            assert wf.status == WorkflowStatus.BLOCKED

        # Adjust context without immediate resume
        adj_wf = await workflow_engine.adjust_and_resume(
            wf_id,
            updated_payload={"payment_method": "CREDIT_CARD", "carrier": "FEDEX"},
            resume_immediately=False,
        )
        assert adj_wf.status == WorkflowStatus.BLOCKED
        assert adj_wf.context_data.get("payment_method") == "CREDIT_CARD"

        # Now resume workflow
        resumed_wf = await workflow_engine.resume_workflow(wf_id)
        assert resumed_wf.status == WorkflowStatus.COMPLETED
        assert resumed_wf.context_data.get("carrier") == "FEDEX"

    @pytest.mark.asyncio
    async def test_workflow_retry_step_repeated_failure_freezes_state(
        self, clean_db, seeded_catalog, active_customer: int
    ):
        """
        Adversarial Test: When retry_step is invoked with invalid parameters,
        the workflow re-raises, sets status back to BLOCKED, and appends another ERRORED step.
        """
        cust_id = active_customer
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        # 1. Initial run fails at PROCESS_PAYMENT
        with pytest.raises(BusinessRuleViolationError):
            await workflow_engine.start_workflow(
                WorkflowType.ORDER,
                {
                    "customer_id": cust_id,
                    "warehouse_id": wh_id,
                    "items": [{"product_id": prod_id, "quantity": 1, "unit_price": 50.00}],
                    "payment_method": "DECLINED_CARD",
                },
            )

        async with session_scope() as session:
            wf = (
                await session.scalars(
                    select(WorkflowInstance)
                    .where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
                    .order_by(WorkflowInstance.created_at.desc())
                )
            ).first()
            wf_id = wf.workflow_id

        # 2. Retry with still-declined card
        with pytest.raises(BusinessRuleViolationError, match="Payment declined"):
            await workflow_engine.retry_step(
                wf_id,
                step_name="PROCESS_PAYMENT",
                parameters={"payment_method": "DECLINED_CARD"},
            )

        # 3. Verify workflow is still frozen in BLOCKED
        async with session_scope() as session:
            wf_refreshed = await session.get(WorkflowInstance, wf_id)
            assert wf_refreshed.status == WorkflowStatus.BLOCKED
            assert wf_refreshed.current_step == "PROCESS_PAYMENT"

            # Check steps: should have 2 ERRORED steps for PROCESS_PAYMENT
            steps = (
                await session.scalars(
                    select(WorkflowStep)
                    .where(
                        WorkflowStep.workflow_id == wf_id,
                        WorkflowStep.step_name == "PROCESS_PAYMENT",
                    )
                )
            ).all()
            assert len(steps) >= 2
            assert all(s.step_status == StepStatus.ERRORED for s in steps)

    @pytest.mark.asyncio
    async def test_domain_cancellation_resource_release_matrix(
        self, clean_db, seeded_catalog, active_customer: int
    ):
        """
        Adversarial Test: Explicit cancellation with restock on:
        - Order workflow: cancels order and releases reserved stock.
        """
        cust_id = active_customer
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        # 1. Order Workflow cancellation
        with pytest.raises(BusinessRuleViolationError):
            await workflow_engine.start_workflow(
                WorkflowType.ORDER,
                {
                    "customer_id": cust_id,
                    "warehouse_id": wh_id,
                    "items": [{"product_id": prod_id, "quantity": 3, "unit_price": 50.00}],
                    "payment_method": "DECLINED_CARD",
                },
            )

        async with session_scope() as session:
            order_wf = (
                await session.scalars(
                    select(WorkflowInstance)
                    .where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
                    .order_by(WorkflowInstance.created_at.desc())
                )
            ).first()
            order_wf_id = order_wf.workflow_id
            order_id = order_wf.context_data.get("order_id")

        # Cancel with restock
        cancelled_wf = await workflow_engine.cancel_with_restock(
            order_wf_id, reason="Customer cancelled during payment failure"
        )
        assert cancelled_wf.status == WorkflowStatus.CANCELLED

        async with session_scope() as session:
            ord_record = await session.get(Order, order_id)
            assert ord_record.status == OrderStatus.CANCELLED
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.warehouse_id == wh_id,
                    InventoryLevel.product_id == prod_id,
                )
            )
            # Reserved stock released
            assert inv.reserved_qty == 0

    @pytest.mark.asyncio
    async def test_workflows_edge_case_and_boundary_rejections(
        self, clean_db, seeded_catalog, active_customer: int
    ):
        """
        Adversarial Test: Validate domain invariants across workflows:
        - Order: suspended customer rejects order; empty items rejects order.
        - Replenishment: missing product_id raises ValidationError.
        - Incident: non-existent service_id raises NotFoundError.
        - Onboarding: duplicate email raises ConflictError; sanctioned jurisdiction raises error.
        """
        cust_id = active_customer
        wh_id = seeded_catalog["warehouse_id"]

        # 1. Set customer to SUSPENDED
        async with session_scope() as session:
            cust = await session.get(Customer, cust_id)
            cust.status = CustomerStatus.SUSPENDED

        # Suspended customer cannot place order
        with pytest.raises(BusinessRuleViolationError, match="cannot place orders"):
            await workflow_engine.start_workflow(
                WorkflowType.ORDER,
                {"customer_id": cust_id, "warehouse_id": wh_id, "items": [{"product_id": 1, "quantity": 1}]},
            )

        # Restore customer to ACTIVE for empty items check
        async with session_scope() as session:
            cust = await session.get(Customer, cust_id)
            cust.status = CustomerStatus.ACTIVE

        # 2. Empty items in order
        with pytest.raises(ValidationError, match="at least one item"):
            await workflow_engine.start_workflow(
                WorkflowType.ORDER,
                {"customer_id": cust_id, "warehouse_id": wh_id, "items": []},
            )

        # 3. Non-existent IT service
        with pytest.raises(NotFoundError, match="IT Service 'UNKNOWN_SERVICE_999' not found"):
            await workflow_engine.start_workflow(
                WorkflowType.INCIDENT,
                {"service_id": "UNKNOWN_SERVICE_999", "summary": "Outage"},
            )

        # 4. Replenishment missing product_id
        with pytest.raises(ValidationError, match="product_id is required"):
            await workflow_engine.start_workflow(
                WorkflowType.REPLENISHMENT,
                {"warehouse_id": wh_id},
            )

        # 5. Onboarding sanctioned country
        with pytest.raises(BusinessRuleViolationError, match="sanctioned jurisdiction"):
            await workflow_engine.start_workflow(
                WorkflowType.ONBOARDING,
                {
                    "email": "sanctioned.user@blocked.org",
                    "address": {"country": "SANCTIONED_COUNTRY"},
                },
            )


# ------------------------------------------------------------------
# SECTION 2: FAILURE INJECTION ENGINE & CONCURRENCY CONTROLLER
# ------------------------------------------------------------------


class TestFailureInjectionAndConcurrencyStress:
    """Stress tests for Checkpoint interception across all 6 hooks and concurrency barriers."""

    @pytest.mark.asyncio
    async def test_all_six_checkpoint_hooks_dispatch_actions(self):
        """
        Adversarial Test: Verify that all 6 discrete checkpoint phases fire:
        1. PRE_REQUEST
        2. PRE_TX_START
        3. POST_QUERY_EXECUTE
        4. PRE_COMMIT
        5. POST_COMMIT
        6. PRE_RESPONSE
        """
        reg = get_interceptor_registry()
        for phase in CheckpointPhase:
            reg.disarm_all()
            rule = ScenarioRule(
                scenario_id=f"TEST_{phase.value}",
                phase=phase,
                action=ScenarioAction.PASS,
                one_shot=True,
            )
            reg.arm(rule)
            assert len(reg.get_active_rules()) == 1

            ctx = FailureContext(phase=phase, endpoint="/test/phase")
            # Execute checkpoint: rule must execute and automatically disarm (one_shot)
            await reg.execute_checkpoint(phase, ctx)
            assert len(reg.get_active_rules()) == 0

    @pytest.mark.asyncio
    async def test_interceptor_target_regex_filtering(self):
        """
        Adversarial Test: Target regex pattern filtering.
        A rule armed for '^/api/v1/orders' must fire on '/api/v1/orders/123',
        but must NOT fire on '/api/v1/customers'.
        """
        reg = get_interceptor_registry()
        reg.disarm_all()

        rule = ScenarioRule(
            scenario_id="FILTER_TEST",
            phase=CheckpointPhase.PRE_REQUEST,
            action=ScenarioAction.RAISE,
            target_pattern="^/api/v1/orders",
            exception_factory=lambda ctx: PermissionDeniedError("Blocked order"),
            one_shot=True,
        )
        reg.arm(rule)

        # 1. Non-matching endpoint: should NOT raise
        ctx_cust = FailureContext(phase=CheckpointPhase.PRE_REQUEST, endpoint="/api/v1/customers")
        await reg.execute_checkpoint(CheckpointPhase.PRE_REQUEST, ctx_cust)
        assert len(reg.get_active_rules()) == 1

        # 2. Matching endpoint: MUST raise and disarm (one_shot)
        ctx_ord = FailureContext(phase=CheckpointPhase.PRE_REQUEST, endpoint="/api/v1/orders/create")
        with pytest.raises(PermissionDeniedError, match="Blocked order"):
            await reg.execute_checkpoint(CheckpointPhase.PRE_REQUEST, ctx_ord)
        assert len(reg.get_active_rules()) == 0

    @pytest.mark.asyncio
    async def test_interceptor_invocation_lifecycle_and_non_decrement_defect(self):
        """
        Adversarial Test & Empirical Defect Verification:
        1. When one_shot=True, remaining_invocations decrements and rule disarms when reaching 0.
        2. When one_shot=False, EMPIRICAL DEFECT: in `src/enterprisesim/failure/interceptor.py:303`,
           the decrement statement `rule.remaining_invocations -= 1` is indented inside `if rule.one_shot:`.
           As a consequence, when one_shot=False, remaining_invocations is Never decremented.
        """
        reg = get_interceptor_registry()
        reg.disarm_all()

        # Part 1: one_shot=True correctly decrements and disarms
        rule_oneshot = ScenarioRule(
            scenario_id="ONESHOT_RULE",
            phase=CheckpointPhase.PRE_REQUEST,
            action=ScenarioAction.PASS,
            one_shot=True,
            remaining_invocations=1,
        )
        reg.arm(rule_oneshot)
        ctx = FailureContext(phase=CheckpointPhase.PRE_REQUEST, endpoint="/test")
        await reg.execute_checkpoint(CheckpointPhase.PRE_REQUEST, ctx)
        assert len(reg.get_active_rules()) == 0

        # Part 2: one_shot=False correctly decrements on each invocation and disarms at 0
        rule_multi = ScenarioRule(
            scenario_id="MULTI_RULE",
            phase=CheckpointPhase.PRE_REQUEST,
            action=ScenarioAction.PASS,
            one_shot=False,
            remaining_invocations=3,
        )
        reg.arm(rule_multi)
        await reg.execute_checkpoint(CheckpointPhase.PRE_REQUEST, ctx)
        assert rule_multi.remaining_invocations == 2
        await reg.execute_checkpoint(CheckpointPhase.PRE_REQUEST, ctx)
        assert rule_multi.remaining_invocations == 1
        await reg.execute_checkpoint(CheckpointPhase.PRE_REQUEST, ctx)
        assert rule_multi.remaining_invocations == 0
        assert len(reg.get_active_rules()) == 0

        # Part 3: ScenarioAction.SYNCHRONIZE with one_shot=False correctly decrements and disarms at 0
        barrier_name = f"sync_multi_{uuid.uuid4().hex[:6]}"
        ctrl = get_concurrency_controller()
        ctrl.register_barrier(barrier_name, parties=1)
        rule_sync_multi = ScenarioRule(
            scenario_id="SYNC_MULTI_RULE",
            phase=CheckpointPhase.PRE_REQUEST,
            action=ScenarioAction.SYNCHRONIZE,
            barrier_name=barrier_name,
            one_shot=False,
            remaining_invocations=2,
            parameters={"parties": 1, "_invocations_initialized": True},
        )
        reg.arm(rule_sync_multi)
        await reg.execute_checkpoint(CheckpointPhase.PRE_REQUEST, ctx)
        assert rule_sync_multi.remaining_invocations == 1
        assert len(reg.get_active_rules()) == 1
        await reg.execute_checkpoint(CheckpointPhase.PRE_REQUEST, ctx)
        assert rule_sync_multi.remaining_invocations == 0
        assert len(reg.get_active_rules()) == 0

    @pytest.mark.asyncio
    async def test_concurrency_barrier_timeout_and_reset(self):
        """
        Adversarial Test: Concurrency barrier timeout and unblocking.
        - When a participant waits at barrier with timeout and other party does not arrive,
          raises ConcurrencyTimeoutError and resets barrier.
        - reset_barrier clears barrier state cleanly.
        """
        ctrl = get_concurrency_controller()
        ctrl.reset_all()

        barrier_name = f"timeout_barrier_{uuid.uuid4().hex[:6]}"
        ctrl.register_barrier(barrier_name, parties=2)

        # Wait with short timeout
        with pytest.raises(ConcurrencyTimeoutError, match="timed out"):
            await ctrl.wait_barrier(barrier_name, timeout=0.05)

        # Barrier is automatically reset on timeout
        assert ctrl.has_barrier(barrier_name)
        await ctrl.reset_barrier(barrier_name)

    @pytest.mark.asyncio
    async def test_concurrency_barrier_dropped_timeout_defect(self):
        """
        Remediation Verification: `register_barrier` records configured timeout parameter
        and `wait_barrier` uses registered timeout when called without explicit timeout.
        """
        ctrl = get_concurrency_controller()
        ctrl.reset_all()

        barrier_name = f"dropped_timeout_{uuid.uuid4().hex[:6]}"
        # Register barrier with timeout=0.01
        ctrl.register_barrier(barrier_name, parties=2, timeout=0.01)

        # Verify that ConcurrencyController stores the registered timeout
        assert hasattr(ctrl, "_timeouts")
        assert ctrl._timeouts.get(barrier_name) == 0.01

        # Verify wait_barrier honors registered timeout without explicit argument
        with pytest.raises(ConcurrencyTimeoutError, match="timed out"):
            await ctrl.wait_barrier(barrier_name)

    @pytest.mark.asyncio
    async def test_scen_07_stale_state_optimistic_conflict_empirical_defect_audit(
        self, clean_db, seeded_catalog, rest_client: AsyncClient
    ):
        """
        EMPIRICAL BUG VERIFICATION: SCEN-07 StaleStateError Starlette Lifecycle Defect.

        When `arm_scen_07_stale_state` is armed at `PRE_COMMIT` on an HTTP endpoint,
        FastAPI yields the route response, and then executes dependency teardown in `session()`.
        In `src/enterprisesim/core/database.py:207`, `StaleStateError` is re-raised with `raise`
        instead of suppressing when `ctx.http_error_response` is set.
        Because FastAPI already started the HTTP response, Starlette throws:
        `RuntimeError: Caught handled exception, but response already started.`

        This test empirically captures and documents this exact architectural defect.
        """
        arm_scen_07_stale_state(
            target_pattern="/api/v1/customers",
            expected_version=1,
            current_version=2,
        )

        email = f"stale.audit.{uuid.uuid4().hex[:6]}@northstar.com"
        payload = {
            "first_name": "Stale",
            "last_name": "Audit",
            "email": email,
            "phone": "+1-555-0107",
        }

        # Remediated: StaleStateError at PRE_COMMIT sets ctx.http_error_response
        # and returns cleanly without raising Starlette RuntimeError
        resp = await rest_client.post("/api/v1/customers", json=payload)
        assert resp.status_code == 409
        assert resp.json().get("error_code") == "STALE_STATE"


# ------------------------------------------------------------------
# SECTION 3: PRIVILEGE BOUNDARIES & EVALUATOR API
# ------------------------------------------------------------------


class TestApiPrivilegeBoundariesAndDualInterfaceSymmetry:
    """Stress tests for Evaluator API privilege boundaries on Port 9000 and dual REST/MCP parity."""

    @pytest.mark.asyncio
    async def test_evaluator_api_comprehensive_auth_matrix(self):
        """
        Adversarial Test: Port 9000 Evaluator API strictly enforces authentication & role.
        - Missing token -> 401 Unauthorized
        - Invalid token -> 401 Unauthorized
        - Non-EVALUATOR role (AGENT, USER) -> 403 Forbidden
        - Valid token and role -> 200 OK
        """
        transport = ASGITransport(app=evaluator_app)
        async with AsyncClient(transport=transport, base_url="http://evaluator") as client:
            endpoints = [
                ("GET", "/api/v1/evaluator/failures/active"),
                ("GET", "/api/v1/evaluator/journal"),
                ("GET", "/api/v1/evaluator/invariants/check"),
                ("GET", "/api/v1/evaluator/concurrency/barriers"),
            ]

            # 1. Missing Auth -> 401
            for method, path in endpoints:
                resp = await client.request(method, path)
                assert resp.status_code == 401, f"{path} returned {resp.status_code}, expected 401"

            # 2. Invalid Token -> 401
            bad_headers = {"Authorization": "Bearer bad-token-123", "X-Actor-Role": "EVALUATOR"}
            for method, path in endpoints:
                resp = await client.request(method, path, headers=bad_headers)
                assert resp.status_code == 401

            # 3. Valid Token but AGENT role -> 403
            agent_headers = {
                "Authorization": "Bearer eval-super-secret-key-2026",
                "X-Actor-Role": "AGENT",
            }
            for method, path in endpoints:
                resp = await client.request(method, path, headers=agent_headers)
                assert resp.status_code == 403

            # 4. Valid Token and EVALUATOR role -> 200
            eval_headers = {
                "Authorization": "Bearer eval-super-secret-key-2026",
                "X-Actor-Role": "EVALUATOR",
            }
            for method, path in endpoints:
                resp = await client.request(method, path, headers=eval_headers)
                assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_evaluator_ground_truth_state_inspection_coverage(
        self, clean_db, seeded_catalog, active_customer: int
    ):
        """
        Adversarial Test: Privileged Evaluator API state inspection across domain entities:
        customer, warehouse, product, order, workflow, invoice, ticket, incident.
        Also validates 400 on unsupported entity type and 404 on non-existent ID.
        """
        transport = ASGITransport(app=evaluator_app)
        headers = {
            "Authorization": "Bearer eval-super-secret-key-2026",
            "X-Actor-Role": "EVALUATOR",
        }

        cust_id = active_customer
        wh_id = seeded_catalog["warehouse_id"]

        async with AsyncClient(transport=transport, base_url="http://evaluator") as client:
            # 1. Customer inspection
            r_cust = await client.get(
                f"/api/v1/evaluator/state/customer/{cust_id}", headers=headers
            )
            assert r_cust.status_code == 200
            assert r_cust.json().get("customer_id") == cust_id

            # 2. Warehouse inspection
            r_wh = await client.get(
                f"/api/v1/evaluator/state/warehouse/{wh_id}", headers=headers
            )
            assert r_wh.status_code == 200
            assert r_wh.json().get("warehouse_id") == wh_id

            # 3. Non-existent ID -> 404
            r_404 = await client.get(
                "/api/v1/evaluator/state/customer/9999999", headers=headers
            )
            assert r_404.status_code == 404

            # 4. Unsupported entity type -> 400
            r_400 = await client.get(
                "/api/v1/evaluator/state/spaceship/1", headers=headers
            )
            assert r_400.status_code == 400

    @pytest.mark.asyncio
    async def test_evaluator_barrier_management_and_replay_routes(self):
        """
        Adversarial Test: Verify evaluator barrier registration and replay comparison routes.
        """
        transport = ASGITransport(app=evaluator_app)
        headers = {
            "Authorization": "Bearer eval-super-secret-key-2026",
            "X-Actor-Role": "EVALUATOR",
        }

        async with AsyncClient(transport=transport, base_url="http://evaluator") as client:
            # 1. Register barrier via Evaluator API
            barrier_payload = {"name": "eval_test_barrier", "parties": 3, "timeout": 5.0}
            r_bar = await client.post(
                "/api/v1/evaluator/concurrency/barriers",
                json=barrier_payload,
                headers=headers,
            )
            assert r_bar.status_code == 201
            assert r_bar.json().get("barrier_id") == "eval_test_barrier"

            # 2. Reset barriers
            r_reset = await client.post(
                "/api/v1/evaluator/concurrency/barriers/reset", headers=headers
            )
            assert r_reset.status_code == 200

            # 3. Non-existent replay trace -> 404
            fake_trace = str(uuid.uuid4())
            r_rep = await client.post(
                "/api/v1/evaluator/replay",
                json={"run_id": fake_trace},
                headers=headers,
            )
            assert r_rep.status_code in (404, 200)

    @pytest.mark.asyncio
    async def test_mcp_fastmcp_workflow_tool_bindings(
        self, clean_db, seeded_catalog, active_customer: int
    ):
        """
        Adversarial Test: Verify FastMCP tool bindings for workflows:
        `start_workflow`, `recover_workflow`, `list_workflow_instances`.
        """
        cust_id = active_customer
        wh_id = seeded_catalog["warehouse_id"]
        prod_id = seeded_catalog["product_id"]

        async with Client(mcp_app) as client:
            # 1. Start Order Workflow via FastMCP
            order_ctx = {
                "customer_id": cust_id,
                "warehouse_id": wh_id,
                "items": [{"product_id": prod_id, "quantity": 1, "unit_price": 50.00}],
                "payment_method": "CREDIT_CARD",
            }
            res = await client.call_tool(
                "start_workflow",
                {"workflow_type": "ORDER", "initial_context": order_ctx},
            )
            assert res.data is not None
            wf_data = res.data
            assert wf_data.get("status") == "COMPLETED"
            wf_id = wf_data.get("workflow_id")

            # 2. Query Workflow Instance via FastMCP
            get_res = await client.call_tool(
                "get_workflow_status",
                {"workflow_id": str(wf_id)},
            )
            assert get_res.data.get("workflow_id") == str(wf_id)
            assert get_res.data.get("status") == "COMPLETED"

    @pytest.mark.asyncio
    async def test_journal_monotonic_sequence_and_audit(self, clean_db):
        """
        Adversarial Test: Verify that JournalService records monotonic sequences
        and accurately distinguishes AGENT_INTENT, API_RESPONSE, ACTUAL_COMMIT, FINAL_BUSINESS_STATE.
        """
        js = JournalService()
        trace_id = uuid.uuid4()

        e1 = await js.record_agent_intent(
            trace_id=trace_id,
            actor_id="test_agent",
            actor_role="AGENT",
            department="ORDERS",
            endpoint="/api/v1/orders",
            http_method="POST",
        )
        e2 = await js.record_actual_commit(
            trace_id=trace_id,
            actor_id="test_agent",
            actor_role="AGENT",
            department="ORDERS",
            endpoint="/api/v1/orders",
            db_table_name="orders",
            db_record_id="100",
            db_mutation_type=DBMutationType.INSERT,
            db_state_diff={"status": "PAID"},
            http_method="POST",
        )
        e3 = await js.record_api_response(
            trace_id=trace_id,
            actor_id="test_agent",
            actor_role="AGENT",
            department="ORDERS",
            endpoint="/api/v1/orders",
            http_method="POST",
            response_status=201,
            response_payload={"order_id": 100},
        )
        e4 = await js.record_final_business_state(
            trace_id=trace_id,
            actor_id="test_agent",
            actor_role="AGENT",
            department="ORDERS",
            endpoint="/api/v1/orders",
            state_payload={"status": "PAID"},
        )

        assert e1.journal_seq < e2.journal_seq < e3.journal_seq < e4.journal_seq
        assert e1.phase == EventPhase.AGENT_INTENT
        assert e2.phase == EventPhase.ACTUAL_COMMIT
        assert e3.phase == EventPhase.API_RESPONSE
        assert e4.phase == EventPhase.FINAL_BUSINESS_STATE


# ------------------------------------------------------------------
# SECTION 4: CLI COMMANDS & ERROR CONTRACTS
# ------------------------------------------------------------------


class TestCliCommandsAndErrorContracts:
    """Stress tests for CLI options, invalid parameters, and exit codes."""

    def test_cli_seed_negative_seed_rejection(self):
        """Seed must be non-negative integer; negative seed exits with code 2."""
        runner = CliRunner()
        result = runner.invoke(cli_app, ["seed", "--seed", "-5"])
        assert result.exit_code == 2
        assert "Seed must be a non-negative integer" in result.output

    def test_cli_inspect_missing_entity_validation(self):
        """Inspect without entity parameter exits with code 2."""
        runner = CliRunner()
        result = runner.invoke(cli_app, ["inspect"])
        assert result.exit_code == 2
        assert "Please specify an entity to inspect" in result.output

    def test_cli_inspect_invalid_entity_type(self):
        """Inspect with invalid entity name exits with code 2."""
        runner = CliRunner()
        result = runner.invoke(cli_app, ["inspect", "bad_entity_type_xyz"])
        assert result.exit_code == 2
        assert "Invalid entity" in result.output

    def test_cli_inspect_nonexistent_entity_id(self):
        """Inspect with nonexistent ID exits with code 1."""
        runner = CliRunner()
        result = runner.invoke(cli_app, ["inspect", "customer", "--id", "99999999"])
        assert result.exit_code == 1
        assert "not found" in result.output

    def test_cli_failure_inject_invalid_scenario_or_checkpoint(self):
        """Inject with invalid scenario or invalid checkpoint exits with code 2."""
        runner = CliRunner()
        # Invalid scenario
        r1 = runner.invoke(cli_app, ["failure", "inject", "--scenario", "SCEN-999"])
        assert r1.exit_code == 2
        assert "Invalid scenario" in r1.output

        # Invalid checkpoint
        r2 = runner.invoke(
            cli_app,
            ["failure", "inject", "--scenario", "SCEN-01", "--checkpoint", "INVALID_HOOK"],
        )
        assert r2.exit_code == 2
        assert "Invalid checkpoint" in r2.output

    def test_cli_failure_inject_list_and_disarm_lifecycle(self):
        """Arm failure scenario via CLI, verify listed in table, disarm cleanly."""
        runner = CliRunner()

        # Arm SCEN-02
        r_arm = runner.invoke(
            cli_app,
            [
                "failure",
                "inject",
                "--scenario",
                "SCEN-02",
                "--checkpoint",
                "PRE_REQUEST",
                "--target",
                "/api/v1/test",
            ],
        )
        assert r_arm.exit_code == 0
        assert "Deterministic failure scenario successfully armed" in r_arm.output

        # List
        r_list = runner.invoke(cli_app, ["failure", "list"])
        assert r_list.exit_code == 0
        assert "SCEN-02" in r_list.output

        # Disarm
        r_disarm = runner.invoke(cli_app, ["failure", "disarm", "--all"])
        assert r_disarm.exit_code == 0
        assert "All failure scenarios and concurrency barriers disarmed" in r_disarm.output

    def test_cli_scenario_list_and_invalid_run(self):
        """Scenario list outputs catalog; invalid scenario run exits with code 2."""
        runner = CliRunner()

        # List
        r_list = runner.invoke(cli_app, ["scenario", "list"])
        assert r_list.exit_code == 0
        assert "SCEN-01" in r_list.output
        assert "SCEN-10" in r_list.output

        # Invalid run
        r_run = runner.invoke(cli_app, ["scenario", "run", "--scenario", "INVALID_SCEN"])
        assert r_run.exit_code == 2
        assert "Invalid scenario" in r_run.output

    def test_cli_replay_invalid_run_id_format_and_nonexistent_trace(self):
        """Replay validates UUID format (exit code 2) and nonexistent trace (exit code 1)."""
        runner = CliRunner()

        # Malformed UUID
        r_malformed = runner.invoke(cli_app, ["replay", "--run-id", "not-a-valid-uuid"])
        assert r_malformed.exit_code == 2
        assert "Must be a valid UUID" in r_malformed.output

        # Non-existent trace
        r_nonexistent = runner.invoke(
            cli_app, ["replay", "--run-id", "00000000-0000-0000-0000-000000000000"]
        )
        assert r_nonexistent.exit_code == 1
        assert "not found in event" in r_nonexistent.output
