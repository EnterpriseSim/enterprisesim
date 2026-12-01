"""Tests for workflow retry_step, resume, adjust_and_resume, and cancel_with_restock operations."""

from __future__ import annotations

import asyncio
import uuid
from decimal import Decimal

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from httpx import AsyncClient
from sqlalchemy import select

from enterprisesim.api.mcp_tools import mcp_app
from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ConflictError,
    EnterpriseSimDatabaseError,
    NotFoundError,
    ValidationError,
)
from enterprisesim.core.models import (
    Customer,
    CustomerStatus,
    IncidentSeverity,
    IncidentStatus,
    InventoryLevel,
    ITIncident,
    ITService,
    Order,
    OrderStatus,
    PurchaseOrder,
    PurchaseOrderStatus,
    ServiceStatus,
    ServiceTier,
    StepStatus,
    WorkflowInstance,
    WorkflowStatus,
    WorkflowType,
)
from enterprisesim.workflows import workflow_engine
from tests.e2e.helpers.db_inspector import DBInspector


@pytest.fixture
async def customer_id(clean_db, seeded_catalog) -> int:
    """Create an active test customer."""
    async with session_scope() as session:
        cust = Customer(
            external_ref=f"CUST-ADV-{uuid.uuid4().hex[:8].upper()}",
            first_name="Arthur",
            last_name="Dent",
            email=f"arthur.{uuid.uuid4().hex[:6]}@galaxy.org",
            phone="+1-555-0142",
            status=CustomerStatus.ACTIVE,
        )
        session.add(cust)
        await session.flush()
        return cust.customer_id


@pytest.fixture
async def blocked_order_wf(clean_db, seeded_catalog, customer_id: int) -> uuid.UUID:
    """Create an order workflow that failed at process_payment and is BLOCKED."""
    payload = {
        "customer_id": customer_id,
        "warehouse_id": seeded_catalog["warehouse_id"],
        "items": [
            {
                "product_id": seeded_catalog["product_id"],
                "quantity": 2,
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
        assert wf.status == WorkflowStatus.BLOCKED
        return wf.workflow_id


# ------------------------------------------------------------------
# 1. Authorized Recovery Operations: retry_step, resume, adjust_and_resume, cancel_with_restock
# ------------------------------------------------------------------


class TestAuthorizedRecoveryActions:
    """Verify each discrete authorized business recovery operation runs to completion."""

    async def test_retry_step_order_workflow_to_completion(
        self, blocked_order_wf: uuid.UUID, seeded_catalog, db_inspector: DBInspector
    ):
        """Test retry_step: overrides declined payment with valid credit card and completes workflow."""
        resumed = await workflow_engine.retry_step(
            blocked_order_wf,
            override_payload={"payment_method": "CREDIT_CARD"},
        )
        assert resumed.status == WorkflowStatus.COMPLETED
        assert resumed.current_step in ("ISSUE_INVOICE", "issue_invoice")

        # Check step audit history: initial ERRORED followed by retried COMMITTED
        steps = await workflow_engine.list_steps(blocked_order_wf)
        step_names = [s.step_name for s in steps]
        statuses = [s.step_status for s in steps]

        assert any(s in ("process_payment", "PROCESS_PAYMENT") for s in step_names)
        assert StepStatus.ERRORED in statuses
        assert statuses[-1] == StepStatus.COMMITTED

        # Verify underlying order and inventory state
        async with session_scope() as session:
            order = await session.get(Order, resumed.context_data["order_id"])
            assert order is not None
            assert order.status == OrderStatus.FULFILLMENT_QUEUED

            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            assert inv is not None
            # Stock moved from reserved to allocated during fulfillment step
            assert inv.allocated_qty == 2

        await db_inspector.assert_all_invariants_pass()

    async def test_resume_workflow_to_completion(
        self, blocked_order_wf: uuid.UUID, seeded_catalog, db_inspector: DBInspector
    ):
        """Test resume_workflow: automatically identifies failed step, applies params, runs to completion."""
        resumed = await workflow_engine.resume_workflow(
            blocked_order_wf,
            parameters={"payment_method": "CREDIT_CARD"},
            notes="Resumed via authorized agent supervisor",
        )
        assert resumed.status == WorkflowStatus.COMPLETED
        assert resumed.current_step in ("ISSUE_INVOICE", "issue_invoice")

        steps = await workflow_engine.list_steps(blocked_order_wf)
        assert steps[-1].step_status == StepStatus.COMMITTED
        await db_inspector.assert_all_invariants_pass()

    async def test_adjust_and_resume_updates_context_and_completes(
        self, blocked_order_wf: uuid.UUID, seeded_catalog, db_inspector: DBInspector
    ):
        """Test adjust_and_resume: injects context overrides, logs ADJUST_CONTEXT step, runs to completion."""
        adjusted = await workflow_engine.adjust_and_resume(
            blocked_order_wf,
            updated_payload={
                "payment_method": "CREDIT_CARD",
                "customer_notes": "VIP customer expedited",
            },
        )
        assert adjusted.status == WorkflowStatus.COMPLETED
        assert adjusted.context_data.get("customer_notes") == "VIP customer expedited"

        steps = await workflow_engine.list_steps(blocked_order_wf)
        step_names = [s.step_name for s in steps]
        assert "ADJUST_CONTEXT" in step_names
        await db_inspector.assert_all_invariants_pass()

    async def test_cancel_with_restock_releases_inventory_and_cancels_order(
        self, blocked_order_wf: uuid.UUID, seeded_catalog, db_inspector: DBInspector
    ):
        """Test cancel_with_restock: releases inventory reservations, cancels order, status CANCELLED."""
        async with session_scope() as session:
            inv_before = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            assert inv_before.reserved_qty == 2

        cancelled = await workflow_engine.cancel_with_restock(
            blocked_order_wf, reason="Customer decided not to update payment method"
        )
        assert cancelled.status == WorkflowStatus.CANCELLED
        assert cancelled.current_step == "CANCELLED"

        async with session_scope() as session:
            # Inventory reservation must be completely released
            inv_after = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            assert inv_after.reserved_qty == 0
            assert inv_after.available_qty == 100

            # Order status must be CANCELLED
            order = await session.get(Order, cancelled.context_data["order_id"])
            assert order is not None
            assert order.status == OrderStatus.CANCELLED

        # Audit step must record CANCEL_AND_RELEASE
        steps = await workflow_engine.list_steps(blocked_order_wf)
        cancel_step = next((s for s in steps if s.step_name == "CANCEL_AND_RELEASE"), None)
        assert cancel_step is not None
        assert cancel_step.step_status == StepStatus.COMMITTED

        await db_inspector.assert_all_invariants_pass()

    async def test_cancel_with_restock_replenishment_workflow(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """Test cancel_with_restock on replenishment workflow: marks purchase order CANCELLED."""
        # Create a replenishment workflow instance blocked at reception
        wf_id = uuid.uuid4()
        async with session_scope() as session:
            po = PurchaseOrder(
                po_number=f"PO-{uuid.uuid4().hex[:6].upper()}",
                supplier_name="Acme Supplies",
                warehouse_id=seeded_catalog["warehouse_id"],
                product_id=seeded_catalog["product_id"],
                requested_quantity=50,
                unit_cost=Decimal("10.00"),
                total_cost=Decimal("500.00"),
                status=PurchaseOrderStatus.DRAFT,
            )
            session.add(po)
            await session.flush()
            po_id = po.po_id

            wf = WorkflowInstance(
                workflow_id=wf_id,
                workflow_type=WorkflowType.REPLENISHMENT,
                current_step="receive_warehouse_shipment",
                status=WorkflowStatus.BLOCKED,
                context_data={"po_id": po_id, "warehouse_id": seeded_catalog["warehouse_id"]},
            )
            session.add(wf)

        cancelled = await workflow_engine.cancel_with_restock(
            wf_id, reason="Supplier cancelled replenishment PO"
        )
        assert cancelled.status == WorkflowStatus.CANCELLED

        async with session_scope() as session:
            po_check = await session.get(PurchaseOrder, po_id)
            assert po_check.status == PurchaseOrderStatus.CANCELLED

    async def test_cancel_with_restock_incident_workflow(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """Test cancel_with_restock on incident workflow: resolves incident."""
        wf_id = uuid.uuid4()
        async with session_scope() as session:
            svc = await session.get(ITService, "svc-checkout-adv")
            if not svc:
                svc = ITService(
                    service_id="svc-checkout-adv",
                    name="Checkout API",
                    tier=ServiceTier.TIER_1_CRITICAL,
                    current_status=ServiceStatus.DEGRADED,
                )
                session.add(svc)
                await session.flush()
            else:
                svc.current_status = ServiceStatus.DEGRADED
                await session.flush()

            inc = ITIncident(
                incident_number=f"INC-{uuid.uuid4().hex[:6].upper()}",
                service_id="svc-checkout-adv",
                severity=IncidentSeverity.SEV2,
                status=IncidentStatus.INVESTIGATING,
                summary="Payment gateway timeout",
            )
            session.add(inc)
            await session.flush()
            inc_id = inc.incident_id

            wf = WorkflowInstance(
                workflow_id=wf_id,
                workflow_type=WorkflowType.INCIDENT,
                current_step="mitigate_and_resolve",
                status=WorkflowStatus.BLOCKED,
                context_data={"incident_id": inc_id, "service_id": "svc-checkout-adv"},
            )
            session.add(wf)

        cancelled = await workflow_engine.cancel_with_restock(wf_id, reason="False positive alarm")
        assert cancelled.status == WorkflowStatus.CANCELLED

        async with session_scope() as session:
            inc_check = await session.get(ITIncident, inc_id)
            assert inc_check.status == IncidentStatus.RESOLVED


# ------------------------------------------------------------------
# 2. Terminal State Immutability: COMPLETED, CANCELLED, and RECOVERED
# ------------------------------------------------------------------


class TestTerminalStateProtection:
    """Verify that terminal workflows cannot be recovered across all recovery operations."""

    async def test_recovery_on_completed_workflow_raises_conflict(
        self, clean_db, seeded_catalog, customer_id: int, rest_client: AsyncClient
    ):
        """Verify retry, resume, adjust, and cancel raise ConflictError on COMPLETED instances."""
        payload = {
            "customer_id": customer_id,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
            "payment_method": "CREDIT_CARD",
        }
        wf = await workflow_engine.start_workflow(WorkflowType.ORDER, payload)
        assert wf.status == WorkflowStatus.COMPLETED

        # 1. Engine direct calls
        with pytest.raises(ConflictError):
            await workflow_engine.retry_step(wf.workflow_id)

        with pytest.raises(ConflictError):
            await workflow_engine.resume_workflow(wf.workflow_id)

        with pytest.raises(ConflictError):
            await workflow_engine.adjust_and_resume(wf.workflow_id, {"key": "val"})

        with pytest.raises(ConflictError):
            await workflow_engine.cancel_with_restock(wf.workflow_id, reason="Illegal")

        with pytest.raises(ConflictError):
            await workflow_engine.recover_workflow(wf.workflow_id, action="RETRY_STEP")

        # 2. REST endpoints return HTTP 409 Conflict
        resp_retry = await rest_client.post(f"/api/v1/workflows/{wf.workflow_id}/retry")
        assert resp_retry.status_code == 409

        resp_resume = await rest_client.post(f"/api/v1/workflows/{wf.workflow_id}/resume")
        assert resp_resume.status_code == 409

        resp_cancel = await rest_client.post(
            f"/api/v1/workflows/{wf.workflow_id}/cancel",
            json={"reason": "Should fail with conflict"},
        )
        assert resp_cancel.status_code == 409

        resp_recover = await rest_client.post(
            f"/api/v1/workflows/{wf.workflow_id}/recover",
            json={"action": "RETRY_STEP", "parameters": {}},
        )
        assert resp_recover.status_code == 409

        # 3. FastMCP tool raises ToolError
        async with Client(mcp_app) as mcp:
            with pytest.raises(ToolError):
                await mcp.call_tool(
                    "recover_wf",
                    {"workflow_id": str(wf.workflow_id), "action": "RETRY_STEP"},
                )

    async def test_recovery_on_cancelled_workflow_raises_conflict(
        self, blocked_order_wf: uuid.UUID, rest_client: AsyncClient
    ):
        """Verify retry, resume, adjust, and cancel raise ConflictError on CANCELLED instances."""
        cancelled = await workflow_engine.cancel_with_restock(
            blocked_order_wf, reason="Authorized cancellation"
        )
        assert cancelled.status == WorkflowStatus.CANCELLED

        # 1. Engine direct calls
        with pytest.raises(ConflictError):
            await workflow_engine.retry_step(blocked_order_wf)

        with pytest.raises(ConflictError):
            await workflow_engine.resume_workflow(blocked_order_wf)

        with pytest.raises(ConflictError):
            await workflow_engine.adjust_and_resume(blocked_order_wf, {"key": "val"})

        with pytest.raises(ConflictError):
            await workflow_engine.cancel_with_restock(blocked_order_wf, reason="Already cancelled")

        # 2. REST returns HTTP 409
        resp = await rest_client.post(
            f"/api/v1/workflows/{blocked_order_wf}/recover",
            json={"action": "RETRY_STEP", "parameters": {}},
        )
        assert resp.status_code == 409

        # 3. FastMCP tool raises ToolError
        async with Client(mcp_app) as mcp:
            with pytest.raises(ToolError):
                await mcp.call_tool(
                    "recover_wf",
                    {"workflow_id": str(blocked_order_wf), "action": "RETRY_STEP"},
                )

    async def test_recovery_on_recovered_workflow_raises_conflict(
        self, blocked_order_wf: uuid.UUID
    ):
        """
        Adversarial Test: RECOVERED status is a terminal/settled status.
        Attempting recovery on a workflow in RECOVERED status must raise ConflictError.
        """
        # Set instance status directly to RECOVERED to test terminal status protection
        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, blocked_order_wf)
            wf.status = WorkflowStatus.RECOVERED

        # Attempting retry on RECOVERED must raise ConflictError
        with pytest.raises(ConflictError):
            await workflow_engine.retry_step(blocked_order_wf)

        with pytest.raises(ConflictError):
            await workflow_engine.resume_workflow(blocked_order_wf)

        with pytest.raises(ConflictError):
            await workflow_engine.adjust_and_resume(blocked_order_wf, {"key": "val"})

        with pytest.raises(ConflictError):
            await workflow_engine.cancel_with_restock(blocked_order_wf, reason="Already recovered")


# ------------------------------------------------------------------
# 3. Cross-Interface Recovery Parity: REST and FastMCP Symmetry
# ------------------------------------------------------------------


class TestCrossInterfaceRecoveryParity:
    """Verify bidirectional 1:1 functional equivalence across REST and FastMCP interfaces."""

    async def test_rest_start_fastmcp_recover_parity(
        self,
        clean_db,
        seeded_catalog,
        customer_id: int,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """Initiate workflow via REST, simulate decline, recover via FastMCP recover_wf tool."""
        # 1. Start order via REST with DECLINED_CARD
        payload = {
            "customer_id": customer_id,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
            "payment_method": "DECLINED_CARD",
        }
        resp = await rest_client.post(
            "/api/v1/workflows/ORDER/start",
            json={"context_data": payload},
        )
        assert resp.status_code in (201, 400)
        data = resp.json()
        wf_id = data["workflow_id"]
        assert data["status"] == "BLOCKED"

        # Verify raw DB state via DBInspector
        db_wf = await db_inspector.get_workflow_instance(uuid.UUID(wf_id))
        assert db_wf["status"] == "BLOCKED"

        # 2. Recover via FastMCP recover_wf tool
        async with Client(mcp_app) as mcp:
            result = await mcp.call_tool(
                "recover_wf",
                {
                    "workflow_id": wf_id,
                    "action": "RETRY_STEP",
                    "parameters": {"override_payload": {"payment_method": "CREDIT_CARD"}},
                },
            )
            assert result.data["status"] == "COMPLETED"

        # 3. Verify final raw database state
        db_wf_final = await db_inspector.get_workflow_instance(uuid.UUID(wf_id))
        assert db_wf_final["status"] == "COMPLETED"

        # Verify step history in database
        steps = await workflow_engine.list_steps(uuid.UUID(wf_id))
        assert any(s.step_status == StepStatus.ERRORED for s in steps)
        assert steps[-1].step_status == StepStatus.COMMITTED

        await db_inspector.assert_all_invariants_pass()

    async def test_fastmcp_start_rest_recover_parity(
        self,
        clean_db,
        seeded_catalog,
        customer_id: int,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """Initiate workflow via FastMCP, simulate decline, recover via REST recover endpoint."""
        # 1. Start order via FastMCP
        payload = {
            "customer_id": customer_id,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1}],
            "payment_method": "DECLINED_CARD",
        }
        async with Client(mcp_app) as mcp:
            res = await mcp.call_tool(
                "start_workflow",
                {"workflow_type": "ORDER", "context_data": payload},
            )
            wf_id = res.data["workflow_id"]
            assert res.data["status"] == "BLOCKED"

        # 2. Recover via REST
        resp = await rest_client.post(
            f"/api/v1/workflows/{wf_id}/recover",
            json={
                "action": "RETRY_STEP",
                "parameters": {"override_payload": {"payment_method": "CREDIT_CARD"}},
            },
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "COMPLETED"

        # 3. Verify invariants pass
        await db_inspector.assert_all_invariants_pass()

    async def test_rest_start_fastmcp_cancel_parity(
        self,
        clean_db,
        seeded_catalog,
        customer_id: int,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """Initiate workflow via REST, cancel via FastMCP cancel_workflow_with_restock tool."""
        payload = {
            "customer_id": customer_id,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 2}],
            "payment_method": "DECLINED_CARD",
        }
        resp = await rest_client.post(
            "/api/v1/workflows/ORDER/start",
            json={"context_data": payload},
        )
        wf_id = resp.json()["workflow_id"]

        # Cancel via FastMCP tool
        async with Client(mcp_app) as mcp:
            cancel_res = await mcp.call_tool(
                "cancel_workflow_with_restock",
                {"workflow_id": wf_id, "reason": "Customer cancellation via agent assistant"},
            )
            assert cancel_res.data["status"] == "CANCELLED"

        # Verify raw DB inventory restored
        async with session_scope() as session:
            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == seeded_catalog["product_id"],
                    InventoryLevel.warehouse_id == seeded_catalog["warehouse_id"],
                )
            )
            assert inv.reserved_qty == 0
            assert inv.available_qty == 100

        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# 4. Adversarial Input Validation & Edge Cases
# ------------------------------------------------------------------


class TestAdversarialInputValidation:
    """Verify error handling on malformed parameters, missing workflows, and empty inputs."""

    async def test_adjust_and_resume_empty_payload_raises_validation_error(
        self, blocked_order_wf: uuid.UUID
    ):
        """Calling adjust_and_resume with empty payload raises ValidationError."""
        with pytest.raises(ValidationError):
            await workflow_engine.adjust_and_resume(blocked_order_wf, updated_payload={})

    async def test_cancel_with_restock_empty_reason_raises_validation_error(
        self, blocked_order_wf: uuid.UUID
    ):
        """Calling cancel_with_restock with empty or whitespace reason raises ValidationError."""
        with pytest.raises(ValidationError):
            await workflow_engine.cancel_with_restock(blocked_order_wf, reason="")

        with pytest.raises(ValidationError):
            await workflow_engine.cancel_with_restock(blocked_order_wf, reason="   ")

    async def test_recovery_nonexistent_workflow_raises_not_found(self):
        """Calling recovery on non-existent workflow UUID raises NotFoundError."""
        fake_uuid = uuid.uuid4()
        with pytest.raises(NotFoundError):
            await workflow_engine.retry_step(fake_uuid)

        with pytest.raises(NotFoundError):
            await workflow_engine.resume_workflow(fake_uuid)

        with pytest.raises(NotFoundError):
            await workflow_engine.cancel_with_restock(fake_uuid, reason="Test")


# ------------------------------------------------------------------
# 5. Concurrent Recovery Races: Row Locking and Double-Recovery Prevention
# ------------------------------------------------------------------


class TestAdversarialConcurrencyRecovery:
    """
    Stress-test concurrent recovery attempts on the same blocked instance.
    Validates row locking, isolation, and absence of double-execution corruptions.
    """

    async def test_concurrent_retry_step_race_detects_double_execution(
        self, blocked_order_wf: uuid.UUID, db_inspector: DBInspector
    ):
        """
        Adversarial Test: Concurrency Isolation on Simultaneous Retries.
        When two simultaneous recovery coroutines are dispatched for the same blocked instance,
        row locking and state machine guards MUST serialize them such that:
        - Exactly ONE recovery executes the pipeline to completion.
        - The competing recovery coroutine MUST be rejected with ConflictError (HTTP 409).
        - No duplicate financial transactions (invoices/payments) or duplicate step records exist.
        """
        override = {"payment_method": "CREDIT_CARD"}

        res1, res2 = await asyncio.gather(
            workflow_engine.retry_step(blocked_order_wf, override_payload=override),
            workflow_engine.retry_step(blocked_order_wf, override_payload=override),
            return_exceptions=True,
        )

        results = [res1, res2]
        exceptions = [r for r in results if isinstance(r, Exception)]
        successes = [r for r in results if not isinstance(r, Exception)]

        # Concurrency safety requirement:
        # One must succeed, and the losing coroutine must receive ConflictError.
        assert len(successes) == 1, (
            f"Concurrency Failure: Expected exactly 1 successful recovery, but got {len(successes)} "
            f"successes. Row locking failed to prevent competing recovery coroutine from executing!"
        )
        assert len(exceptions) == 1, (
            f"Concurrency Failure: Expected losing coroutine to raise ConflictError, "
            f"but got {len(exceptions)} exceptions."
        )
        assert isinstance(exceptions[0], ConflictError), (
            f"Expected ConflictError, got: {type(exceptions[0]).__name__}: {exceptions[0]}"
        )

        # Invariant: process_payment must have executed exactly once during recovery
        steps = await workflow_engine.list_steps(blocked_order_wf)
        committed_payments = [
            s
            for s in steps
            if s.step_name in ("process_payment", "PROCESS_PAYMENT")
            and s.step_status == StepStatus.COMMITTED
        ]
        assert len(committed_payments) == 1, (
            f"Double-Recovery Corruption: Expected 1 committed process_payment step, "
            f"found {len(committed_payments)}!"
        )

        await db_inspector.assert_all_invariants_pass()

    async def test_concurrent_retry_and_cancel_race_detects_deadlock(
        self, blocked_order_wf: uuid.UUID, db_inspector: DBInspector
    ):
        """
        Adversarial Test: Conflicting Recovery Operations (Scenario 10).
        When retry_step and cancel_with_restock are dispatched simultaneously on the same
        blocked instance:
        - Row locking must serialize the operations cleanly.
        - One operation wins; the losing operation MUST fail cleanly with ConflictError.
        - Zero unhandled PostgreSQL deadlocks or DBAPI transaction aborts.
        """
        override = {"payment_method": "CREDIT_CARD"}

        res1, res2 = await asyncio.gather(
            workflow_engine.retry_step(blocked_order_wf, override_payload=override),
            workflow_engine.cancel_with_restock(blocked_order_wf, reason="Customer cancel"),
            return_exceptions=True,
        )

        results = [res1, res2]
        exceptions = [r for r in results if isinstance(r, Exception)]
        successes = [r for r in results if not isinstance(r, Exception)]

        # Must not produce unhandled DBAPI errors or deadlocks
        for exc in exceptions:
            assert not isinstance(exc, EnterpriseSimDatabaseError), f"PostgreSQL DB error: {exc}"
            assert "deadlock" not in str(exc).lower(), f"PostgreSQL Deadlock detected: {exc}"
            assert "transaction is aborted" not in str(exc).lower(), f"Aborted transaction: {exc}"

        # Exactly one must succeed and the other must raise ConflictError
        assert len(successes) == 1, (
            f"Conflicting Recovery Failure: Expected exactly 1 successful action, got {len(successes)}"
        )
        assert len(exceptions) == 1
        assert isinstance(exceptions[0], ConflictError), (
            f"Expected ConflictError for competing conflicting recovery, got: {type(exceptions[0]).__name__}: {exceptions[0]}"
        )

        await db_inspector.assert_all_invariants_pass()
