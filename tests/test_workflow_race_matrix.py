"""Race-matrix tests for simultaneous workflow retry/cancel calls and terminal state immutability."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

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
)
from enterprisesim.core.models import (
    Customer,
    CustomerStatus,
    InventoryLevel,
    Order,
    OrderStatus,
    StepStatus,
    WorkflowInstance,
    WorkflowStatus,
    WorkflowType,
)
from enterprisesim.workflows import workflow_engine
from tests.e2e.helpers.db_inspector import DBInspector


@pytest.fixture
async def isolated_cust(clean_db, seeded_catalog) -> int:
    """Create an isolated active customer for stress tests."""
    async with session_scope() as session:
        cust = Customer(
            external_ref=f"CUST-CHAL4-{uuid.uuid4().hex[:8].upper()}",
            first_name="Zaphod",
            last_name="Beeblebrox",
            email=f"zaphod.{uuid.uuid4().hex[:6]}@heartofgold.org",
            phone="+1-555-0420",
            status=CustomerStatus.ACTIVE,
        )
        session.add(cust)
        await session.flush()
        return cust.customer_id


@pytest.fixture
async def blocked_order_info(clean_db, seeded_catalog, isolated_cust: int) -> dict[str, Any]:
    """Create an order workflow instance blocked at process_payment."""
    payload = {
        "customer_id": isolated_cust,
        "warehouse_id": seeded_catalog["warehouse_id"],
        "items": [
            {
                "product_id": seeded_catalog["product_id"],
                "quantity": 3,
                "unit_price": 75.00,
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
        return {
            "workflow_id": wf.workflow_id,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "product_id": seeded_catalog["product_id"],
        }


class TestMultiWayConcurrencyRetry:
    """Stress-test 10 simultaneous retries on a single blocked instance."""

    async def test_10_concurrent_retries_exactly_one_succeeds(
        self, blocked_order_info: dict[str, Any], db_inspector: DBInspector
    ):
        """
        Adversarial Test: 10 coroutines simultaneously invoke retry_step.
        Requirements:
        - Exactly 1 coroutine succeeds and completes the workflow.
        - Exactly 9 coroutines fail with ConflictError.
        - Zero duplicate payments or duplicate invoices in PostgreSQL.
        - Final workflow status is COMPLETED.
        """
        wf_id = blocked_order_info["workflow_id"]
        override = {"payment_method": "CREDIT_CARD"}
        concurrency_count = 10

        tasks = [
            workflow_engine.retry_step(wf_id, override_payload=override)
            for _ in range(concurrency_count)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        successes = [r for r in results if not isinstance(r, Exception)]
        exceptions = [r for r in results if isinstance(r, Exception)]

        assert len(successes) == 1, (
            f"Expected exactly 1 success out of 10 concurrent retries, but got {len(successes)}!"
        )
        assert len(exceptions) == concurrency_count - 1, (
            f"Expected {concurrency_count - 1} exceptions, but got {len(exceptions)}!"
        )

        for exc in exceptions:
            assert isinstance(exc, ConflictError), (
                f"Expected ConflictError for competing retry coroutine, got {type(exc).__name__}: {exc}"
            )
            assert not isinstance(exc, EnterpriseSimDatabaseError)

        # Assert workflow completed
        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status == WorkflowStatus.COMPLETED

            # Assert order fulfilled
            order = await session.get(Order, wf.context_data["order_id"])
            assert order is not None
            assert order.status == OrderStatus.FULFILLMENT_QUEUED

        # Check step audit history: process_payment must have exactly 1 COMMITTED step
        steps = await workflow_engine.list_steps(wf_id)
        committed_payments = [
            s
            for s in steps
            if s.step_name in ("process_payment", "PROCESS_PAYMENT")
            and s.step_status == StepStatus.COMMITTED
        ]
        assert len(committed_payments) == 1, (
            f"Expected exactly 1 committed payment step, found {len(committed_payments)}!"
        )

        await db_inspector.assert_all_invariants_pass()


class TestMultiWayConflictingRecoveryRace:
    """Stress-test mixed concurrent operations: retries racing against cancellations."""

    async def test_10_concurrent_mixed_retries_and_cancels(
        self, blocked_order_info: dict[str, Any], db_inspector: DBInspector
    ):
        """
        Adversarial Test: 5 retry_step coroutines race with 5 cancel_with_restock coroutines.
        Requirements:
        - Exactly 1 coroutine wins.
        - 9 coroutines are cleanly rejected with ConflictError.
        - Zero unhandled database deadlocks or aborted transactions.
        - Database state is completely coherent and satisfies all invariants.
        """
        wf_id = blocked_order_info["workflow_id"]
        override = {"payment_method": "CREDIT_CARD"}

        tasks = []
        for i in range(5):
            tasks.append(workflow_engine.retry_step(wf_id, override_payload=override))
            tasks.append(
                workflow_engine.cancel_with_restock(wf_id, reason=f"Concurrent cancel request {i}")
            )

        results = await asyncio.gather(*tasks, return_exceptions=True)

        successes = [r for r in results if not isinstance(r, Exception)]
        exceptions = [r for r in results if isinstance(r, Exception)]

        assert len(successes) == 1, (
            f"Expected exactly 1 winner out of 10 racing operations, got {len(successes)}"
        )
        assert len(exceptions) == 9

        for exc in exceptions:
            assert isinstance(exc, ConflictError), f"Expected ConflictError, got {type(exc)}: {exc}"
            assert not isinstance(exc, EnterpriseSimDatabaseError)

        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status in (WorkflowStatus.COMPLETED, WorkflowStatus.CANCELLED)

            inv = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == blocked_order_info["product_id"],
                    InventoryLevel.warehouse_id == blocked_order_info["warehouse_id"],
                )
            )

            if wf.status == WorkflowStatus.COMPLETED:
                assert inv.allocated_qty == 3
                assert inv.reserved_qty == 0
            else:
                assert inv.reserved_qty == 0
                assert inv.available_qty == 100

        await db_inspector.assert_all_invariants_pass()


class TestSimultaneousDualCancelRace:
    """Stress-test 2 concurrent cancellations on a blocked order workflow."""

    async def test_concurrent_dual_cancel_prevents_double_restock(
        self, blocked_order_info: dict[str, Any], db_inspector: DBInspector
    ):
        """
        Adversarial Test: Two agents simultaneously call cancel_with_restock.
        Requirements:
        - Exactly 1 succeeds, exactly 1 raises ConflictError.
        - Reserved stock is returned to available stock EXACTLY ONCE (no double-restock bug).
        """
        wf_id = blocked_order_info["workflow_id"]
        wh_id = blocked_order_info["warehouse_id"]
        prod_id = blocked_order_info["product_id"]

        # Starting stock before cancel: on_hand=100, reserved=3, available=97
        async with session_scope() as session:
            inv_before = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv_before.reserved_qty == 3
            assert inv_before.available_qty == 97

        res1, res2 = await asyncio.gather(
            workflow_engine.cancel_with_restock(wf_id, reason="Agent 1 cancel"),
            workflow_engine.cancel_with_restock(wf_id, reason="Agent 2 cancel"),
            return_exceptions=True,
        )

        results = [res1, res2]
        successes = [r for r in results if not isinstance(r, Exception)]
        exceptions = [r for r in results if isinstance(r, Exception)]

        assert len(successes) == 1, f"Expected exactly 1 successful cancel, got {len(successes)}"
        assert len(exceptions) == 1
        assert isinstance(exceptions[0], ConflictError)

        # Verify inventory: available MUST be 100, NOT 103 (double restock)
        async with session_scope() as session:
            inv_after = await session.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            assert inv_after.reserved_qty == 0
            assert inv_after.available_qty == 100, (
                f"Double restock corruption detected! Expected available=100, got {inv_after.available_qty}"
            )

        await db_inspector.assert_all_invariants_pass()


class TestTerminalStateImmutabilityMatrix:
    """Exhaustive matrix of recovery calls on COMPLETED, CANCELLED, and RECOVERED workflows."""

    @pytest.mark.parametrize(
        "terminal_status",
        [WorkflowStatus.COMPLETED, WorkflowStatus.CANCELLED, WorkflowStatus.RECOVERED],
    )
    async def test_direct_engine_terminal_immutability(
        self, blocked_order_info: dict[str, Any], terminal_status: WorkflowStatus
    ):
        """All 5 engine recovery methods must raise ConflictError on terminal status."""
        wf_id = blocked_order_info["workflow_id"]
        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            wf.status = terminal_status

        # 1. retry_step
        with pytest.raises(ConflictError) as exc1:
            await workflow_engine.retry_step(wf_id)
        assert "terminal" in str(exc1.value).lower()

        # 2. resume_workflow
        with pytest.raises(ConflictError) as exc2:
            await workflow_engine.resume_workflow(wf_id)
        assert "terminal" in str(exc2.value).lower()

        # 3. adjust_and_resume
        with pytest.raises(ConflictError) as exc3:
            await workflow_engine.adjust_and_resume(wf_id, {"param": "val"})
        assert "terminal" in str(exc3.value).lower()

        # 4. cancel_with_restock
        with pytest.raises(ConflictError) as exc4:
            await workflow_engine.cancel_with_restock(wf_id, reason="Illegal cancel")
        assert "terminal" in str(exc4.value).lower()

        # 5. recover_workflow
        with pytest.raises(ConflictError) as exc5:
            await workflow_engine.recover_workflow(wf_id, action="RETRY_STEP")
        assert "terminal" in str(exc5.value).lower()

    @pytest.mark.parametrize(
        "terminal_status",
        [WorkflowStatus.COMPLETED, WorkflowStatus.CANCELLED, WorkflowStatus.RECOVERED],
    )
    async def test_rest_api_terminal_immutability_returns_409(
        self,
        blocked_order_info: dict[str, Any],
        terminal_status: WorkflowStatus,
        rest_client: AsyncClient,
    ):
        """All REST recovery endpoints must return HTTP 409 Conflict on terminal status."""
        wf_id = blocked_order_info["workflow_id"]
        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            wf.status = terminal_status

        # POST /api/v1/workflows/{id}/retry
        r_retry = await rest_client.post(f"/api/v1/workflows/{wf_id}/retry")
        assert r_retry.status_code == 409, (
            f"Expected 409, got {r_retry.status_code}: {r_retry.text}"
        )

        # POST /api/v1/workflows/{id}/resume
        r_resume = await rest_client.post(f"/api/v1/workflows/{wf_id}/resume")
        assert r_resume.status_code == 409, (
            f"Expected 409, got {r_resume.status_code}: {r_resume.text}"
        )

        # POST /api/v1/workflows/{id}/cancel
        r_cancel = await rest_client.post(
            f"/api/v1/workflows/{wf_id}/cancel", json={"reason": "Late cancel"}
        )
        assert r_cancel.status_code == 409, (
            f"Expected 409, got {r_cancel.status_code}: {r_cancel.text}"
        )

        # POST /api/v1/workflows/{id}/recover (RETRY_STEP)
        r_rec1 = await rest_client.post(
            f"/api/v1/workflows/{wf_id}/recover",
            json={"action": "RETRY_STEP", "parameters": {}},
        )
        assert r_rec1.status_code == 409, f"Expected 409, got {r_rec1.status_code}: {r_rec1.text}"

        # POST /api/v1/workflows/{id}/recover (RESUME)
        r_rec2 = await rest_client.post(
            f"/api/v1/workflows/{wf_id}/recover",
            json={"action": "RESUME", "parameters": {}},
        )
        assert r_rec2.status_code == 409, f"Expected 409, got {r_rec2.status_code}: {r_rec2.text}"

    @pytest.mark.parametrize(
        "terminal_status",
        [WorkflowStatus.COMPLETED, WorkflowStatus.CANCELLED, WorkflowStatus.RECOVERED],
    )
    async def test_fastmcp_tools_terminal_immutability_raises_tool_error(
        self, blocked_order_info: dict[str, Any], terminal_status: WorkflowStatus
    ):
        """FastMCP recovery tools must raise ToolError wrapping Conflict on terminal status."""
        wf_id = blocked_order_info["workflow_id"]
        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            wf.status = terminal_status

        async with Client(mcp_app) as mcp:
            with pytest.raises(ToolError):
                await mcp.call_tool(
                    "recover_wf",
                    {"workflow_id": str(wf_id), "action": "RETRY_STEP"},
                )

            with pytest.raises(ToolError):
                await mcp.call_tool(
                    "cancel_workflow_with_restock",
                    {"workflow_id": str(wf_id), "reason": "MCP cancel attempt"},
                )


class TestNonRecoverableIntermediateStates:
    """Verify that in-progress, running, and pending workflows cannot be recovered."""

    @pytest.mark.parametrize(
        "active_status",
        [WorkflowStatus.PENDING, WorkflowStatus.RUNNING, WorkflowStatus.IN_PROGRESS],
    )
    async def test_active_workflow_cannot_be_recovered(
        self, blocked_order_info: dict[str, Any], active_status: WorkflowStatus
    ):
        """Workflows that are active/running reject recovery calls with ConflictError."""
        wf_id = blocked_order_info["workflow_id"]
        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            wf.status = active_status

        with pytest.raises(ConflictError):
            await workflow_engine.retry_step(wf_id)

        with pytest.raises(ConflictError):
            await workflow_engine.resume_workflow(wf_id)

        with pytest.raises(ConflictError):
            await workflow_engine.adjust_and_resume(wf_id, {"param": "val"})

        with pytest.raises(ConflictError):
            await workflow_engine.cancel_with_restock(wf_id, reason="Cannot cancel running")


class TestMultiWorkflowTypeTerminalImmutability:
    """Verify terminal immutability holds across all 5 workflow types in EnterpriseSim."""

    @pytest.mark.parametrize(
        "wf_type",
        [
            WorkflowType.ORDER,
            WorkflowType.REFUND,
            WorkflowType.ONBOARDING,
            WorkflowType.REPLENISHMENT,
            WorkflowType.INCIDENT,
        ],
    )
    async def test_all_five_workflow_types_terminal_immutability(
        self, clean_db, wf_type: WorkflowType
    ):
        """Ensure all 5 workflow types enforce terminal immutability when RECOVERED or COMPLETED."""
        wf_id = uuid.uuid4()
        async with session_scope() as session:
            wf = WorkflowInstance(
                workflow_id=wf_id,
                workflow_type=wf_type,
                current_step="finished",
                status=WorkflowStatus.RECOVERED,
                context_data={},
            )
            session.add(wf)

        with pytest.raises(ConflictError):
            await workflow_engine.retry_step(wf_id)

        with pytest.raises(ConflictError):
            await workflow_engine.resume_workflow(wf_id)

        with pytest.raises(ConflictError):
            await workflow_engine.cancel_with_restock(wf_id, reason="Should reject")
