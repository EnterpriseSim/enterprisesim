"""Concurrency tests for simultaneous REST and FastMCP workflow recovery state machines."""

from __future__ import annotations

import asyncio
import uuid
from decimal import Decimal
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from httpx import AsyncClient
from sqlalchemy import select

from enterprisesim.api.mcp_tools import mcp_app
from enterprisesim.business.billing import STANDARD_CHART_OF_ACCOUNTS
from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ConflictError,
    EnterpriseSimDatabaseError,
)
from enterprisesim.core.models import (
    AddressType,
    Customer,
    CustomerAddress,
    CustomerStatus,
    LedgerAccount,
    Order,
    OrderStatus,
    WorkflowInstance,
    WorkflowStatus,
    WorkflowType,
)
from enterprisesim.workflows import workflow_engine
from tests.e2e.helpers.db_inspector import DBInspector

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


async def ensure_accounts() -> None:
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


async def create_blocked_order_workflow(
    wh_id: int,
    prod_id: int,
    qty: int = 2,
) -> uuid.UUID:
    """Create a real order workflow instance blocked at payment step."""
    tag = uuid.uuid4().hex[:6]
    async with session_scope() as session:
        cust = Customer(
            external_ref=f"CUST-C2-{tag}",
            first_name="TestUser",
            last_name="Tester",
            email=f"chal2_{tag}@adversarial.org",
            phone="+1-555-0911",
            status=CustomerStatus.ACTIVE,
        )
        session.add(cust)
        await session.flush()

        addr = CustomerAddress(
            customer_id=cust.customer_id,
            street1=f"{tag} stress Blvd",
            city="Seattle",
            state="WA",
            postal_code="98101",
            type=AddressType.SHIPPING,
        )
        session.add(addr)
        await session.flush()
        cust_id = cust.customer_id

    payload = {
        "customer_id": cust_id,
        "warehouse_id": wh_id,
        "items": [{"product_id": prod_id, "quantity": qty, "unit_price": 50.00}],
        "payment_method": "DECLINED_CARD",
    }
    with pytest.raises(BusinessRuleViolationError) as exc_info:
        await workflow_engine.start_workflow(WorkflowType.ORDER, payload)

    wf_id = getattr(exc_info.value, "workflow_id", None)
    if not wf_id:
        async with session_scope() as session:
            wf = await session.scalar(
                select(WorkflowInstance)
                .where(WorkflowInstance.workflow_type == WorkflowType.ORDER)
                .order_by(WorkflowInstance.created_at.desc())
            )
            assert wf is not None
            wf_id = wf.workflow_id

    return wf_id


# ------------------------------------------------------------------
# Adversarial Challenge 1: Cross-Interface Race (REST vs FastMCP)
# ------------------------------------------------------------------


class TestCrossInterfaceRecoveryRace:
    """Simultaneous recovery collision between REST and FastMCP on the exact same workflow."""

    async def test_simultaneous_rest_and_mcp_recovery_race(
        self,
        clean_db,
        seeded_catalog,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        Adversarial Scenario:
        - A real blocked order workflow is targeted by REST POST /recover and FastMCP recover_wf simultaneously.
        - Exactly one interface must succeed:
          - If REST wins: HTTP 200, FastMCP gets ToolError.
          - If FastMCP wins: MCP returns dict, REST gets HTTP 409 Conflict.
        - Terminal state is RECOVERED or COMPLETED.
        - Zero unhandled exceptions or database corruption.
        """
        await ensure_accounts()
        wh_id = seeded_catalog["warehouse_id"]
        prod_id = seeded_catalog["product_id"]

        wf_id = await create_blocked_order_workflow(wh_id, prod_id, qty=1)

        rest_task = rest_client.post(
            f"/api/v1/workflows/{wf_id}/recover",
            json={
                "action": "RETRY_STEP",
                "parameters": {"payment_method": "CREDIT_CARD"},
            },
        )

        async with Client(mcp_app) as mcp:
            mcp_task = mcp.call_tool(
                "recover_wf",
                {
                    "workflow_id": str(wf_id),
                    "action": "CANCEL_AND_RELEASE",
                    "parameters": {"reason": "Concurrent MCP cancellation"},
                },
            )

            rest_res, mcp_res = await asyncio.gather(rest_task, mcp_task, return_exceptions=True)

        # Evaluate REST result
        assert not isinstance(rest_res, Exception), f"REST crashed unexpectedly: {rest_res}"
        rest_status = rest_res.status_code

        # Evaluate FastMCP result
        mcp_succeeded = not isinstance(mcp_res, Exception) and not (
            isinstance(mcp_res, dict) and (mcp_res.get("isError") or "error" in mcp_res)
        )
        mcp_conflicted = isinstance(mcp_res, ToolError) or (
            isinstance(mcp_res, Exception) and "Conflict" in str(mcp_res)
        )

        # Assert exactly one winner across the REST/MCP boundary
        if rest_status in (200, 201):
            assert mcp_conflicted, f"REST won (200), but FastMCP did not conflict: {mcp_res}"
        elif rest_status == 409:
            assert mcp_succeeded, f"REST got 409 Conflict, but FastMCP did not succeed: {mcp_res}"
        else:
            pytest.fail(f"Unexpected REST status code: {rest_status}, text: {rest_res.text}")

        # Assert final workflow status is valid terminal state
        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            assert wf.status in (
                WorkflowStatus.COMPLETED,
                WorkflowStatus.CANCELLED,
                WorkflowStatus.RECOVERED,
            )

        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# Adversarial Challenge 2: Multi-Workflow Fleet Saturation Under Concurrent Recovery
# ------------------------------------------------------------------


class TestFleetSaturationRecoveryStress:
    """Stress-test 10 independent workflows undergoing 5 concurrent recovery operations each."""

    async def test_fleet_of_10_workflows_5_way_concurrent_recovery_each(
        self,
        clean_db,
        seeded_catalog,
        db_inspector: DBInspector,
    ):
        """
        Adversarial Scenario:
        - 10 distinct blocked workflows.
        - For EACH workflow, launch 5 simultaneous operations:
          - 2x retry_step
          - 2x cancel_with_restock
          - 1x adjust_and_resume
        - Total 50 operations executing in parallel.
        - For EACH workflow: exactly 1 operation must succeed and exactly 4 must fail with ConflictError.
        - Zero deadlocks (Postgres error 40P01), zero database transaction errors.
        - All 10 workflows reach terminal states (COMPLETED or CANCELLED).
        """
        await ensure_accounts()
        wh_id = seeded_catalog["warehouse_id"]
        prod_id = seeded_catalog["product_id"]

        # Create 10 blocked workflows
        wf_ids = [await create_blocked_order_workflow(wh_id, prod_id, qty=1) for _ in range(10)]
        assert len(wf_ids) == 10

        async def race_single_workflow(wf_id: uuid.UUID) -> list[Any]:
            tasks = [
                workflow_engine.retry_step(
                    wf_id, override_payload={"payment_method": "CREDIT_CARD"}
                ),
                workflow_engine.retry_step(
                    wf_id, override_payload={"payment_method": "CREDIT_CARD"}
                ),
                workflow_engine.cancel_with_restock(wf_id, reason="Stress cancel 1"),
                workflow_engine.cancel_with_restock(wf_id, reason="Stress cancel 2"),
                workflow_engine.adjust_and_resume(
                    wf_id, updated_payload={"payment_method": "CREDIT_CARD"}
                ),
            ]
            return await asyncio.gather(*tasks, return_exceptions=True)

        # Launch all 10 fleet races simultaneously (50 operations in flight)
        fleet_tasks = [race_single_workflow(wf_id) for wf_id in wf_ids]
        fleet_results = await asyncio.gather(*fleet_tasks)

        # Audit results for each workflow
        for i, results in enumerate(fleet_results):
            successes = [r for r in results if not isinstance(r, Exception)]
            exceptions = [r for r in results if isinstance(r, Exception)]

            assert len(successes) == 1, (
                f"Workflow {wf_ids[i]} expected exactly 1 winner, got {len(successes)}: {successes}"
            )
            assert len(exceptions) == 4, (
                f"Workflow {wf_ids[i]} expected exactly 4 losers, got {len(exceptions)}: {exceptions}"
            )

            for exc in exceptions:
                assert isinstance(exc, ConflictError), (
                    f"Workflow {wf_ids[i]} loser was not ConflictError: {type(exc)}: {exc}"
                )
                assert not isinstance(exc, EnterpriseSimDatabaseError)

        # Check all 10 workflows are in valid terminal status
        async with session_scope() as session:
            for wf_id in wf_ids:
                wf = await session.get(WorkflowInstance, wf_id)
                assert wf.status in (
                    WorkflowStatus.COMPLETED,
                    WorkflowStatus.CANCELLED,
                )

        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# Adversarial Challenge 3: Real DAG Concurrent Race (Retry vs Cancel)
# ------------------------------------------------------------------


class TestRealDagRetryVsCancelRace:
    """Stress-test retry_step racing with cancel_with_restock on real order workflows."""

    async def test_real_dag_retry_vs_cancel_conservation_of_stock(
        self,
        clean_db,
        seeded_catalog,
        db_inspector: DBInspector,
    ):
        """
        Adversarial Scenario:
        - Real order workflow blocked at payment with 5 units reserved.
        - Starting inventory: on_hand=100, reserved=5, available=95.
        - Concurrent retry_step (with valid card) vs cancel_with_restock.
        - If retry wins:
          - Workflow COMPLETED
          - Order FULFILLMENT_QUEUED
          - on_hand=100, allocated=5, reserved=0, available=95
        - If cancel wins:
          - Workflow CANCELLED
          - Order CANCELLED
          - on_hand=100, allocated=0, reserved=0, available=100
        - Exactly one succeeds; loser gets ConflictError.
        - Invariant INV-01 and INV-02 strictly hold.
        """
        await ensure_accounts()
        wh_id = seeded_catalog["warehouse_id"]
        prod_id = seeded_catalog["product_id"]

        wf_id = await create_blocked_order_workflow(wh_id, prod_id, qty=5)

        # Verify initial reservation
        inv_init = await db_inspector.get_inventory(wh_id, prod_id)
        assert inv_init["reserved_qty"] == 5
        assert inv_init["available_qty"] == 95

        t_retry = workflow_engine.retry_step(
            wf_id, override_payload={"payment_method": "CREDIT_CARD"}
        )
        t_cancel = workflow_engine.cancel_with_restock(wf_id, reason="Customer cancelled")

        res_retry, res_cancel = await asyncio.gather(t_retry, t_cancel, return_exceptions=True)

        results = [res_retry, res_cancel]
        successes = [r for r in results if not isinstance(r, Exception)]
        exceptions = [r for r in results if isinstance(r, Exception)]

        assert len(successes) == 1, f"Expected 1 winner, got {len(successes)}"
        assert len(exceptions) == 1, f"Expected 1 loser, got {len(exceptions)}"
        assert isinstance(exceptions[0], ConflictError)

        inv_final = await db_inspector.get_inventory(wh_id, prod_id)

        async with session_scope() as session:
            wf = await session.get(WorkflowInstance, wf_id)
            order = await session.get(Order, wf.context_data["order_id"])

            if not isinstance(res_retry, Exception):
                # Retry won
                assert wf.status == WorkflowStatus.COMPLETED
                assert order.status == OrderStatus.FULFILLMENT_QUEUED
                assert inv_final["allocated_qty"] == 5
                assert inv_final["reserved_qty"] == 0
                assert inv_final["available_qty"] == 95
            else:
                # Cancel won
                assert wf.status == WorkflowStatus.CANCELLED
                assert order.status == OrderStatus.CANCELLED
                assert inv_final["allocated_qty"] == 0
                assert inv_final["reserved_qty"] == 0
                assert inv_final["available_qty"] == 100

        await db_inspector.assert_all_invariants_pass()
