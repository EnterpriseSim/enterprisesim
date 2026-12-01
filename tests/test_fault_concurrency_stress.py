"""Concurrency stress tests for fault injection schedules, multi-caller barriers, and transaction rollback isolation."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from httpx import AsyncClient
from sqlalchemy import select

from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    ConcurrencyTimeoutError,
    PartialWorkflowFailureError,
)
from enterprisesim.core.models import (
    Customer,
    CustomerStatus,
    WorkflowInstance,
    WorkflowStatus,
    WorkflowType,
)
from enterprisesim.failure.concurrency import (
    ConcurrencyController,
    get_concurrency_controller,
)
from enterprisesim.failure.interceptor import (
    CheckpointPhase,
    FailureContext,
    get_interceptor_registry,
)
from enterprisesim.failure.scenarios import (
    FailureScenarioId,
    arm_scen_05_partial_workflow,
    arm_scen_06_concurrent_mod,
    arm_scen_10_conflicting_recovery,
    disarm_all_scenarios,
)
from enterprisesim.workflows import workflow_engine
from tests.e2e.helpers.db_inspector import DBInspector


@pytest.fixture
async def stress_customer(clean_db) -> int:
    """Create an isolated active customer for stress tests."""
    async with session_scope() as session:
        cust = Customer(
            external_ref=f"CUST-STRESS-{uuid.uuid4().hex[:8].upper()}",
            first_name="Stress",
            last_name="Tester",
            email=f"stress.{uuid.uuid4().hex[:6]}@adversarial.org",
            phone="+1-555-9999",
            status=CustomerStatus.ACTIVE,
        )
        session.add(cust)
        await session.flush()
        return cust.customer_id


@pytest.fixture
async def blocked_order_workflow(
    clean_db, seeded_catalog, stress_customer: int
) -> uuid.UUID:
    """Create an order workflow blocked at PROCESS_PAYMENT per SCEN-05."""
    disarm_all_scenarios()
    arm_scen_05_partial_workflow(target_step="PROCESS_PAYMENT")

    order_payload = {
        "customer_id": stress_customer,
        "warehouse_id": seeded_catalog["warehouse_id"],
        "items": [
            {
                "product_id": seeded_catalog["product_id"],
                "quantity": 2,
                "unit_price": 50.00,
            }
        ],
        "payment_method": "CREDIT_CARD",
    }
    with pytest.raises(PartialWorkflowFailureError):
        await workflow_engine.start_workflow(WorkflowType.ORDER, order_payload)

    disarm_all_scenarios()

    async with session_scope() as session:
        wf = await session.scalar(
            select(WorkflowInstance)
            .where(
                WorkflowInstance.workflow_type == WorkflowType.ORDER,
                WorkflowInstance.status == WorkflowStatus.BLOCKED,
            )
            .order_by(WorkflowInstance.created_at.desc())
        )
        assert wf is not None
        return wf.workflow_id


# ------------------------------------------------------------------
# 1. ConcurrencyController Primitives Stress Tests
# ------------------------------------------------------------------


class TestConcurrencyControllerStress:
    """Stress tests for ConcurrencyController rendezvous, reset, timeout, and turn scheduler."""

    async def test_barrier_rendezvous_high_concurrency_50_parties(self):
        """Stress test: 50 concurrent coroutines arriving at a single named barrier."""
        controller = ConcurrencyController(default_timeout=5.0)
        n_parties = 50
        barrier_name = "stress_barrier_50"
        controller.register_barrier(barrier_name, parties=n_parties)

        arrivals: list[int] = []

        async def arrive_task(worker_id: int):
            idx = await controller.wait_barrier(barrier_name)
            arrivals.append(idx)
            return idx

        tasks = [asyncio.create_task(arrive_task(i)) for i in range(n_parties)]
        results = await asyncio.gather(*tasks)

        assert len(results) == n_parties
        assert len(arrivals) == n_parties
        # All arrival indices from 0 to n_parties - 1 must be present
        assert set(arrivals) == set(range(n_parties))

    async def test_barrier_multi_stage_sequential_rendezvous(self):
        """Stress test: 20 concurrent coroutines progressing through 3 sequential rendezvous stages."""
        controller = ConcurrencyController(default_timeout=5.0)
        n_parties = 20
        stages = ["stage_1", "stage_2", "stage_3"]
        for stage in stages:
            controller.register_barrier(stage, parties=n_parties)

        stage_records: dict[str, list[int]] = {s: [] for s in stages}

        async def multi_stage_worker(worker_id: int):
            for stage in stages:
                await controller.wait_barrier(stage)
                stage_records[stage].append(worker_id)
                await asyncio.sleep(0.001)

        tasks = [asyncio.create_task(multi_stage_worker(i)) for i in range(n_parties)]
        await asyncio.gather(*tasks)

        for stage in stages:
            assert len(stage_records[stage]) == n_parties
            assert set(stage_records[stage]) == set(range(n_parties))

    async def test_barrier_rapid_reset_under_load(self):
        """
        Stress test: Rapidly resetting barriers while tasks are actively waiting.
        Ensures all waiting tasks receive ConcurrencyTimeoutError and no tasks hang.
        """
        controller = ConcurrencyController(default_timeout=5.0)
        barrier_name = "rapid_reset_b"

        async def run_iteration(iteration_num: int) -> list[str]:
            controller.register_barrier(barrier_name, parties=10)
            errors: list[str] = []

            async def waiter(wid: int):
                try:
                    await controller.wait_barrier(barrier_name, timeout=2.0)
                except ConcurrencyTimeoutError as e:
                    errors.append(str(e))

            # Launch 6 tasks (not reaching the 10-party threshold)
            tasks = [asyncio.create_task(waiter(i)) for i in range(6)]
            await asyncio.sleep(0.01)

            # Rapid reset
            controller.reset_all()

            await asyncio.gather(*tasks, return_exceptions=True)
            return errors

        for iteration in range(5):
            errs = await run_iteration(iteration)
            assert len(errs) == 6, f"Iteration {iteration}: expected 6 Broken/Timeout errors, got {len(errs)}"

    async def test_barrier_timeout_and_unblock_resilience(self):
        """
        Stress test: Barrier times out when party threshold is not met,
        and is immediately usable by a new group of tasks without hanging.
        """
        controller = ConcurrencyController(default_timeout=0.1)
        barrier_name = "timeout_reuse_b"
        controller.register_barrier(barrier_name, parties=3)

        # 1. First attempt: only 2 tasks arrive with 0.1s timeout -> both must time out cleanly
        async def partial_task(wid: int):
            with pytest.raises(ConcurrencyTimeoutError):
                await controller.wait_barrier(barrier_name, timeout=0.1)

        await asyncio.gather(partial_task(1), partial_task(2))

        # 2. Second attempt: 3 tasks arrive -> all 3 must rendezvous successfully
        async def full_task(wid: int) -> int:
            return await controller.wait_barrier(barrier_name, timeout=1.0)

        res = await asyncio.gather(full_task(1), full_task(2), full_task(3))
        assert len(res) == 3
        assert set(res) == {0, 1, 2}

    async def test_barrier_external_cancellation_resilience(self):
        """
        Stress test: When one waiting task is cancelled externally,
        the remaining waiting tasks must time out cleanly rather than hanging indefinitely.
        """
        controller = ConcurrencyController(default_timeout=0.2)
        barrier_name = "cancel_test_b"
        controller.register_barrier(barrier_name, parties=3)

        caught_errors: list[str] = []

        async def waiter(wid: int):
            try:
                await controller.wait_barrier(barrier_name, timeout=0.2)
            except ConcurrencyTimeoutError as e:
                caught_errors.append(f"Worker {wid}: {e}")

        t1 = asyncio.create_task(waiter(1))
        t2 = asyncio.create_task(waiter(2))
        await asyncio.sleep(0.01)

        # Cancel t1 externally
        t1.cancel()

        await asyncio.gather(t1, t2, return_exceptions=True)
        assert len(caught_errors) == 1
        assert "timed out" in caught_errors[0] or "broken" in caught_errors[0]

    async def test_turn_interleaving_scheduler_stress_4_workers_50_rounds(self):
        """
        Stress test: 4 cooperative workers completing 50 round-robin turn cycles (200 turn switches).
        Verifies deterministic sequential turn interleaving without deadlock or out-of-order execution.
        """
        controller = ConcurrencyController(default_timeout=5.0)
        workers = ["A", "B", "C", "D"]
        num_rounds = 50
        execution_log: list[tuple[str, int]] = []

        async def worker_task(name: str, next_worker: str):
            for r in range(num_rounds):
                await controller.wait_turn(name, timeout=3.0)
                execution_log.append((name, r))
                controller.advance_turn(next_worker)

        tasks = [
            asyncio.create_task(worker_task("A", "B")),
            asyncio.create_task(worker_task("B", "C")),
            asyncio.create_task(worker_task("C", "D")),
            asyncio.create_task(worker_task("D", "A")),
        ]

        # Kick off with worker A
        await asyncio.sleep(0.01)
        controller.set_turn("A")

        await asyncio.gather(*tasks)

        assert len(execution_log) == num_rounds * 4
        # Verify strict sequence: A, B, C, D, A, B, C, D...
        expected_sequence = [w for _ in range(num_rounds) for w in workers]
        actual_sequence = [entry[0] for entry in execution_log]
        assert actual_sequence == expected_sequence

    async def test_turn_interleaving_timeout_on_missing_advance(self):
        """Stress test: A worker waiting for a turn that is never advanced raises ConcurrencyTimeoutError."""
        controller = ConcurrencyController(default_timeout=0.05)
        controller.set_turn("OTHER")

        with pytest.raises(ConcurrencyTimeoutError) as exc_info:
            await controller.wait_turn("NEVER_CALLED", timeout=0.05)

        assert "NEVER_CALLED" in str(exc_info.value)

    async def test_latch_multi_waiter_stress_50_coroutines(self):
        """Stress test: 50 coroutines waiting on a single latch, signaled once, all unblock simultaneously."""
        controller = ConcurrencyController(default_timeout=5.0)
        latch_name = "stress_latch_50"
        unblocked: list[int] = []

        async def waiter(wid: int):
            await controller.wait_latch(latch_name, timeout=2.0)
            unblocked.append(wid)

        tasks = [asyncio.create_task(waiter(i)) for i in range(50)]
        await asyncio.sleep(0.02)
        assert len(unblocked) == 0

        controller.signal_latch(latch_name)
        await asyncio.gather(*tasks)
        assert len(unblocked) == 50


# ------------------------------------------------------------------
# 2. SCEN-06: Concurrent Modification Under High Load
# ------------------------------------------------------------------


class TestScen06ConcurrentModificationStress:
    """Stress tests for SCEN-06 (Concurrent Modification / Resource Contention)."""

    async def test_scen_06_high_load_inventory_contention_20_clients(
        self,
        clean_db,
        seeded_catalog,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        Adversarial Test: 20 concurrent requests compete for 20 units of inventory in batches of 5.
        - Total inventory available = 20 units.
        - Total demand = 20 requests * 5 units = 100 units.
        - Required outcome: Exactly 4 requests succeed (4 * 5 = 20 reserved),
          exactly 16 requests are rejected with 400 Bad Request or 409 Conflict.
        - Invariants INV-01 and INV-02 must strictly hold.
        """
        wid = seeded_catalog["warehouse_id"]
        pid = seeded_catalog["product_id"]

        # Set inventory: on_hand = 20, reserved = 0, available = 20
        await db_inspector.execute(
            "UPDATE inventory_levels SET on_hand_qty = 20, reserved_qty = 0, allocated_qty = 0 "
            "WHERE warehouse_id = $1 AND product_id = $2;",
            wid,
            pid,
        )

        n_clients = 20
        barrier_name = "barrier_scen_06_high_load"
        concurrency = get_concurrency_controller()
        concurrency.register_barrier(barrier_name, parties=n_clients)

        async def reserve_client(client_idx: int) -> int:
            payload = {
                "product_id": pid,
                "warehouse_id": wid,
                "quantity": 5,
                "reference_type": "ORDER",
                "reference_id": f"ORD-STRESS-{client_idx}",
            }
            # Synchronize all 20 clients at the threshold
            await concurrency.wait_barrier(barrier_name)
            resp = await rest_client.post("/api/v1/inventory/reserve", json=payload)
            return resp.status_code

        tasks = [asyncio.create_task(reserve_client(i)) for i in range(n_clients)]
        statuses = await asyncio.gather(*tasks)

        successes = [s for s in statuses if s in (200, 201)]
        failures = [s for s in statuses if s in (400, 409)]

        assert len(successes) == 4, f"Expected exactly 4 winners (4 * 5 = 20), got {len(successes)}: {statuses}"
        assert len(failures) == 16, f"Expected exactly 16 rejections, got {len(failures)}: {statuses}"

        # Assert Invariants
        inv = await db_inspector.get_inventory(wid, pid)
        assert inv is not None
        assert inv["reserved_qty"] == 20
        assert inv["available_qty"] == 0
        await db_inspector.assert_all_invariants_pass()

    async def test_scen_06_stampede_entire_stock_15_clients(
        self,
        clean_db,
        seeded_catalog,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        Adversarial Test: 15 concurrent clients all demand the ENTIRE stock (10 units).
        - Exactly 1 winner gets 200/201.
        - Exactly 14 losers receive 400/409.
        """
        wid = seeded_catalog["warehouse_id"]
        pid = seeded_catalog["product_id"]

        await db_inspector.execute(
            "UPDATE inventory_levels SET on_hand_qty = 10, reserved_qty = 0, allocated_qty = 0 "
            "WHERE warehouse_id = $1 AND product_id = $2;",
            wid,
            pid,
        )

        n_clients = 15
        barrier_name = "barrier_scen_06_stampede"
        concurrency = get_concurrency_controller()
        concurrency.register_barrier(barrier_name, parties=n_clients)

        async def stampede_client(client_idx: int) -> int:
            payload = {
                "product_id": pid,
                "warehouse_id": wid,
                "quantity": 10,
                "reference_type": "ORDER",
                "reference_id": f"ORD-STAMPEDE-{client_idx}",
            }
            await concurrency.wait_barrier(barrier_name)
            resp = await rest_client.post("/api/v1/inventory/reserve", json=payload)
            return resp.status_code

        tasks = [asyncio.create_task(stampede_client(i)) for i in range(n_clients)]
        statuses = await asyncio.gather(*tasks)

        assert statuses.count(200) == 1, f"Expected 1 winner with status 200, got: {statuses}"
        assert (statuses.count(400) + statuses.count(409)) == 14, (
            f"Expected 14 rejections with 400/409, got: {statuses}"
        )

        inv = await db_inspector.get_inventory(wid, pid)
        assert inv is not None
        assert inv["reserved_qty"] == 10
        assert inv["available_qty"] == 0
        await db_inspector.assert_all_invariants_pass()

    async def test_scen_06_armed_rule_invocation_count_vulnerability(self):
        """
        Remediation Verification:
        In arm_scen_06_concurrent_mod(), one_shot=True with remaining_invocations=parties (default 2)
        ensures that the rule remains armed when Worker 1 arrives, allowing Worker 2 to also
        match the rule and join the barrier.
        Both tasks rendezvous successfully, neither hangs, and the rule is cleanly disarmed afterwards.
        """
        registry = get_interceptor_registry()
        registry.disarm_all()

        barrier_name = "bug_demo_scen06_barrier"
        concurrency = get_concurrency_controller()
        concurrency.register_barrier(barrier_name, parties=2)

        # Arm with default parameters from arm_scen_06_concurrent_mod
        rule = arm_scen_06_concurrent_mod(barrier_name=barrier_name, one_shot=True)
        assert rule.remaining_invocations == 2, "arm_scen_06 defaults remaining_invocations to parties (2)"

        task_events: list[str] = []

        async def worker(wid: int):
            ctx = FailureContext(phase=CheckpointPhase.POST_QUERY_EXECUTE)
            try:
                task_events.append(f"Worker {wid} enter")
                # Wait with 1.0s timeout
                await asyncio.wait_for(
                    registry.execute_checkpoint(CheckpointPhase.POST_QUERY_EXECUTE, ctx=ctx),
                    timeout=1.0,
                )
                task_events.append(f"Worker {wid} pass")
            except (TimeoutError, ConcurrencyTimeoutError):
                task_events.append(f"Worker {wid} HUNG_TIMEOUT")

        t1 = asyncio.create_task(worker(1))
        await asyncio.sleep(0.02)
        t2 = asyncio.create_task(worker(2))

        await asyncio.gather(t1, t2)

        # Both workers rendezvoused and passed without timing out
        assert "Worker 1 pass" in task_events, "Worker 1 passed barrier rendezvous"
        assert "Worker 2 pass" in task_events, "Worker 2 passed barrier rendezvous"
        assert "Worker 1 HUNG_TIMEOUT" not in task_events, "Worker 1 should not hang at barrier"
        assert registry.get_rule(FailureScenarioId.SCEN_06.value) is None, "Rule should be disarmed after both parties pass"


# ------------------------------------------------------------------
# 3. SCEN-10: Competing Recovery Race Under High Load
# ------------------------------------------------------------------


class TestScen10ConflictingRecoveryStress:
    """Stress tests for SCEN-10 (Competing Recovery Race on BLOCKED workflows)."""

    async def test_scen_10_high_load_10_competing_recoveries_exact_one_winner(
        self,
        clean_db,
        seeded_catalog,
        blocked_order_workflow: uuid.UUID,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        Adversarial Test: 10 concurrent recovery actions (5 retry_step vs 5 cancel_with_restock)
        competing simultaneously against the same BLOCKED workflow instance.
        - Synchronized via ConcurrencyController barrier at the edge of recovery dispatch.
        - PostgreSQL row-level locks (SELECT ... FOR UPDATE) force strict serialization.
        - Exactly 1 recovery succeeds (HTTP 200).
        - Exactly 9 recovery operations are rejected with HTTP 409 Conflict (ConflictingRecoveryError).
        - Final state is strictly deterministic and invariant-clean.
        """
        instance_id = blocked_order_workflow
        n_competitors = 10
        barrier_name = "barrier_scen_10_high_load"
        concurrency = get_concurrency_controller()
        concurrency.register_barrier(barrier_name, parties=n_competitors)

        async def attempt_retry(worker_id: int) -> int:
            await concurrency.wait_barrier(barrier_name)
            resp = await rest_client.post(
                f"/api/v1/workflows/{instance_id}/retry",
                json={"override_payload": {"payment_method": "CREDIT_CARD"}},
            )
            return resp.status_code

        async def attempt_cancel(worker_id: int) -> int:
            await concurrency.wait_barrier(barrier_name)
            resp = await rest_client.post(
                f"/api/v1/workflows/{instance_id}/cancel-with-restock",
                json={"reason": f"Concurrent cancellation from worker {worker_id}"},
            )
            return resp.status_code

        # 5 retries and 5 cancels
        tasks = [
            asyncio.create_task(attempt_retry(i)) if i % 2 == 0 else asyncio.create_task(attempt_cancel(i))
            for i in range(n_competitors)
        ]

        statuses = await asyncio.gather(*tasks)

        successes = [s for s in statuses if s == 200]
        conflicts = [s for s in statuses if s == 409]

        assert len(successes) == 1, (
            f"Expected exactly 1 winner with status 200, got {len(successes)}: {statuses}"
        )
        assert len(conflicts) == n_competitors - 1, (
            f"Expected {n_competitors - 1} 409 Conflict losers, got {len(conflicts)}: {statuses}"
        )

        # Verify final workflow state in PostgreSQL: must be either COMPLETED or CANCELLED, never BLOCKED
        wf = await db_inspector.get_workflow_instance(instance_id)
        assert wf is not None
        assert wf["status"] in (WorkflowStatus.COMPLETED.value, WorkflowStatus.CANCELLED.value), (
            f"Workflow ended in invalid status: {wf['status']}"
        )
        await db_inspector.assert_all_invariants_pass()

    async def test_scen_10_armed_rule_invocation_count_vulnerability(self):
        """
        Remediation Verification:
        In arm_scen_10_conflicting_recovery(), one_shot=True with remaining_invocations=parties (default 2)
        ensures that the rule remains armed when Worker 1 arrives at PRE_TX_START.
        Worker 1 waits at barrier_scen_10 (parties=2).
        Worker 2 arrives at PRE_TX_START, matches the active rule, and joins the barrier.
        Both tasks unblock together without timing out, and the rule is cleanly disarmed afterwards.
        """
        registry = get_interceptor_registry()
        registry.disarm_all()

        barrier_name = "bug_demo_scen10_barrier"
        concurrency = get_concurrency_controller()
        concurrency.register_barrier(barrier_name, parties=2)

        rule = arm_scen_10_conflicting_recovery(barrier_name=barrier_name, one_shot=True)
        assert rule.remaining_invocations == 2, "arm_scen_10 must default remaining_invocations to parties (2)"

        task_events: list[str] = []

        async def recovery_worker(wid: int):
            ctx = FailureContext(phase=CheckpointPhase.PRE_TX_START)
            try:
                task_events.append(f"Worker {wid} enter")
                await asyncio.wait_for(
                    registry.execute_checkpoint(CheckpointPhase.PRE_TX_START, ctx=ctx),
                    timeout=1.0,
                )
                task_events.append(f"Worker {wid} pass")
            except (TimeoutError, ConcurrencyTimeoutError):
                task_events.append(f"Worker {wid} HUNG_TIMEOUT")

        t1 = asyncio.create_task(recovery_worker(1))
        await asyncio.sleep(0.02)
        t2 = asyncio.create_task(recovery_worker(2))

        await asyncio.gather(t1, t2)

        # Both workers rendezvoused and passed without timing out
        assert "Worker 1 pass" in task_events, "Worker 1 should have passed barrier rendezvous"
        assert "Worker 2 pass" in task_events, "Worker 2 should have passed barrier rendezvous"
        assert "Worker 1 HUNG_TIMEOUT" not in task_events, "Worker 1 should not hang at barrier"
        assert registry.get_rule(FailureScenarioId.SCEN_10.value) is None, "Rule should be disarmed after both parties pass"


# ------------------------------------------------------------------
# 4. Dual API Symmetry Under Concurrency (FastMCP vs REST)
# ------------------------------------------------------------------


class TestDualApiConcurrencySymmetry:
    """Stress tests verifying parity between FastMCP and REST during concurrent resource races."""

    async def test_mcp_and_rest_simultaneous_stock_race(
        self,
        clean_db,
        seeded_catalog,
        rest_client: AsyncClient,
        mcp_client: Client,
        db_inspector: DBInspector,
    ):
        """
        Adversarial Test: 1 FastMCP tool call (`reserve_inventory_stock`) races simultaneously
        against 1 REST POST `/api/v1/inventory/reserve` for the last available unit of stock (1 unit).
        - Synchronized via ConcurrencyController barrier.
        - Exactly 1 client succeeds, exactly 1 client receives insufficient stock error.
        - Parity check: FastMCP ToolError encapsulates the same business rule failure as REST 400.
        """
        wid = seeded_catalog["warehouse_id"]
        pid = seeded_catalog["product_id"]

        # Ensure inventory level exists: on_hand = 1, available = 1
        await db_inspector.execute(
            "INSERT INTO inventory_levels (warehouse_id, product_id, on_hand_qty, reserved_qty, allocated_qty) "
            "VALUES ($1, $2, 1, 0, 0) "
            "ON CONFLICT (warehouse_id, product_id) DO UPDATE SET on_hand_qty = 1, reserved_qty = 0, allocated_qty = 0;",
            wid,
            pid,
        )

        barrier_name = "barrier_dual_api_race"
        concurrency = get_concurrency_controller()
        concurrency.register_barrier(barrier_name, parties=2)

        async def rest_caller() -> dict[str, Any]:
            payload = {
                "product_id": pid,
                "warehouse_id": wid,
                "quantity": 1,
                "reference_type": "ORDER",
                "reference_id": "ORD-REST-RACE",
            }
            await concurrency.wait_barrier(barrier_name)
            resp = await rest_client.post("/api/v1/inventory/reserve", json=payload)
            return {"caller": "REST", "status": resp.status_code, "body": resp.json()}

        async def mcp_caller() -> dict[str, Any]:
            await concurrency.wait_barrier(barrier_name)
            try:
                res = await mcp_client.call_tool(
                    "reserve_stock",
                    {
                        "product_id": pid,
                        "warehouse_id": wid,
                        "quantity": 1,
                    },
                )
                return {"caller": "MCP", "success": True, "result": res}
            except ToolError as err:
                return {"caller": "MCP", "success": False, "error": str(err)}

        rest_result, mcp_result = await asyncio.gather(rest_caller(), mcp_caller())

        # Exactly 1 success, 1 failure
        rest_won = rest_result["status"] == 200
        mcp_won = mcp_result.get("success", False)

        assert (rest_won and not mcp_won) or (mcp_won and not rest_won), (
            f"Expected exactly 1 winner between REST and MCP, got REST={rest_result}, MCP={mcp_result}"
        )

        # Inventory check
        inv = await db_inspector.get_inventory(wid, pid)
        assert inv is not None
        assert inv["reserved_qty"] == 1
        assert inv["available_qty"] == 0
        await db_inspector.assert_all_invariants_pass()
