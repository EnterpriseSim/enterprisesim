"""Edge-case tests for synchronization barrier invocation counts, retry idempotency, and fault cleanup."""

from __future__ import annotations

import asyncio
import uuid

import pytest
from httpx import AsyncClient

from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    ConcurrencyTimeoutError,
    PartialWorkflowFailureError,
)
from enterprisesim.core.models import (
    Customer,
    CustomerStatus,
    WorkflowStatus,
    WorkflowType,
)
from enterprisesim.failure.concurrency import (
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
    arm_scenario,
    disarm_all_scenarios,
)
from enterprisesim.workflows import workflow_engine
from tests.e2e.helpers.db_inspector import DBInspector


@pytest.fixture
async def rechallenge_customer(clean_db) -> int:
    """Create an isolated active customer for re-challenge tests."""
    async with session_scope() as session:
        cust = Customer(
            external_ref=f"CUST-RC-{uuid.uuid4().hex[:8].upper()}",
            first_name="Rechallenge",
            last_name="Tester",
            email=f"rc.{uuid.uuid4().hex[:6]}@adversarial.org",
            phone="+1-555-8888",
            status=CustomerStatus.ACTIVE,
        )
        session.add(cust)
        await session.flush()
        return cust.customer_id


@pytest.fixture(autouse=True)
def clean_interceptor_state():
    """Ensure clean interceptor registry and concurrency state before and after each test."""
    reg = get_interceptor_registry()
    concurrency = get_concurrency_controller()
    reg.disarm_all()
    concurrency.reset_all()
    yield
    reg.disarm_all()
    concurrency.reset_all()


class TestBarrierRemediationAdversarialStress:
    """Adversarial stress-testing of barrier party mechanics and rule disarm lifecycle."""

    async def test_multi_party_barrier_rendezvous_and_clean_disarm_3_parties(self):
        """
        Adversarial test: 3-party barrier rendezvous.
        All 3 workers must rendezvous, none may hang, and the rule must be cleanly
        disarmed after the 3rd worker enters.
        Subsequent (4th) worker must pass through unblocked.
        """
        registry = get_interceptor_registry()
        barrier_name = f"b_3parties_{uuid.uuid4().hex[:6]}"

        rule = arm_scen_06_concurrent_mod(
            barrier_name=barrier_name,
            parties=3,
            one_shot=True,
        )
        assert rule.remaining_invocations == 3

        task_events: list[str] = []

        async def worker(wid: int):
            ctx = FailureContext(phase=CheckpointPhase.POST_QUERY_EXECUTE)
            try:
                task_events.append(f"Worker {wid} enter")
                await asyncio.wait_for(
                    registry.execute_checkpoint(CheckpointPhase.POST_QUERY_EXECUTE, ctx=ctx),
                    timeout=1.0,
                )
                task_events.append(f"Worker {wid} pass")
            except (TimeoutError, ConcurrencyTimeoutError):
                task_events.append(f"Worker {wid} HUNG")

        # Launch 3 workers with slight stagger
        t1 = asyncio.create_task(worker(1))
        await asyncio.sleep(0.01)
        t2 = asyncio.create_task(worker(2))
        await asyncio.sleep(0.01)
        t3 = asyncio.create_task(worker(3))

        await asyncio.gather(t1, t2, t3)

        assert "Worker 1 pass" in task_events
        assert "Worker 2 pass" in task_events
        assert "Worker 3 pass" in task_events
        assert not any("HUNG" in evt for evt in task_events)

        # Rule must be cleanly disarmed post-rendezvous
        assert registry.get_rule(FailureScenarioId.SCEN_06.value) is None

        # 4th worker arriving after rendezvous must pass immediately without synchronizing
        w4_ctx = FailureContext(phase=CheckpointPhase.POST_QUERY_EXECUTE)
        res4 = await asyncio.wait_for(
            registry.execute_checkpoint(CheckpointPhase.POST_QUERY_EXECUTE, ctx=w4_ctx),
            timeout=0.1,
        )
        assert res4 is None

    async def test_multi_party_barrier_rendezvous_and_clean_disarm_5_parties(self):
        """
        Adversarial test: 5-party barrier rendezvous.
        Verifies scalability to larger barrier party sizes without deadlock.
        """
        registry = get_interceptor_registry()
        barrier_name = f"b_5parties_{uuid.uuid4().hex[:6]}"

        rule = arm_scen_06_concurrent_mod(
            barrier_name=barrier_name,
            parties=5,
            one_shot=True,
        )
        assert rule.remaining_invocations == 5

        passed_workers: list[int] = []

        async def worker(wid: int):
            ctx = FailureContext(phase=CheckpointPhase.POST_QUERY_EXECUTE)
            await asyncio.wait_for(
                registry.execute_checkpoint(CheckpointPhase.POST_QUERY_EXECUTE, ctx=ctx),
                timeout=1.5,
            )
            passed_workers.append(wid)

        tasks = [asyncio.create_task(worker(i)) for i in range(5)]
        await asyncio.gather(*tasks)

        assert len(passed_workers) == 5
        assert registry.get_rule(FailureScenarioId.SCEN_06.value) is None

    async def test_barrier_timeout_cleanup_on_partial_arrival(self):
        """
        Adversarial test: Only 1 worker arrives at a 2-party barrier and times out.
        Verifies that:
        1. Worker 1 times out cleanly via ConcurrencyTimeoutError.
        2. The exception handler cleans up / disarms the rule.
        3. Worker 2 arriving later does NOT hang on a broken or lingering barrier.
        """
        registry = get_interceptor_registry()
        concurrency = get_concurrency_controller()
        concurrency.default_timeout = 0.1
        barrier_name = f"b_timeout_{uuid.uuid4().hex[:6]}"

        concurrency.register_barrier(barrier_name, parties=2)

        arm_scen_06_concurrent_mod(
            barrier_name=barrier_name,
            parties=2,
            one_shot=True,
        )

        # Worker 1 enters and waits for the barrier timeout (0.1s)
        w1_hung = False
        try:
            ctx1 = FailureContext(phase=CheckpointPhase.POST_QUERY_EXECUTE)
            await registry.execute_checkpoint(CheckpointPhase.POST_QUERY_EXECUTE, ctx=ctx1)
        except ConcurrencyTimeoutError:
            w1_hung = True

        assert w1_hung, "Worker 1 should have raised ConcurrencyTimeoutError waiting for Worker 2"

        # Worker 1 timed out: rule must have been disarmed in the exception handler
        assert registry.get_rule(FailureScenarioId.SCEN_06.value) is None

        # Worker 2 arriving later must not block on the barrier
        ctx2 = FailureContext(phase=CheckpointPhase.POST_QUERY_EXECUTE)
        res2 = await asyncio.wait_for(
            registry.execute_checkpoint(CheckpointPhase.POST_QUERY_EXECUTE, ctx=ctx2),
            timeout=0.2,
        )
        assert res2 is None

    async def test_barrier_external_cancellation_of_first_worker(self):
        """
        Adversarial test: Worker 1 enters the barrier and is cancelled externally.
        Worker 2 arrives later. Worker 2 must not deadlock or hang indefinitely.
        """
        registry = get_interceptor_registry()
        barrier_name = f"b_cancel_{uuid.uuid4().hex[:6]}"

        arm_scen_06_concurrent_mod(
            barrier_name=barrier_name,
            parties=2,
            one_shot=True,
        )

        async def worker1():
            ctx = FailureContext(phase=CheckpointPhase.POST_QUERY_EXECUTE)
            await registry.execute_checkpoint(CheckpointPhase.POST_QUERY_EXECUTE, ctx=ctx)

        t1 = asyncio.create_task(worker1())
        await asyncio.sleep(0.01)

        # Cancel worker 1 while waiting
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1

        # Worker 2 arrives later: barrier is broken or times out cleanly, does not hang indefinitely
        ctx2 = FailureContext(phase=CheckpointPhase.POST_QUERY_EXECUTE)
        with pytest.raises((ConcurrencyTimeoutError, Exception)):
            await asyncio.wait_for(
                registry.execute_checkpoint(CheckpointPhase.POST_QUERY_EXECUTE, ctx=ctx2),
                timeout=0.5,
            )

        # Post-cancellation: rule should be disarmed
        assert registry.get_rule(FailureScenarioId.SCEN_06.value) is None

    async def test_user_under_provisioned_invocations_safeguard(self):
        """
        Adversarial test: User mistakenly specifies remaining_invocations=1 on a 2-party barrier.
        The interceptor pipeline must detect remaining_invocations < barrier_parties,
        automatically correct it to barrier_parties (2), and prevent premature disarming.
        Both workers must successfully rendezvous.
        """
        registry = get_interceptor_registry()
        barrier_name = f"b_underprov_{uuid.uuid4().hex[:6]}"

        # Force remaining_invocations=1 on a 2-party barrier
        rule = arm_scen_06_concurrent_mod(
            barrier_name=barrier_name,
            parties=2,
            remaining_invocations=1,
            one_shot=True,
        )
        assert rule.remaining_invocations == 1

        task_events: list[str] = []

        async def worker(wid: int):
            ctx = FailureContext(phase=CheckpointPhase.POST_QUERY_EXECUTE)
            try:
                await asyncio.wait_for(
                    registry.execute_checkpoint(CheckpointPhase.POST_QUERY_EXECUTE, ctx=ctx),
                    timeout=1.0,
                )
                task_events.append(f"Worker {wid} pass")
            except (TimeoutError, ConcurrencyTimeoutError):
                task_events.append(f"Worker {wid} HUNG")

        t1 = asyncio.create_task(worker(1))
        await asyncio.sleep(0.02)
        t2 = asyncio.create_task(worker(2))

        await asyncio.gather(t1, t2)

        assert "Worker 1 pass" in task_events
        assert "Worker 2 pass" in task_events
        assert registry.get_rule(FailureScenarioId.SCEN_06.value) is None

    async def test_generic_arm_scenario_dispatch_parties_parameterization(self):
        """
        Verifies that arm_scenario correctly propagates parties and invocation counts
        for both SCEN-06 and SCEN-10.
        """
        registry = get_interceptor_registry()

        rule6 = arm_scenario("SCEN-06", parties=3, barrier_name="gen_b6")
        assert rule6.remaining_invocations == 3
        assert rule6.parameters["parties"] == 3

        registry.disarm_all()

        rule10 = arm_scenario("SCEN-10", parties=4, barrier_name="gen_b10")
        assert rule10.remaining_invocations == 4
        assert rule10.parameters["parties"] == 4

    async def test_reusable_barrier_when_one_shot_false(self):
        """
        Verifies that when one_shot=False, the barrier and rule can be reused across
        multiple successive rendezvous waves without being prematurely disarmed.
        """
        registry = get_interceptor_registry()
        barrier_name = f"b_reusable_{uuid.uuid4().hex[:6]}"

        rule = arm_scen_06_concurrent_mod(
            barrier_name=barrier_name,
            parties=2,
            one_shot=False,
        )
        assert rule.one_shot is False

        async def wave(wave_id: int):
            async def worker(wid: int):
                ctx = FailureContext(phase=CheckpointPhase.POST_QUERY_EXECUTE)
                await asyncio.wait_for(
                    registry.execute_checkpoint(CheckpointPhase.POST_QUERY_EXECUTE, ctx=ctx),
                    timeout=1.0,
                )

            t1 = asyncio.create_task(worker(1))
            t2 = asyncio.create_task(worker(2))
            await asyncio.gather(t1, t2)

        # Wave 1
        await wave(1)
        assert registry.get_rule(FailureScenarioId.SCEN_06.value) is not None

        # Wave 2
        await wave(2)
        assert registry.get_rule(FailureScenarioId.SCEN_06.value) is not None


class TestEndToEnd3PartyRendezvousWithPostgres:
    """End-to-end tests exercising 3 concurrent requests/recoveries against PostgreSQL."""

    async def test_scen_06_3_party_simultaneous_stock_race_via_rest(
        self,
        clean_db,
        seeded_catalog,
        rechallenge_customer: int,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-06: 3 concurrent requests compete for the entire remaining inventory stock.
        All 3 requests rendezvous at PRE_REQUEST via a 3-party barrier rule.
        PostgreSQL row-level locking (SELECT ... FOR UPDATE) forces serialization:
        - Exactly 1 succeeds (HTTP 200).
        - Exactly 2 fail (HTTP 400 or 409).
        - The barrier rule cleanly disarms post-rendezvous.
        - Invariants INV-01 and INV-02 strictly hold.
        """
        wid = seeded_catalog["warehouse_id"]
        pid = seeded_catalog["product_id"]

        # Set available stock = 10
        await db_inspector.execute(
            "UPDATE inventory_levels SET on_hand_qty = 10, reserved_qty = 0, allocated_qty = 0 "
            "WHERE warehouse_id = $1 AND product_id = $2;",
            wid,
            pid,
        )

        barrier_name = f"scen06_3party_race_{uuid.uuid4().hex[:6]}"
        rule = arm_scen_06_concurrent_mod(
            barrier_name=barrier_name,
            target_pattern="/api/v1/inventory/reserve",
            phase=CheckpointPhase.PRE_REQUEST,
            parties=3,
        )
        assert rule.remaining_invocations == 3

        async def client_task(cid: int) -> int:
            payload = {
                "product_id": pid,
                "warehouse_id": wid,
                "quantity": 10,  # Each requests entire stock
                "reference_type": "ORDER",
                "reference_id": f"ORD-3P-RACE-{cid}",
            }
            resp = await rest_client.post("/api/v1/inventory/reserve", json=payload)
            return resp.status_code

        tasks = [asyncio.create_task(client_task(i)) for i in range(3)]
        statuses = await asyncio.gather(*tasks)

        # Rule must be cleanly disarmed
        registry = get_interceptor_registry()
        assert registry.get_rule(FailureScenarioId.SCEN_06.value) is None

        # Exactly 1 winner (200) and 2 losers (400 or 409)
        assert statuses.count(200) == 1, f"Expected exactly 1 winner (200), got: {statuses}"
        assert (statuses.count(400) + statuses.count(409)) == 2, (
            f"Expected exactly 2 losers (400/409), got: {statuses}"
        )

        # Verify DB inventory
        inv = await db_inspector.get_inventory(wid, pid)
        assert inv is not None
        assert inv["reserved_qty"] == 10
        assert inv["available_qty"] == 0

        await db_inspector.assert_all_invariants_pass()

    async def test_scen_10_3_party_simultaneous_recovery_race(
        self,
        clean_db,
        seeded_catalog,
        rechallenge_customer: int,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-10: 3 concurrent recovery operations attempt to resolve the same BLOCKED workflow.
        All 3 requests rendezvous at PRE_TX_START via a 3-party barrier rule.
        PostgreSQL row-level locking (SELECT ... FOR UPDATE) forces serialization:
        - Exactly 1 recovery succeeds (HTTP 200).
        - Exactly 2 recovery operations are rejected with HTTP 409 Conflict.
        - The barrier rule cleanly disarms post-rendezvous.
        - Final workflow state is CANCELLED.
        - Invariants strictly hold.
        """
        # 1. Create a blocked workflow instance
        arm_scen_05_partial_workflow(target_step="PROCESS_PAYMENT")
        order_payload = {
            "customer_id": rechallenge_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 2, "unit_price": 50.00}],
            "payment_method": "CREDIT_CARD",
        }
        with pytest.raises(PartialWorkflowFailureError):
            await workflow_engine.start_workflow(WorkflowType.ORDER, order_payload)

        # Retrieve blocked instance ID
        instances = await db_inspector.fetch_all(
            "SELECT * FROM workflow_instances WHERE workflow_type = 'ORDER' AND status = 'BLOCKED' ORDER BY created_at DESC;"
        )
        assert len(instances) >= 1
        instance_id = instances[0]["workflow_id"]

        # Disarm partial workflow failure so recovery can succeed
        disarm_all_scenarios()

        # 2. Race 3 simultaneous cancel_with_restock recoveries
        barrier_name = f"scen10_3party_race_{uuid.uuid4().hex[:6]}"
        rule = arm_scen_10_conflicting_recovery(
            barrier_name=barrier_name,
            target_pattern="cancel-with-restock",
            parties=3,
        )
        assert rule.remaining_invocations == 3

        async def recovery_action(worker_id: int) -> int:
            resp = await rest_client.post(
                f"/api/v1/workflows/{instance_id}/cancel-with-restock",
                json={"reason": f"Concurrent cancellation from worker {worker_id}"},
            )
            return resp.status_code

        tasks = [asyncio.create_task(recovery_action(i)) for i in range(3)]
        statuses = await asyncio.gather(*tasks)

        # Rule must be cleanly disarmed
        registry = get_interceptor_registry()
        assert registry.get_rule(FailureScenarioId.SCEN_10.value) is None

        # Exactly 1 winner (200) and 2 losers (409 Conflict)
        assert statuses.count(200) == 1, f"Expected 1 winner (200), got: {statuses}"
        assert statuses.count(409) == 2, f"Expected 2 conflict rejections (409), got: {statuses}"

        # 3. Verify final DB state: workflow is CANCELLED
        wf = await db_inspector.get_workflow_instance(instance_id)
        assert wf is not None
        assert wf["status"] == WorkflowStatus.CANCELLED.value

        await db_inspector.assert_all_invariants_pass()
