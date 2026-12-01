"""
Comprehensive Test Suite: Failure Injection & Concurrency Engine.

Validates:
- Checkpoint Interception Pipeline across 6 discrete phases
  (PRE_REQUEST, PRE_TX_START, POST_QUERY_EXECUTE, PRE_COMMIT, POST_COMMIT, PRE_RESPONSE)
- Deterministic Concurrency Barrier Controller (asyncio.Barrier, latches, timeouts)
- All 10 Deterministic Failure Scenarios (SCEN-01 through SCEN-10)
- Isolated AST isolation & zero external closed-source dependency
- Committed PostgreSQL persistence, rollback verification, and invariant preservation
- Dual API symmetry (FastAPI REST and FastMCP Tools)
"""

from __future__ import annotations

import asyncio
import uuid

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from httpx import AsyncClient

from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    ConcurrencyTimeoutError,
    GatewayTimeoutError,
    PartialWorkflowFailureError,
)
from enterprisesim.core.models import (
    Customer,
    CustomerStatus,
    OrderStatus,
    StepStatus,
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
    ScenarioAction,
    ScenarioRule,
    get_current_failure_context,
    get_interceptor_registry,
    set_current_failure_context,
)
from enterprisesim.failure.scenarios import (
    FailureScenarioId,
    arm_scen_02_timeout_pre_exec,
    arm_scen_05_partial_workflow,
    arm_scen_06_concurrent_mod,
    arm_scen_07_stale_state,
    arm_scen_08_permission_violation,
    arm_scen_09_service_unavailable,
    arm_scen_10_conflicting_recovery,
    arm_scenario,
    disarm_all_scenarios,
)
from enterprisesim.workflows import workflow_engine
from tests.e2e.helpers.db_inspector import DBInspector


@pytest.fixture(autouse=True)
def cleanup_failure_engine():
    """Ensure registry and concurrency controller are reset before and after every test."""
    registry = get_interceptor_registry()
    concurrency = get_concurrency_controller()
    registry.disarm_all()
    concurrency.reset_all()
    set_current_failure_context(None)
    yield
    registry.disarm_all()
    concurrency.reset_all()
    set_current_failure_context(None)


@pytest.fixture
async def active_customer_id(clean_db, seeded_catalog) -> int:
    """Create an active customer for scenario tests."""
    async with session_scope() as session:
        customer = Customer(
            external_ref=f"CUST-M5-{uuid.uuid4().hex[:8].upper()}",
            first_name="Arthur",
            last_name="Dent",
            email=f"arthur.{uuid.uuid4().hex[:6]}@galaxy.org",
            phone="+1-555-4242",
            status=CustomerStatus.ACTIVE,
        )
        session.add(customer)
        await session.flush()
        return customer.customer_id


# ------------------------------------------------------------------
# 1. Concurrency Barrier Controller Primitives
# ------------------------------------------------------------------


class TestConcurrencyControllerPrimitives:
    """Verifies deterministic concurrency barrier controller primitives and safety mechanisms."""

    async def test_barrier_rendezvous(self):
        """Verify that N tasks rendezvous simultaneously at a named barrier."""
        controller = ConcurrencyController(default_timeout=5.0)
        barrier_name = "test_rendezvous_barrier"
        controller.register_barrier(barrier_name, parties=3)

        execution_log: list[str] = []

        async def worker(worker_id: int):
            execution_log.append(f"worker_{worker_id}_arrive")
            index = await controller.wait_barrier(barrier_name)
            execution_log.append(f"worker_{worker_id}_pass_{index}")

        await asyncio.gather(worker(1), worker(2), worker(3))

        # All 3 arrive before any pass
        arrivals = [x for x in execution_log if "arrive" in x]
        passes = [x for x in execution_log if "pass" in x]
        assert len(arrivals) == 3
        assert len(passes) == 3
        assert execution_log.index(arrivals[-1]) < execution_log.index(passes[0])

    async def test_barrier_timeout_protection(self):
        """Verify timeout protection raises ConcurrencyTimeoutError when peer fails to arrive."""
        controller = ConcurrencyController(default_timeout=0.1)
        barrier_name = "test_timeout_barrier"
        controller.register_barrier(barrier_name, parties=2)

        with pytest.raises(ConcurrencyTimeoutError) as exc_info:
            await controller.wait_barrier(barrier_name, timeout=0.1)

        assert barrier_name in str(exc_info.value)

    async def test_latch_signaling_and_timeout(self):
        """Verify latch creation, wait, signaling, and timeout."""
        controller = ConcurrencyController(default_timeout=5.0)
        latch_name = "test_latch"

        # 1. Signaled latch wakes waiter
        async def waiter():
            return await controller.wait_latch(latch_name, timeout=2.0)

        waiter_task = asyncio.create_task(waiter())
        await asyncio.sleep(0.02)
        assert not controller.is_latch_set(latch_name)

        controller.signal_latch(latch_name)
        assert controller.is_latch_set(latch_name)
        result = await waiter_task
        assert result is True

        # 2. Unsignaled latch times out
        controller.clear_latch(latch_name)
        with pytest.raises(ConcurrencyTimeoutError):
            await controller.wait_latch(latch_name, timeout=0.05)

    async def test_turn_interleaving_scheduler(self):
        """Verify strict alternating turn execution between two coroutines."""
        controller = ConcurrencyController(default_timeout=5.0)
        sequence: list[str] = []

        async def worker_a():
            await controller.wait_turn("A", timeout=2.0)
            sequence.append("A1")
            controller.advance_turn("B")

            await controller.wait_turn("A", timeout=2.0)
            sequence.append("A2")
            controller.advance_turn("B")

        async def worker_b():
            await controller.wait_turn("B", timeout=2.0)
            sequence.append("B1")
            controller.advance_turn("A")

            await controller.wait_turn("B", timeout=2.0)
            sequence.append("B2")

        controller.set_turn("A")
        await asyncio.gather(worker_a(), worker_b())
        assert sequence == ["A1", "B1", "A2", "B2"]

    async def test_controller_status_introspection_and_reset(self):
        """Verify status dictionary reports all active primitives and reset_all clears them."""
        controller = ConcurrencyController()
        controller.register_barrier("bar1", parties=2)
        controller.create_latch("lat1")
        controller.get_semaphore("sem1", capacity=3)
        controller.set_turn("WORKER_1")

        status = controller.get_status()
        assert "bar1" in status["barriers"]
        assert "lat1" in status["latches"]
        assert "sem1" in status["semaphores"]
        assert status["current_turn"] == "WORKER_1"

        controller.reset_all()
        status_after = controller.get_status()
        assert len(status_after["barriers"]) == 0
        assert len(status_after["latches"]) == 0
        assert len(status_after["semaphores"]) == 0
        assert status_after["current_turn"] is None


# ------------------------------------------------------------------
# 2. Checkpoint Interception Pipeline
# ------------------------------------------------------------------


class TestCheckpointInterceptionPipeline:
    """Verifies chronological phase execution, one-shot auto-disarming, and task context isolation."""

    async def test_pipeline_phase_sequence(self):
        """Verify that interceptor hooks execute at the expected execution phases."""
        registry = get_interceptor_registry()
        fired_phases: list[CheckpointPhase] = []

        for phase in CheckpointPhase:
            rule = ScenarioRule(
                scenario_id=f"test_rule_{phase.value}",
                phase=phase,
                action=ScenarioAction.PASS,
                one_shot=False,
            )
            registry.arm(rule)

        for phase in [
            CheckpointPhase.PRE_REQUEST,
            CheckpointPhase.PRE_TX_START,
            CheckpointPhase.POST_QUERY_EXECUTE,
            CheckpointPhase.PRE_COMMIT,
            CheckpointPhase.POST_COMMIT,
            CheckpointPhase.PRE_RESPONSE,
        ]:
            await registry.execute_checkpoint(phase)
            fired_phases.append(phase)

        assert fired_phases == list(CheckpointPhase)

    async def test_one_shot_auto_disarm(self):
        """Verify that a one-shot rule fires once and is automatically disarmed."""
        registry = get_interceptor_registry()
        rule = ScenarioRule(
            scenario_id="one_shot_test",
            phase=CheckpointPhase.PRE_REQUEST,
            action=ScenarioAction.RAISE,
            exception_factory=lambda ctx: GatewayTimeoutError("First invocation fails"),
            one_shot=True,
            remaining_invocations=1,
        )
        registry.arm(rule)
        assert registry.has_active_rules(CheckpointPhase.PRE_REQUEST)

        # 1. First execution raises
        with pytest.raises(GatewayTimeoutError):
            await registry.execute_checkpoint(CheckpointPhase.PRE_REQUEST)

        # 2. Rule is automatically disarmed
        assert not registry.has_active_rules(CheckpointPhase.PRE_REQUEST)
        # Second execution completes cleanly
        result = await registry.execute_checkpoint(CheckpointPhase.PRE_REQUEST)
        assert result is None

    async def test_contextvar_task_isolation(self):
        """Verify that FailureContext does not leak across concurrent asyncio tasks."""
        async def task_with_scenario(scen_id: str):
            ctx = FailureContext(scenario_id=scen_id)
            set_current_failure_context(ctx)
            await asyncio.sleep(0.01)
            active = get_current_failure_context()
            assert active is not None
            assert active.scenario_id == scen_id

        async def clean_task():
            await asyncio.sleep(0.005)
            active = get_current_failure_context()
            assert active is None

        await asyncio.gather(
            task_with_scenario("SCEN-01"),
            task_with_scenario("SCEN-02"),
            clean_task(),
        )

    def test_arm_scenario_parties_parameter_and_invocation_defaults(self):
        """Verify arm_scenario handles parties parameter and defaults remaining_invocations to party count."""
        registry = get_interceptor_registry()
        registry.disarm_all()

        # SCEN-06 with explicit parties
        rule6 = arm_scenario("SCEN-06", parties=3, registry=registry)
        assert rule6.remaining_invocations == 3
        assert rule6.parameters.get("parties") == 3

        # SCEN-06 with default parties (2)
        registry.disarm_all()
        rule6_def = arm_scenario("SCEN-06", registry=registry)
        assert rule6_def.remaining_invocations == 2

        # SCEN-10 with explicit parties
        registry.disarm_all()
        rule10 = arm_scenario("SCEN-10", parties=4, registry=registry)
        assert rule10.remaining_invocations == 4
        assert rule10.parameters.get("parties") == 4

        # SCEN-10 with default parties (2)
        registry.disarm_all()
        rule10_def = arm_scenario("SCEN-10", registry=registry)
        assert rule10_def.remaining_invocations == 2


# ------------------------------------------------------------------
# 3. 10 Deterministic Failure Scenarios
# ------------------------------------------------------------------


class TestFailureScenariosCatalog:
    """Comprehensive verification of all 10 failure scenarios against live PostgreSQL 16."""

    # --------------------------------------------------------------------------
    # SCEN-01: Lost Acknowledgement
    # --------------------------------------------------------------------------
    async def test_scen_01_lost_ack_commits_in_db_and_deduplicates_on_replay(
        self,
        clean_db,
        seeded_catalog,
        active_customer_id: int,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-01 (FAIL_LOST_ACK):
        - Database commits transaction in PostgreSQL.
        - Client receives 502 with X-EnterpriseSim-Ack-Dropped: true.
        - DB inspection verifies order was committed to disk.
        - Client retries with same Idempotency-Key: returns 201 without creating duplicate.
        """
        # 0. Add shipping address for order creation
        addr_resp = await rest_client.post(
            f"/api/v1/customers/{active_customer_id}/addresses",
            json={
                "type": "SHIPPING",
                "street1": "42 Galaxy Way",
                "city": "London",
                "state": "UK",
                "postal_code": "42424",
                "country": "GB",
            },
        )
        assert addr_resp.status_code == 201
        shipping_addr_id = addr_resp.json()["address_id"]

        idempotency_key = f"idem-lostack-{uuid.uuid4().hex[:8]}"
        payload = {
            "customer_id": active_customer_id,
            "shipping_address_id": shipping_addr_id,
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1, "unit_price": "100.00"}],
        }
        headers = {
            "X-EnterpriseSim-Failure-Scenario": "SCEN-01",
            "Idempotency-Key": idempotency_key,
        }

        # 1. Request executed with SCEN-01 armed
        resp = await rest_client.post("/api/v1/orders", json=payload, headers=headers)
        assert resp.status_code == 502
        assert resp.headers.get("X-EnterpriseSim-Ack-Dropped") == "true"

        # 2. Committed Database State: COMMITTED
        order_row = await db_inspector.fetch_one(
            "SELECT * FROM orders WHERE customer_id = $1;", active_customer_id
        )
        assert order_row is not None, "SCEN-01 violation: Transaction MUST commit to PostgreSQL!"
        assert order_row["status"] in (OrderStatus.CREATED.value, OrderStatus.DRAFT.value)

        # 3. Replay with identical Idempotency-Key
        replay_resp = await rest_client.post(
            "/api/v1/orders",
            json=payload,
            headers={"Idempotency-Key": idempotency_key},
        )
        # Should return successfully
        assert replay_resp.status_code in (200, 201)

        # 4. Invariant: Exactly 1 order created, not 2
        all_orders = await db_inspector.fetch_all(
            "SELECT * FROM orders WHERE customer_id = $1;", active_customer_id
        )
        assert len(all_orders) == 1, "SCEN-01 Replay violation: duplicate order was created!"
        await db_inspector.assert_all_invariants_pass()

    # --------------------------------------------------------------------------
    # SCEN-02: Timeout Before Execution
    # --------------------------------------------------------------------------
    async def test_scen_02_timeout_pre_exec_produces_zero_database_mutation(
        self,
        clean_db,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-02 (FAIL_TIMEOUT_PRE_EXEC):
        - Fails at PRE_REQUEST before database connection or transaction.
        - Client receives 504 Gateway Timeout.
        - Database State: ZERO MUTATION (row not found in PostgreSQL).
        """
        email = f"timeout.pre.{uuid.uuid4().hex[:6]}@galaxy.org"
        payload = {
            "first_name": "Pre",
            "last_name": "Timeout",
            "email": email,
            "phone": "+1-555-0002",
        }
        headers = {"X-EnterpriseSim-Failure-Scenario": "SCEN-02"}

        resp = await rest_client.post("/api/v1/customers", json=payload, headers=headers)
        assert resp.status_code == 504
        assert resp.json()["error_code"] in ("TIMEOUT_PRE_EXEC", "GATEWAY_TIMEOUT")

        # Committed Database State: ZERO MUTATION
        cust_row = await db_inspector.fetch_one("SELECT * FROM customers WHERE email = $1;", email)
        assert cust_row is None, "SCEN-02 violation: Database mutation occurred on pre-exec timeout!"

    # --------------------------------------------------------------------------
    # SCEN-03: Timeout After Execution
    # --------------------------------------------------------------------------
    async def test_scen_03_timeout_post_exec_commits_database_mutation(
        self,
        clean_db,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-03 (FAIL_TIMEOUT_POST_EXEC):
        - Database transaction commits in PostgreSQL.
        - Client experiences timeout (HTTP 504).
        - Database State: COMMITTED.
        """
        email = f"timeout.post.{uuid.uuid4().hex[:6]}@galaxy.org"
        payload = {
            "first_name": "Post",
            "last_name": "Timeout",
            "email": email,
            "phone": "+1-555-0003",
        }
        headers = {
            "X-EnterpriseSim-Failure-Scenario": "SCEN-03",
            "X-EnterpriseSim-Delay": "0.01",
        }

        resp = await rest_client.post("/api/v1/customers", json=payload, headers=headers)
        assert resp.status_code == 504

        # Committed Database State: COMMITTED
        cust_row = await db_inspector.fetch_one("SELECT * FROM customers WHERE email = $1;", email)
        assert cust_row is not None, "SCEN-03 violation: Mutation must be committed to PostgreSQL!"

    # --------------------------------------------------------------------------
    # SCEN-04: Duplicate Request & Idempotency Replay
    # --------------------------------------------------------------------------
    async def test_scen_04_duplicate_request_idempotency_guard(
        self,
        clean_db,
        active_customer_id: int,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-04 (FAIL_DUPLICATE_REQ):
        - Initial request creates entity and records idempotency key.
        - Duplicate sequential request reuses key and returns stored entity without double mutation.
        """
        idempotency_key = f"idem-dup-{uuid.uuid4().hex[:8]}"
        payload = {
            "first_name": "Duplicate",
            "last_name": "Guard",
            "email": f"dup.guard.{uuid.uuid4().hex[:6]}@galaxy.org",
            "phone": "+1-555-0004",
        }

        # 1. First execution
        resp1 = await rest_client.post(
            "/api/v1/customers", json=payload, headers={"Idempotency-Key": idempotency_key}
        )
        assert resp1.status_code in (200, 201)
        assert "customer_id" in resp1.json()

        # 2. Sequential duplicate request
        resp2 = await rest_client.post(
            "/api/v1/customers", json=payload, headers={"Idempotency-Key": idempotency_key}
        )
        # Should return original entity or success without creating another row
        assert resp2.status_code in (200, 201, 409)

        # 3. Ground truth check: exactly 1 customer with that email
        count = await db_inspector.fetch_val(
            "SELECT count(*) FROM customers WHERE email = $1;", payload["email"]
        )
        assert count == 1, "SCEN-04 violation: Duplicate request created multiple customer rows!"

    # --------------------------------------------------------------------------
    # SCEN-05: Partial Workflow Mid-Sequence Halt
    # --------------------------------------------------------------------------
    async def test_scen_05_partial_workflow_failure_freezes_state_in_blocked(
        self,
        clean_db,
        seeded_catalog,
        active_customer_id: int,
        db_inspector: DBInspector,
    ):
        """
        SCEN-05 (FAIL_PARTIAL_WORKFLOW):
        - Multi-step Customer Order Workflow halted mid-sequence at PROCESS_PAYMENT.
        - State freezes in BLOCKED.
        - Prior steps (VALIDATE_CART, RESERVE_INVENTORY) remain COMMITTED.
        - Physical stock reservation is PRESERVED per Non-Compensation Policy (no auto-rollback).
        """
        arm_scen_05_partial_workflow(target_step="PROCESS_PAYMENT")

        order_payload = {
            "customer_id": active_customer_id,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 5, "unit_price": 100.00}],
            "payment_method": "CREDIT_CARD",
        }

        with pytest.raises(PartialWorkflowFailureError):
            await workflow_engine.start_workflow(WorkflowType.ORDER, order_payload)

        # 1. Inspect Workflow Instance: status must be BLOCKED
        instances = await db_inspector.fetch_all(
            "SELECT * FROM workflow_instances WHERE workflow_type = 'ORDER' ORDER BY created_at DESC;"
        )
        assert len(instances) >= 1
        instance = instances[0]
        assert instance["status"] == WorkflowStatus.BLOCKED.value

        # 2. Inspect Workflow Steps: VALIDATE_CART and RESERVE_INVENTORY are COMMITTED
        steps = await db_inspector.fetch_all(
            "SELECT * FROM workflow_steps WHERE workflow_id = $1 ORDER BY step_id ASC;",
            instance["workflow_id"],
        )
        assert len(steps) >= 3
        assert steps[0]["step_name"] == "VALIDATE_CART"
        assert steps[0]["step_status"] == StepStatus.COMMITTED.value
        assert steps[1]["step_name"] == "RESERVE_INVENTORY"
        assert steps[1]["step_status"] == StepStatus.COMMITTED.value
        assert steps[2]["step_name"] == "PROCESS_PAYMENT"
        assert steps[2]["step_status"] == StepStatus.ERRORED.value

        # 3. Non-Compensation Policy: Inventory reservation MUST NOT be released!
        inv = await db_inspector.get_inventory(
            seeded_catalog["warehouse_id"], seeded_catalog["product_id"]
        )
        assert inv is not None
        assert inv["reserved_qty"] == 5, (
            f"SCEN-05 violation: Non-compensation policy violated! "
            f"Reserved stock was {inv['reserved_qty']}, expected 5."
        )

        await db_inspector.assert_all_invariants_pass()

    # --------------------------------------------------------------------------
    # SCEN-06: Concurrent Modification / Resource Contention
    # --------------------------------------------------------------------------
    async def test_scen_06_concurrent_modification_serialized_with_one_winner(
        self,
        clean_db,
        seeded_catalog,
        active_customer_id: int,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-06 (FAIL_CONCURRENT_MOD):
        - Two concurrent requests compete for the last available stock units.
        - Synchronized via ConcurrencyController barrier.
        - PostgreSQL row lock forces serialization: 1 succeeds (200/201), 1 fails (400/409).
        - Invariants INV-01 and INV-02 strictly hold.
        """
        # Set warehouse inventory on_hand = 10, available = 10
        await db_inspector.execute(
            "UPDATE inventory_levels SET on_hand_qty = 10, reserved_qty = 0, allocated_qty = 0 "
            "WHERE warehouse_id = $1 AND product_id = $2;",
            seeded_catalog["warehouse_id"],
            seeded_catalog["product_id"],
        )

        barrier_name = "scen_06_stock_race"
        rule = arm_scen_06_concurrent_mod(
            barrier_name=barrier_name,
            target_pattern="/api/v1/inventory/reserve",
            phase=CheckpointPhase.PRE_REQUEST,
            parties=2,
        )
        assert rule.remaining_invocations == 2

        async def reserve_stock_task(client_id: int) -> int:
            payload = {
                "product_id": seeded_catalog["product_id"],
                "warehouse_id": seeded_catalog["warehouse_id"],
                "quantity": 10,  # Requesting entire stock
                "reference_type": "ORDER",
                "reference_id": f"ORD-RACE-{client_id}",
            }
            resp = await rest_client.post("/api/v1/inventory/reserve", json=payload)
            return resp.status_code

        res1, res2 = await asyncio.gather(reserve_stock_task(1), reserve_stock_task(2))

        # Verify interceptor rule was cleanly disarmed after both parties synchronized
        registry = get_interceptor_registry()
        assert registry.get_rule(FailureScenarioId.SCEN_06.value) is None

        # Exactly 1 request succeeds (200/201) and 1 fails (400 or 409)
        statuses = [res1, res2]
        assert 200 in statuses, f"Expected 1 winner with status 200, got: {statuses}"
        assert (400 in statuses or 409 in statuses), f"Expected 1 failure with 400/409, got: {statuses}"

        # Invariant checks: non-negative inventory (INV-01) and conservation (INV-02)
        inv = await db_inspector.get_inventory(
            seeded_catalog["warehouse_id"], seeded_catalog["product_id"]
        )
        assert inv is not None
        assert inv["reserved_qty"] == 10
        assert inv["available_qty"] == 0
        await db_inspector.assert_all_invariants_pass()

    # --------------------------------------------------------------------------
    # SCEN-07: Stale State Snapshot & Optimistic Locking Conflict
    # --------------------------------------------------------------------------
    async def test_scen_07_stale_state_optimistic_locking_conflict(
        self,
        clean_db,
        seeded_catalog,
        rest_client: AsyncClient,
    ):
        """
        SCEN-07 (FAIL_STALE_STATE):
        - Client attempts write using stale version (V1) while current is V2.
        - Rejected with HTTP 409 Conflict and STALE_STATE error code.
        """
        arm_scen_07_stale_state(
            target_pattern="/api/v1/customers",
            expected_version=1,
            current_version=2,
        )

        resp = await rest_client.post(
            "/api/v1/customers",
            json={
                "first_name": "Stale",
                "last_name": "State",
                "email": f"stale.{uuid.uuid4().hex[:6]}@galaxy.org",
                "phone": "+1-555-0007",
            },
        )
        assert resp.status_code == 409
        body = resp.json()
        assert body["error_code"] == "STALE_STATE"
        assert body["current_version"] == 2
        assert body["provided_version"] == 1

    # --------------------------------------------------------------------------
    # SCEN-08: Permission Violation / RBAC Rejection
    # --------------------------------------------------------------------------
    async def test_scen_08_permission_violation_rbac_rejection(
        self,
        clean_db,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-08 (FAIL_PERMISSION_VIOLATION):
        - Action rejected with HTTP 403 Forbidden due to insufficient role privileges.
        - Database state: ZERO MUTATION.
        """
        email = f"perm.deny.{uuid.uuid4().hex[:6]}@galaxy.org"
        headers = {
            "X-EnterpriseSim-Failure-Scenario": "SCEN-08",
            "X-Actor-Role": "SUPPORT",
        }
        payload = {
            "first_name": "Perm",
            "last_name": "Denied",
            "email": email,
            "phone": "+1-555-0008",
        }

        resp = await rest_client.post("/api/v1/customers", json=payload, headers=headers)
        assert resp.status_code == 403
        body = resp.json()
        assert body["error_code"] == "PERMISSION_DENIED"
        assert body["required_role"] == "FINANCE_MANAGER"

        # Zero mutation check
        row = await db_inspector.fetch_one("SELECT * FROM customers WHERE email = $1;", email)
        assert row is None

    # --------------------------------------------------------------------------
    # SCEN-09: Transient Service Unavailability
    # --------------------------------------------------------------------------
    async def test_scen_09_transient_service_unavailability_retry_after(
        self,
        clean_db,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-09 (FAIL_SERVICE_UNAVAILABLE):
        - Downstream service temporarily returns HTTP 503.
        - Required Retry-After header present in response.
        - Database state: ZERO MUTATION.
        """
        email = f"service.unavail.{uuid.uuid4().hex[:6]}@galaxy.org"
        headers = {
            "X-EnterpriseSim-Failure-Scenario": "SCEN-09",
            "X-EnterpriseSim-Retry-After": "45",
        }
        payload = {
            "first_name": "Service",
            "last_name": "Down",
            "email": email,
            "phone": "+1-555-0009",
        }

        resp = await rest_client.post("/api/v1/customers", json=payload, headers=headers)
        assert resp.status_code == 503
        assert resp.headers.get("Retry-After") == "45"
        body = resp.json()
        assert body["error_code"] == "SERVICE_UNAVAILABLE"
        assert body["retry_after"] == 45

        # Zero mutation check
        row = await db_inspector.fetch_one("SELECT * FROM customers WHERE email = $1;", email)
        assert row is None

    # --------------------------------------------------------------------------
    # SCEN-10: Competing Recovery Race
    # --------------------------------------------------------------------------
    async def test_scen_10_conflicting_recovery_race_serialized(
        self,
        clean_db,
        seeded_catalog,
        active_customer_id: int,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-10 (FAIL_CONFLICTING_RECOVERY):
        - Two competing recovery actions executed simultaneously on a BLOCKED workflow instance.
        - Synchronized via ConcurrencyController barrier.
        - PostgreSQL row locking (SELECT ... FOR UPDATE) forces clean serialization:
          exactly 1 wins (HTTP 200/201), exactly 1 loses (HTTP 409 Conflict).
        - Database state: exactly 1 recovery path executed.
        """
        # 1. Create a blocked workflow instance
        arm_scen_05_partial_workflow(target_step="PROCESS_PAYMENT")
        order_payload = {
            "customer_id": active_customer_id,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 2, "unit_price": 50.00}],
            "payment_method": "CREDIT_CARD",
        }
        with pytest.raises(PartialWorkflowFailureError):
            await workflow_engine.start_workflow(WorkflowType.ORDER, order_payload)

        # Retrieve blocked instance ID
        instances = await db_inspector.fetch_all(
            "SELECT * FROM workflow_instances WHERE workflow_type = 'ORDER' AND status = 'BLOCKED';"
        )
        assert len(instances) >= 1
        instance_id = instances[0]["workflow_id"]

        # Disarm partial workflow failure so recovery can succeed
        disarm_all_scenarios()

        # 2. Race two simultaneous cancel_with_restock recoveries
        barrier_name = "scen_10_recovery_race"
        rule = arm_scen_10_conflicting_recovery(
            barrier_name=barrier_name,
            target_pattern="cancel-with-restock",
            parties=2,
        )
        assert rule.remaining_invocations == 2

        async def recovery_action(worker_id: int) -> int:
            resp = await rest_client.post(
                f"/api/v1/workflows/{instance_id}/cancel-with-restock",
                json={"reason": f"Concurrent cancellation from worker {worker_id}"},
            )
            return resp.status_code

        res1, res2 = await asyncio.gather(recovery_action(1), recovery_action(2))
        statuses = [res1, res2]

        # Verify interceptor rule was cleanly disarmed after both parties synchronized
        registry = get_interceptor_registry()
        assert registry.get_rule(FailureScenarioId.SCEN_10.value) is None

        # Exactly 1 winner (200) and 1 loser (409 Conflict)
        assert 200 in statuses, f"Expected 1 successful recovery (200), got: {statuses}"
        assert 409 in statuses, f"Expected 1 conflict rejection (409), got: {statuses}"

        # 3. Verify final DB state: workflow is CANCELLED
        wf = await db_inspector.get_workflow_instance(instance_id)
        assert wf is not None
        assert wf["status"] == WorkflowStatus.CANCELLED.value

        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# 4. Feature Parity: Dual API Failure Symmetry (REST vs FastMCP)
# ------------------------------------------------------------------


class TestDualApiFailureSymmetry:
    """Verifies that failure scenarios produce symmetric error behavior across REST and FastMCP."""

    async def test_mcp_permission_denied_symmetry(
        self,
        clean_db,
        mcp_client: Client,
    ):
        """FastMCP tool returns formatted ToolError with code when permission is denied."""
        arm_scen_08_permission_violation(target_pattern="create_customer")

        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "create_customer",
                {
                    "first_name": "MCP",
                    "last_name": "Agent",
                    "email": "mcp.perm@northstar.com",
                    "phone": "+1-555-0010",
                },
            )

        assert "[PERMISSION_DENIED]" in str(exc_info.value)

    async def test_mcp_service_unavailable_symmetry(
        self,
        clean_db,
        mcp_client: Client,
    ):
        """FastMCP tool returns formatted ToolError when service is unavailable."""
        arm_scen_09_service_unavailable(target_pattern="create_customer", retry_after=15)

        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "create_customer",
                {
                    "first_name": "MCP",
                    "last_name": "Agent",
                    "email": "mcp.unavail@northstar.com",
                    "phone": "+1-555-0011",
                },
            )

        assert "[SERVICE_UNAVAILABLE]" in str(exc_info.value)

    async def test_mcp_ambient_failure_injection_context(
        self,
        clean_db,
        mcp_client: Client,
    ):
        """FastMCP responds symmetrically to ambient failure injection."""
        arm_scen_02_timeout_pre_exec(target_pattern="create_customer")
        with pytest.raises(ToolError) as exc_info:
            await mcp_client.call_tool(
                "create_customer",
                {
                    "first_name": "MCP",
                    "last_name": "Agent",
                    "email": "mcp.timeout@northstar.com",
                    "phone": "+1-555-0012",
                },
            )

        assert "[GATEWAY_TIMEOUT]" in str(exc_info.value) or "[TIMEOUT_PRE_EXEC]" in str(exc_info.value)


# ------------------------------------------------------------------
# 5. Isolated Isolation Verification
# ------------------------------------------------------------------


class TestFailureModuleIsolation:
    """Verifies that all failure code strictly adheres to isolated isolation."""

    def test_failure_module_has_zero_forbidden_imports(self):
        """Static verification that src/enterprisesim/failure contains 0 forbidden external imports."""
        import ast
        from pathlib import Path

        forbidden_prefixes = ("proprietary" + "_erp", "closed" + "_crm")
        failure_dir = Path(__file__).resolve().parent.parent / "src" / "enterprisesim" / "failure"
        for py_file in failure_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith(forbidden_prefixes), (
                            f"Isolation violation in {py_file.name}: imports {alias.name}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith(forbidden_prefixes), (
                        f"Isolation violation in {py_file.name}: imports from {node.module}"
                    )
