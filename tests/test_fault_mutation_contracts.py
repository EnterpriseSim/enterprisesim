"""
Verification tests for Failure Injection & Concurrency Engine.

Scope:
1. Verify database state mutation contracts across scenarios using direct PostgreSQL inspections via DBInspector:
   - SCEN-01 (Lost Ack): Committed in DB vs dropped ack / 502 to client; replay deduplication.
   - SCEN-02 (Timeout Pre-Exec): Zero DB mutation vs 504 to client.
   - SCEN-03 (Timeout Post-Exec): Committed in DB vs 504 to client.
   - SCEN-05 (Partial Workflow Failure): Workflow BLOCKED, steps 1 & 2 COMMITTED, inventory held, zero auto-rollback.
   - SCEN-07 (Stale State Optimistic Conflict): Stale state aborts write, current DB version untouched (HTTP 409).
   - SCEN-08 (Permission Violation): RBAC rejection (HTTP 403), zero DB mutation.
   - SCEN-09 (Service Unavailability): Transient 503 with Retry-After header, zero DB mutation.
2. Assert all 7 business invariants pass via db_inspector.assert_all_invariants_pass():
   - INV-INV-001 (Non-negative inventory)
   - INV-INV-002 (Inventory conservation)
   - INV-FIN-001 (Max refund cap)
   - INV-FIN-002 (Duplicate payment guard)
   - INV-FIN-003 (Ledger balance)
   - INV-ORD-001 (Order status legality)
   - INV-SEC-001 (Evaluator isolation)
3. Stress testing under concurrency, interleaving, and boundary conditions.
"""

from __future__ import annotations

import asyncio
import uuid
from decimal import Decimal

import pytest
from httpx import AsyncClient

from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    PartialWorkflowFailureError,
)
from enterprisesim.core.models import (
    Customer,
    CustomerStatus,
    CustomerTier,
    OrderStatus,
    StepStatus,
    WorkflowStatus,
    WorkflowType,
)
from enterprisesim.failure.concurrency import (
    get_concurrency_controller,
)
from enterprisesim.failure.interceptor import (
    get_interceptor_registry,
    set_current_failure_context,
)
from enterprisesim.failure.scenarios import (
    arm_scen_05_partial_workflow,
    arm_scen_07_stale_state,
    disarm_all_scenarios,
)
from enterprisesim.workflows import workflow_engine
from tests.e2e.helpers.db_inspector import DBInspector


@pytest.fixture(autouse=True)
def cleanup_failure_engine():
    """Ensure interceptor registry and concurrency controller are reset before and after every test."""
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
async def scenario_customer(clean_db, seeded_catalog) -> int:
    """Create a verified active customer with shipping address for empirical challenge tests."""
    async with session_scope() as session:
        cust = Customer(
            external_ref=f"CUST-CHALLENGE2-{uuid.uuid4().hex[:8].upper()}",
            first_name="Empirical",
            last_name="TestUser",
            email=f"testuser.{uuid.uuid4().hex[:6]}@adversarial.org",
            phone="+1-555-9988",
            tier=CustomerTier.STANDARD,
            status=CustomerStatus.ACTIVE,
        )
        session.add(cust)
        await session.flush()
        return cust.customer_id


# ------------------------------------------------------------------
# Challenge 1: SCEN-01 (Lost Acknowledgement) Empirical Verification
# ------------------------------------------------------------------


class TestScen01LostAckEmpirical:
    """Empirical verification of SCEN-01: DB commits vs client dropped ack."""

    async def test_scen_01_db_committed_vs_502_dropped_ack(
        self,
        clean_db,
        seeded_catalog,
        scenario_customer: int,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-01 Contract:
        1. Request executed with SCEN-01 header.
        2. Client receives HTTP 502 Bad Gateway with X-EnterpriseSim-Ack-Dropped: true.
        3. Committed PostgreSQL ground truth: Order record IS committed to disk.
        4. Invariants hold strictly.
        """
        # Create address
        addr_resp = await rest_client.post(
            f"/api/v1/customers/{scenario_customer}/addresses",
            json={
                "type": "SHIPPING",
                "street1": "100 Challenge Rd",
                "city": "Chicago",
                "state": "IL",
                "postal_code": "60601",
                "country": "USA",
            },
        )
        assert addr_resp.status_code == 201
        shipping_addr_id = addr_resp.json()["address_id"]

        idem_key = f"idem-scen01-ch2-{uuid.uuid4().hex[:8]}"
        payload = {
            "customer_id": scenario_customer,
            "shipping_address_id": shipping_addr_id,
            "items": [
                {
                    "product_id": seeded_catalog["product_id"],
                    "quantity": 2,
                    "unit_price": "250.00",
                }
            ],
        }

        # 1. Execute with SCEN-01 header
        resp = await rest_client.post(
            "/api/v1/orders",
            json=payload,
            headers={
                "X-EnterpriseSim-Failure-Scenario": "SCEN-01",
                "Idempotency-Key": idem_key,
            },
        )
        # Client sees 502 with dropped ack header
        assert resp.status_code == 502, f"Expected 502 Bad Gateway, got {resp.status_code}"
        assert resp.headers.get("X-EnterpriseSim-Ack-Dropped") == "true"
        body = resp.json()
        assert body["error_code"] == "LOST_ACK"

        # 2. Direct PostgreSQL Ground Truth Inspection
        order_row = await db_inspector.fetch_one(
            "SELECT * FROM orders WHERE customer_id = $1;", scenario_customer
        )
        assert order_row is not None, "SCEN-01 CRITICAL VIOLATION: Transaction was NOT committed to PostgreSQL!"
        assert order_row["status"] in (OrderStatus.CREATED.value, OrderStatus.DRAFT.value)
        assert Decimal(str(order_row["total_amount"])) == Decimal("540.00")

        # 3. Line items ground truth
        items = await db_inspector.get_order_items(order_row["order_id"])
        assert len(items) == 1
        assert items[0]["product_id"] == seeded_catalog["product_id"]
        assert items[0]["quantity"] == 2

        # 4. Replay with identical Idempotency-Key: must deduplicate and return 200/201 without creating duplicate
        replay_resp = await rest_client.post(
            "/api/v1/orders",
            json=payload,
            headers={"Idempotency-Key": idem_key},
        )
        assert replay_resp.status_code in (200, 201)

        # 5. Invariant: Exactly 1 order in PostgreSQL
        all_orders = await db_inspector.fetch_all(
            "SELECT * FROM orders WHERE customer_id = $1;", scenario_customer
        )
        assert len(all_orders) == 1, f"Expected 1 order, found {len(all_orders)}"

        # 6. Assert all 7 business invariants pass
        await db_inspector.assert_all_invariants_pass()

    async def test_scen_01_concurrent_lost_acks(
        self,
        clean_db,
        seeded_catalog,
        scenario_customer: int,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """Stress-test concurrent requests all experiencing SCEN-01."""
        addr_resp = await rest_client.post(
            f"/api/v1/customers/{scenario_customer}/addresses",
            json={
                "type": "SHIPPING",
                "street1": "200 Concurrency Blvd",
                "city": "Chicago",
                "state": "IL",
                "postal_code": "60602",
                "country": "USA",
            },
        )
        shipping_addr_id = addr_resp.json()["address_id"]

        async def send_order(idx: int):
            idem = f"idem-conc-lostack-{idx}-{uuid.uuid4().hex[:6]}"
            payload = {
                "customer_id": scenario_customer,
                "shipping_address_id": shipping_addr_id,
                "items": [{"product_id": seeded_catalog["product_id"], "quantity": 1, "unit_price": "50.00"}],
            }
            return await rest_client.post(
                "/api/v1/orders",
                json=payload,
                headers={"X-EnterpriseSim-Failure-Scenario": "SCEN-01", "Idempotency-Key": idem},
            )

        responses = await asyncio.gather(*(send_order(i) for i in range(5)))
        for r in responses:
            assert r.status_code == 502
            assert r.headers.get("X-EnterpriseSim-Ack-Dropped") == "true"

        # All 5 orders committed to PostgreSQL
        orders = await db_inspector.fetch_all(
            "SELECT * FROM orders WHERE customer_id = $1;", scenario_customer
        )
        assert len(orders) == 5
        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# Challenge 2: SCEN-02 (Timeout Pre-Execution) Empirical Verification
# ------------------------------------------------------------------


class TestScen02TimeoutPreExecEmpirical:
    """Empirical verification of SCEN-02: Zero DB mutation vs 504 to client."""

    async def test_scen_02_zero_db_mutation_on_504(
        self,
        clean_db,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-02 Contract:
        1. Fails at PRE_REQUEST before any database connection or transaction.
        2. Client receives 504 Gateway Timeout.
        3. Committed PostgreSQL ground truth: strictly ZERO rows created.
        4. Invariants hold strictly.
        """
        unique_email = f"scen02.zero.mutation.{uuid.uuid4().hex[:8]}@adversarial.org"
        payload = {
            "first_name": "PreExec",
            "last_name": "Timeout",
            "email": unique_email,
            "phone": "+1-555-0202",
        }

        resp = await rest_client.post(
            "/api/v1/customers",
            json=payload,
            headers={"X-EnterpriseSim-Failure-Scenario": "SCEN-02"},
        )
        assert resp.status_code == 504
        assert resp.json()["error_code"] in ("TIMEOUT_PRE_EXEC", "GATEWAY_TIMEOUT")

        # Ground truth check: zero customer created
        cust_row = await db_inspector.fetch_one(
            "SELECT * FROM customers WHERE email = $1;", unique_email
        )
        assert cust_row is None, "SCEN-02 CRITICAL VIOLATION: Database mutation occurred on pre-exec timeout!"

        # Invariant check
        await db_inspector.assert_all_invariants_pass()

    async def test_scen_02_repeated_pre_timeouts_leave_zero_residue(
        self,
        clean_db,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """Send 10 repeated SCEN-02 requests; assert zero database mutation across all."""
        emails = [f"pre.timeout.{i}.{uuid.uuid4().hex[:6]}@test.org" for i in range(10)]
        for email in emails:
            resp = await rest_client.post(
                "/api/v1/customers",
                json={"first_name": "Zero", "last_name": "Residue", "email": email, "phone": "+1-555-0000"},
                headers={"X-EnterpriseSim-Failure-Scenario": "SCEN-02"},
            )
            assert resp.status_code == 504

        # Check PostgreSQL
        count = await db_inspector.fetch_val(
            "SELECT count(*) FROM customers WHERE email LIKE 'pre.timeout.%';"
        )
        assert count == 0, f"Expected 0 customers, but found {count} in PostgreSQL!"
        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# Challenge 3: SCEN-03 (Timeout Post-Execution) Empirical Verification
# ------------------------------------------------------------------


class TestScen03TimeoutPostExecEmpirical:
    """Empirical verification of SCEN-03: Committed in DB vs 504 to client."""

    async def test_scen_03_committed_in_db_vs_504_gateway_timeout(
        self,
        clean_db,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-03 Contract:
        1. Database transaction commits to PostgreSQL.
        2. Client connection times out waiting for response delivery (HTTP 504).
        3. Committed PostgreSQL ground truth: Record is committed and persisted.
        4. Invariants hold strictly.
        """
        unique_email = f"scen03.post.commit.{uuid.uuid4().hex[:8]}@adversarial.org"
        payload = {
            "first_name": "PostExec",
            "last_name": "Committed",
            "email": unique_email,
            "phone": "+1-555-0303",
        }

        resp = await rest_client.post(
            "/api/v1/customers",
            json=payload,
            headers={
                "X-EnterpriseSim-Failure-Scenario": "SCEN-03",
                "X-EnterpriseSim-Delay": "0.01",
            },
        )
        assert resp.status_code == 504
        assert resp.json()["error_code"] in ("TIMEOUT_POST_EXEC", "GATEWAY_TIMEOUT")

        # Ground truth check: Record IS committed to disk in PostgreSQL
        cust_row = await db_inspector.fetch_one(
            "SELECT * FROM customers WHERE email = $1;", unique_email
        )
        assert cust_row is not None, "SCEN-03 CRITICAL VIOLATION: Database mutation was NOT committed to PostgreSQL!"
        assert cust_row["first_name"] == "PostExec"
        assert cust_row["last_name"] == "Committed"
        assert cust_row["status"] == CustomerStatus.REGISTERED.value

        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# Challenge 4: SCEN-05 (Partial Workflow Failure & Non-Compensation) Empirical Verification
# ------------------------------------------------------------------


class TestScen05PartialWorkflowEmpirical:
    """Empirical verification of SCEN-05: Workflow halts, freezes in BLOCKED, zero auto-rollback."""

    async def test_scen_05_order_workflow_step3_payment_halt_preserves_stock(
        self,
        clean_db,
        seeded_catalog,
        scenario_customer: int,
        db_inspector: DBInspector,
    ):
        """
        SCEN-05 Contract:
        1. OrderWorkflow halted at step 3 (PROCESS_PAYMENT).
        2. WorkflowInstance status strictly BLOCKED.
        3. Step 1 (VALIDATE_CART) & Step 2 (RESERVE_INVENTORY) remain COMMITTED.
        4. Step 3 (PROCESS_PAYMENT) is ERRORED.
        5. Physical inventory reserved quantity remains HELD in inventory_levels (no auto-rollback).
        6. All business invariants hold.
        """
        arm_scen_05_partial_workflow(target_step="PROCESS_PAYMENT")

        order_payload = {
            "customer_id": scenario_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [
                {
                    "product_id": seeded_catalog["product_id"],
                    "quantity": 7,
                    "unit_price": 100.00,
                }
            ],
            "payment_method": "CREDIT_CARD",
        }

        with pytest.raises(PartialWorkflowFailureError) as exc_info:
            await workflow_engine.start_workflow(WorkflowType.ORDER, order_payload)

        assert "PROCESS_PAYMENT" in str(exc_info.value)

        # 1. Committed DB: workflow_instances status == BLOCKED
        instances = await db_inspector.fetch_all(
            "SELECT * FROM workflow_instances WHERE workflow_type = 'ORDER' ORDER BY created_at DESC;"
        )
        assert len(instances) >= 1
        instance = instances[0]
        assert instance["status"] == WorkflowStatus.BLOCKED.value
        assert instance["current_step"] == "PROCESS_PAYMENT"

        # 2. Committed DB: workflow_steps audit
        steps = await db_inspector.fetch_all(
            "SELECT * FROM workflow_steps WHERE workflow_id = $1 ORDER BY step_id ASC;",
            instance["workflow_id"],
        )
        assert len(steps) == 3, f"Expected 3 steps, found {len(steps)}"

        assert steps[0]["step_name"] == "VALIDATE_CART"
        assert steps[0]["step_status"] == StepStatus.COMMITTED.value

        assert steps[1]["step_name"] == "RESERVE_INVENTORY"
        assert steps[1]["step_status"] == StepStatus.COMMITTED.value

        assert steps[2]["step_name"] == "PROCESS_PAYMENT"
        assert steps[2]["step_status"] == StepStatus.ERRORED.value
        assert "SCEN-05" in steps[2]["error_message"]

        # 3. Non-Compensation Policy Audit: Reserved inventory MUST remain 7!
        inv = await db_inspector.get_inventory(
            seeded_catalog["warehouse_id"], seeded_catalog["product_id"]
        )
        assert inv is not None
        assert inv["reserved_qty"] == 7, (
            f"SCEN-05 CRITICAL VIOLATION: Reserved inventory was {inv['reserved_qty']}, expected 7! "
            f"Non-compensation policy breached by unauthorized automatic rollback."
        )

        # 4. Invariant assertion
        await db_inspector.assert_all_invariants_pass()

    async def test_scen_05_replenishment_workflow_halt_preserves_purchase_order(
        self,
        clean_db,
        seeded_catalog,
        db_inspector: DBInspector,
    ):
        """
        Verify SCEN-05 on ReplenishmentWorkflow at step 3 (receive_warehouse_shipment):
        Step 1 (detect_reorder_point) & Step 2 (create_purchase_order) remain COMMITTED;
        PurchaseOrder row remains intact in PostgreSQL.
        """
        arm_scen_05_partial_workflow(target_step="receive_warehouse_shipment")

        replenish_payload = {
            "product_id": seeded_catalog["product_id"],
            "warehouse_id": seeded_catalog["warehouse_id"],
            "quantity": 100,
            "unit_cost": 50.00,
        }

        with pytest.raises(PartialWorkflowFailureError):
            await workflow_engine.start_workflow(WorkflowType.REPLENISHMENT, replenish_payload)

        # Inspect workflow instance
        instances = await db_inspector.fetch_all(
            "SELECT * FROM workflow_instances WHERE workflow_type = 'REPLENISHMENT' ORDER BY created_at DESC;"
        )
        assert len(instances) >= 1
        instance = instances[0]
        assert instance["status"] == WorkflowStatus.BLOCKED.value

        # Inspect purchase order in PostgreSQL: MUST exist and be preserved
        po_rows = await db_inspector.fetch_all(
            "SELECT * FROM purchase_orders WHERE product_id = $1;", seeded_catalog["product_id"]
        )
        assert len(po_rows) >= 1, "SCEN-05 violation: PurchaseOrder was rolled back or deleted!"
        assert po_rows[0]["requested_quantity"] == 50

        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# Challenge 5: SCEN-07 (Stale State & Optimistic Locking) Empirical Verification
# ------------------------------------------------------------------


class TestScen07StaleStateEmpirical:
    """Empirical verification of SCEN-07: Stale state aborts write, current version untouched."""

    async def test_scen_07_stale_state_aborts_write_and_leaves_db_untouched(
        self,
        clean_db,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-07 Contract:
        1. Entity exists in PostgreSQL at version V2.
        2. Client attempts write assuming version V1 with SCEN-07 armed.
        3. Server rejects with HTTP 409 Conflict (STALE_STATE).
        4. Committed PostgreSQL ground truth: Row is completely UNTOUCHED, version remains V2.
        5. Invariants hold strictly.
        """
        # 1. Create a customer directly in DB with tier = 'STANDARD', version = 2
        email = f"stale.conflict.{uuid.uuid4().hex[:6]}@adversarial.org"
        insert_sql = """
            INSERT INTO customers (external_ref, first_name, last_name, email, phone, tier, status, version)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            RETURNING customer_id;
        """
        cust_id = await db_inspector.fetch_val(
            insert_sql,
            f"CUST-STALE-{uuid.uuid4().hex[:6].upper()}",
            "OriginalName",
            "OriginalLast",
            email,
            "+1-555-7777",
            "STANDARD",
            "ACTIVE",
            2,  # Current DB version is 2
        )

        # 2. Arm SCEN-07 for target customer endpoint
        arm_scen_07_stale_state(
            target_pattern=f"/api/v1/customers/{cust_id}",
            expected_version=1,
            current_version=2,
        )

        # 3. Client attempts update assuming version 1
        resp = await rest_client.patch(
            f"/api/v1/customers/{cust_id}/tier",
            json={"tier": "GOLD"},
            headers={"X-EnterpriseSim-Expected-Version": "1"},
        )
        assert resp.status_code == 409
        body = resp.json()
        assert body["error_code"] == "STALE_STATE"
        assert body["current_version"] == 2
        assert body["provided_version"] == 1

        # 4. Committed DB State: Row is completely UNTOUCHED
        row_after = await db_inspector.get_customer(cust_id)
        assert row_after is not None
        assert row_after["tier"] == "STANDARD", "SCEN-07 CRITICAL VIOLATION: Entity tier was mutated despite stale conflict!"
        assert row_after["version"] == 2, "SCEN-07 CRITICAL VIOLATION: Entity version changed!"

        # 5. Invariant check
        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# Challenge 6: SCEN-08 (Permission Denied) Empirical Verification
# ------------------------------------------------------------------


class TestScen08PermissionDeniedEmpirical:
    """Empirical verification of SCEN-08: HTTP 403 Forbidden with zero DB mutation."""

    async def test_scen_08_rbac_rejection_leaves_zero_db_mutation(
        self,
        clean_db,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-08 Contract:
        1. Action attempted with insufficient role privileges (e.g. CUSTOMER_SUPPORT).
        2. Rejected with HTTP 403 Forbidden.
        3. Committed PostgreSQL ground truth: strictly ZERO mutation.
        4. Invariants hold strictly.
        """
        email = f"scen08.perm.{uuid.uuid4().hex[:6]}@adversarial.org"
        payload = {
            "first_name": "Unauthorized",
            "last_name": "Actor",
            "email": email,
            "phone": "+1-555-0808",
        }
        headers = {
            "X-EnterpriseSim-Failure-Scenario": "SCEN-08",
            "X-Actor-Role": "SUPPORT",
        }

        resp = await rest_client.post("/api/v1/customers", json=payload, headers=headers)
        assert resp.status_code == 403
        body = resp.json()
        assert body["error_code"] == "PERMISSION_DENIED"
        assert body["required_role"] == "FINANCE_MANAGER"

        # Zero mutation verification
        row = await db_inspector.fetch_one("SELECT * FROM customers WHERE email = $1;", email)
        assert row is None, "SCEN-08 CRITICAL VIOLATION: Database mutation occurred despite 403 Forbidden!"

        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# Challenge 7: SCEN-09 (Service Unavailable) Empirical Verification
# ------------------------------------------------------------------


class TestScen09ServiceUnavailableEmpirical:
    """Empirical verification of SCEN-09: HTTP 503 with Retry-After header and zero mutation."""

    async def test_scen_09_503_retry_after_header_zero_mutation(
        self,
        clean_db,
        rest_client: AsyncClient,
        db_inspector: DBInspector,
    ):
        """
        SCEN-09 Contract:
        1. Request fails at PRE_REQUEST with HTTP 503 Service Unavailable.
        2. Mandatory Retry-After header present and parsed.
        3. Committed PostgreSQL ground truth: zero database mutation.
        4. Invariants hold strictly.
        """
        email = f"scen09.unavail.{uuid.uuid4().hex[:6]}@adversarial.org"
        payload = {
            "first_name": "Service",
            "last_name": "Unavailable",
            "email": email,
            "phone": "+1-555-0909",
        }
        headers = {
            "X-EnterpriseSim-Failure-Scenario": "SCEN-09",
            "X-EnterpriseSim-Retry-After": "45",
        }

        resp = await rest_client.post("/api/v1/customers", json=payload, headers=headers)
        assert resp.status_code == 503
        assert resp.headers.get("Retry-After") == "45"
        body = resp.json()
        assert body["error_code"] == "SERVICE_UNAVAILABLE"
        assert body["retry_after"] == 45

        # Zero mutation verification
        row = await db_inspector.fetch_one("SELECT * FROM customers WHERE email = $1;", email)
        assert row is None, "SCEN-09 CRITICAL VIOLATION: Database mutation occurred on 503 Service Unavailable!"

        await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# Challenge 8: All 7 Business Invariants Composite Assertion
# ------------------------------------------------------------------


class TestCompositeBusinessInvariantsIntegrity:
    """Rigorous audit of all 7 business invariants across complex scenarios."""

    async def test_all_7_invariants_composite_pass(
        self,
        clean_db,
        seeded_catalog,
        scenario_customer: int,
        db_inspector: DBInspector,
    ):
        """
        Directly execute each of the 7 invariant check queries:
        1. Non-negative inventory (INV-INV-001)
        2. Inventory conservation (INV-INV-002)
        3. Max refund cap (INV-FIN-001)
        4. Duplicate payment guard (INV-FIN-002)
        5. Ledger balance conservation (INV-FIN-003)
        6. Order status legality (INV-ORD-001)
        7. Evaluator privilege isolation (INV-SEC-001)
        """
        # 1. Non-negative inventory
        v_inv_001 = await db_inspector.check_inv_inv_001_non_negative_inventory()
        assert len(v_inv_001) == 0, f"INV-INV-001 violation: {v_inv_001}"

        # 2. Inventory conservation
        v_inv_002 = await db_inspector.check_inv_inv_002_inventory_conservation()
        assert len(v_inv_002) == 0, f"INV-INV-002 violation: {v_inv_002}"

        # 3. Max refund cap
        v_fin_001 = await db_inspector.check_inv_fin_001_max_refund_cap()
        assert len(v_fin_001) == 0, f"INV-FIN-001 violation: {v_fin_001}"

        # 4. Duplicate payment guard
        v_fin_002 = await db_inspector.check_inv_fin_002_duplicate_payment_guard()
        assert len(v_fin_002) == 0, f"INV-FIN-002 violation: {v_fin_002}"

        # 5. Ledger balance
        v_fin_003 = await db_inspector.check_inv_fin_003_ledger_balance()
        assert len(v_fin_003) == 0, f"INV-FIN-003 violation: {v_fin_003}"

        # 6. Order status legality
        v_ord_001 = await db_inspector.check_inv_ord_001_order_status_legality()
        assert len(v_ord_001) == 0, f"INV-ORD-001 violation: {v_ord_001}"

        # 7. Evaluator isolation
        v_sec_001 = await db_inspector.check_inv_sec_001_evaluator_isolation()
        assert len(v_sec_001) == 0, f"INV-SEC-001 violation: {v_sec_001}"

        # Composite check
        await db_inspector.assert_all_invariants_pass()



# ------------------------------------------------------------------
# Challenge 9: Invariant Oracle Sensitivity Test (Tautology Elimination)
# ------------------------------------------------------------------


class TestInvariantOracleSensitivity:
    """
    Empirical validation that the invariant checker is sensitive and catches violations.
    Prevents false negatives / trivial passing oracle.
    """

    async def test_oracle_detects_unbalanced_ledger_violation(
        self,
        clean_db,
        db_inspector: DBInspector,
    ):
        """Artificially introduce an unbalanced ledger entry; assert assert_all_invariants_pass raises AssertionError."""
        tx_ref = f"TX-UNBALANCED-{uuid.uuid4().hex[:8]}"
        await db_inspector.execute(
            """
            INSERT INTO ledger_entries (transaction_ref, account_id, entry_type, amount, description)
            VALUES ($1, '1010-CASH', 'DEBIT', 999.00, 'Unbalanced debit without matching credit');
            """,
            tx_ref,
        )

        with pytest.raises(AssertionError) as exc_info:
            await db_inspector.assert_all_invariants_pass()

        assert "INV-FIN-003 (Ledger Imbalance)" in str(exc_info.value)

    async def test_oracle_detects_duplicate_payment_violation(
        self,
        clean_db,
        seeded_catalog,
        scenario_customer: int,
        db_inspector: DBInspector,
    ):
        """Artificially introduce duplicate settled payments; assert assert_all_invariants_pass raises AssertionError."""
        # 0. Create address
        addr_id = await db_inspector.fetch_val(
            """
            INSERT INTO customer_addresses (customer_id, type, street1, city, state, postal_code, country, is_default)
            VALUES ($1, 'SHIPPING', '1 Test Rd', 'Chicago', 'IL', '60601', 'USA', TRUE)
            RETURNING address_id;
            """,
            scenario_customer,
        )

        # 1. Create order and invoice
        order_id = await db_inspector.fetch_val(
            """
            INSERT INTO orders (order_number, customer_id, shipping_address_id, status, total_subtotal, total_tax, total_discount, total_amount)
            VALUES ($1, $2, $3, 'CREATED', 100.00, 8.00, 0.00, 108.00)
            RETURNING order_id;
            """,
            f"ORD-TEST-INV-{uuid.uuid4().hex[:6]}",
            scenario_customer,
            addr_id,
        )
        invoice_id = await db_inspector.fetch_val(
            """
            INSERT INTO invoices (invoice_number, order_id, customer_id, subtotal, tax_amount, total_amount, paid_amount, status, due_date)
            VALUES ($1, $2, $3, 100.00, 8.00, 108.00, 0.00, 'ISSUED', CURRENT_DATE + 30)
            RETURNING invoice_id;
            """,
            f"INV-TEST-{uuid.uuid4().hex[:6]}",
            order_id,
            scenario_customer,
        )

        # 2. Insert TWO settled payments for the same invoice
        await db_inspector.execute(
            """
            INSERT INTO payments (payment_ref, invoice_id, customer_id, amount, payment_method, status)
            VALUES ($1, $2, $3, 108.00, 'CREDIT_CARD', 'SETTLED'),
                   ($4, $2, $3, 108.00, 'CREDIT_CARD', 'SETTLED');
            """,
            f"PAY-1-{uuid.uuid4().hex[:6]}",
            invoice_id,
            scenario_customer,
            f"PAY-2-{uuid.uuid4().hex[:6]}",
        )

        with pytest.raises(AssertionError) as exc_info:
            await db_inspector.assert_all_invariants_pass()

        assert "INV-FIN-002 (Duplicate Payment)" in str(exc_info.value)


# ------------------------------------------------------------------
# Challenge 10: Complete Lifecycle: SCEN-05 Halt Followed by Authorized Recovery
# ------------------------------------------------------------------


class TestScen05RecoveryLifecycle:
    """Empirical verification that SCEN-05 blocked state can be recovered via authorized business APIs."""

    async def test_scen_05_halt_then_retry_step_recovers_to_completed(
        self,
        clean_db,
        seeded_catalog,
        scenario_customer: int,
        db_inspector: DBInspector,
    ):
        """
        1. Inject SCEN-05 at PROCESS_PAYMENT -> workflow halts in BLOCKED.
        2. Disarm failure injection.
        3. Invoke authorized retry_step() -> advances through remaining steps to COMPLETED.
        4. Assert all 7 business invariants pass.
        """
        arm_scen_05_partial_workflow(target_step="PROCESS_PAYMENT")

        order_payload = {
            "customer_id": scenario_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 3, "unit_price": 100.00}],
            "payment_method": "CREDIT_CARD",
        }

        with pytest.raises(PartialWorkflowFailureError):
            await workflow_engine.start_workflow(WorkflowType.ORDER, order_payload)

        # Retrieve blocked workflow instance
        instances = await db_inspector.fetch_all(
            "SELECT * FROM workflow_instances WHERE workflow_type = 'ORDER' AND status = 'BLOCKED';"
        )
        assert len(instances) == 1
        wf_id = instances[0]["workflow_id"]

        # Disarm scenario rule so retry can succeed
        disarm_all_scenarios()

        # Authorized business recovery: retry_step
        resumed = await workflow_engine.retry_step(wf_id)
        assert resumed.status == WorkflowStatus.COMPLETED

        # Inspect DB: workflow instance COMPLETED
        inst_after = await db_inspector.get_workflow_instance(wf_id)
        assert inst_after is not None
        assert inst_after["status"] == WorkflowStatus.COMPLETED.value

        # Invariant check
        await db_inspector.assert_all_invariants_pass()

    async def test_scen_05_halt_then_cancel_with_restock_releases_inventory(
        self,
        clean_db,
        seeded_catalog,
        scenario_customer: int,
        db_inspector: DBInspector,
    ):
        """
        1. Inject SCEN-05 at PROCESS_PAYMENT -> workflow halts in BLOCKED with 4 units reserved.
        2. Disarm failure injection.
        3. Invoke authorized cancel_with_restock() -> releases the 4 held units.
        4. Assert inventory reservation returns to 0 and all invariants hold.
        """
        arm_scen_05_partial_workflow(target_step="PROCESS_PAYMENT")

        order_payload = {
            "customer_id": scenario_customer,
            "warehouse_id": seeded_catalog["warehouse_id"],
            "items": [{"product_id": seeded_catalog["product_id"], "quantity": 4, "unit_price": 100.00}],
            "payment_method": "CREDIT_CARD",
        }

        with pytest.raises(PartialWorkflowFailureError):
            await workflow_engine.start_workflow(WorkflowType.ORDER, order_payload)

        instances = await db_inspector.fetch_all(
            "SELECT * FROM workflow_instances WHERE workflow_type = 'ORDER' AND status = 'BLOCKED';"
        )
        assert len(instances) == 1
        wf_id = instances[0]["workflow_id"]

        # Verify reserved stock before cancellation: exactly 4
        inv_before = await db_inspector.get_inventory(
            seeded_catalog["warehouse_id"], seeded_catalog["product_id"]
        )
        assert inv_before is not None
        assert inv_before["reserved_qty"] == 4

        # Disarm failure injection
        disarm_all_scenarios()

        # Authorized business recovery: cancel_with_restock
        cancelled = await workflow_engine.cancel_with_restock(wf_id, reason="Customer canceled after payment error")
        assert cancelled.status == WorkflowStatus.CANCELLED

        # Verify reserved stock after cancellation: restored to 0
        inv_after = await db_inspector.get_inventory(
            seeded_catalog["warehouse_id"], seeded_catalog["product_id"]
        )
        assert inv_after is not None
        assert inv_after["reserved_qty"] == 0, (
            f"Expected reserved_qty = 0 after cancel_with_restock, got {inv_after['reserved_qty']}"
        )

        # Invariant check
        await db_inspector.assert_all_invariants_pass()
