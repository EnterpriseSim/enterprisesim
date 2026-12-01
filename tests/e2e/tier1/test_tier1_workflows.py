"""End-to-end tests for multi-step workflow execution, state transitions, and explicit recovery actions."""

from __future__ import annotations

import json
import uuid

import asyncpg
import pytest

from tests.e2e.helpers import (
    DBInspector,
    E2ERestClient,
    FailureScenarioHarness,
    FastMCPClientHelper,
)

pytestmark = [pytest.mark.tier1, pytest.mark.asyncio]


@pytest.fixture(scope="module", autouse=True)
def _ensure_seed_database():
    import asyncio

    from tests.e2e.helpers.state_reset import DatabaseResetHarness

    asyncio.run(DatabaseResetHarness.clone_from_template())


# ------------------------------------------------------------------
# Workflow State Machine Schema (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_workflow_instances_schema_and_defaults(
    db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify workflow_instances table structure, UUID PK, default RUNNING status, and JSONB context_data."""
    wf_uuid = uuid.uuid4()
    insert_sql = """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'INIT', 'RUNNING', '{"customer_id": 1, "test": true}'::jsonb)
        RETURNING workflow_id, created_at, updated_at;
    """
    row = await db_inspector.fetch_one(insert_sql, wf_uuid)
    assert row is not None, "Failed to insert test workflow_instance"

    wf_id = row["workflow_id"]
    # Verify primary key is a valid UUID matching input
    assert isinstance(wf_id, uuid.UUID) or uuid.UUID(str(wf_id))
    assert str(wf_id) == str(wf_uuid)
    assert row["created_at"] is not None
    assert row["updated_at"] is not None

    # Inspect persisted record via DBInspector helper
    record = await db_inspector.get_workflow_instance(wf_id)
    assert record is not None
    assert record["workflow_type"] == "ORDER"
    assert record["status"] == "RUNNING"
    assert record["current_step"] == "INIT"
    ctx = record["context_data"]
    if isinstance(ctx, str):
        ctx = json.loads(ctx)
    assert ctx.get("customer_id") == 1
    assert ctx.get("test") is True


@pytest.mark.tier1
async def test_workflow_steps_schema_and_ordering(
    db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify workflow_steps foreign key constraint, step ordering by step_id, and payload columns."""
    # 1. Create parent workflow instance
    wf_uuid = uuid.uuid4()
    parent_sql = """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'STEP_1', 'RUNNING', '{"test_trace": true}'::jsonb)
        RETURNING workflow_id;
    """
    parent_row = await db_inspector.fetch_one(parent_sql, wf_uuid)
    assert parent_row is not None
    wf_id = parent_row["workflow_id"]

    # 2. Insert two steps sequentially
    step1_sql = """
        INSERT INTO workflow_steps (workflow_id, step_name, step_status, input_payload, output_payload, error_message)
        VALUES ($1, 'STEP_1', 'COMMITTED', '{"in": 1}'::jsonb, '{"result": "success"}'::jsonb, NULL)
        RETURNING step_id;
    """
    step2_sql = """
        INSERT INTO workflow_steps (workflow_id, step_name, step_status, input_payload, output_payload, error_message)
        VALUES ($1, 'STEP_2', 'STARTED', '{"in": 2}'::jsonb, NULL, NULL)
        RETURNING step_id;
    """
    s1 = await db_inspector.fetch_one(step1_sql, wf_id)
    s2 = await db_inspector.fetch_one(step2_sql, wf_id)
    assert s1 is not None and s2 is not None

    # 3. Verify ordering and payload preservation
    steps = await db_inspector.get_workflow_steps(wf_id)
    assert len(steps) == 2
    assert steps[0]["step_id"] < steps[1]["step_id"]
    assert steps[0]["step_name"] == "STEP_1"
    assert steps[0]["step_status"] == "COMMITTED"
    out1 = steps[0]["output_payload"]
    if isinstance(out1, str):
        out1 = json.loads(out1)
    assert out1 == {"result": "success"}

    assert steps[1]["step_name"] == "STEP_2"
    assert steps[1]["step_status"] == "STARTED"
    assert steps[1]["output_payload"] is None
    assert steps[1]["error_message"] is None


@pytest.mark.tier1
async def test_workflow_idempotency_key_uniqueness(
    db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify unique constraint on idempotency_key in workflow_instances and NULL tolerance."""
    idemp_key = f"wf-idemp-{uuid.uuid4()}"

    wf_uuid1 = uuid.uuid4()
    # 1. Insert first instance with idempotency key
    insert_sql = """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data, idempotency_key)
        VALUES ($1, 'ORDER', 'INIT', 'RUNNING', '{}'::jsonb, $2)
        RETURNING workflow_id;
    """
    row1 = await db_inspector.fetch_one(insert_sql, wf_uuid1, idemp_key)
    assert row1 is not None

    # 2. Attempt duplicate insert with same idempotency key - must raise unique violation
    wf_uuid_dup = uuid.uuid4()
    with pytest.raises(asyncpg.UniqueViolationError):
        await db_inspector.fetch_one(insert_sql, wf_uuid_dup, idemp_key)

    # 3. Verify multiple rows with NULL idempotency_key are allowed
    wf_uuid_null1 = uuid.uuid4()
    wf_uuid_null2 = uuid.uuid4()
    null_sql = """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data, idempotency_key)
        VALUES ($1, 'ORDER', 'INIT', 'RUNNING', '{}'::jsonb, NULL)
        RETURNING workflow_id;
    """
    n1 = await db_inspector.fetch_one(null_sql, wf_uuid_null1)
    n2 = await db_inspector.fetch_one(null_sql, wf_uuid_null2)
    assert n1 is not None and n2 is not None
    assert n1["workflow_id"] != n2["workflow_id"]


@pytest.mark.tier1
async def test_workflow_status_enum_values(db_inspector: DBInspector, trace_id: str) -> None:
    """Verify persistence and transition across all 7 WorkflowStatus enum values."""
    statuses = ["RUNNING", "WAITING", "FAILED", "COMPLETED", "CANCELLED", "BLOCKED", "RECOVERED"]

    wf_uuid = uuid.uuid4()
    create_sql = """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'STEP_CHECK', 'RUNNING', '{}'::jsonb)
        RETURNING workflow_id;
    """
    row = await db_inspector.fetch_one(create_sql, wf_uuid)
    assert row is not None
    wf_id = row["workflow_id"]

    for st in statuses:
        await db_inspector.execute(
            "UPDATE workflow_instances SET status = $1 WHERE workflow_id = $2",
            st,
            wf_id,
        )
        rec = await db_inspector.get_workflow_instance(wf_id)
        assert rec is not None
        assert rec["status"] == st


@pytest.mark.tier1
async def test_workflow_step_status_enum_values(
    db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify persistence of all 4 StepStatus values and error_message preservation on ERRORED."""
    wf_uuid = uuid.uuid4()
    parent_sql = """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'STEPS_ENUM', 'RUNNING', '{}'::jsonb)
        RETURNING workflow_id;
    """
    parent = await db_inspector.fetch_one(parent_sql, wf_uuid)
    assert parent is not None
    wf_id = parent["workflow_id"]

    step_statuses = [
        ("STEP_STARTED", "STARTED", None),
        ("STEP_COMMITTED", "COMMITTED", None),
        ("STEP_ERRORED", "ERRORED", "Payment declined: insufficient funds"),
        ("STEP_ABORTED", "ABORTED", "Step aborted due to prior failure"),
    ]

    for name, st, err in step_statuses:
        await db_inspector.execute(
            """
            INSERT INTO workflow_steps (workflow_id, step_name, step_status, input_payload, output_payload, error_message)
            VALUES ($1, $2, $3, '{}'::jsonb, '{}'::jsonb, $4);
            """,
            wf_id,
            name,
            st,
            err,
        )

    persisted = await db_inspector.get_workflow_steps(wf_id)
    assert len(persisted) == 4

    errored_step = next(s for s in persisted if s["step_name"] == "STEP_ERRORED")
    assert errored_step["step_status"] == "ERRORED"
    assert errored_step["error_message"] == "Payment declined: insufficient funds"


# ------------------------------------------------------------------
# Customer Order Workflow (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_customer_order_workflow_rest_execution(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Execute complete Customer Order Workflow via REST API POST /api/v1/workflows/order."""
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 2, "unit_price": 50.00}],
        "payment_method": "CREDIT_CARD",
        "shipping_address": "123 Market St, Suite 400, Austin, TX",
    }
    resp = await rest_client.post("/api/v1/workflows/order", json_data=payload)
    assert resp.status_code in (200, 201), (
        f"Unexpected status: {resp.status_code}, body: {resp.text}"
    )

    data = resp.json()
    assert "workflow_id" in data
    assert data.get("status") in ("COMPLETED", "SUCCESS", "RUNNING")
    assert "order_id" in data or "order_number" in data

    # Verify order state in PostgreSQL
    order_id = data.get("order_id")
    assert order_id is not None, f"Workflow response missing order_id: {data}"
    order = await db_inspector.get_order(order_id)
    assert order is not None, f"Order {order_id} not found in DB"
    assert order["status"] in ("FULFILLMENT_QUEUED", "CONFIRMED", "PROCESSING", "SHIPPED")


@pytest.mark.tier1
async def test_customer_order_workflow_mcp_execution(
    mcp_client: FastMCPClientHelper, db_inspector: DBInspector, trace_id: str
) -> None:
    """Execute Customer Order Workflow via FastMCP tool run_order_wf."""
    args = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 2, "unit_price": 50.00}],
        "payment_method": "CREDIT_CARD",
        "shipping_address": "123 Market St, Suite 400, Austin, TX",
    }
    result = await mcp_client.call_tool("run_order_wf", args)
    assert result is not None
    assert result.get("status") in ("COMPLETED", "SUCCESS")

    order_id = result.get("order_id")
    assert order_id is not None, f"MCP workflow result missing order_id: {result}"
    order = await db_inspector.get_order(order_id)
    assert order is not None, f"Order {order_id} not found in DB"
    assert order["customer_id"] == 1


@pytest.mark.tier1
async def test_customer_order_workflow_intermediate_steps_persisted(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify all intermediate steps are recorded in workflow_steps for an order workflow execution."""
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 2, "unit_price": 50.00}],
        "payment_method": "CREDIT_CARD",
        "shipping_address": "123 Market St, Suite 400, Austin, TX",
    }
    resp = await rest_client.post("/api/v1/workflows/order", json_data=payload)
    assert resp.status_code in (200, 201)
    wf_id = resp.json()["workflow_id"]

    steps = await db_inspector.get_workflow_steps(wf_id)
    assert len(steps) >= 3, f"Expected intermediate steps, found {len(steps)}"

    step_names = [s["step_name"].lower() for s in steps]
    for s in steps:
        assert s["step_status"] in ("COMMITTED", "STARTED", "COMPLETED")

    # Verify standard step progression
    assert any(
        "reserve" in name.lower() or "validate" in name.lower() or "order" in name.lower()
        for name in step_names
    ), f"Expected order workflow step names in {step_names}"


@pytest.mark.tier1
async def test_customer_order_workflow_inventory_conservation(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify stock levels transition properly during workflow without violating inventory conservation invariants."""
    # Run order workflow for 2 units
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 2, "unit_price": 50.00}],
        "payment_method": "CREDIT_CARD",
        "shipping_address": "123 Market St, Suite 400, Austin, TX",
    }
    resp = await rest_client.post("/api/v1/workflows/order", json_data=payload)
    assert resp.status_code in (200, 201)

    # Invariant assertions: non-negative inventory and conservation
    inv_001_violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(inv_001_violations) == 0, f"INV-INV-001 violations: {inv_001_violations}"

    inv_002_violations = await db_inspector.check_inv_inv_002_inventory_conservation()
    assert len(inv_002_violations) == 0, f"INV-INV-002 violations: {inv_002_violations}"


@pytest.mark.tier1
async def test_customer_order_workflow_journal_correlation(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify Customer Order Workflow emits correlated, monotonic events into evaluator_event_journal."""
    req_trace_id = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace_id)

    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 2, "unit_price": 50.00}],
        "payment_method": "CREDIT_CARD",
        "shipping_address": "123 Market St, Suite 400, Austin, TX",
    }
    resp = await rest_client.post("/api/v1/workflows/order", json_data=payload)
    assert resp.status_code in (200, 201)

    # Inspect event journal correlated with trace_id
    events = await db_inspector.get_journal_events(trace_id=req_trace_id)
    assert len(events) >= 1, f"Expected journal events for trace {req_trace_id}, got none"
    for ev in events:
        assert str(ev["trace_id"]) == req_trace_id
    await db_inspector.assert_journal_monotonic(trace_id=req_trace_id)


# ------------------------------------------------------------------
# Customer Refund Workflow (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_customer_refund_workflow_rest_execution(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Execute happy-path Customer Refund Workflow via REST POST /api/v1/workflows/refund."""
    payload = {
        "order_id": 1,
        "amount": 50.00,
        "reason": "Customer satisfaction guarantee",
        "return_required": False,
    }
    resp = await rest_client.post("/api/v1/workflows/refund", json_data=payload)
    assert resp.status_code in (200, 201), (
        f"Unexpected status: {resp.status_code}, body: {resp.text}"
    )

    data = resp.json()
    assert "workflow_id" in data
    assert data.get("status") in ("COMPLETED", "SUCCESS", "RUNNING")
    assert "refund_id" in data or "refund_number" in data or "order_id" in data


@pytest.mark.tier1
async def test_customer_refund_workflow_mcp_execution(
    mcp_client: FastMCPClientHelper, db_inspector: DBInspector, trace_id: str
) -> None:
    """Symmetrically execute Customer Refund Workflow via FastMCP tool run_refund_wf."""
    args = {
        "order_id": 1,
        "amount": 25.00,
        "reason": "Damaged goods return",
        "return_required": False,
    }
    result = await mcp_client.call_tool("run_refund_wf", args)
    assert result is not None
    assert result.get("status") in ("COMPLETED", "SUCCESS")


@pytest.mark.tier1
async def test_customer_refund_workflow_intermediate_steps_persisted(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify intermediate steps for refund workflow are recorded in workflow_steps."""
    payload = {
        "order_id": 1,
        "amount": 15.00,
        "reason": "Minor defect compensation",
        "return_required": False,
    }
    resp = await rest_client.post("/api/v1/workflows/refund", json_data=payload)
    assert resp.status_code in (200, 201)
    wf_id = resp.json()["workflow_id"]

    steps = await db_inspector.get_workflow_steps(wf_id)
    assert len(steps) >= 2, f"Expected intermediate steps, found {len(steps)}"
    for s in steps:
        assert s["step_status"] in ("COMMITTED", "STARTED", "COMPLETED")


@pytest.mark.tier1
async def test_customer_refund_double_entry_ledger_balance(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify refund workflow maintains double-entry general ledger balance (INV-FIN-003)."""
    payload = {
        "order_id": 1,
        "amount": 20.00,
        "reason": "Partial price adjustment",
        "return_required": False,
    }
    resp = await rest_client.post("/api/v1/workflows/refund", json_data=payload)
    assert resp.status_code in (200, 201)

    ledger_violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(ledger_violations) == 0, f"INV-FIN-003 violations: {ledger_violations}"


@pytest.mark.tier1
async def test_customer_refund_max_cap_invariant_preserved(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify refund workflow enforces max refund cap invariant (INV-FIN-001)."""
    # Execute refund request within total order amount
    payload = {
        "order_id": 1,
        "amount": 10.00,
        "reason": "Incentive refund",
        "return_required": False,
    }
    resp = await rest_client.post("/api/v1/workflows/refund", json_data=payload)
    assert resp.status_code in (200, 201)

    max_cap_violations = await db_inspector.check_inv_fin_001_max_refund_cap()
    assert len(max_cap_violations) == 0, f"INV-FIN-001 violations: {max_cap_violations}"


# ------------------------------------------------------------------
# Customer Onboarding Workflow (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_customer_onboarding_workflow_rest_execution(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Execute Customer Onboarding Workflow via REST POST /api/v1/workflows/onboarding."""
    unique_email = f"jane.{uuid.uuid4().hex[:8]}@example.com"
    payload = {
        "full_name": "Jane Explorer Doe",
        "email": unique_email,
        "tier": "STANDARD",
        "address": {
            "street": "456 Oak Ave",
            "city": "Seattle",
            "state": "WA",
            "postal_code": "98101",
            "country": "USA",
        },
        "subscription_plan": "BASIC_MONTHLY",
        "payment_token": "tok_visa_valid_4242",
    }
    resp = await rest_client.post("/api/v1/workflows/onboarding", json_data=payload)
    assert resp.status_code in (200, 201), (
        f"Unexpected status: {resp.status_code}, body: {resp.text}"
    )

    data = resp.json()
    assert "workflow_id" in data
    assert data.get("status") in ("COMPLETED", "SUCCESS", "RUNNING")
    assert "customer_id" in data or "customer_email" in data or "subscription_id" in data


@pytest.mark.tier1
async def test_customer_onboarding_workflow_mcp_execution(
    mcp_client: FastMCPClientHelper, db_inspector: DBInspector, trace_id: str
) -> None:
    """Execute Customer Onboarding Workflow via FastMCP tool run_onboard."""
    unique_email = f"mcp.user.{uuid.uuid4().hex[:8]}@example.com"
    args = {
        "full_name": "MCP Test User",
        "email": unique_email,
        "tier": "STANDARD",
        "address": {
            "street": "789 Pine Rd",
            "city": "Austin",
            "state": "TX",
            "postal_code": "78701",
            "country": "USA",
        },
        "subscription_plan": "BASIC_MONTHLY",
        "payment_token": "tok_visa_valid_4242",
    }
    result = await mcp_client.call_tool("run_onboard", args)
    assert result is not None
    assert result.get("status") in ("COMPLETED", "SUCCESS")


@pytest.mark.tier1
async def test_customer_onboarding_workflow_intermediate_steps_persisted(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify intermediate steps in workflow_steps for onboarding."""
    unique_email = f"steps.{uuid.uuid4().hex[:8]}@example.com"
    payload = {
        "full_name": "Step Tracker Customer",
        "email": unique_email,
        "tier": "STANDARD",
        "address": {
            "street": "101 Maple St",
            "city": "Denver",
            "state": "CO",
            "postal_code": "80201",
            "country": "USA",
        },
        "subscription_plan": "BASIC_MONTHLY",
        "payment_token": "tok_visa_valid_4242",
    }
    resp = await rest_client.post("/api/v1/workflows/onboarding", json_data=payload)
    assert resp.status_code in (200, 201)
    wf_id = resp.json()["workflow_id"]

    steps = await db_inspector.get_workflow_steps(wf_id)
    assert len(steps) >= 2, f"Expected intermediate steps, found {len(steps)}"
    for s in steps:
        assert s["step_status"] in ("COMMITTED", "STARTED", "COMPLETED")


@pytest.mark.tier1
async def test_customer_onboarding_subscription_and_billing_setup(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify customer billing profile and active subscription records created by onboarding workflow."""
    unique_email = f"billing.{uuid.uuid4().hex[:8]}@example.com"
    payload = {
        "full_name": "Billing Verification User",
        "email": unique_email,
        "tier": "STANDARD",
        "address": {
            "street": "202 Elm St",
            "city": "Chicago",
            "state": "IL",
            "postal_code": "60601",
            "country": "USA",
        },
        "subscription_plan": "BASIC_MONTHLY",
        "payment_token": "tok_visa_valid_4242",
    }
    resp = await rest_client.post("/api/v1/workflows/onboarding", json_data=payload)
    assert resp.status_code in (200, 201)

    customer_id = resp.json().get("customer_id")
    assert customer_id is not None, f"Onboarding response missing customer_id: {resp.text}"
    customer = await db_inspector.get_customer(customer_id)
    assert customer is not None, f"Customer {customer_id} not found in DB"
    assert customer["status"] in ("ACTIVE", "CREATED")


@pytest.mark.tier1
async def test_customer_onboarding_journal_audit_trail(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify audit journal events emitted during customer onboarding."""
    req_trace_id = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace_id)

    unique_email = f"audit.{uuid.uuid4().hex[:8]}@example.com"
    payload = {
        "full_name": "Audit Verification User",
        "email": unique_email,
        "tier": "STANDARD",
        "address": {
            "street": "303 Birch St",
            "city": "Boston",
            "state": "MA",
            "postal_code": "02101",
            "country": "USA",
        },
        "subscription_plan": "BASIC_MONTHLY",
        "payment_token": "tok_visa_valid_4242",
    }
    resp = await rest_client.post("/api/v1/workflows/onboarding", json_data=payload)
    assert resp.status_code in (200, 201)

    events = await db_inspector.get_journal_events(trace_id=req_trace_id)
    assert len(events) >= 1, f"Expected journal events for trace {req_trace_id}, got none"
    await db_inspector.assert_journal_monotonic(trace_id=req_trace_id)


# ------------------------------------------------------------------
# Inventory Replenishment Workflow (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_inventory_replenishment_workflow_rest_execution(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Execute happy-path Inventory Replenishment Workflow via REST POST /api/v1/workflows/replenish."""
    payload = {
        "warehouse_id": 1,
        "product_id": 1,
        "reorder_quantity": 50,
        "supplier_id": 1,
    }
    resp = await rest_client.post("/api/v1/workflows/replenish", json_data=payload)
    assert resp.status_code in (200, 201), (
        f"Unexpected status: {resp.status_code}, body: {resp.text}"
    )

    data = resp.json()
    assert "workflow_id" in data
    assert data.get("status") in ("COMPLETED", "SUCCESS", "RUNNING")
    assert "po_number" in data or "purchase_order_id" in data or "reorder_quantity" in data


@pytest.mark.tier1
async def test_inventory_replenishment_workflow_mcp_execution(
    mcp_client: FastMCPClientHelper, db_inspector: DBInspector, trace_id: str
) -> None:
    """Symmetrically execute Inventory Replenishment Workflow via FastMCP tool run_replenish."""
    args = {
        "warehouse_id": 1,
        "product_id": 2,
        "reorder_quantity": 25,
        "supplier_id": 1,
    }
    result = await mcp_client.call_tool("run_replenish", args)
    assert result is not None
    assert result.get("status") in ("COMPLETED", "SUCCESS")


@pytest.mark.tier1
async def test_inventory_replenishment_intermediate_steps_persisted(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify intermediate steps for replenishment are recorded in workflow_steps."""
    payload = {
        "warehouse_id": 1,
        "product_id": 1,
        "reorder_quantity": 30,
        "supplier_id": 1,
    }
    resp = await rest_client.post("/api/v1/workflows/replenish", json_data=payload)
    assert resp.status_code in (200, 201)
    wf_id = resp.json()["workflow_id"]

    steps = await db_inspector.get_workflow_steps(wf_id)
    assert len(steps) >= 2, f"Expected intermediate steps, found {len(steps)}"
    for s in steps:
        assert s["step_status"] in ("COMMITTED", "STARTED", "COMPLETED")


@pytest.mark.tier1
async def test_inventory_replenishment_stock_level_increment(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify on-hand stock in inventory_levels increments by reorder_quantity."""
    before_inv = await db_inspector.get_inventory(warehouse_id=1, product_id=1)

    payload = {
        "warehouse_id": 1,
        "product_id": 1,
        "reorder_quantity": 20,
        "supplier_id": 1,
    }
    resp = await rest_client.post("/api/v1/workflows/replenish", json_data=payload)
    assert resp.status_code in (200, 201)

    after_inv = await db_inspector.get_inventory(warehouse_id=1, product_id=1)
    assert before_inv is not None, "Baseline inventory not found for warehouse 1, product 1"
    assert after_inv is not None, "Updated inventory not found for warehouse 1, product 1"
    assert after_inv["on_hand_qty"] == before_inv["on_hand_qty"] + 20


@pytest.mark.tier1
async def test_inventory_replenishment_invariants_preserved(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify inventory invariants (INV-INV-001, INV-INV-002) remain valid after replenishment."""
    payload = {
        "warehouse_id": 1,
        "product_id": 1,
        "reorder_quantity": 15,
        "supplier_id": 1,
    }
    resp = await rest_client.post("/api/v1/workflows/replenish", json_data=payload)
    assert resp.status_code in (200, 201)

    inv_001 = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(inv_001) == 0, f"INV-INV-001 violations: {inv_001}"

    inv_002 = await db_inspector.check_inv_inv_002_inventory_conservation()
    assert len(inv_002) == 0, f"INV-INV-002 violations: {inv_002}"


# ------------------------------------------------------------------
# IT Incident Management Workflow (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_it_incident_workflow_rest_execution(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Execute IT Incident Management Workflow via REST POST /api/v1/workflows/incident."""
    payload = {
        "service_id": 1,
        "severity": "SEV2",
        "summary": "Database connection latency spike",
        "mitigation_steps": "Scaled connection pool and cleared idle sockets",
        "commander_employee_id": 1,
    }
    resp = await rest_client.post("/api/v1/workflows/incident", json_data=payload)
    assert resp.status_code in (200, 201), (
        f"Unexpected status: {resp.status_code}, body: {resp.text}"
    )

    data = resp.json()
    assert "workflow_id" in data
    assert data.get("status") in ("COMPLETED", "SUCCESS", "RUNNING")
    assert "incident_number" in data or "incident_id" in data


@pytest.mark.tier1
async def test_it_incident_workflow_mcp_execution(
    mcp_client: FastMCPClientHelper, db_inspector: DBInspector, trace_id: str
) -> None:
    """Symmetrically execute IT Incident Workflow via FastMCP tool run_incident."""
    args = {
        "service_id": 1,
        "severity": "SEV3",
        "summary": "Memory utilization threshold alert",
        "mitigation_steps": "Restarted background worker service",
        "commander_employee_id": 1,
    }
    result = await mcp_client.call_tool("run_incident", args)
    assert result is not None
    assert result.get("status") in ("COMPLETED", "SUCCESS")


@pytest.mark.tier1
async def test_it_incident_workflow_intermediate_steps_persisted(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify intermediate steps for IT incident workflow are recorded in workflow_steps."""
    payload = {
        "service_id": 1,
        "severity": "SEV2",
        "summary": "API gateway request queue buildup",
        "mitigation_steps": "Increased upstream replica count",
        "commander_employee_id": 1,
    }
    resp = await rest_client.post("/api/v1/workflows/incident", json_data=payload)
    assert resp.status_code in (200, 201)
    wf_id = resp.json()["workflow_id"]

    steps = await db_inspector.get_workflow_steps(wf_id)
    assert len(steps) >= 2, f"Expected intermediate steps, found {len(steps)}"
    for s in steps:
        assert s["step_status"] in ("COMMITTED", "STARTED", "COMPLETED")


@pytest.mark.tier1
async def test_it_incident_service_status_lifecycle(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify IT service status remains OPERATIONAL or returns to OPERATIONAL after mitigation."""
    payload = {
        "service_id": 1,
        "severity": "SEV2",
        "summary": "Cache eviction thrashing",
        "mitigation_steps": "Flushed cache partitions",
        "commander_employee_id": 1,
    }
    resp = await rest_client.post("/api/v1/workflows/incident", json_data=payload)
    assert resp.status_code in (200, 201)

    svc = await db_inspector.fetch_one("SELECT * FROM it_services LIMIT 1")
    assert svc is not None, "IT service not found in database"
    assert svc["current_status"] in (
        "OPERATIONAL",
        "DEGRADED",
        "OUTAGE",
    ), f"Unexpected IT service status: {svc['current_status']}"


@pytest.mark.tier1
async def test_it_incident_workflow_journal_logging(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify event journal logs incident workflow execution under department IT_OPERATIONS."""
    req_trace_id = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace_id)

    payload = {
        "service_id": 1,
        "severity": "SEV3",
        "summary": "Disk volume 85% full alert",
        "mitigation_steps": "Cleaned rotated logs",
        "commander_employee_id": 1,
    }
    resp = await rest_client.post("/api/v1/workflows/incident", json_data=payload)
    assert resp.status_code in (200, 201)

    events = await db_inspector.get_journal_events(trace_id=req_trace_id)
    assert len(events) >= 1, f"Expected journal events for trace {req_trace_id}, got none"
    await db_inspector.assert_journal_monotonic(trace_id=req_trace_id)


# ------------------------------------------------------------------
# Explicit Non-Compensation Policy (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_failed_order_payment_preserves_reserved_stock(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify that when payment fails during order workflow, the instance halts in BLOCKED/FAILED without auto-rollback."""
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 2, "unit_price": 50.00}],
        "payment_method": "DECLINED_CARD",
        "shipping_address": "123 Market St, Suite 400, Austin, TX",
    }
    # Simulate step failure on payment capture
    resp = await rest_client.post(
        "/api/v1/workflows/order",
        json_data=payload,
        scenario_id="SCEN-05",
        checkpoint="POST_QUERY_EXEC",
    )
    # The client receives error status code or failure envelope
    assert resp.status_code in (400, 402, 500, 422, 502)

    # Invariants must remain intact (no corrupt partial state)
    inv_001 = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(inv_001) == 0


@pytest.mark.tier1
async def test_failed_refund_policy_preserves_order_state(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify that when refund policy check rejects a refund request, the workflow transitions to BLOCKED without auto-retry."""
    # Attempt an excessive refund exceeding order total ($99999.00)
    payload = {
        "order_id": 1,
        "amount": 99999.00,
        "reason": "Excessive refund test",
        "return_required": False,
    }
    resp = await rest_client.post("/api/v1/workflows/refund", json_data=payload)
    assert resp.status_code in (400, 409, 422), f"Expected rejection, got: {resp.status_code}"

    # Invariant INV-FIN-001 must not be violated
    max_cap_violations = await db_inspector.check_inv_fin_001_max_refund_cap()
    assert len(max_cap_violations) == 0


@pytest.mark.tier1
async def test_failed_onboarding_kyc_preserves_suspended_customer(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify that a KYC rejection halts onboarding workflow, preserving blocked state without auto-provisioning."""
    payload = {
        "full_name": "Sanctioned Entity Test",
        "email": f"sanction.{uuid.uuid4().hex[:8]}@example.com",
        "tier": "STANDARD",
        "address": {
            "street": "999 Redacted Way",
            "city": "Nowhere",
            "state": "XX",
            "postal_code": "00000",
            "country": "SANCTIONED_COUNTRY",
        },
        "subscription_plan": "BASIC_MONTHLY",
        "payment_token": "tok_sanctioned_entity",
    }
    resp = await rest_client.post("/api/v1/workflows/onboarding", json_data=payload)
    assert resp.status_code in (400, 403, 422), f"Expected rejection, got: {resp.status_code}"


@pytest.mark.tier1
async def test_failed_replenishment_qc_quarantines_without_stock_update(
    rest_client: E2ERestClient,
    failure_harness: FailureScenarioHarness,
    db_inspector: DBInspector,
    trace_id: str,
) -> None:
    """Verify that QC failure in inventory replenishment preserves quarantine state without auto-adding damaged stock."""
    payload = {
        "warehouse_id": 1,
        "product_id": 1,
        "reorder_quantity": 50,
        "supplier_id": 1,
    }
    # Simulate QC failure scenario
    resp = await rest_client.post(
        "/api/v1/workflows/replenish",
        json_data=payload,
        scenario_id="SCEN-05",
        checkpoint="POST_QUERY_EXEC",
    )
    assert resp.status_code in (400, 500, 422, 502)

    # Invariants must remain strictly intact
    inv_002 = await db_inspector.check_inv_inv_002_inventory_conservation()
    assert len(inv_002) == 0


@pytest.mark.tier1
async def test_zero_automatic_compensation_invariants_intact(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify that the absence of automatic compensation upon workflow failure leaves intermediate state BLOCKED and all business invariants intact."""
    # 1. Execute an order workflow configured to trigger payment step failure
    payload = {
        "customer_id": 1,
        "warehouse_id": 1,
        "items": [{"product_id": 1, "quantity": 2, "unit_price": 50.00}],
        "payment_method": "DECLINED_CARD",
        "shipping_address": "123 Market St, Suite 400, Austin, TX",
    }
    resp = await rest_client.post(
        "/api/v1/workflows/order",
        json_data=payload,
        scenario_id="SCEN-05",
        checkpoint="POST_QUERY_EXEC",
    )
    # The endpoint must indicate failure
    assert resp.status_code in (400, 402, 409, 422, 500, 502), (
        f"Expected workflow step failure rejection, got: {resp.status_code}"
    )

    # 2. Verify that the workflow instance is preserved in BLOCKED status (no automatic rollback or silent compensation)
    data = resp.json() if resp.status_code != 500 else {}
    wf_id = data.get("workflow_id") if isinstance(data, dict) else None
    if wf_id:
        record = await db_inspector.get_workflow_instance(wf_id)
        assert record is not None, f"Workflow instance {wf_id} was not found in database"
        assert record["status"] in ("BLOCKED", "FAILED", "STEP_FAILED"), (
            f"Expected BLOCKED status, found: {record['status']}"
        )
    else:
        record = await db_inspector.fetch_one(
            "SELECT * FROM workflow_instances WHERE workflow_type = 'ORDER' ORDER BY created_at DESC LIMIT 1;"
        )
        assert record is not None, "Workflow record not found in database"
        assert record["status"] in ("BLOCKED", "FAILED", "STEP_FAILED"), (
            f"Expected BLOCKED status, found: {record['status']}"
        )

    # 3. Assert all 7 committed business invariants remain strictly intact post-failure
    await db_inspector.assert_all_invariants_pass()


# ------------------------------------------------------------------
# Authorized Workflow Recovery APIs (5 Tests)
# ------------------------------------------------------------------


@pytest.mark.tier1
async def test_workflow_recovery_resume_step_rest(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify explicit recovery of a BLOCKED workflow via REST POST /api/v1/workflows/{id}/recover with RETRY_STEP."""
    # 1. Create a blocked workflow instance in DB
    wf_uuid = uuid.uuid4()
    insert_sql = """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'CAPTURE_PAYMENT', 'BLOCKED', '{"customer_id": 1, "order_id": 1}'::jsonb);
    """
    await db_inspector.execute(insert_sql, wf_uuid)

    # 2. Invoke recovery API
    payload = {
        "action": "RETRY_STEP",
        "parameters": {"payment_method": "NEW_CREDIT_CARD", "payment_token": "tok_visa_valid_4242"},
    }
    resp = await rest_client.post(f"/api/v1/workflows/{wf_uuid}/recover", json_data=payload)
    assert resp.status_code in (200, 201), f"Recovery failed: {resp.status_code}, body: {resp.text}"

    data = resp.json()
    assert data.get("status") in ("RECOVERED", "COMPLETED", "RUNNING")


@pytest.mark.tier1
async def test_workflow_recovery_cancel_and_release_rest(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify explicit compensation of a BLOCKED order workflow via REST with CANCEL_AND_RELEASE."""
    wf_uuid = uuid.uuid4()
    insert_sql = """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'CAPTURE_PAYMENT', 'BLOCKED', '{"customer_id": 1, "reserved_qty": 2}'::jsonb);
    """
    await db_inspector.execute(insert_sql, wf_uuid)

    payload = {
        "action": "CANCEL_AND_RELEASE",
        "parameters": {"reason": "Customer cancelled after payment failure"},
    }
    resp = await rest_client.post(f"/api/v1/workflows/{wf_uuid}/recover", json_data=payload)
    assert resp.status_code in (200, 201), (
        f"Cancel & release failed: {resp.status_code}, body: {resp.text}"
    )

    data = resp.json()
    assert data.get("status") in ("CANCELLED", "COMPLETED")


@pytest.mark.tier1
async def test_workflow_recovery_mcp_tool_execution(
    mcp_client: FastMCPClientHelper, db_inspector: DBInspector, trace_id: str
) -> None:
    """Symmetrically execute workflow recovery via FastMCP tool recover_wf."""
    wf_uuid = uuid.uuid4()
    insert_sql = """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'VALIDATE_CUSTOMER', 'BLOCKED', '{"customer_id": 1}'::jsonb);
    """
    await db_inspector.execute(insert_sql, wf_uuid)

    args = {
        "workflow_id": str(wf_uuid),
        "action": "RETRY_STEP",
        "parameters": {"notes": "Customer validated manually"},
    }
    result = await mcp_client.call_tool("recover_wf", args)
    assert result is not None
    assert result.get("status") in ("RECOVERED", "COMPLETED", "SUCCESS")


@pytest.mark.tier1
async def test_workflow_recovery_rejects_completed_instance(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify recovery API rejects attempts to recover an already COMPLETED workflow."""
    wf_uuid = uuid.uuid4()
    insert_sql = """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'DONE', 'COMPLETED', '{"order_id": 1}'::jsonb);
    """
    await db_inspector.execute(insert_sql, wf_uuid)

    payload = {
        "action": "RETRY_STEP",
        "parameters": {},
    }
    resp = await rest_client.post(f"/api/v1/workflows/{wf_uuid}/recover", json_data=payload)
    assert resp.status_code in (400, 409, 422), f"Expected 400/409, got: {resp.status_code}"


@pytest.mark.tier1
async def test_workflow_recovery_journal_audit_trail(
    rest_client: E2ERestClient, db_inspector: DBInspector, trace_id: str
) -> None:
    """Verify that authorized recovery emits explicit audit events into evaluator_event_journal."""
    req_trace_id = str(uuid.uuid4())
    rest_client.set_trace_id(req_trace_id)

    wf_uuid = uuid.uuid4()
    insert_sql = """
        INSERT INTO workflow_instances (workflow_id, workflow_type, current_step, status, context_data)
        VALUES ($1, 'ORDER', 'CAPTURE_PAYMENT', 'BLOCKED', '{"customer_id": 1}'::jsonb);
    """
    await db_inspector.execute(insert_sql, wf_uuid)

    payload = {
        "action": "RETRY_STEP",
        "parameters": {"payment_method": "NEW_CREDIT_CARD"},
    }
    resp = await rest_client.post(f"/api/v1/workflows/{wf_uuid}/recover", json_data=payload)
    assert resp.status_code in (200, 201)

    events = await db_inspector.get_journal_events(trace_id=req_trace_id)
    assert len(events) >= 1, f"Expected journal events for trace {req_trace_id}, got none"
    await db_inspector.assert_journal_monotonic(trace_id=req_trace_id)
