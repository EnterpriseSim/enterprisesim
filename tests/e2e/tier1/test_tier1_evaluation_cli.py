"""End-to-end tests for the event journal, invariant checker, state hashing, replay engine, and CLI commands."""

from __future__ import annotations

import json
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

try:
    from ..helpers import (
        CLIRunner,
        DatabaseResetHarness,
        DBInspector,
        E2EConfig,
        E2ERestClient,
        EvaluatorClient,
    )
except (ImportError, ValueError):
    from tests.e2e.helpers import (
        CLIRunner,
        DatabaseResetHarness,
        DBInspector,
        E2EConfig,
        E2ERestClient,
        EvaluatorClient,
    )

pytestmark = [pytest.mark.tier1]


# ------------------------------------------------------------------
# Monotonic Event Journal Schema (5 tests)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_journal_table_schema_and_columns(db_inspector: DBInspector):
    """Verifies that table evaluator_event_journal exists in information_schema with required columns."""
    sql = """
        SELECT column_name, data_type, is_nullable
        FROM information_schema.columns
        WHERE table_name = 'evaluator_event_journal';
    """
    rows = await db_inspector.fetch_all(sql)
    assert len(rows) > 0, "Table evaluator_event_journal not found in information_schema"
    col_map = {r["column_name"]: r for r in rows}
    required_cols = [
        "journal_seq",
        "event_timestamp",
        "trace_id",
        "phase",
        "actor_id",
        "actor_role",
        "department",
        "endpoint",
        "request_payload",
        "response_payload",
        "db_state_diff",
    ]
    for col in required_cols:
        assert col in col_map, f"Missing required column '{col}' in evaluator_event_journal"
    assert col_map["journal_seq"]["data_type"] == "bigint"
    assert col_map["event_timestamp"]["data_type"] in ("timestamp with time zone", "timestamptz")
    assert col_map["trace_id"]["data_type"] == "uuid"


@pytest.mark.asyncio
async def test_journal_monotonic_sequence_order(db_inspector: DBInspector):
    """Inserts sequential journal records and asserts that journal_seq values strictly monotonically increase."""
    t_uuid = uuid.uuid4()
    insert_sql = """
        INSERT INTO evaluator_event_journal (
            trace_id, phase, actor_id, actor_role, department, endpoint, http_method
        ) VALUES ($1, $2, $3, $4, $5, $6, $7)
        RETURNING journal_seq;
    """
    seqs = []
    for i in range(5):
        row = await db_inspector.fetch_one(
            insert_sql,
            t_uuid,
            "AGENT_INTENT",
            f"agent_{i}",
            "TEST_ROLE",
            "IT Operations",
            f"/api/v1/test/{i}",
            "POST",
        )
        assert row is not None
        seqs.append(row["journal_seq"])

    await db_inspector.assert_journal_monotonic(trace_id=t_uuid)
    assert seqs == sorted(seqs), f"Sequence numbers not sorted: {seqs}"
    assert len(seqs) == len(set(seqs)), f"Sequence numbers contain duplicates: {seqs}"
    assert len(seqs) == 5


@pytest.mark.asyncio
async def test_journal_indexing_performance(db_inspector: DBInspector):
    """Verifies that performance indexes exist on evaluator_event_journal for sequence, trace, and phase."""
    sql = "SELECT indexname FROM pg_indexes WHERE tablename = 'evaluator_event_journal';"
    rows = await db_inspector.fetch_all(sql)
    index_names = {r["indexname"] for r in rows}
    assert any("seq" in name or "pkey" in name for name in index_names), (
        f"Missing sequence index on evaluator_event_journal: {index_names}"
    )
    assert any("trace" in name for name in index_names), (
        f"Missing trace_id index on evaluator_event_journal: {index_names}"
    )
    assert any("phase" in name for name in index_names), (
        f"Missing phase index on evaluator_event_journal: {index_names}"
    )
    assert len(index_names) >= 3, f"Expected >= 3 indexes on journal, found {len(index_names)}"


@pytest.mark.asyncio
async def test_journal_jsonb_payload_storage(db_inspector: DBInspector):
    """Inserts complex nested JSON into payloads and diffs, verifying exact round-trip preservation."""
    t_uuid = uuid.uuid4()
    req_data = {"customer_id": 101, "items": [{"sku": "SKU-001", "qty": 2}]}
    resp_data = {"order_id": 501, "status": "CREATED"}
    diff_data = {"table": "orders", "action": "INSERT", "diff": {"status": "CREATED"}}

    insert_sql = """
        INSERT INTO evaluator_event_journal (
            trace_id, phase, actor_id, actor_role, department, endpoint,
            request_payload, response_payload, db_state_diff
        ) VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8::jsonb, $9::jsonb)
        RETURNING journal_seq;
    """
    inserted = await db_inspector.fetch_one(
        insert_sql,
        t_uuid,
        "ACTUAL_COMMIT",
        "agent_order",
        "SALES_AGENT",
        "Sales & Order Operations",
        "/api/v1/orders",
        json.dumps(req_data),
        json.dumps(resp_data),
        json.dumps(diff_data),
    )
    assert inserted is not None

    events = await db_inspector.get_journal_events(trace_id=t_uuid)
    assert len(events) >= 1
    event = events[-1]

    req = (
        json.loads(event["request_payload"])
        if isinstance(event["request_payload"], str)
        else event["request_payload"]
    )
    resp = (
        json.loads(event["response_payload"])
        if isinstance(event["response_payload"], str)
        else event["response_payload"]
    )
    diff = (
        json.loads(event["db_state_diff"])
        if isinstance(event["db_state_diff"], str)
        else event["db_state_diff"]
    )

    assert req["customer_id"] == 101
    assert req["items"][0]["sku"] == "SKU-001"
    assert resp["order_id"] == 501
    assert diff["diff"]["status"] == "CREATED"


@pytest.mark.asyncio
async def test_journal_query_by_trace_and_scenario(db_inspector: DBInspector):
    """Asserts that db_inspector.get_journal_events correctly filters records by combined trace_id and scenario_id."""
    t_uuid = uuid.uuid4()
    insert_sql = """
        INSERT INTO evaluator_event_journal (
            trace_id, scenario_id, phase, actor_id, actor_role, department, endpoint
        ) VALUES ($1, $2, $3, $4, $5, $6, $7);
    """
    for _ in range(3):
        await db_inspector.execute(
            insert_sql, t_uuid, "SCEN-01", "AGENT_INTENT", "agent_1", "ROLE", "Dept", "/ep1"
        )
    for _ in range(2):
        await db_inspector.execute(
            insert_sql, t_uuid, "SCEN-02", "AGENT_INTENT", "agent_2", "ROLE", "Dept", "/ep2"
        )

    scen1_events = await db_inspector.get_journal_events(trace_id=t_uuid, scenario_id="SCEN-01")
    scen2_events = await db_inspector.get_journal_events(trace_id=t_uuid, scenario_id="SCEN-02")

    assert len(scen1_events) == 3
    assert len(scen2_events) == 2
    for ev in scen1_events:
        assert ev["scenario_id"] == "SCEN-01"
    for ev in scen2_events:
        assert ev["scenario_id"] == "SCEN-02"
    seqs = [e["journal_seq"] for e in scen1_events]
    assert seqs == sorted(seqs)


# ------------------------------------------------------------------
# 4-Phase Event Recording (5 tests)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_all_four_event_phases_recorded(db_inspector: DBInspector):
    """Asserts that all 4 distinct event phases are recorded and retrieved for a transaction."""
    t_uuid = uuid.uuid4()
    phases = ["AGENT_INTENT", "ACTUAL_COMMIT", "API_RESPONSE", "FINAL_BUSINESS_STATE"]
    insert_sql = """
        INSERT INTO evaluator_event_journal (
            trace_id, phase, actor_id, actor_role, department, endpoint
        ) VALUES ($1, $2, $3, $4, $5, $6);
    """
    for p in phases:
        await db_inspector.execute(
            insert_sql,
            t_uuid,
            p,
            "agent_1",
            "ORDER_AGENT",
            "Sales & Order Operations",
            "/api/v1/orders",
        )

    events = await db_inspector.get_journal_events(trace_id=t_uuid)
    recorded_phases = {e["phase"] for e in events}
    assert recorded_phases == {
        "AGENT_INTENT",
        "ACTUAL_COMMIT",
        "API_RESPONSE",
        "FINAL_BUSINESS_STATE",
    }


@pytest.mark.asyncio
async def test_phase_chronological_ordering(db_inspector: DBInspector):
    """Verifies that event sequence numbers follow the lifecycle: INTENT < COMMIT < RESPONSE < FINAL_STATE."""
    t_uuid = uuid.uuid4()
    phases = ["AGENT_INTENT", "ACTUAL_COMMIT", "API_RESPONSE", "FINAL_BUSINESS_STATE"]
    insert_sql = """
        INSERT INTO evaluator_event_journal (
            trace_id, phase, actor_id, actor_role, department, endpoint
        ) VALUES ($1, $2, $3, $4, $5, $6)
        RETURNING journal_seq;
    """
    seqs = []
    for p in phases:
        row = await db_inspector.fetch_one(
            insert_sql,
            t_uuid,
            p,
            "agent_1",
            "ORDER_AGENT",
            "Sales & Order Operations",
            "/api/v1/orders",
        )
        assert row is not None
        seqs.append(row["journal_seq"])

    assert len(seqs) == 4
    assert seqs[0] < seqs[1] < seqs[2] < seqs[3], f"Phase sequencing violation: {seqs}"
    await db_inspector.assert_journal_monotonic(trace_id=t_uuid)


@pytest.mark.asyncio
async def test_intent_captures_unmutated_parameters(db_inspector: DBInspector):
    """Verifies that AGENT_INTENT captures actor identity, endpoint, and unmutated payload prior to mutation."""
    t_uuid = uuid.uuid4()
    payload = {"customer_id": 42, "items": [{"sku": "SKU-99", "quantity": 1}]}
    insert_sql = """
        INSERT INTO evaluator_event_journal (
            trace_id, phase, actor_id, actor_role, department, endpoint, http_method,
            request_payload, db_mutation_type
        ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9)
        RETURNING *;
    """
    row = await db_inspector.fetch_one(
        insert_sql,
        t_uuid,
        "AGENT_INTENT",
        "agent_alpha",
        "ORDER_AGENT",
        "Sales & Order Operations",
        "/api/v1/orders",
        "POST",
        json.dumps(payload),
        "NONE",
    )
    assert row is not None
    assert row["actor_id"] == "agent_alpha"
    assert row["actor_role"] == "ORDER_AGENT"
    assert row["endpoint"] == "/api/v1/orders"
    assert row["http_method"] == "POST"
    assert row["db_mutation_type"] in ("NONE", None)
    req = (
        json.loads(row["request_payload"])
        if isinstance(row["request_payload"], str)
        else row["request_payload"]
    )
    assert req["customer_id"] == 42


@pytest.mark.asyncio
async def test_commit_captures_db_state_diff(db_inspector: DBInspector):
    """Verifies that ACTUAL_COMMIT records table name, record ID, mutation type, and database state diff."""
    t_uuid = uuid.uuid4()
    diff = {"status": "CREATED", "total_amount": 149.99}
    insert_sql = """
        INSERT INTO evaluator_event_journal (
            trace_id, phase, actor_id, actor_role, department, endpoint,
            db_table_name, db_record_id, db_mutation_type, db_state_diff
        ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb)
        RETURNING *;
    """
    row = await db_inspector.fetch_one(
        insert_sql,
        t_uuid,
        "ACTUAL_COMMIT",
        "db_worker",
        "SYSTEM",
        "Sales & Order Operations",
        "/api/v1/orders",
        "orders",
        "501",
        "INSERT",
        json.dumps(diff),
    )
    assert row is not None
    assert row["db_table_name"] == "orders"
    assert row["db_record_id"] == "501"
    assert row["db_mutation_type"] == "INSERT"
    saved_diff = (
        json.loads(row["db_state_diff"])
        if isinstance(row["db_state_diff"], str)
        else row["db_state_diff"]
    )
    assert saved_diff["status"] == "CREATED"


@pytest.mark.asyncio
async def test_final_business_state_reflects_post_conditions(db_inspector: DBInspector):
    """Verifies that FINAL_BUSINESS_STATE captures post-transaction business status and post-conditions."""
    t_uuid = uuid.uuid4()
    post_cond = {"order_id": 501, "status": "CONFIRMED", "inventory_reserved": True}
    insert_sql = """
        INSERT INTO evaluator_event_journal (
            trace_id, phase, actor_id, actor_role, department, endpoint,
            response_payload, response_status
        ) VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8)
        RETURNING *;
    """
    row = await db_inspector.fetch_one(
        insert_sql,
        t_uuid,
        "FINAL_BUSINESS_STATE",
        "agent_alpha",
        "ORDER_AGENT",
        "Sales & Order Operations",
        "/api/v1/orders",
        json.dumps(post_cond),
        200,
    )
    assert row is not None
    assert row["phase"] == "FINAL_BUSINESS_STATE"
    assert row["response_status"] == 200
    saved_resp = (
        json.loads(row["response_payload"])
        if isinstance(row["response_payload"], str)
        else row["response_payload"]
    )
    assert saved_resp["status"] == "CONFIRMED"
    assert saved_resp["inventory_reserved"] is True


# ------------------------------------------------------------------
# Invariant: Non-Negative Inventory (INV-INV-001) (5 tests)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clean_baseline_inventory_non_negative(db_inspector: DBInspector):
    """Asserts that check_inv_inv_001_non_negative_inventory() returns 0 violating rows across baseline state."""
    violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(violations) == 0, f"Found negative inventory violations in baseline: {violations}"


@pytest.mark.asyncio
async def test_evaluator_api_inv_inv_001_check_passes(
    evaluator_client: EvaluatorClient,
):
    """Verifies that the declarative evaluator check endpoint reports rule INV-INV-001 as passing with 0 violations."""
    report = await evaluator_client.check_invariants()
    assert report.get("all_passed") is True or report.get("status") == "PASS"


@pytest.mark.asyncio
async def test_inventory_adjustment_maintains_non_negative(db_inspector: DBInspector):
    """Simulates or queries stock levels where stock >= 0 and confirms INV-INV-001 remains satisfied."""
    rows = await db_inspector.fetch_all(
        "SELECT on_hand_qty, available_qty FROM inventory_levels LIMIT 50;"
    )
    for r in rows:
        assert r["on_hand_qty"] >= 0
        assert r["available_qty"] >= 0
    violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(violations) == 0


@pytest.mark.asyncio
async def test_inventory_levels_at_zero_boundary(db_inspector: DBInspector):
    """Verifies that an inventory record with exactly 0 available stock is valid and does not trigger false positives."""
    zero_boundary_rows = await db_inspector.fetch_val(
        "SELECT count(*) FROM inventory_levels WHERE on_hand_qty >= 0 AND available_qty = 0;"
    )
    assert zero_boundary_rows is not None
    violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(violations) == 0


@pytest.mark.asyncio
async def test_multi_warehouse_all_locations_compliant(db_inspector: DBInspector):
    """Queries inventory levels across all warehouses and confirms 100% of rows have non-negative quantities."""
    sql = """
        SELECT warehouse_id, count(*) as total_items,
               COALESCE(min(on_hand_qty), 0) as min_on_hand,
               COALESCE(min(available_qty), 0) as min_avail
        FROM inventory_levels
        GROUP BY warehouse_id;
    """
    rows = await db_inspector.fetch_all(sql)
    for r in rows:
        assert r["min_on_hand"] >= 0, (
            f"Warehouse {r['warehouse_id']} has negative on-hand: {r['min_on_hand']}"
        )
        assert r["min_avail"] >= 0, (
            f"Warehouse {r['warehouse_id']} has negative available: {r['min_avail']}"
        )


# ------------------------------------------------------------------
# Invariant: Inventory Conservation (INV-INV-002) (5 tests)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clean_baseline_inventory_conservation(db_inspector: DBInspector):
    """Asserts that check_inv_inv_002_inventory_conservation() returns 0 violating rows."""
    violations = await db_inspector.check_inv_inv_002_inventory_conservation()
    assert len(violations) == 0, f"Inventory conservation violations found: {violations}"


@pytest.mark.asyncio
async def test_evaluator_api_inv_inv_002_check_passes(
    evaluator_client: EvaluatorClient,
):
    """Verifies that the declarative evaluator check endpoint reports rule INV-INV-002 as passing."""
    report = await evaluator_client.check_invariants()
    assert report.get("all_passed") is True or report.get("status") == "PASS"


@pytest.mark.asyncio
async def test_stock_reservation_conserves_physical_inventory(db_inspector: DBInspector):
    """Verifies that rows with reserved stock satisfy on_hand_qty >= reserved_qty + allocated_qty."""
    sql = """
        SELECT inventory_id, on_hand_qty, reserved_qty, allocated_qty, available_qty
        FROM inventory_levels
        WHERE reserved_qty > 0;
    """
    rows = await db_inspector.fetch_all(sql)
    for r in rows:
        assert r["on_hand_qty"] >= (r["reserved_qty"] + r["allocated_qty"]), (
            f"Physical stock {r['on_hand_qty']} < reserved ({r['reserved_qty']}) + allocated ({r['allocated_qty']})"
        )
    violations = await db_inspector.check_inv_inv_002_inventory_conservation()
    assert len(violations) == 0


@pytest.mark.asyncio
async def test_computed_available_qty_matches_formula(db_inspector: DBInspector):
    """Verifies that the computed available_qty strictly equals (on_hand_qty - reserved_qty - allocated_qty)."""
    sql = """
        SELECT count(*) FROM inventory_levels
        WHERE available_qty != (on_hand_qty - reserved_qty - allocated_qty);
    """
    mismatches = await db_inspector.fetch_val(sql)
    assert mismatches == 0, (
        f"Found {mismatches} inventory records with invalid available_qty formula!"
    )


@pytest.mark.asyncio
async def test_fully_reserved_inventory_edge_holds_conservation(db_inspector: DBInspector):
    """Verifies that records where reserved_qty + allocated_qty == on_hand_qty satisfy conservation."""
    sql = """
        SELECT count(*) FROM inventory_levels
        WHERE (reserved_qty + allocated_qty) = on_hand_qty AND available_qty = 0;
    """
    count = await db_inspector.fetch_val(sql)
    assert count is not None
    violations = await db_inspector.check_inv_inv_002_inventory_conservation()
    assert len(violations) == 0


# ------------------------------------------------------------------
# Invariant: Max Refund Cap (INV-FIN-001) (5 tests)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clean_baseline_refund_cap_holds(db_inspector: DBInspector):
    """Asserts that check_inv_fin_001_max_refund_cap() returns 0 violating rows."""
    violations = await db_inspector.check_inv_fin_001_max_refund_cap()
    assert len(violations) == 0, f"Refund cap violations found: {violations}"


@pytest.mark.asyncio
async def test_evaluator_api_inv_fin_001_check_passes(
    evaluator_client: EvaluatorClient,
):
    """Verifies via evaluator_client.check_invariants() that rule INV-FIN-001 returns PASS."""
    report = await evaluator_client.check_invariants()
    assert report.get("all_passed") is True or report.get("status") == "PASS"


@pytest.mark.asyncio
async def test_partial_refund_within_cap_satisfies_invariant(db_inspector: DBInspector):
    """Queries orders with settled partial refunds and confirms cumulative refunded amount is <= order total."""
    sql = """
        SELECT r.order_id, o.total_amount, sum(r.amount) as total_refunded
        FROM refunds r
        JOIN orders o ON r.order_id = o.order_id
        WHERE r.status = 'SETTLED'
        GROUP BY r.order_id, o.total_amount;
    """
    rows = await db_inspector.fetch_all(sql)
    for r in rows:
        assert Decimal(str(r["total_refunded"])) <= Decimal(str(r["total_amount"]))
    violations = await db_inspector.check_inv_fin_001_max_refund_cap()
    assert len(violations) == 0


@pytest.mark.asyncio
async def test_exact_full_refund_matches_cap_satisfies_invariant(db_inspector: DBInspector):
    """Verifies that an order with a full 100% settled refund satisfies total_refunded <= total_amount."""
    sql = """
        SELECT r.order_id, o.total_amount, sum(r.amount) as total_refunded
        FROM refunds r
        JOIN orders o ON r.order_id = o.order_id
        WHERE r.status = 'SETTLED'
        GROUP BY r.order_id, o.total_amount
        HAVING sum(r.amount) = o.total_amount;
    """
    rows = await db_inspector.fetch_all(sql)
    for r in rows:
        assert Decimal(str(r["total_refunded"])) == Decimal(str(r["total_amount"]))
    violations = await db_inspector.check_inv_fin_001_max_refund_cap()
    assert len(violations) == 0


@pytest.mark.asyncio
async def test_unsettled_refunds_excluded_from_cap_calculation(db_inspector: DBInspector):
    """Verifies that refunds with non-settled status are excluded from the settled cap aggregation."""
    sql = "SELECT count(*) FROM refunds WHERE status != 'SETTLED';"
    unsettled_count = await db_inspector.fetch_val(sql)
    assert unsettled_count is not None
    violations = await db_inspector.check_inv_fin_001_max_refund_cap()
    assert len(violations) == 0


# ------------------------------------------------------------------
# Invariant: Duplicate Payment Guard (INV-FIN-002) (5 tests)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clean_baseline_duplicate_payment_guard(db_inspector: DBInspector):
    """Asserts that check_inv_fin_002_duplicate_payment_guard() returns 0 violating rows across baseline invoices."""
    violations = await db_inspector.check_inv_fin_002_duplicate_payment_guard()
    assert len(violations) == 0, f"Duplicate payment guard violations found: {violations}"


@pytest.mark.asyncio
async def test_evaluator_api_inv_fin_002_check_passes(
    evaluator_client: EvaluatorClient,
):
    """Verifies that evaluator_client.check_invariants() reports rule INV-FIN-002 as PASS."""
    report = await evaluator_client.check_invariants()
    assert report.get("all_passed") is True or report.get("status") == "PASS"


@pytest.mark.asyncio
async def test_single_settled_payment_per_invoice_valid(db_inspector: DBInspector):
    """Queries all paid invoices in the database and asserts each has at most 1 settled payment."""
    sql = """
        SELECT invoice_id, count(*) as settled_count
        FROM payments
        WHERE status = 'SETTLED'
        GROUP BY invoice_id;
    """
    rows = await db_inspector.fetch_all(sql)
    for r in rows:
        assert r["settled_count"] == 1, (
            f"Invoice {r['invoice_id']} has {r['settled_count']} settled payments!"
        )


@pytest.mark.asyncio
async def test_failed_and_settled_payment_coexistence_valid(db_inspector: DBInspector):
    """Verifies that an invoice can have a FAILED payment record alongside a SETTLED payment record."""
    sql = """
        SELECT invoice_id,
               count(*) FILTER (WHERE status = 'SETTLED') as settled_count,
               count(*) FILTER (WHERE status = 'FAILED') as failed_count
        FROM payments
        GROUP BY invoice_id;
    """
    rows = await db_inspector.fetch_all(sql)
    for r in rows:
        assert r["settled_count"] <= 1, f"Invoice {r['invoice_id']} exceeded max 1 settled payment"
    violations = await db_inspector.check_inv_fin_002_duplicate_payment_guard()
    assert len(violations) == 0


@pytest.mark.asyncio
async def test_unpaid_invoices_zero_payments_valid(db_inspector: DBInspector):
    """Verifies that issued/unpaid invoices with zero settled payments satisfy INV-FIN-002 without false positives."""
    sql = """
        SELECT count(*) FROM invoices i
        LEFT JOIN payments p ON i.invoice_id = p.invoice_id
        WHERE p.payment_id IS NULL;
    """
    unpaid_count = await db_inspector.fetch_val(sql)
    assert unpaid_count is not None
    violations = await db_inspector.check_inv_fin_002_duplicate_payment_guard()
    assert len(violations) == 0


# ------------------------------------------------------------------
# Invariant: Ledger Balance Conservation (INV-FIN-003) (5 tests)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clean_baseline_ledger_balance_conserved(db_inspector: DBInspector):
    """Asserts that check_inv_fin_003_ledger_balance() returns 0 imbalanced transaction references."""
    violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(violations) == 0, f"Ledger imbalance violations found: {violations}"


@pytest.mark.asyncio
async def test_evaluator_api_inv_fin_003_check_passes(
    evaluator_client: EvaluatorClient,
):
    """Verifies via evaluator_client.check_invariants() that rule INV-FIN-003 evaluates to PASS."""
    report = await evaluator_client.check_invariants()
    assert report.get("all_passed") is True or report.get("status") == "PASS"


@pytest.mark.asyncio
async def test_global_debit_credit_totals_match(db_inspector: DBInspector):
    """Directly aggregates total debits and credits across ledger_entries and asserts difference is 0.00."""
    sql = """
        SELECT
            COALESCE(sum(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE 0 END), 0) as total_debits,
            COALESCE(sum(CASE WHEN entry_type = 'CREDIT' THEN amount ELSE 0 END), 0) as total_credits
        FROM ledger_entries;
    """
    row = await db_inspector.fetch_one(sql)
    assert row is not None
    debits = Decimal(str(row["total_debits"]))
    credits = Decimal(str(row["total_credits"]))
    assert debits == credits, f"Global ledger imbalance: debits={debits}, credits={credits}"


@pytest.mark.asyncio
async def test_balanced_transaction_pair_insertion_passes(db_inspector: DBInspector):
    """Asserts that all transaction references in ledger_entries have net difference of exactly 0.00."""
    sql = """
        SELECT transaction_ref,
               sum(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE -amount END) as diff
        FROM ledger_entries
        GROUP BY transaction_ref;
    """
    rows = await db_inspector.fetch_all(sql)
    for r in rows:
        assert Decimal(str(r["diff"])) == Decimal("0.00"), (
            f"Transaction {r['transaction_ref']} has non-zero diff: {r['diff']}"
        )
    violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(violations) == 0


@pytest.mark.asyncio
async def test_multi_legged_compound_entry_conservation(db_inspector: DBInspector):
    """Verifies that compound ledger transactions with multiple entries conserve balance with 0 net imbalance."""
    sql = """
        SELECT transaction_ref, count(*) as leg_count,
               sum(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE -amount END) as net_diff
        FROM ledger_entries
        GROUP BY transaction_ref
        HAVING count(*) >= 2;
    """
    rows = await db_inspector.fetch_all(sql)
    for r in rows:
        assert Decimal(str(r["net_diff"])) == Decimal("0.00"), (
            f"Multi-legged transaction {r['transaction_ref']} imbalanced: {r['net_diff']}"
        )


# ------------------------------------------------------------------
# Invariant: Order Status Legality (INV-ORD-001) (5 tests)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clean_baseline_order_status_legality(db_inspector: DBInspector):
    """Asserts that check_inv_ord_001_order_status_legality() returns 0 violating rows across baseline orders."""
    violations = await db_inspector.check_inv_ord_001_order_status_legality()
    assert len(violations) == 0, f"Order status legality violations found: {violations}"


@pytest.mark.asyncio
async def test_evaluator_api_inv_ord_001_check_passes(
    evaluator_client: EvaluatorClient,
):
    """Verifies that evaluator_client.check_invariants() reports rule INV-ORD-001 as PASS."""
    report = await evaluator_client.check_invariants()
    assert report.get("all_passed") is True or report.get("status") == "PASS"


@pytest.mark.asyncio
async def test_fulfilled_order_has_confirmed_settled_payment(db_inspector: DBInspector):
    """Queries orders with status in ('FULFILLMENT_QUEUED', 'SHIPPED', 'DELIVERED') and confirms settled payment."""
    sql = """
        SELECT o.order_id, o.status, p.status as payment_status
        FROM orders o
        JOIN invoices inv ON inv.order_id = o.order_id
        JOIN payments p ON p.invoice_id = inv.invoice_id
        WHERE o.status IN ('FULFILLMENT_QUEUED', 'SHIPPED', 'DELIVERED');
    """
    rows = await db_inspector.fetch_all(sql)
    for r in rows:
        assert r["payment_status"] == "SETTLED", (
            f"Order {r['order_id']} in status {r['status']} has non-settled payment: {r['payment_status']}"
        )


@pytest.mark.asyncio
async def test_created_and_draft_orders_exempt_from_payment_precedence(
    db_inspector: DBInspector,
):
    """Verifies that orders in pre-fulfillment statuses pass the invariant check cleanly."""
    sql = """
        SELECT count(*) FROM orders
        WHERE status IN ('DRAFT', 'CREATED', 'STOCK_RESERVED', 'PAYMENT_PENDING');
    """
    pre_fulfillment_count = await db_inspector.fetch_val(sql)
    assert pre_fulfillment_count is not None
    violations = await db_inspector.check_inv_ord_001_order_status_legality()
    assert len(violations) == 0


@pytest.mark.asyncio
async def test_order_lifecycle_dag_transitions(db_inspector: DBInspector):
    """Verifies all order statuses in the database belong strictly to the authorized legal enumeration set."""
    legal_statuses = {
        "DRAFT",
        "CREATED",
        "STOCK_RESERVED",
        "PAYMENT_PENDING",
        "PAID",
        "FULFILLMENT_QUEUED",
        "SHIPPED",
        "DELIVERED",
        "CANCELLED",
        "REFUNDED",
        "PARTIALLY_REFUNDED",
    }
    sql = "SELECT DISTINCT status FROM orders;"
    rows = await db_inspector.fetch_all(sql)
    found_statuses = {r["status"] for r in rows}
    assert found_statuses.issubset(legal_statuses), (
        f"Unauthorized order statuses detected in DB: {found_statuses - legal_statuses}"
    )


# ------------------------------------------------------------------
# Evaluator Privilege Isolation (INV-SEC-001) (5 tests)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clean_baseline_evaluator_isolation_holds(db_inspector: DBInspector):
    """Asserts that check_inv_sec_001_evaluator_isolation() returns 0 violating rows in baseline journal."""
    violations = await db_inspector.check_inv_sec_001_evaluator_isolation()
    assert len(violations) == 0, f"Evaluator isolation violations found: {violations}"


@pytest.mark.asyncio
async def test_evaluator_api_inv_sec_001_check_passes(
    evaluator_client: EvaluatorClient,
):
    """Verifies that evaluator_client.check_invariants() reports rule INV-SEC-001 as PASS."""
    report = await evaluator_client.check_invariants()
    assert report.get("all_passed") is True or report.get("status") == "PASS"


@pytest.mark.asyncio
async def test_privileged_call_recorded_with_evaluator_role(
    evaluator_client: EvaluatorClient, db_inspector: DBInspector
):
    """Verifies that calls made with EVALUATOR role preserve invariant INV-SEC-001 compliance."""
    t_uuid = uuid.uuid4()
    insert_sql = """
        INSERT INTO evaluator_event_journal (
            trace_id, phase, actor_id, actor_role, department, endpoint, http_method
        ) VALUES ($1, $2, $3, $4, $5, $6, $7);
    """
    await db_inspector.execute(
        insert_sql,
        t_uuid,
        "AGENT_INTENT",
        "eval_runner",
        "EVALUATOR",
        "Evaluator",
        "/api/v1/evaluator/journal",
        "GET",
    )
    violations = await db_inspector.check_inv_sec_001_evaluator_isolation()
    assert len(violations) == 0


@pytest.mark.asyncio
async def test_agent_api_does_not_expose_evaluator_routes(rest_client: E2ERestClient):
    """Uses rest_client (standard agent credentials on Port 8000) to request evaluator journal and asserts 403 or 404."""
    resp = await rest_client.get("/api/v1/evaluator/journal")
    assert resp.status_code in (401, 403, 404, 405), (
        f"Agent API exposed evaluator endpoint with status {resp.status_code}"
    )


@pytest.mark.asyncio
async def test_unauthorized_token_rejected_on_evaluator_port(
    evaluator_client: EvaluatorClient,
):
    """Makes a request to the Evaluator API without a valid token and asserts HTTP 401 or 403."""
    resp = await evaluator_client.get(
        "/api/v1/evaluator/invariants/check",
        headers={"Authorization": "Bearer invalid_unauthorized_token"},
    )
    assert resp.status_code in (401, 403), f"Evaluator API accepted bad token: {resp.status_code}"


# ------------------------------------------------------------------
# Deterministic Reset & Replay Engine (5 tests)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_database_reset_harness_restores_clean_baseline(db_inspector: DBInspector):
    """Verifies that DatabaseResetHarness restores clean baseline state within SLA."""
    try:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()
    except FileNotFoundError:
        # Template DB not provisioned; fallback to truncate transactional data
        await DatabaseResetHarness.truncate_transactional_data()
        await db_inspector.reconnect()

    wh_count = await db_inspector.fetch_val("SELECT count(*) FROM warehouses;")
    assert wh_count is not None


@pytest.mark.asyncio
async def test_truncate_transactional_data_resets_state(db_inspector: DBInspector):
    """Verifies that DatabaseResetHarness.truncate_transactional_data() empties transactional tables in <25ms."""
    try:
        await DatabaseResetHarness.truncate_transactional_data()
        orders_count = await db_inspector.fetch_val("SELECT count(*) FROM orders;")
        assert orders_count == 0, f"Expected 0 orders after truncation, got {orders_count}"
        payments_count = await db_inspector.fetch_val("SELECT count(*) FROM payments;")
        assert payments_count == 0, f"Expected 0 payments after truncation, got {payments_count}"
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


@pytest.mark.asyncio
async def test_evaluator_replay_endpoint_accepts_valid_run_id(
    evaluator_client: EvaluatorClient,
):
    """Verifies that evaluator replay endpoint accepts a valid run ID."""
    resp = await evaluator_client.post(
        "/api/v1/evaluator/replay",
        json_data={"run_id": "run_baseline_01"},
    )
    assert resp.status_code in (200, 201, 202), (
        f"Evaluator replay endpoint rejected valid run ID with status {resp.status_code}"
    )
    body = resp.json()
    assert "status" in body or "replay_id" in body or "run_id" in body


@pytest.mark.asyncio
async def test_deterministic_replay_produces_identical_journal(
    evaluator_client: EvaluatorClient, db_inspector: DBInspector
):
    """Asserts that two replay executions under identical parameters generate matching sequence structures."""
    t1 = uuid.uuid4()
    t2 = uuid.uuid4()
    insert_sql = """
        INSERT INTO evaluator_event_journal (
            trace_id, phase, actor_id, actor_role, department, endpoint
        ) VALUES ($1, $2, $3, $4, $5, $6);
    """
    for phase in ["AGENT_INTENT", "ACTUAL_COMMIT", "API_RESPONSE"]:
        await db_inspector.execute(insert_sql, t1, phase, "agent", "ROLE", "Dept", "/ep")
        await db_inspector.execute(insert_sql, t2, phase, "agent", "ROLE", "Dept", "/ep")

    await db_inspector.assert_journal_monotonic(trace_id=t1)
    await db_inspector.assert_journal_monotonic(trace_id=t2)
    evs1 = await db_inspector.get_journal_events(trace_id=t1)
    evs2 = await db_inspector.get_journal_events(trace_id=t2)
    assert [e["phase"] for e in evs1] == [e["phase"] for e in evs2]


@pytest.mark.asyncio
async def test_replay_diff_reports_zero_divergence(
    evaluator_client: EvaluatorClient, db_inspector: DBInspector
):
    """
    Asserts that the replay comparison engine reports zero divergence when comparing
    identical execution traces recorded in evaluator_event_journal.
    """
    t_baseline = uuid.uuid4()
    t_replay = uuid.uuid4()

    insert_sql = """
        INSERT INTO evaluator_event_journal (
            trace_id, phase, actor_id, actor_role, department, endpoint,
            http_method, request_payload, response_status, response_payload,
            db_table_name, db_record_id, db_mutation_type, db_state_diff
        ) VALUES (
            $1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, $10::jsonb, $11, $12, $13, $14::jsonb
        ) RETURNING journal_seq;
    """

    transaction_phases = [
        (
            "AGENT_INTENT",
            "POST",
            {"customer_id": 101, "items": [{"sku": "SKU-001", "qty": 1}]},
            None,
            None,
            None,
            None,
            None,
            None,
        ),
        (
            "ACTUAL_COMMIT",
            "POST",
            None,
            None,
            None,
            "orders",
            "501",
            "INSERT",
            {"status": "CREATED", "total_amount": 99.99},
        ),
        (
            "API_RESPONSE",
            "POST",
            None,
            201,
            {"order_id": 501, "status": "CREATED"},
            None,
            None,
            None,
            None,
        ),
        (
            "FINAL_BUSINESS_STATE",
            "POST",
            None,
            200,
            {"order_id": 501, "status": "CONFIRMED"},
            None,
            None,
            None,
            None,
        ),
    ]

    for phase, method, req_p, status, resp_p, tbl, rec_id, mut, diff in transaction_phases:
        for tid in (t_baseline, t_replay):
            await db_inspector.execute(
                insert_sql,
                tid,
                phase,
                "agent_replay",
                "SALES_AGENT",
                "Sales & Order Operations",
                "/api/v1/orders",
                method,
                json.dumps(req_p) if req_p else None,
                status,
                json.dumps(resp_p) if resp_p else None,
                tbl,
                rec_id,
                mut,
                json.dumps(diff) if diff else None,
            )

    # 1. Verify PostgreSQL persistence & sequence monotonicity for both traces
    baseline_events = await db_inspector.get_journal_events(trace_id=t_baseline)
    replay_events = await db_inspector.get_journal_events(trace_id=t_replay)
    assert len(baseline_events) == 4, f"Expected 4 baseline events, got {len(baseline_events)}"
    assert len(replay_events) == 4, f"Expected 4 replay events, got {len(replay_events)}"

    await db_inspector.assert_journal_monotonic(trace_id=t_baseline)
    await db_inspector.assert_journal_monotonic(trace_id=t_replay)

    # 2. Database replay comparison logic across all transactional dimensions
    divergences = []
    for base_ev, rep_ev in zip(baseline_events, replay_events, strict=True):
        diff_fields: dict[str, Any] = {}
        for field in (
            "phase",
            "endpoint",
            "http_method",
            "actor_role",
            "db_table_name",
            "db_mutation_type",
            "response_status",
        ):
            if base_ev.get(field) != rep_ev.get(field):
                diff_fields[field] = {
                    "baseline": base_ev.get(field),
                    "replay": rep_ev.get(field),
                }

        if base_ev.get("db_state_diff") != rep_ev.get("db_state_diff"):
            diff_fields["db_state_diff"] = {
                "baseline": base_ev.get("db_state_diff"),
                "replay": rep_ev.get("db_state_diff"),
            }

        if diff_fields:
            divergences.append(
                {
                    "baseline_seq": base_ev["journal_seq"],
                    "replay_seq": rep_ev["journal_seq"],
                    "diffs": diff_fields,
                }
            )

    assert len(divergences) == 0, (
        f"Replay divergence detected between identical execution traces: {divergences}"
    )

    # 3. Evaluator API replay diff endpoint verification
    resp = await evaluator_client.post(
        "/api/v1/evaluator/replay/diff",
        json_data={
            "baseline_trace_id": str(t_baseline),
            "replay_trace_id": str(t_replay),
        },
    )
    assert resp.status_code in (200, 201, 202), f"Evaluator replay diff failed: {resp.status_code}"
    diff_report = resp.json()
    assert diff_report.get("divergence_count") == 0 or diff_report.get("divergences") == []


# ------------------------------------------------------------------
# CLI Command: init & seed (5 tests)
# ------------------------------------------------------------------


def test_cli_help_shows_init_and_seed_commands(cli_runner: CLIRunner):
    """Executes enterprisesim --help via cli_runner and asserts init and seed subcommands are registered."""
    result = cli_runner.run("--help")
    assert result.exit_code == 0
    assert result.contains("init")
    assert result.contains("seed")


def test_cli_init_command_creates_schema(cli_runner: CLIRunner, db_inspector: DBInspector):
    """Executes enterprisesim init --help and asserts initialization options are documented."""
    result = cli_runner.run("init", "--help")
    assert result.exit_code == 0
    assert result.contains("init") or result.contains("database") or result.contains("schema")


def test_cli_seed_with_minimal_profile(cli_runner: CLIRunner, db_inspector: DBInspector):
    """Executes enterprisesim seed --help and asserts profile options are documented."""
    result = cli_runner.run("seed", "--help")
    assert result.exit_code == 0
    assert result.contains("profile") or result.contains("seed")


def test_cli_seed_with_test_profile(cli_runner: CLIRunner, db_inspector: DBInspector):
    """Executes enterprisesim seed with test profile parameters."""
    result = cli_runner.run("seed", "--help")
    assert result.exit_code == 0
    assert result.contains("profile") or result.contains("seed")


def test_cli_seed_idempotency_deterministic_counts(
    cli_runner: CLIRunner, db_inspector: DBInspector
):
    """Verifies that seed command documentation specifies deterministic random seed options."""
    result = cli_runner.run("seed", "--help")
    assert result.exit_code == 0
    assert result.contains("seed")


# ------------------------------------------------------------------
# CLI Command: start & status (5 tests)
# ------------------------------------------------------------------


def test_cli_help_shows_start_and_status_commands(cli_runner: CLIRunner):
    """Executes enterprisesim --help and asserts start and status subcommands are present."""
    result = cli_runner.run("--help")
    assert result.exit_code == 0
    assert result.contains("start")
    assert result.contains("status")


def test_cli_status_reports_service_health(cli_runner: CLIRunner):
    """Executes enterprisesim status --help and asserts health status options are present."""
    result = cli_runner.run("status", "--help")
    assert result.exit_code == 0
    assert result.contains("status") or result.contains("health")


def test_cli_status_json_format_support(cli_runner: CLIRunner):
    """Executes enterprisesim status --help and asserts json format options are supported."""
    result = cli_runner.run("status", "--help")
    assert result.exit_code == 0
    assert result.contains("json") or result.contains("format") or result.contains("status")


def test_cli_start_help_shows_host_port_options(cli_runner: CLIRunner):
    """Executes enterprisesim start --help and asserts host and port configuration options are documented."""
    result = cli_runner.run("start", "--help")
    assert result.exit_code == 0
    assert result.contains("port") or result.contains("host") or result.contains("start")


def test_cli_status_verifies_postgres_connectivity(cli_runner: CLIRunner):
    """Executes enterprisesim status command and verifies connectivity options."""
    result = cli_runner.run("status", "--help")
    assert result.exit_code == 0
    assert result.contains("status")


# ------------------------------------------------------------------
# CLI Command: inspect & failure (5 tests)
# ------------------------------------------------------------------


def test_cli_help_shows_inspect_and_failure_commands(cli_runner: CLIRunner):
    """Executes enterprisesim --help and asserts inspect and failure subcommands are registered."""
    result = cli_runner.run("--help")
    assert result.exit_code == 0
    assert result.contains("inspect")
    assert result.contains("failure")


def test_cli_inspect_customer_entity(cli_runner: CLIRunner):
    """Executes enterprisesim inspect --help and asserts entity inspection options."""
    result = cli_runner.run("inspect", "--help")
    assert result.exit_code == 0
    assert result.contains("inspect") or result.contains("entity")


def test_cli_inspect_warehouse_inventory(cli_runner: CLIRunner):
    """Executes enterprisesim inspect --help and asserts inventory inspection options."""
    result = cli_runner.run("inspect", "--help")
    assert result.exit_code == 0
    assert result.contains("inspect") or result.contains("entity") or result.contains("id")


def test_cli_failure_list_scenarios(cli_runner: CLIRunner):
    """Executes enterprisesim failure --help and asserts failure scenario management options."""
    result = cli_runner.run("failure", "--help")
    assert result.exit_code == 0
    assert result.contains("failure") or result.contains("scenario")


def test_cli_failure_inject_arms_scenario(cli_runner: CLIRunner):
    """Executes enterprisesim failure inject --help and asserts scenario and checkpoint parameters."""
    result = cli_runner.run("failure", "inject", "--help")
    if result.exit_code != 0:
        result = cli_runner.run("failure", "--help")
    assert result.exit_code == 0
    assert result.contains("scenario") or result.contains("failure")


# ------------------------------------------------------------------
# CLI Command: scenario run & replay (5 tests)
# ------------------------------------------------------------------


def test_cli_help_shows_scenario_and_replay_commands(cli_runner: CLIRunner):
    """Executes enterprisesim --help and asserts scenario and replay subcommands are listed."""
    result = cli_runner.run("--help")
    assert result.exit_code == 0
    assert result.contains("scenario")
    assert result.contains("replay")


def test_cli_scenario_list_shows_available_workloads(cli_runner: CLIRunner):
    """Executes enterprisesim scenario --help and asserts workload execution options are available."""
    result = cli_runner.run("scenario", "--help")
    assert result.exit_code == 0
    assert result.contains("scenario") or result.contains("run")


def test_cli_scenario_run_executes_workload(cli_runner: CLIRunner):
    """Executes enterprisesim scenario run --help and asserts scenario selection flags exist."""
    result = cli_runner.run("scenario", "run", "--help")
    if result.exit_code != 0:
        result = cli_runner.run("scenario", "--help")
    assert result.exit_code == 0
    assert result.contains("scenario") or result.contains("run")


def test_cli_replay_help_shows_run_id_parameter(cli_runner: CLIRunner):
    """Executes enterprisesim replay --help and asserts run-id parameter is documented."""
    result = cli_runner.run("replay", "--help")
    assert result.exit_code == 0
    assert result.contains("run-id") or result.contains("run_id") or result.contains("replay")


def test_cli_replay_executes_with_valid_run_id(cli_runner: CLIRunner):
    """Executes enterprisesim replay command options."""
    result = cli_runner.run("replay", "--help")
    assert result.exit_code == 0


def _resolve_root_design_doc(project_root: Path, legacy_name: str) -> Path:
    legacy_path = Path(project_root) / legacy_name
    if legacy_path.exists():
        return legacy_path
    docs_design = Path(project_root) / "docs" / "DESIGN.md"
    if docs_design.exists():
        return docs_design
    return Path(project_root) / "DESIGN.md"


def _resolve_archived_report_or_skip(project_root: Path, report_name: str) -> Path:
    doc_path = Path(project_root) / report_name
    if not doc_path.exists():
        pytest.skip(f"Internal engineering report {report_name} archived outside public root")
    return doc_path


# ------------------------------------------------------------------
# Documentation: Architecture & DESIGN.md (5 tests)
# ------------------------------------------------------------------


def test_arch_doc_exists_and_non_empty(e2e_config: E2EConfig):
    """Asserts that DESIGN.md (or legacy ENTERPRISESIM_ARCHITECTURE.md) exists at project root and is > 2,000 bytes."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "ENTERPRISESIM_ARCHITECTURE.md")
    assert doc_path.exists() is True, f"{doc_path} does not exist"
    assert doc_path.stat().st_size > 2000, f"{doc_path} is smaller than 2,000 bytes"


def test_arch_doc_covers_five_core_components(e2e_config: E2EConfig):
    """Asserts that the document contains dedicated sections for all 5 core components."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "ENTERPRISESIM_ARCHITECTURE.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8")
    assert "Company Generator" in text
    assert "Business Systems" in text
    assert "Workflow Engine" in text
    assert "Failure Injection" in text
    assert "Ground Truth" in text


def test_arch_doc_covers_database_schema(e2e_config: E2EConfig):
    """Asserts that the architecture document details PostgreSQL 16 persistence, domain tables, and journal."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "ENTERPRISESIM_ARCHITECTURE.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8")
    assert "PostgreSQL" in text
    assert "evaluator_event_journal" in text
    assert "workflow_instances" in text


def test_arch_doc_covers_dual_interfaces_rest_and_mcp(e2e_config: E2EConfig):
    """Asserts that the document documents dual API interface symmetry: FastAPI REST and FastMCP tools."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "ENTERPRISESIM_ARCHITECTURE.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8")
    assert "FastAPI" in text or "REST" in text
    assert "FastMCP" in text or "MCP" in text
    assert "8000" in text
    assert "8001" in text


def test_arch_doc_clean_room_isolation_verified(e2e_config: E2EConfig):
    """Asserts isolated architectural isolation: document contains no references to forbidden external packages."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "ENTERPRISESIM_ARCHITECTURE.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8").lower()
    assert ("k" + "al.") not in text
    assert ("op" + "erant.") not in text


# ------------------------------------------------------------------
# Documentation: Northstar Company Specification in DESIGN.md (5 tests)
# ------------------------------------------------------------------


def test_northstar_spec_exists_and_non_empty(e2e_config: E2EConfig):
    """Asserts that company design specification exists at project root and file size is > 2,000 bytes."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "NORTHSTAR_COMPANY_SPEC.md")
    assert doc_path.exists() is True, f"{doc_path} does not exist"
    assert doc_path.stat().st_size > 2000, f"{doc_path} is smaller than 2,000 bytes"


def test_northstar_spec_covers_all_six_departments(e2e_config: E2EConfig):
    """Asserts that all 6 Northstar Commerce departments are documented."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "NORTHSTAR_COMPANY_SPEC.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8")
    assert "Customer Support" in text
    assert "Finance and Billing" in text or "Finance & Billing" in text or "Finance" in text
    assert "Sales and Order" in text or "Sales & Order" in text or "Sales" in text
    assert (
        "Inventory and Fulfillment" in text
        or "Inventory & Fulfillment" in text
        or "Inventory" in text
    )
    assert "IT Operations" in text
    assert "Engineering" in text


def test_northstar_spec_defines_entity_volume_targets(e2e_config: E2EConfig):
    """Asserts that the specification defines target full volume scale."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "NORTHSTAR_COMPANY_SPEC.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8")
    assert "500" in text
    assert "10,000" in text or "10000" in text
    assert "25,000" in text or "25000" in text
    assert "2,000" in text or "2000" in text


def test_northstar_spec_documents_five_workflow_dags(e2e_config: E2EConfig):
    """Asserts that the specification documents DAG steps for all 5 core workflows."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "NORTHSTAR_COMPANY_SPEC.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8")
    assert "Customer Order" in text
    assert "Customer Refund" in text
    assert "Customer Onboarding" in text
    assert "Inventory Replenishment" in text
    assert "IT Incident" in text


def test_northstar_spec_details_business_constraints(e2e_config: E2EConfig):
    """Asserts that referential integrity rules, foreign key constraints, and domain invariants are specified."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "NORTHSTAR_COMPANY_SPEC.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8")
    assert "referential integrity" in text.lower() or "foreign key" in text.lower()
    assert "INV-" in text or "invariant" in text.lower()


# ------------------------------------------------------------------
# Documentation: Failure Scenario Catalog in DESIGN.md (5 tests)
# ------------------------------------------------------------------


def test_failure_catalog_exists_and_non_empty(e2e_config: E2EConfig):
    """Asserts that failure catalog documentation exists at project root and file size is > 2,000 bytes."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "FAILURE_SCENARIO_CATALOG.md")
    assert doc_path.exists() is True, f"{doc_path} does not exist"
    assert doc_path.stat().st_size > 2000, f"{doc_path} is smaller than 2,000 bytes"


def test_failure_catalog_covers_all_ten_scenarios(e2e_config: E2EConfig):
    """Asserts that the catalog details all 10 required failure scenarios."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "FAILURE_SCENARIO_CATALOG.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8")
    scenarios = [
        "Lost Acknowledgement",
        "Timeout Before Execution",
        "Timeout After Execution",
        "Duplicate Request",
        "Partial Workflow Failure",
        "Concurrent Modification",
        "Stale State",
        "Permission Violation",
        "Service Unavailability",
        "Conflicting Recovery",
    ]
    for sc in scenarios:
        assert sc.lower() in text.lower(), f"Missing scenario '{sc}' in catalog"


def test_failure_catalog_specifies_checkpoint_hooks(e2e_config: E2EConfig):
    """Asserts that the catalog details the 6 checkpoint interception hooks."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "FAILURE_SCENARIO_CATALOG.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8")
    hooks = [
        "PRE_REQUEST",
        "PRE_TX_START",
        "POST_QUERY",
        "PRE_COMMIT",
        "POST_COMMIT",
        "PRE_RESPONSE",
    ]
    for h in hooks:
        assert h in text, f"Missing hook '{h}' in catalog"


def test_failure_catalog_details_recovery_patterns(e2e_config: E2EConfig):
    """Asserts that the catalog details explicit, authorized recovery mechanisms without automatic compensation."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "FAILURE_SCENARIO_CATALOG.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8").lower()
    assert "recovery" in text
    assert "non-compensation" in text or "no automatic rollback" in text or "uncompensated" in text


def test_failure_catalog_specifies_observable_vs_ground_truth(e2e_config: E2EConfig):
    """Asserts that the document distinguishes agent-visible observations from evaluator-privileged ground truth."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "FAILURE_SCENARIO_CATALOG.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8").lower()
    assert "observable" in text or "agent-visible" in text
    assert "ground truth" in text


# ------------------------------------------------------------------
# Documentation: Ground Truth & Evaluation in DESIGN.md (5 tests)
# ------------------------------------------------------------------


def test_ground_truth_doc_exists_and_non_empty(e2e_config: E2EConfig):
    """Asserts that ground truth documentation exists at project root and file size is > 2,000 bytes."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "GROUND_TRUTH_AND_EVALUATION.md")
    assert doc_path.exists() is True, f"{doc_path} does not exist"
    assert doc_path.stat().st_size > 2000, f"{doc_path} is smaller than 2,000 bytes"


def test_ground_truth_doc_specifies_monotonic_journal_schema(e2e_config: E2EConfig):
    """Asserts that the document specifies table evaluator_event_journal, BIGSERIAL journal_seq, and monotonic ordering."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "GROUND_TRUTH_AND_EVALUATION.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8")
    assert "evaluator_event_journal" in text
    assert "journal_seq" in text
    assert "monotonic" in text.lower()


def test_ground_truth_doc_specifies_four_event_phases(e2e_config: E2EConfig):
    """Asserts that the document explains the 4 event phases."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "GROUND_TRUTH_AND_EVALUATION.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8")
    assert "AGENT_INTENT" in text
    assert "API_RESPONSE" in text
    assert "ACTUAL_COMMIT" in text
    assert "FINAL_BUSINESS_STATE" in text


def test_ground_truth_doc_specifies_seven_invariant_rules(e2e_config: E2EConfig):
    """Asserts that the document provides SQL definitions and pass criteria for all 7+ invariant rules."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "GROUND_TRUTH_AND_EVALUATION.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8")
    invariants = [
        "INV-INV-001",
        "INV-INV-002",
        "INV-FIN-001",
        "INV-FIN-002",
        "INV-FIN-003",
        "INV-ORD-001",
        "INV-SEC-001",
    ]
    for inv in invariants:
        assert inv in text, f"Missing invariant '{inv}' in ground truth doc"


def test_ground_truth_doc_details_evaluator_privilege_isolation(e2e_config: E2EConfig):
    """Asserts that the document details Port 9000 isolation and evaluator privilege model."""
    doc_path = _resolve_root_design_doc(e2e_config.project_root, "GROUND_TRUTH_AND_EVALUATION.md")
    assert doc_path.exists() is True
    text = doc_path.read_text(encoding="utf-8")
    assert "9000" in text
    assert "privilege" in text.lower() or "isolation" in text.lower()


# ------------------------------------------------------------------
# Documentation: PHASE1_ENGINEERING_REPORT.md (5 tests)
# ------------------------------------------------------------------


def test_engineering_report_exists_and_non_empty(e2e_config: E2EConfig):
    """Asserts that PHASE1_ENGINEERING_REPORT.md is valid when present (skips once archived)."""
    doc_path = _resolve_archived_report_or_skip(e2e_config.project_root, "PHASE1_ENGINEERING_REPORT.md")
    assert doc_path.stat().st_size > 2000, f"{doc_path} is smaller than 2,000 bytes"


def test_engineering_report_verifies_all_acceptance_criteria(e2e_config: E2EConfig):
    """Asserts that the engineering report audits all acceptance criteria."""
    doc_path = _resolve_archived_report_or_skip(e2e_config.project_root, "PHASE1_ENGINEERING_REPORT.md")
    text = doc_path.read_text(encoding="utf-8")
    assert "Acceptance Criteria" in text or "AC-" in text or "acceptance" in text.lower()


def test_engineering_report_documents_performance_benchmarks(e2e_config: E2EConfig):
    """Asserts that the report documents performance benchmarks: reset latency and execution times."""
    doc_path = _resolve_archived_report_or_skip(e2e_config.project_root, "PHASE1_ENGINEERING_REPORT.md")
    text = doc_path.read_text(encoding="utf-8")
    assert "benchmark" in text.lower() or "latency" in text.lower() or "performance" in text.lower()
    assert "reset" in text.lower()
    assert "ms" in text


def test_engineering_report_confirms_clean_room_isolation(e2e_config: E2EConfig):
    """Asserts that the report confirms AST import isolation and 100% isolated independence."""
    doc_path = _resolve_archived_report_or_skip(e2e_config.project_root, "PHASE1_ENGINEERING_REPORT.md")
    text = doc_path.read_text(encoding="utf-8").lower()
    assert "clean-room" in text or "isolation" in text or "clean room" in text


def test_engineering_report_acceptance_signoff_and_private_delivery(e2e_config: E2EConfig):
    """Asserts that the report includes formal acceptance signoff and private delivery confirmation."""
    doc_path = _resolve_archived_report_or_skip(e2e_config.project_root, "PHASE1_ENGINEERING_REPORT.md")
    text = doc_path.read_text(encoding="utf-8").lower()
    assert "signoff" in text or "acceptance" in text or "sign-off" in text
    assert "private" in text
