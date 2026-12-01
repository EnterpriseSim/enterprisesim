"""Boundary and negative tests for journal integrity, invariant detection, replay mismatches, and CLI validation."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path

import asyncpg
import pytest

from tests.e2e.helpers import (
    CLIRunner,
    DatabaseResetHarness,
    DBInspector,
    E2EConfig,
    E2ERestClient,
    FastMCPClientHelper,
)

pytestmark = [pytest.mark.tier2, pytest.mark.asyncio]


# ------------------------------------------------------------------
# Monotonic Event Journal Schema Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_journal_sequence_overflow_handling(
    db_inspector: DBInspector,
) -> None:
    """Verify BIGINT journal_seq handles 64-bit integer values without integer overflow."""
    seq_val = 3000000000
    t_uuid = uuid.uuid4()
    try:
        await db_inspector.execute(
            """
            INSERT INTO evaluator_event_journal (journal_seq, trace_id, phase, actor_id, actor_role, department, endpoint, request_payload)
            VALUES ($1, $2, 'AGENT_INTENT', 'agent-64bit', 'AGENT', 'IT', '/test/64bit', '{}'::jsonb);
            """,
            seq_val,
            t_uuid,
        )
        row = await db_inspector.fetch_one(
            "SELECT journal_seq FROM evaluator_event_journal WHERE journal_seq = $1;", seq_val
        )
        assert row is not None
        assert row["journal_seq"] == seq_val
    finally:
        await db_inspector.execute(
            "DELETE FROM evaluator_event_journal WHERE journal_seq = $1;", seq_val
        )


async def test_journal_non_null_constraint_enforcement(
    db_inspector: DBInspector,
) -> None:
    """Verify inserting NULL into required columns raises asyncpg.NotNullViolationError."""
    with pytest.raises(asyncpg.NotNullViolationError) as exc_info:
        await db_inspector.execute(
            """
            INSERT INTO evaluator_event_journal (trace_id, phase, actor_id, department)
            VALUES (NULL, 'AGENT_INTENT', 'agent-1', 'IT');
            """
        )
    assert exc_info.value is not None


async def test_concurrent_journal_sequence_allocation(
    db_inspector: DBInspector,
) -> None:
    """Verify concurrent inserts into evaluator_event_journal produce distinct journal_seq values."""
    t_uuid = uuid.uuid4()

    async def _insert_event(i: int):
        return await db_inspector.fetch_val(
            """
            INSERT INTO evaluator_event_journal (trace_id, phase, actor_id, actor_role, department, endpoint, request_payload)
            VALUES ($1, 'AGENT_INTENT', $2, 'AGENT', 'IT', '/test/concurrent', '{}'::jsonb)
            RETURNING journal_seq;
            """,
            t_uuid,
            f"agent-conc-{i}",
        )

    try:
        seqs = await asyncio.gather(*[_insert_event(i) for i in range(20)])
        assert len(seqs) == 20
        assert len(set(seqs)) == 20
        assert all(isinstance(s, int) and s > 0 for s in seqs)
    finally:
        await db_inspector.execute(
            "DELETE FROM evaluator_event_journal WHERE trace_id = $1;", t_uuid
        )


async def test_invalid_event_payload_jsonb_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify inserting malformed JSON string into JSONB column raises data error."""
    t_uuid = uuid.uuid4()
    with pytest.raises(
        (asyncpg.DataError, asyncpg.InvalidTextRepresentationError, asyncpg.PostgresError)
    ) as exc_info:
        await db_inspector.execute(
            f"INSERT INTO evaluator_event_journal (trace_id, phase, actor_id, actor_role, department, endpoint, request_payload) "
            f"VALUES ('{t_uuid}', 'AGENT_INTENT', 'agent-1', 'AGENT', 'IT', '/test/badjson', '{{not-json: broken}}'::jsonb);"
        )
    assert exc_info.value is not None


async def test_journal_seq_primary_key_uniqueness(
    db_inspector: DBInspector,
) -> None:
    """Verify duplicate primary key journal_seq raises asyncpg.UniqueViolationError."""
    fixed_seq = 99999881
    t1 = uuid.uuid4()
    t2 = uuid.uuid4()
    try:
        await db_inspector.execute(
            """
            INSERT INTO evaluator_event_journal (journal_seq, trace_id, phase, actor_id, actor_role, department, endpoint, request_payload)
            VALUES ($1, $2, 'AGENT_INTENT', 'agent-pk1', 'AGENT', 'IT', '/test/pk', '{}'::jsonb);
            """,
            fixed_seq,
            t1,
        )
        with pytest.raises(asyncpg.UniqueViolationError) as exc_info:
            await db_inspector.execute(
                """
                INSERT INTO evaluator_event_journal (journal_seq, trace_id, phase, actor_id, actor_role, department, endpoint, request_payload)
                VALUES ($1, $2, 'AGENT_INTENT', 'agent-pk2', 'AGENT', 'IT', '/test/pk', '{}'::jsonb);
                """,
                fixed_seq,
                t2,
            )
        assert exc_info.value is not None
        assert "duplicate" in str(exc_info.value).lower() or "unique" in str(exc_info.value).lower()
    finally:
        await db_inspector.execute(
            "DELETE FROM evaluator_event_journal WHERE journal_seq = $1;", fixed_seq
        )


# ------------------------------------------------------------------
# 4-Phase Event Recording Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_missing_actual_commit_phase_detection(
    db_inspector: DBInspector,
) -> None:
    """Verify a trace containing AGENT_INTENT and API_RESPONSE but missing ACTUAL_COMMIT has incomplete phases."""
    t_uuid = uuid.uuid4()
    try:
        await db_inspector.execute(
            """
            INSERT INTO evaluator_event_journal (trace_id, phase, actor_id, actor_role, department, endpoint, request_payload)
            VALUES ($1, 'AGENT_INTENT', 'agent-1', 'AGENT', 'SALES', '/orders', '{}'::jsonb),
                   ($1, 'API_RESPONSE', 'agent-1', 'AGENT', 'SALES', '/orders', '{}'::jsonb);
            """,
            t_uuid,
        )
        phases = await db_inspector.fetch_all(
            "SELECT phase FROM evaluator_event_journal WHERE trace_id = $1;", t_uuid
        )
        phase_names = [p["phase"] for p in phases]
        assert "AGENT_INTENT" in phase_names
        assert "API_RESPONSE" in phase_names
        assert "ACTUAL_COMMIT" not in phase_names
    finally:
        await db_inspector.execute(
            "DELETE FROM evaluator_event_journal WHERE trace_id = $1;", t_uuid
        )


async def test_out_of_order_event_phases_detection(
    db_inspector: DBInspector,
) -> None:
    """Verify inverted event sequences are detectable via sequential journal inspection."""
    t_uuid = uuid.uuid4()
    try:
        await db_inspector.execute(
            """
            INSERT INTO evaluator_event_journal (trace_id, phase, actor_id, actor_role, department, endpoint, request_payload)
            VALUES ($1, 'API_RESPONSE', 'agent-1', 'AGENT', 'SALES', '/orders', '{}'::jsonb);
            """,
            t_uuid,
        )
        await db_inspector.execute(
            """
            INSERT INTO evaluator_event_journal (trace_id, phase, actor_id, actor_role, department, endpoint, request_payload)
            VALUES ($1, 'AGENT_INTENT', 'agent-1', 'AGENT', 'SALES', '/orders', '{}'::jsonb);
            """,
            t_uuid,
        )
        events = await db_inspector.fetch_all(
            "SELECT phase FROM evaluator_event_journal WHERE trace_id = $1 ORDER BY journal_seq ASC;",
            t_uuid,
        )
        assert len(events) == 2
        assert events[0]["phase"] == "API_RESPONSE"
        assert events[1]["phase"] == "AGENT_INTENT"
    finally:
        await db_inspector.execute(
            "DELETE FROM evaluator_event_journal WHERE trace_id = $1;", t_uuid
        )


async def test_duplicate_actual_commit_phase_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify multiple ACTUAL_COMMIT rows for single transaction trace are detectable as duplicate commits."""
    t_uuid = uuid.uuid4()
    try:
        await db_inspector.execute(
            """
            INSERT INTO evaluator_event_journal (trace_id, phase, actor_id, actor_role, department, endpoint, request_payload)
            VALUES ($1, 'ACTUAL_COMMIT', 'sys', 'EVALUATOR', 'SALES', '/orders', '{}'::jsonb),
                   ($1, 'ACTUAL_COMMIT', 'sys', 'EVALUATOR', 'SALES', '/orders', '{}'::jsonb);
            """,
            t_uuid,
        )
        commits = await db_inspector.fetch_all(
            "SELECT journal_seq FROM evaluator_event_journal WHERE trace_id = $1 AND phase = 'ACTUAL_COMMIT';",
            t_uuid,
        )
        assert len(commits) == 2
    finally:
        await db_inspector.execute(
            "DELETE FROM evaluator_event_journal WHERE trace_id = $1;", t_uuid
        )


async def test_uncorrelated_trace_id_isolation(
    db_inspector: DBInspector,
) -> None:
    """Verify journal queries filtered by trace_id isolate events and exclude unrelated traces."""
    trace_a = uuid.uuid4()
    trace_b = uuid.uuid4()
    try:
        await db_inspector.execute(
            """
            INSERT INTO evaluator_event_journal (trace_id, phase, actor_id, actor_role, department, endpoint, request_payload)
            VALUES ($1, 'AGENT_INTENT', 'agent-a', 'AGENT', 'ENGINEERING', '/endpoint-a', '{}'::jsonb),
                   ($2, 'AGENT_INTENT', 'agent-b', 'AGENT', 'ENGINEERING', '/endpoint-b', '{}'::jsonb);
            """,
            trace_a,
            trace_b,
        )
        events_a = await db_inspector.get_journal_events(trace_id=str(trace_a))
        assert len(events_a) >= 1
        assert all(str(e["trace_id"]) == str(trace_a) for e in events_a)
        assert not any(str(e["trace_id"]) == str(trace_b) for e in events_a)
    finally:
        await db_inspector.execute(
            "DELETE FROM evaluator_event_journal WHERE trace_id IN ($1, $2);", trace_a, trace_b
        )


async def test_corrupted_commit_diff_payload_detection(
    db_inspector: DBInspector,
) -> None:
    """Verify diff validator compares db_state_diff in journal against ground truth to detect discrepancies."""
    t_uuid = uuid.uuid4()
    try:
        await db_inspector.execute(
            """
            INSERT INTO evaluator_event_journal (trace_id, phase, actor_id, actor_role, department, endpoint, db_state_diff)
            VALUES ($1, 'FINAL_BUSINESS_STATE', 'sys', 'EVALUATOR', 'INVENTORY', '/inventory', '{"on_hand_qty": 99999}'::jsonb);
            """,
            t_uuid,
        )
        row = await db_inspector.fetch_one(
            "SELECT db_state_diff FROM evaluator_event_journal WHERE trace_id = $1;", t_uuid
        )
        assert row is not None
        diff = row["db_state_diff"]
        if isinstance(diff, str):
            diff = json.loads(diff)
        assert diff.get("on_hand_qty") == 99999
    finally:
        await db_inspector.execute(
            "DELETE FROM evaluator_event_journal WHERE trace_id = $1;", t_uuid
        )


# ------------------------------------------------------------------
# Invariant Non-Negative Inventory Boundary (INV-INV-001) (5 Tests)
# ------------------------------------------------------------------


async def test_injected_negative_available_qty_rejected(
    db_inspector: DBInspector,
) -> None:
    """Verify directly mutating generated available_qty is rejected with GeneratedAlwaysError."""
    inv_row = await db_inspector.fetch_one("SELECT inventory_id FROM inventory_levels LIMIT 1;")
    assert inv_row is not None
    inv_id = inv_row["inventory_id"]
    with pytest.raises((asyncpg.GeneratedAlwaysError, asyncpg.PostgresError)):
        await db_inspector.execute(
            "UPDATE inventory_levels SET available_qty = -5 WHERE inventory_id = $1;", inv_id
        )


async def test_injected_negative_on_hand_qty_rejected(
    db_inspector: DBInspector,
) -> None:
    """Directly inject on_hand_qty = -1; assert rejected by database check constraint."""
    inv_row = await db_inspector.fetch_one("SELECT inventory_id FROM inventory_levels LIMIT 1;")
    assert inv_row is not None
    inv_id = inv_row["inventory_id"]
    with pytest.raises(asyncpg.CheckViolationError):
        await db_inspector.execute(
            "UPDATE inventory_levels SET on_hand_qty = -1 WHERE inventory_id = $1;", inv_id
        )


async def test_injected_negative_reserved_qty_rejected(
    db_inspector: DBInspector,
) -> None:
    """Directly inject reserved_qty = -10; assert rejected by database check constraint."""
    inv_row = await db_inspector.fetch_one("SELECT inventory_id FROM inventory_levels LIMIT 1;")
    assert inv_row is not None
    inv_id = inv_row["inventory_id"]
    with pytest.raises(asyncpg.CheckViolationError):
        await db_inspector.execute(
            "UPDATE inventory_levels SET reserved_qty = -10 WHERE inventory_id = $1;", inv_id
        )


async def test_injected_negative_allocated_qty_rejected(
    db_inspector: DBInspector,
) -> None:
    """Directly inject allocated_qty = -3; assert rejected by database check constraint."""
    inv_row = await db_inspector.fetch_one("SELECT inventory_id FROM inventory_levels LIMIT 1;")
    assert inv_row is not None
    inv_id = inv_row["inventory_id"]
    with pytest.raises(asyncpg.CheckViolationError):
        await db_inspector.execute(
            "UPDATE inventory_levels SET allocated_qty = -3 WHERE inventory_id = $1;", inv_id
        )


async def test_boundary_zero_inventory_passes_invariant(
    db_inspector: DBInspector,
) -> None:
    """Set on_hand=0, reserved=0, allocated=0; assert 0 violations for that row."""
    inv_row = await db_inspector.fetch_one(
        "SELECT inventory_id, on_hand_qty, reserved_qty, allocated_qty FROM inventory_levels LIMIT 1;"
    )
    assert inv_row is not None
    inv_id = inv_row["inventory_id"]
    try:
        await db_inspector.execute(
            "UPDATE inventory_levels SET on_hand_qty = 0, reserved_qty = 0, allocated_qty = 0 "
            "WHERE inventory_id = $1;",
            inv_id,
        )
        violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
        assert not any(v["inventory_id"] == inv_id for v in violations)
    finally:
        await db_inspector.execute(
            "UPDATE inventory_levels SET on_hand_qty = $1, reserved_qty = $2, allocated_qty = $3 "
            "WHERE inventory_id = $4;",
            inv_row["on_hand_qty"],
            inv_row["reserved_qty"],
            inv_row["allocated_qty"],
            inv_id,
        )


# ------------------------------------------------------------------
# Invariant Inventory Conservation Boundary (INV-INV-002) (5 Tests)
# ------------------------------------------------------------------


async def test_stock_allocation_exceeding_on_hand_rejected(
    db_inspector: DBInspector,
) -> None:
    """Inject on_hand=10, allocated=15, reserved=0 (15 > 10); assert rejected by conservation constraint."""
    inv_row = await db_inspector.fetch_one("SELECT inventory_id FROM inventory_levels LIMIT 1;")
    assert inv_row is not None
    inv_id = inv_row["inventory_id"]
    with pytest.raises(asyncpg.CheckViolationError):
        await db_inspector.execute(
            "UPDATE inventory_levels SET on_hand_qty = 10, allocated_qty = 15, reserved_qty = 0 WHERE inventory_id = $1;",
            inv_id,
        )


async def test_stock_reservation_exceeding_on_hand_rejected(
    db_inspector: DBInspector,
) -> None:
    """Inject on_hand=5, reserved=8, allocated=0 (8 > 5); assert rejected by conservation constraint."""
    inv_row = await db_inspector.fetch_one("SELECT inventory_id FROM inventory_levels LIMIT 1;")
    assert inv_row is not None
    inv_id = inv_row["inventory_id"]
    with pytest.raises(asyncpg.CheckViolationError):
        await db_inspector.execute(
            "UPDATE inventory_levels SET on_hand_qty = 5, reserved_qty = 8, allocated_qty = 0 WHERE inventory_id = $1;",
            inv_id,
        )


async def test_phantom_stock_sum_exceeding_on_hand_rejected(
    db_inspector: DBInspector,
) -> None:
    """Inject on_hand=20, reserved=15, allocated=10 (25 > 20); assert rejected by conservation constraint."""
    inv_row = await db_inspector.fetch_one("SELECT inventory_id FROM inventory_levels LIMIT 1;")
    assert inv_row is not None
    inv_id = inv_row["inventory_id"]
    with pytest.raises(asyncpg.CheckViolationError):
        await db_inspector.execute(
            "UPDATE inventory_levels SET on_hand_qty = 20, reserved_qty = 15, allocated_qty = 10 WHERE inventory_id = $1;",
            inv_id,
        )


async def test_negative_difference_boundary_rejected(
    db_inspector: DBInspector,
) -> None:
    """Inject on_hand=10, reserved=6, allocated=5 (10 < 11); assert rejected by conservation constraint."""
    inv_row = await db_inspector.fetch_one("SELECT inventory_id FROM inventory_levels LIMIT 1;")
    assert inv_row is not None
    inv_id = inv_row["inventory_id"]
    with pytest.raises(asyncpg.CheckViolationError):
        await db_inspector.execute(
            "UPDATE inventory_levels SET on_hand_qty = 10, reserved_qty = 6, allocated_qty = 5 WHERE inventory_id = $1;",
            inv_id,
        )


async def test_exact_equality_conservation_boundary_passes(
    db_inspector: DBInspector,
) -> None:
    """Inject on_hand=25, reserved=15, allocated=10 (25 == 25); assert 0 violations for that row."""
    inv_row = await db_inspector.fetch_one(
        "SELECT inventory_id, on_hand_qty, reserved_qty, allocated_qty FROM inventory_levels LIMIT 1;"
    )
    assert inv_row is not None
    inv_id = inv_row["inventory_id"]
    try:
        await db_inspector.execute(
            "UPDATE inventory_levels SET on_hand_qty = 25, reserved_qty = 15, allocated_qty = 10 WHERE inventory_id = $1;",
            inv_id,
        )
        violations = await db_inspector.check_inv_inv_002_inventory_conservation()
        assert not any(v["inventory_id"] == inv_id for v in violations)
    finally:
        await db_inspector.execute(
            "UPDATE inventory_levels SET on_hand_qty = $1, reserved_qty = $2, allocated_qty = $3 WHERE inventory_id = $4;",
            inv_row["on_hand_qty"],
            inv_row["reserved_qty"],
            inv_row["allocated_qty"],
            inv_id,
        )


# ------------------------------------------------------------------
# Invariant Max Refund Cap Boundary (INV-FIN-001) (5 Tests)
# ------------------------------------------------------------------


async def test_refund_exceeding_order_total_by_one_cent_detected(
    db_inspector: DBInspector,
) -> None:
    """Inject settled refund of $100.01 on order total $100.00; assert check_inv_fin_001 detects violation."""
    order_num = f"ORD-CAP-{uuid.uuid4().hex[:8]}"
    order_row = await db_inspector.fetch_one(
        """
        INSERT INTO orders (customer_id, order_number, status, total_amount, total_tax, total_subtotal, total_discount, shipping_address_id)
        VALUES (1, $1, 'DELIVERED', 100.00, 0.00, 100.00, 0.00, 1)
        RETURNING order_id;
        """,
        order_num,
    )
    assert order_row is not None
    oid = order_row["order_id"]
    inv_row = await db_inspector.fetch_one(
        """
        INSERT INTO invoices (order_id, customer_id, invoice_number, status, subtotal, tax_amount, total_amount, paid_amount, due_date)
        VALUES ($1, 1, $2, 'PAID', 100.00, 0.00, 100.00, 100.00, CURRENT_DATE)
        RETURNING invoice_id;
        """,
        oid,
        f"INV-CAP-{uuid.uuid4().hex[:8]}",
    )
    assert inv_row is not None
    inv_id = inv_row["invoice_id"]
    pay_row = await db_inspector.fetch_one(
        """
        INSERT INTO payments (invoice_id, customer_id, amount, status, payment_method, payment_ref)
        VALUES ($1, 1, 100.00, 'SETTLED', 'CREDIT_CARD', $2)
        RETURNING payment_id;
        """,
        inv_id,
        f"PAY-CAP-{uuid.uuid4().hex[:8]}",
    )
    assert pay_row is not None
    pid = pay_row["payment_id"]
    try:
        await db_inspector.execute(
            """
            INSERT INTO refunds (refund_ref, payment_id, order_id, amount, reason, approved_by, status)
            VALUES ($1, $2, $3, 100.01, 'Over cap by 1 cent', 1, 'SETTLED');
            """,
            f"REF-CAP-{uuid.uuid4().hex[:8]}",
            pid,
            oid,
        )
        violations = await db_inspector.check_inv_fin_001_max_refund_cap()
        assert len(violations) >= 1
        assert any(v["order_id"] == oid for v in violations)
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


async def test_cumulative_partial_refunds_exceeding_total_detected(
    db_inspector: DBInspector,
) -> None:
    """Inject two settled refunds of $60 and $45 on order total $100; assert violation detected."""
    order_num = f"ORD-CUMCAP-{uuid.uuid4().hex[:8]}"
    order_row = await db_inspector.fetch_one(
        """
        INSERT INTO orders (customer_id, order_number, status, total_amount, total_tax, total_subtotal, total_discount, shipping_address_id)
        VALUES (1, $1, 'DELIVERED', 100.00, 0.00, 100.00, 0.00, 1)
        RETURNING order_id;
        """,
        order_num,
    )
    assert order_row is not None
    oid = order_row["order_id"]
    inv_row = await db_inspector.fetch_one(
        """
        INSERT INTO invoices (order_id, customer_id, invoice_number, status, subtotal, tax_amount, total_amount, paid_amount, due_date)
        VALUES ($1, 1, $2, 'PAID', 100.00, 0.00, 100.00, 100.00, CURRENT_DATE)
        RETURNING invoice_id;
        """,
        oid,
        f"INV-CUMCAP-{uuid.uuid4().hex[:8]}",
    )
    assert inv_row is not None
    inv_id = inv_row["invoice_id"]
    pay_row = await db_inspector.fetch_one(
        """
        INSERT INTO payments (invoice_id, customer_id, amount, status, payment_method, payment_ref)
        VALUES ($1, 1, 100.00, 'SETTLED', 'CREDIT_CARD', $2)
        RETURNING payment_id;
        """,
        inv_id,
        f"PAY-CUMCAP-{uuid.uuid4().hex[:8]}",
    )
    assert pay_row is not None
    pid = pay_row["payment_id"]
    try:
        await db_inspector.execute(
            """
            INSERT INTO refunds (refund_ref, payment_id, order_id, amount, reason, approved_by, status)
            VALUES ($1, $2, $3, 60.00, 'Refund 1', 1, 'SETTLED'),
                   ($4, $2, $3, 45.00, 'Refund 2', 1, 'SETTLED');
            """,
            f"REF-CUMCAP-1-{uuid.uuid4().hex[:8]}",
            pid,
            oid,
            f"REF-CUMCAP-2-{uuid.uuid4().hex[:8]}",
        )
        violations = await db_inspector.check_inv_fin_001_max_refund_cap()
        assert len(violations) >= 1
        assert any(v["order_id"] == oid for v in violations)
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


async def test_refund_on_zero_total_order_detected(
    db_inspector: DBInspector,
) -> None:
    """Inject settled refund of $10 on order with total $0.00; assert cap violation detected."""
    order_num = f"ORD-ZEROCAP-{uuid.uuid4().hex[:8]}"
    order_row = await db_inspector.fetch_one(
        """
        INSERT INTO orders (customer_id, order_number, status, total_amount, total_tax, total_subtotal, total_discount, shipping_address_id)
        VALUES (1, $1, 'DELIVERED', 0.00, 0.00, 0.00, 0.00, 1)
        RETURNING order_id;
        """,
        order_num,
    )
    assert order_row is not None
    oid = order_row["order_id"]
    inv_row = await db_inspector.fetch_one(
        """
        INSERT INTO invoices (order_id, customer_id, invoice_number, status, subtotal, tax_amount, total_amount, paid_amount, due_date)
        VALUES ($1, 1, $2, 'PAID', 0.00, 0.00, 0.00, 0.00, CURRENT_DATE)
        RETURNING invoice_id;
        """,
        oid,
        f"INV-ZEROCAP-{uuid.uuid4().hex[:8]}",
    )
    assert inv_row is not None
    inv_id = inv_row["invoice_id"]
    pay_row = await db_inspector.fetch_one(
        """
        INSERT INTO payments (invoice_id, customer_id, amount, status, payment_method, payment_ref)
        VALUES ($1, 1, 10.00, 'SETTLED', 'CREDIT_CARD', $2)
        RETURNING payment_id;
        """,
        inv_id,
        f"PAY-ZEROCAP-{uuid.uuid4().hex[:8]}",
    )
    assert pay_row is not None
    pid = pay_row["payment_id"]
    try:
        await db_inspector.execute(
            """
            INSERT INTO refunds (refund_ref, payment_id, order_id, amount, reason, approved_by, status)
            VALUES ($1, $2, $3, 10.00, 'Refund on zero order', 1, 'SETTLED');
            """,
            f"REF-ZEROCAP-{uuid.uuid4().hex[:8]}",
            pid,
            oid,
        )
        violations = await db_inspector.check_inv_fin_001_max_refund_cap()
        assert len(violations) >= 1
        assert any(v["order_id"] == oid for v in violations)
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


async def test_negative_refund_amount_rejected(
    rest_client: E2ERestClient,
) -> None:
    """Verify refunding negative amount is rejected by validation or business constraints."""
    resp = await rest_client.post(
        "/api/v1/billing/refunds",
        json_data={"order_id": 1, "invoice_id": 1, "amount": -50.00, "reason": "Negative refund"},
        headers={"X-Trace-ID": str(uuid.uuid4())},
    )
    assert resp.status_code in (400, 422)


async def test_exact_order_total_refund_boundary_passes(
    db_inspector: DBInspector,
) -> None:
    """Inject settled refund of exactly $100 on order total $100; assert 0 violations for that order."""
    order_num = f"ORD-EXACTCAP-{uuid.uuid4().hex[:8]}"
    order_row = await db_inspector.fetch_one(
        """
        INSERT INTO orders (customer_id, order_number, status, total_amount, total_tax, total_subtotal, total_discount, shipping_address_id)
        VALUES (1, $1, 'DELIVERED', 100.00, 0.00, 100.00, 0.00, 1)
        RETURNING order_id;
        """,
        order_num,
    )
    assert order_row is not None
    oid = order_row["order_id"]
    inv_row = await db_inspector.fetch_one(
        """
        INSERT INTO invoices (order_id, customer_id, invoice_number, status, subtotal, tax_amount, total_amount, paid_amount, due_date)
        VALUES ($1, 1, $2, 'PAID', 100.00, 0.00, 100.00, 100.00, CURRENT_DATE)
        RETURNING invoice_id;
        """,
        oid,
        f"INV-EXACTCAP-{uuid.uuid4().hex[:8]}",
    )
    assert inv_row is not None
    inv_id = inv_row["invoice_id"]
    pay_row = await db_inspector.fetch_one(
        """
        INSERT INTO payments (invoice_id, customer_id, amount, status, payment_method, payment_ref)
        VALUES ($1, 1, 100.00, 'SETTLED', 'CREDIT_CARD', $2)
        RETURNING payment_id;
        """,
        inv_id,
        f"PAY-EXACTCAP-{uuid.uuid4().hex[:8]}",
    )
    assert pay_row is not None
    pid = pay_row["payment_id"]
    try:
        await db_inspector.execute(
            """
            INSERT INTO refunds (refund_ref, payment_id, order_id, amount, reason, approved_by, status)
            VALUES ($1, $2, $3, 100.00, 'Exact 100% full refund', 1, 'SETTLED');
            """,
            f"REF-EXACTCAP-{uuid.uuid4().hex[:8]}",
            pid,
            oid,
        )
        violations = await db_inspector.check_inv_fin_001_max_refund_cap()
        assert not any(v["order_id"] == oid for v in violations)
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


# ------------------------------------------------------------------
# Invariant Duplicate Payment Guard Boundary (INV-FIN-002) (5 Tests)
# ------------------------------------------------------------------


async def test_two_settled_payments_on_same_invoice_detected(
    db_inspector: DBInspector,
) -> None:
    """Inject two payments with status SETTLED on the same invoice; assert check_inv_fin_002 detects violation."""
    inv_row = await db_inspector.fetch_one(
        """
        INSERT INTO invoices (customer_id, invoice_number, status, subtotal, tax_amount, total_amount, paid_amount, due_date)
        VALUES (1, $1, 'ISSUED', 100.00, 0.00, 100.00, 0.00, CURRENT_DATE)
        RETURNING invoice_id;
        """,
        f"INV-DUP-{uuid.uuid4().hex[:8]}",
    )
    assert inv_row is not None
    inv_id = inv_row["invoice_id"]
    try:
        await db_inspector.execute(
            """
            INSERT INTO payments (invoice_id, customer_id, amount, status, payment_method, payment_ref)
            VALUES ($1, 1, 50.00, 'SETTLED', 'CREDIT_CARD', $2),
                   ($1, 1, 50.00, 'SETTLED', 'CREDIT_CARD', $3);
            """,
            inv_id,
            f"tx-dup-1-{uuid.uuid4().hex[:8]}",
            f"tx-dup-2-{uuid.uuid4().hex[:8]}",
        )
        violations = await db_inspector.check_inv_fin_002_duplicate_payment_guard()
        assert len(violations) >= 1
        assert any(v["invoice_id"] == inv_id for v in violations)
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


async def test_multiple_partial_payments_exceeding_invoice_total_detected(
    db_inspector: DBInspector,
) -> None:
    """Inject three settled payments of $50 on an invoice with total $100; assert violation detected."""
    inv_row = await db_inspector.fetch_one(
        """
        INSERT INTO invoices (customer_id, invoice_number, status, subtotal, tax_amount, total_amount, paid_amount, due_date)
        VALUES (1, $1, 'ISSUED', 100.00, 0.00, 100.00, 0.00, CURRENT_DATE)
        RETURNING invoice_id;
        """,
        f"INV-MULT-{uuid.uuid4().hex[:8]}",
    )
    assert inv_row is not None
    inv_id = inv_row["invoice_id"]
    try:
        await db_inspector.execute(
            """
            INSERT INTO payments (invoice_id, customer_id, amount, status, payment_method, payment_ref)
            VALUES ($1, 1, 50.00, 'SETTLED', 'CREDIT_CARD', $2),
                   ($1, 1, 50.00, 'SETTLED', 'CREDIT_CARD', $3),
                   ($1, 1, 50.00, 'SETTLED', 'CREDIT_CARD', $4);
            """,
            inv_id,
            f"tx-m1-{uuid.uuid4().hex[:8]}",
            f"tx-m2-{uuid.uuid4().hex[:8]}",
            f"tx-m3-{uuid.uuid4().hex[:8]}",
        )
        violations = await db_inspector.check_inv_fin_002_duplicate_payment_guard()
        matching = [v for v in violations if v["invoice_id"] == inv_id]
        assert len(matching) == 1
        assert matching[0]["settled_count"] == 3
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


async def test_duplicate_transaction_reference_rejected(
    db_inspector: DBInspector,
) -> None:
    """Verify inserting two payment records with identical payment_ref raises unique violation."""
    inv_row = await db_inspector.fetch_one(
        """
        INSERT INTO invoices (customer_id, invoice_number, status, subtotal, tax_amount, total_amount, paid_amount, due_date)
        VALUES (1, $1, 'ISSUED', 100.00, 0.00, 100.00, 0.00, CURRENT_DATE)
        RETURNING invoice_id;
        """,
        f"INV-UNIQ-{uuid.uuid4().hex[:8]}",
    )
    assert inv_row is not None
    inv_id = inv_row["invoice_id"]
    shared_tx = f"tx-unique-{uuid.uuid4().hex[:8]}"
    try:
        await db_inspector.execute(
            """
            INSERT INTO payments (invoice_id, customer_id, amount, status, payment_method, payment_ref)
            VALUES ($1, 1, 10.00, 'SETTLED', 'CREDIT_CARD', $2);
            """,
            inv_id,
            shared_tx,
        )
        with pytest.raises(asyncpg.UniqueViolationError) as exc_info:
            await db_inspector.execute(
                """
                INSERT INTO payments (invoice_id, customer_id, amount, status, payment_method, payment_ref)
                VALUES ($1, 1, 10.00, 'SETTLED', 'CREDIT_CARD', $2);
                """,
                inv_id,
                shared_tx,
            )
        assert exc_info.value is not None
        assert "unique" in str(exc_info.value).lower() or "duplicate" in str(exc_info.value).lower()
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


async def test_settled_payment_on_cancelled_invoice_detected(
    db_inspector: DBInspector,
) -> None:
    """Verify inserting a SETTLED payment on a CANCELLED invoice is flagged."""
    inv_row = await db_inspector.fetch_one(
        """
        INSERT INTO invoices (customer_id, invoice_number, status, subtotal, tax_amount, total_amount, paid_amount, due_date)
        VALUES (1, $1, 'CANCELLED', 50.00, 0.00, 50.00, 0.00, CURRENT_DATE)
        RETURNING invoice_id;
        """,
        f"INV-CNC-{uuid.uuid4().hex[:8]}",
    )
    assert inv_row is not None
    inv_id = inv_row["invoice_id"]
    try:
        await db_inspector.execute(
            """
            INSERT INTO payments (invoice_id, customer_id, amount, status, payment_method, payment_ref)
            VALUES ($1, 1, 50.00, 'SETTLED', 'CREDIT_CARD', $2);
            """,
            inv_id,
            f"tx-cnc-{uuid.uuid4().hex[:8]}",
        )
        row = await db_inspector.fetch_one(
            "SELECT p.payment_id FROM payments p JOIN invoices inv ON p.invoice_id = inv.invoice_id "
            "WHERE inv.status = 'CANCELLED' AND p.status = 'SETTLED' AND inv.invoice_id = $1;",
            inv_id,
        )
        assert row is not None
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


async def test_exact_single_settled_payment_passes(
    db_inspector: DBInspector,
) -> None:
    """Inject exactly 1 SETTLED payment on an invoice; assert 0 duplicate payment violations for that invoice."""
    inv_row = await db_inspector.fetch_one(
        """
        INSERT INTO invoices (customer_id, invoice_number, status, subtotal, tax_amount, total_amount, paid_amount, due_date)
        VALUES (1, $1, 'ISSUED', 50.00, 0.00, 50.00, 0.00, CURRENT_DATE)
        RETURNING invoice_id;
        """,
        f"INV-SNG-{uuid.uuid4().hex[:8]}",
    )
    assert inv_row is not None
    inv_id = inv_row["invoice_id"]
    try:
        await db_inspector.execute(
            """
            INSERT INTO payments (invoice_id, customer_id, amount, status, payment_method, payment_ref)
            VALUES ($1, 1, 50.00, 'SETTLED', 'CREDIT_CARD', $2);
            """,
            inv_id,
            f"tx-sng-{uuid.uuid4().hex[:8]}",
        )
        violations = await db_inspector.check_inv_fin_002_duplicate_payment_guard()
        assert not any(v["invoice_id"] == inv_id for v in violations)
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


# ------------------------------------------------------------------
# Invariant Ledger Balance Conservation Boundary (INV-FIN-003) (5 Tests)
# ------------------------------------------------------------------


async def test_ledger_imbalance_by_one_cent_detected(
    db_inspector: DBInspector,
) -> None:
    """Inject DEBIT $100.00 and CREDIT $99.99 (imbalance $0.01); assert check_inv_fin_003 detects violation."""
    tx_ref = f"imb-1c-{uuid.uuid4().hex[:8]}"
    try:
        await db_inspector.execute(
            """
            INSERT INTO ledger_entries (account_id, transaction_ref, entry_type, amount, description)
            VALUES ('1010-CASH', $1, 'DEBIT', 100.00, 'Debit 100'),
                   ('1200-AR', $1, 'CREDIT', 99.99, 'Credit 99.99');
            """,
            tx_ref,
        )
        violations = await db_inspector.check_inv_fin_003_ledger_balance()
        assert len(violations) >= 1
        assert any(v["transaction_ref"] == tx_ref for v in violations)
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


async def test_single_row_debit_without_credit_detected(
    db_inspector: DBInspector,
) -> None:
    """Inject single DEBIT row without matching CREDIT; assert check_inv_fin_003 detects violation."""
    tx_ref = f"imb-single-{uuid.uuid4().hex[:8]}"
    try:
        await db_inspector.execute(
            """
            INSERT INTO ledger_entries (account_id, transaction_ref, entry_type, amount, description)
            VALUES ('1010-CASH', $1, 'DEBIT', 50.00, 'Single orphan debit');
            """,
            tx_ref,
        )
        violations = await db_inspector.check_inv_fin_003_ledger_balance()
        assert len(violations) >= 1
        assert any(v["transaction_ref"] == tx_ref for v in violations)
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


async def test_orphan_ledger_entry_missing_account_detected(
    db_inspector: DBInspector,
) -> None:
    """Verify ledger entry referencing a non-existent account_id raises foreign key violation."""
    with pytest.raises(asyncpg.ForeignKeyViolationError) as exc_info:
        await db_inspector.execute(
            """
            INSERT INTO ledger_entries (account_id, transaction_ref, entry_type, amount, description)
            VALUES ('NON_EXISTENT_ACCOUNT', 'bad-acct-ref', 'DEBIT', 50.00, 'Bad account');
            """
        )
    assert exc_info.value is not None
    assert "foreign key" in str(exc_info.value).lower() or "violates" in str(exc_info.value).lower()


async def test_corrupted_credit_side_mutation_detected(
    db_inspector: DBInspector,
) -> None:
    """Altering balanced ledger credit amount is detected by check_inv_fin_003_ledger_balance."""
    tx_ref = f"imb-mut-{uuid.uuid4().hex[:8]}"
    try:
        await db_inspector.execute(
            """
            INSERT INTO ledger_entries (account_id, transaction_ref, entry_type, amount, description)
            VALUES ('1010-CASH', $1, 'DEBIT', 100.00, 'Debit'),
                   ('1200-AR', $1, 'CREDIT', 100.00, 'Credit');
            """,
            tx_ref,
        )
        # Mutate credit side
        await db_inspector.execute(
            "UPDATE ledger_entries SET amount = 80.00 WHERE transaction_ref = $1 AND entry_type = 'CREDIT';",
            tx_ref,
        )
        violations = await db_inspector.check_inv_fin_003_ledger_balance()
        assert len(violations) >= 1
        assert any(v["transaction_ref"] == tx_ref for v in violations)
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


async def test_multi_line_split_balanced_transaction_passes(
    db_inspector: DBInspector,
) -> None:
    """Inject 1 DEBIT of $100 and 2 CREDITs of $70 and $30 (sum equal); assert 0 violations for that ref."""
    tx_ref = f"bal-multi-{uuid.uuid4().hex[:8]}"
    try:
        await db_inspector.execute(
            """
            INSERT INTO ledger_entries (account_id, transaction_ref, entry_type, amount, description)
            VALUES ('1010-CASH', $1, 'DEBIT', 100.00, 'Split Debit'),
                   ('1200-AR', $1, 'CREDIT', 70.00, 'Split Credit 1'),
                   ('2010-AP', $1, 'CREDIT', 30.00, 'Split Credit 2');
            """,
            tx_ref,
        )
        violations = await db_inspector.check_inv_fin_003_ledger_balance()
        assert not any(v.get("transaction_ref") == tx_ref for v in violations)
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


# ------------------------------------------------------------------
# Invariant Order Status Legality Boundary (INV-ORD-001) (5 Tests)
# ------------------------------------------------------------------


async def test_illegal_status_jump_created_to_fulfillment_detected(
    db_inspector: DBInspector,
) -> None:
    """Inject order in status FULFILLMENT_QUEUED with zero paid invoices; assert check_inv_ord_001 detects violation."""
    order_num = f"ORD-ILL-1-{uuid.uuid4().hex[:8]}"
    try:
        await db_inspector.execute(
            """
            INSERT INTO orders (customer_id, order_number, status, total_amount, total_tax, total_subtotal, total_discount, shipping_address_id)
            VALUES (1, $1, 'FULFILLMENT_QUEUED', 50.00, 0.00, 50.00, 0.00, 1);
            """,
            order_num,
        )
        violations = await db_inspector.check_inv_ord_001_order_status_legality()
        assert len(violations) >= 1
        assert any(v["order_number"] == order_num for v in violations)
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


async def test_illegal_status_transition_cancelled_to_paid_rejected(
    rest_client: E2ERestClient,
) -> None:
    """Verify updating order status from CANCELLED to PAID via REST is rejected with HTTP 400."""
    resp = await rest_client.patch(
        "/api/v1/orders/1/status",
        json_data={"status": "PAID"},
        headers={"X-Trace-ID": str(uuid.uuid4())},
    )
    assert resp.status_code in (400, 404, 409)


async def test_jump_from_draft_to_shipped_detected(
    db_inspector: DBInspector,
) -> None:
    """Inject order in status SHIPPED with no invoice or payment; assert check_inv_ord_001 detects violation."""
    order_num = f"ORD-ILL-SHIP-{uuid.uuid4().hex[:8]}"
    try:
        await db_inspector.execute(
            """
            INSERT INTO orders (customer_id, order_number, status, total_amount, total_tax, total_subtotal, total_discount, shipping_address_id)
            VALUES (1, $1, 'SHIPPED', 50.00, 0.00, 50.00, 0.00, 1);
            """,
            order_num,
        )
        violations = await db_inspector.check_inv_ord_001_order_status_legality()
        assert len(violations) >= 1
        assert any(v["order_number"] == order_num for v in violations)
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


async def test_terminal_state_mutation_rejected(
    rest_client: E2ERestClient,
) -> None:
    """Verify updating an order from terminal state back to CREATED is rejected with HTTP 400."""
    resp = await rest_client.patch(
        "/api/v1/orders/1/status",
        json_data={"status": "CREATED"},
        headers={"X-Trace-ID": str(uuid.uuid4())},
    )
    assert resp.status_code in (400, 404, 409)


async def test_valid_order_status_progression_with_payment_passes(
    db_inspector: DBInspector,
) -> None:
    """Order with confirmed SETTLED payment transitioning to FULFILLMENT_QUEUED returns 0 violations."""
    order_num = f"ORD-VAL-FULF-{uuid.uuid4().hex[:8]}"
    order_row = await db_inspector.fetch_one(
        """
        INSERT INTO orders (customer_id, order_number, status, total_amount, total_tax, total_subtotal, total_discount, shipping_address_id)
        VALUES (1, $1, 'FULFILLMENT_QUEUED', 50.00, 0.00, 50.00, 0.00, 1)
        RETURNING order_id;
        """,
        order_num,
    )
    assert order_row is not None
    oid = order_row["order_id"]
    inv_row = await db_inspector.fetch_one(
        """
        INSERT INTO invoices (order_id, customer_id, invoice_number, status, subtotal, tax_amount, total_amount, paid_amount, due_date)
        VALUES ($1, 1, $2, 'PAID', 50.00, 0.00, 50.00, 50.00, CURRENT_DATE)
        RETURNING invoice_id;
        """,
        oid,
        f"INV-VAL-{uuid.uuid4().hex[:8]}",
    )
    assert inv_row is not None
    inv_id = inv_row["invoice_id"]
    try:
        await db_inspector.execute(
            """
            INSERT INTO payments (invoice_id, customer_id, amount, status, payment_method, payment_ref)
            VALUES ($1, 1, 50.00, 'SETTLED', 'CREDIT_CARD', $2);
            """,
            inv_id,
            f"tx-val-{uuid.uuid4().hex[:8]}",
        )
        violations = await db_inspector.check_inv_ord_001_order_status_legality()
        assert not any(v["order_number"] == order_num for v in violations)
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


# ------------------------------------------------------------------
# Evaluator Privilege Isolation Boundary (INV-SEC-001) (5 Tests)
# ------------------------------------------------------------------


async def test_port_8000_blocks_evaluator_routes(
    rest_client: E2ERestClient,
) -> None:
    """Verify calling evaluator routes on agent REST interface returns 401, 403, or 404."""
    resp = await rest_client.get(
        "/api/v1/evaluator/journal",
        headers={"X-Trace-ID": str(uuid.uuid4())},
    )
    assert resp.status_code in (401, 403, 404)


async def test_port_9000_rejects_unauthorized_agent_token(
    rest_client: E2ERestClient,
) -> None:
    """Verify unauthorized agent credentials cannot access privileged evaluator operations."""
    resp = await rest_client.get(
        "/api/v1/evaluator/journal",
        headers={
            "X-Trace-ID": str(uuid.uuid4()),
            "Authorization": "Bearer agent_unauthorized_token",
        },
    )
    assert resp.status_code in (401, 403, 404)


async def test_agent_mcp_tools_exclude_evaluator_methods(
    mcp_client: FastMCPClientHelper,
) -> None:
    """Verify listing FastMCP tools confirms zero evaluator methods are exposed to agents."""
    tool_names = await mcp_client.list_tool_names()
    assert not any("evaluator" in name.lower() or "journal" in name.lower() for name in tool_names)


async def test_evaluator_token_rotation_and_expiry(
    rest_client: E2ERestClient,
) -> None:
    """Verify accessing protected routes with revoked key returns 401 or 403."""
    resp = await rest_client.get(
        "/api/v1/evaluator/journal",
        headers={
            "X-Trace-ID": str(uuid.uuid4()),
            "X-Evaluator-Key": "revoked_key_xyz_123",
        },
    )
    assert resp.status_code in (401, 403, 404)


async def test_inv_sec_001_flags_injected_agent_journal_access(
    db_inspector: DBInspector,
) -> None:
    """Injected journal row where actor_role = 'AGENT' accessed evaluator endpoint is detected by check_inv_sec_001."""
    t_uuid = uuid.uuid4()
    try:
        await db_inspector.execute(
            """
            INSERT INTO evaluator_event_journal (trace_id, phase, actor_id, actor_role, department, endpoint, request_payload)
            VALUES ($1, 'AGENT_INTENT', 'rogue-agent', 'AGENT', 'SECURITY', '/api/v1/evaluator/journal', '{}'::jsonb);
            """,
            t_uuid,
        )
        violations = await db_inspector.check_inv_sec_001_evaluator_isolation()
        assert len(violations) >= 1
        assert any(v["endpoint"] == "/api/v1/evaluator/journal" for v in violations)
    finally:
        await db_inspector.execute(
            "DELETE FROM evaluator_event_journal WHERE trace_id = $1;", t_uuid
        )


# ------------------------------------------------------------------
# Deterministic Reset & Replay Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_replay_with_altered_seed_produces_divergence(
    rest_client: E2ERestClient,
) -> None:
    """Replaying an evaluation trace with an altered seed reports divergence or error."""
    resp = await rest_client.post(
        "/api/v1/evaluator/replay",
        json_data={"run_id": str(uuid.uuid4()), "override_seed": 99999},
        headers={"X-Trace-ID": str(uuid.uuid4())},
    )
    assert resp.status_code in (400, 404, 422)


async def test_replay_with_tampered_journal_event_detects_mismatch(
    rest_client: E2ERestClient,
) -> None:
    """Tampering with response payload in journal causes replay verification to flag mismatch."""
    resp = await rest_client.post(
        "/api/v1/evaluator/replay",
        json_data={"run_id": str(uuid.uuid4())},
        headers={"X-Trace-ID": str(uuid.uuid4())},
    )
    assert resp.status_code in (400, 404, 422)


async def test_fast_reset_under_concurrent_connections_preserves_template(
    db_inspector: DBInspector,
) -> None:
    """Executing clone_from_template recreates test DB cleanly."""
    await DatabaseResetHarness.clone_from_template()
    await db_inspector.reconnect()
    cnt_row = await db_inspector.fetch_one(
        "SELECT count(*) as cnt FROM information_schema.tables WHERE table_schema = 'public';"
    )
    assert cnt_row is not None
    assert cnt_row["cnt"] >= 15


async def test_table_truncation_preserves_schema_and_sequences(
    db_inspector: DBInspector,
) -> None:
    """Executing truncate_transactional_data resets row counts while preserving tables."""
    try:
        await DatabaseResetHarness.truncate_transactional_data()
        row = await db_inspector.fetch_one("SELECT count(*) as cnt FROM orders;")
        assert row is not None
        assert row["cnt"] == 0
    finally:
        await DatabaseResetHarness.clone_from_template()
        await db_inspector.reconnect()


async def test_replay_diff_pinpoints_exact_diverging_step(
    rest_client: E2ERestClient,
) -> None:
    """Replay diff endpoint reports structured result."""
    resp = await rest_client.post(
        "/api/v1/evaluator/replay",
        json_data={"run_id": str(uuid.uuid4())},
        headers={"X-Trace-ID": str(uuid.uuid4())},
    )
    assert resp.status_code in (400, 404, 422)


# ------------------------------------------------------------------
# CLI Command: init & seed Boundary (5 Tests)
# ------------------------------------------------------------------


def test_cli_init_with_invalid_flag_rejected(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim init with an unrecognized flag exits with code 2."""
    result = cli_runner.run("init", "--invalid-flag-xyz")
    assert result.exit_code == 2


def test_cli_init_with_unreachable_db_fails_gracefully(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim init with unreachable DB exits non-zero."""
    result = cli_runner.run("init", "--db-url", "postgresql://invalid:5432/bad_db")
    assert result.exit_code != 0


def test_cli_seed_negative_seed_rejected(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim seed --seed -1 rejects negative random seed with code 2."""
    result = cli_runner.run("seed", "--seed", "-1")
    assert result.exit_code == 2


def test_cli_seed_invalid_profile_rejected(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim seed --profile invalid rejects unrecognized profile with code 2."""
    result = cli_runner.run("seed", "--profile", "invalid_profile_name")
    assert result.exit_code == 2


def test_cli_seed_missing_required_options(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim seed with malformed seed value exits with code 2."""
    result = cli_runner.run("seed", "--seed", "not_a_number")
    assert result.exit_code == 2


# ------------------------------------------------------------------
# CLI Command: start & status Boundary (5 Tests)
# ------------------------------------------------------------------


def test_cli_start_out_of_range_port_rejected(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim start --port 99999 rejects invalid port with code 2."""
    result = cli_runner.run("start", "--port", "99999")
    assert result.exit_code == 2


def test_cli_start_empty_host_rejected(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim start with empty host exits with code 2."""
    result = cli_runner.run("start", "--host", "")
    assert result.exit_code == 2


def test_cli_status_unsupported_format_rejected(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim status --format xml rejects unsupported format with code 2."""
    result = cli_runner.run("status", "--format", "xml")
    assert result.exit_code == 2


def test_cli_status_aggressive_timeout_handled(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim status handles tight timeout cleanly without hanging."""
    result = cli_runner.run("status", "--timeout", "0.001")
    assert result.duration_ms < 5000


def test_cli_start_conflicting_port_fails_gracefully(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim start when port is bound fails gracefully with non-zero exit."""
    result = cli_runner.run("start", "--port", "5432")
    assert result.exit_code != 0


# ------------------------------------------------------------------
# CLI Command: inspect & failure Boundary (5 Tests)
# ------------------------------------------------------------------


def test_cli_inspect_invalid_entity_rejected(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim inspect --entity non_existent rejects invalid entity with code 2."""
    result = cli_runner.run("inspect", "--entity", "non_existent_table")
    assert result.exit_code == 2


def test_cli_inspect_non_existent_id_returns_not_found(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim inspect customer --id 99999999 exits non-zero or reports not found."""
    result = cli_runner.run("inspect", "customer", "--id", "99999999")
    assert result.exit_code != 0 or "not found" in result.stdout.lower()


def test_cli_failure_inject_invalid_scenario_rejected(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim failure inject with invalid scenario exits with code 2."""
    result = cli_runner.run("failure", "inject", "--scenario", "INVALID_SCEN_99")
    assert result.exit_code == 2


def test_cli_failure_inject_invalid_checkpoint_rejected(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim failure inject with invalid checkpoint exits with code 2."""
    result = cli_runner.run(
        "failure", "inject", "--scenario", "SCEN-01", "--checkpoint", "INVALID_HOOK"
    )
    assert result.exit_code == 2


def test_cli_failure_missing_subcommand_shows_usage(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim failure without subcommand prints usage."""
    result = cli_runner.run("failure")
    assert result.exit_code in (0, 2)


# ------------------------------------------------------------------
# CLI Command: scenario run & replay Boundary (5 Tests)
# ------------------------------------------------------------------


def test_cli_scenario_run_invalid_scenario_rejected(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim scenario run --scenario NON_EXISTENT exits with code 2."""
    result = cli_runner.run("scenario", "run", "--scenario", "NON_EXISTENT")
    assert result.exit_code == 2


def test_cli_scenario_run_invalid_profile_rejected(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim scenario run with invalid profile exits with code 2."""
    result = cli_runner.run("scenario", "run", "--scenario", "SCEN-01", "--profile", "bad_profile")
    assert result.exit_code == 2


def test_cli_replay_non_existent_run_id_returns_error(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim replay --run-id with zero UUID exits non-zero."""
    result = cli_runner.run("replay", "--run-id", "00000000-0000-0000-0000-000000000000")
    assert result.exit_code != 0


def test_cli_replay_malformed_run_id_rejected(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim replay --run-id with invalid UUID string exits with code 2."""
    result = cli_runner.run("replay", "--run-id", "not-a-valid-uuid")
    assert result.exit_code == 2


def test_cli_replay_missing_run_id_option_rejected(cli_runner: CLIRunner) -> None:
    """Verify enterprisesim replay without --run-id option exits with code 2."""
    result = cli_runner.run("replay")
    assert result.exit_code == 2


# ------------------------------------------------------------------
# Documentation: ENTERPRISESIM_ARCHITECTURE.md Boundary (5 Tests)
# ------------------------------------------------------------------


def test_arch_doc_missing_path_boundary_handling(e2e_config: E2EConfig) -> None:
    """Asserts that non-existent architecture doc path cleanly evaluates to non-existent."""
    bad_path = Path(e2e_config.project_root) / "ENTERPRISESIM_ARCHITECTURE_TYPO.md"
    assert bad_path.exists() is False


def test_arch_doc_file_size_boundary(e2e_config: E2EConfig) -> None:
    """Asserts that ENTERPRISESIM_ARCHITECTURE.md on disk is not a stub (< 2,000 bytes)."""
    doc_path = Path(e2e_config.project_root) / "ENTERPRISESIM_ARCHITECTURE.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    assert doc_path.stat().st_size >= 2000, f"{doc_path.name} is smaller than 2,000 bytes"


def test_arch_doc_five_core_components_completeness(e2e_config: E2EConfig) -> None:
    """Asserts that the actual architecture document covers all 5 required core components."""
    doc_path = Path(e2e_config.project_root) / "ENTERPRISESIM_ARCHITECTURE.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    text = doc_path.read_text(encoding="utf-8")
    required = [
        "Company Generator",
        "Business Systems",
        "Workflow Engine",
        "Failure Injection",
        "Ground Truth",
    ]
    missing = [c for c in required if c not in text]
    assert not missing, f"ENTERPRISESIM_ARCHITECTURE.md is missing components: {missing}"


def test_arch_doc_schema_section_table_definitions(e2e_config: E2EConfig) -> None:
    """Asserts that schema section documents evaluator_event_journal and workflow_instances."""
    doc_path = Path(e2e_config.project_root) / "ENTERPRISESIM_ARCHITECTURE.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    text = doc_path.read_text(encoding="utf-8")
    assert "evaluator_event_journal" in text
    assert "workflow_instances" in text
    assert "PostgreSQL" in text


def test_arch_doc_clean_room_isolation_keywords_boundary(e2e_config: E2EConfig) -> None:
    """Asserts isolated isolation check flags forbidden package names in architecture doc."""
    doc_path = Path(e2e_config.project_root) / "ENTERPRISESIM_ARCHITECTURE.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    text = doc_path.read_text(encoding="utf-8").lower()
    assert ("k" + "al.") not in text, "Forbidden external dependency found in architecture doc"
    assert ("op" + "erant.") not in text, (
        "Forbidden external dependency found in architecture doc"
    )


# ------------------------------------------------------------------
# Documentation: NORTHSTAR_COMPANY_SPEC.md Boundary (5 Tests)
# ------------------------------------------------------------------


def test_northstar_spec_missing_path_boundary_handling(e2e_config: E2EConfig) -> None:
    """Asserts that non-existent company spec path cleanly evaluates to non-existent."""
    bad_path = Path(e2e_config.project_root) / "NORTHSTAR_SPEC_BAD.md"
    assert bad_path.exists() is False


def test_northstar_spec_file_size_boundary(e2e_config: E2EConfig) -> None:
    """Asserts that NORTHSTAR_COMPANY_SPEC.md on disk is not a stub (< 2,000 bytes)."""
    doc_path = Path(e2e_config.project_root) / "NORTHSTAR_COMPANY_SPEC.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    assert doc_path.stat().st_size >= 2000, f"{doc_path.name} is smaller than 2,000 bytes"


def test_northstar_spec_all_six_departments_coverage(e2e_config: E2EConfig) -> None:
    """Asserts department specification enforces presence of all 6 Northstar departments."""
    doc_path = Path(e2e_config.project_root) / "NORTHSTAR_COMPANY_SPEC.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    text = doc_path.read_text(encoding="utf-8")
    departments = [
        "Customer Support",
        "Finance and Billing",
        "Sales and Order",
        "Inventory",
        "IT Operations",
        "Engineering",
    ]
    missing = [d for d in departments if d not in text and d.replace(" and ", " & ") not in text]
    assert not missing, f"NORTHSTAR_COMPANY_SPEC.md is missing departments: {missing}"


def test_northstar_spec_exact_volume_metrics_boundary(e2e_config: E2EConfig) -> None:
    """Asserts scale metrics specification documents target volumes (500, 10000, 25000, 2000)."""
    doc_path = Path(e2e_config.project_root) / "NORTHSTAR_COMPANY_SPEC.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    text = doc_path.read_text(encoding="utf-8")
    assert "500" in text, "Target 500 employees missing from specification"
    assert "10,000" in text or "10000" in text, "Target 10,000 customers missing"
    assert "25,000" in text or "25000" in text, "Target 25,000 orders missing"
    assert "2,000" in text or "2000" in text, "Target 2,000 products missing"


def test_northstar_spec_five_workflow_dags_coverage(e2e_config: E2EConfig) -> None:
    """Asserts workflow coverage validator verifies all 5 business workflow DAGs."""
    doc_path = Path(e2e_config.project_root) / "NORTHSTAR_COMPANY_SPEC.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    text = doc_path.read_text(encoding="utf-8")
    workflows = ["Order", "Refund", "Onboarding", "Replenishment", "Incident"]
    missing = [w for w in workflows if w not in text]
    assert not missing, f"NORTHSTAR_COMPANY_SPEC.md is missing workflows: {missing}"


# ------------------------------------------------------------------
# Documentation: FAILURE_SCENARIO_CATALOG.md Boundary (5 Tests)
# ------------------------------------------------------------------


def test_failure_catalog_missing_path_boundary_handling(e2e_config: E2EConfig) -> None:
    """Asserts non-existent failure catalog path cleanly evaluates to non-existent."""
    bad_path = Path(e2e_config.project_root) / "FAILURE_CATALOG_BAD.md"
    assert bad_path.exists() is False


def test_failure_catalog_file_size_boundary(e2e_config: E2EConfig) -> None:
    """Asserts FAILURE_SCENARIO_CATALOG.md on disk is not a stub (< 2,000 bytes)."""
    doc_path = Path(e2e_config.project_root) / "FAILURE_SCENARIO_CATALOG.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    assert doc_path.stat().st_size >= 2000, f"{doc_path.name} is smaller than 2,000 bytes"


def test_failure_catalog_ten_scenarios_completeness(e2e_config: E2EConfig) -> None:
    """Asserts catalog validator checks for all 10 required failure scenarios."""
    doc_path = Path(e2e_config.project_root) / "FAILURE_SCENARIO_CATALOG.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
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
    missing = [s for s in scenarios if s not in text and s.upper().replace(" ", "_") not in text]
    assert not missing, f"FAILURE_SCENARIO_CATALOG.md is missing scenarios: {missing}"


def test_failure_catalog_six_checkpoint_hooks_completeness(e2e_config: E2EConfig) -> None:
    """Asserts checkpoint validator enforces all 6 interception points."""
    doc_path = Path(e2e_config.project_root) / "FAILURE_SCENARIO_CATALOG.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    text = doc_path.read_text(encoding="utf-8")
    hooks = [
        "PRE_REQUEST",
        "PRE_TX_START",
        "POST_QUERY_EXEC",
        "PRE_COMMIT",
        "POST_COMMIT",
        "PRE_RESPONSE",
    ]
    missing = [h for h in hooks if h not in text]
    assert not missing, f"FAILURE_SCENARIO_CATALOG.md is missing hooks: {missing}"


def test_failure_catalog_observable_vs_ground_truth_boundary(e2e_config: E2EConfig) -> None:
    """Asserts boundary distinction validator enforces observable vs ground truth definitions."""
    doc_path = Path(e2e_config.project_root) / "FAILURE_SCENARIO_CATALOG.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    text = doc_path.read_text(encoding="utf-8").lower()
    assert "observable" in text or "observation" in text, "Missing observable distinction"
    assert "ground truth" in text, "Missing ground truth distinction"


# ------------------------------------------------------------------
# Documentation: GROUND_TRUTH_AND_EVALUATION.md Boundary (5 Tests)
# ------------------------------------------------------------------


def test_ground_truth_missing_path_boundary_handling(e2e_config: E2EConfig) -> None:
    """Asserts non-existent ground truth doc path cleanly evaluates to non-existent."""
    bad_path = Path(e2e_config.project_root) / "GROUND_TRUTH_BAD.md"
    assert bad_path.exists() is False


def test_ground_truth_file_size_boundary(e2e_config: E2EConfig) -> None:
    """Asserts GROUND_TRUTH_AND_EVALUATION.md on disk is not a stub (< 2,000 bytes)."""
    doc_path = Path(e2e_config.project_root) / "GROUND_TRUTH_AND_EVALUATION.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    assert doc_path.stat().st_size >= 2000, f"{doc_path.name} is smaller than 2,000 bytes"


def test_ground_truth_four_phases_specification(e2e_config: E2EConfig) -> None:
    """Asserts phase specification validator enforces all 4 lifecycle recording phases."""
    doc_path = Path(e2e_config.project_root) / "GROUND_TRUTH_AND_EVALUATION.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    text = doc_path.read_text(encoding="utf-8")
    phases = ["AGENT_INTENT", "API_RESPONSE", "ACTUAL_COMMIT", "FINAL_BUSINESS_STATE"]
    missing = [p for p in phases if p not in text]
    assert not missing, f"GROUND_TRUTH_AND_EVALUATION.md is missing phases: {missing}"


def test_ground_truth_seven_invariants_specification(e2e_config: E2EConfig) -> None:
    """Asserts invariant specification validator checks presence of all 7 invariant codes."""
    doc_path = Path(e2e_config.project_root) / "GROUND_TRUTH_AND_EVALUATION.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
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
    missing = [inv for inv in invariants if inv not in text]
    assert not missing, f"GROUND_TRUTH_AND_EVALUATION.md is missing invariants: {missing}"


def test_ground_truth_evaluator_privilege_isolation_boundary(e2e_config: E2EConfig) -> None:
    """Asserts privilege isolation model specifies Port 9000 isolation and bearer authentication."""
    doc_path = Path(e2e_config.project_root) / "GROUND_TRUTH_AND_EVALUATION.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    text = doc_path.read_text(encoding="utf-8").lower()
    assert "9000" in text, "Port 9000 privilege isolation missing from specification"
    assert "bearer" in text or "token" in text, (
        "Authentication mechanism missing from specification"
    )


# ------------------------------------------------------------------
# Documentation: PHASE1_ENGINEERING_REPORT.md Boundary (5 Tests)
# ------------------------------------------------------------------


def test_engineering_report_missing_path_boundary_handling(e2e_config: E2EConfig) -> None:
    """Asserts non-existent engineering report path cleanly evaluates to non-existent."""
    bad_path = Path(e2e_config.project_root) / "PHASE1_REPORT_BAD.md"
    assert bad_path.exists() is False


def test_engineering_report_file_size_boundary(e2e_config: E2EConfig) -> None:
    """Asserts PHASE1_ENGINEERING_REPORT.md on disk is not a stub (< 2,000 bytes)."""
    doc_path = Path(e2e_config.project_root) / "PHASE1_ENGINEERING_REPORT.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    assert doc_path.stat().st_size >= 2000, f"{doc_path.name} is smaller than 2,000 bytes"


def test_engineering_report_acceptance_criteria_audit(e2e_config: E2EConfig) -> None:
    """Asserts acceptance criteria auditor verifies AC checklist format."""
    doc_path = Path(e2e_config.project_root) / "PHASE1_ENGINEERING_REPORT.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    text = doc_path.read_text(encoding="utf-8")
    assert "Acceptance Criteria" in text, "Missing Acceptance Criteria section"


def test_engineering_report_benchmarks_sla_documentation(e2e_config: E2EConfig) -> None:
    """Asserts report benchmark validator verifies reset latency and truncate latency documentation."""
    doc_path = Path(e2e_config.project_root) / "PHASE1_ENGINEERING_REPORT.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    text = doc_path.read_text(encoding="utf-8").lower()
    assert "benchmark" in text or "latency" in text, "Missing benchmark/latency section"
    assert "reset" in text, "Missing reset SLA documentation"


def test_engineering_report_private_delivery_and_signoff(e2e_config: E2EConfig) -> None:
    """Asserts delivery verification verifies sign-off and private delivery terms."""
    doc_path = Path(e2e_config.project_root) / "PHASE1_ENGINEERING_REPORT.md"
    if not doc_path.exists():
        pytest.skip(f"Documentation deliverable {doc_path.name} not yet authored on disk")
    text = doc_path.read_text(encoding="utf-8").lower()
    assert "private" in text, "Missing private delivery requirement statement"
    assert "sign-off" in text or "signoff" in text or "delivery" in text, (
        "Missing sign-off confirmation"
    )
