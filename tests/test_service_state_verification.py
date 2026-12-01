"""Tests for order-invoice invariant join accuracy, line-item ordering, and service state inspection helpers."""

from __future__ import annotations

import uuid

import pytest
from fastmcp import FastMCP

from tests.e2e.helpers.db_inspector import DBInspector
from tests.e2e.helpers.mcp_client import FastMCPClientHelper
from tests.e2e.helpers.state_reset import TRANSACTIONAL_TABLES, DatabaseResetHarness


@pytest.fixture
async def inspector():
    insp = DBInspector()
    await insp.connect()
    yield insp
    await insp.close()


async def _get_or_create_customer_and_address(conn) -> tuple[int, int]:
    """Helper to obtain or create baseline customer and shipping address."""
    cust_row = await conn.fetchrow("SELECT customer_id FROM customers LIMIT 1")
    if cust_row:
        cust_id = cust_row["customer_id"]
    else:
        cust_id = await conn.fetchval("""
            INSERT INTO customers (external_ref, first_name, last_name, email, tier, status)
            VALUES ('cust-stress-default', 'stress', 'Tester', 'stress@test.com', 'STANDARD', 'ACTIVE')
            RETURNING customer_id
        """)

    addr_row = await conn.fetchrow(
        "SELECT address_id FROM customer_addresses WHERE customer_id = $1 LIMIT 1", cust_id
    )
    if addr_row:
        addr_id = addr_row["address_id"]
    else:
        addr_id = await conn.fetchval(
            """
            INSERT INTO customer_addresses (customer_id, type, street1, city, state, postal_code, country, is_default)
            VALUES ($1, 'SHIPPING', '100 stress Way', 'Austin', 'TX', '78701', 'US', true)
            RETURNING address_id
        """,
            cust_id,
        )
    return cust_id, addr_id


async def _get_or_create_product(conn) -> int:
    """Helper to obtain or create baseline product."""
    prod_row = await conn.fetchrow("SELECT product_id FROM products LIMIT 1")
    if prod_row:
        return prod_row["product_id"]
    return await conn.fetchval("""
        INSERT INTO products (sku, title, category, unit_cost, retail_price, reorder_threshold, reorder_quantity)
        VALUES ('SKU-stress-01', 'stress Product', 'GENERAL', 10.00, 20.00, 5, 20)
        RETURNING product_id
    """)


async def _get_or_create_service(conn) -> str:
    """Helper to obtain or create baseline IT service."""
    svc_row = await conn.fetchrow("SELECT service_id FROM it_services LIMIT 1")
    if svc_row:
        return svc_row["service_id"]
    return await conn.fetchval("""
        INSERT INTO it_services (service_id, name, tier, current_status)
        VALUES ('SVC-stress-01', 'stress Service', 'TIER_1', 'HEALTHY')
        RETURNING service_id
    """)


# ------------------------------------------------------------------
# 1. EMPIRICAL CHALLENGE: INV-ORD-001 Relational Join Correctness
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inv_ord_001_no_false_positive_when_order_id_differs_from_invoice_id(
    inspector: DBInspector,
):
    """
    Adversarial Attack: Create an order with order_id that strictly differs from invoice_id.
    Under the old flawed query `o.order_id NOT IN (SELECT p.invoice_id ...)`, this was falsely flagged.
    Remediated join MUST report 0 violations for this order.
    """
    async with inspector.pool.acquire() as conn:
        cust_id, addr_id = await _get_or_create_customer_and_address(conn)

        # Create Order (status SHIPPED)
        order_id = await conn.fetchval(
            """
            INSERT INTO orders (order_number, customer_id, shipping_address_id, total_subtotal, total_tax, total_discount, total_amount, status)
            VALUES ($1, $2, $3, 100.00, 0, 0, 100.00, 'SHIPPED')
            RETURNING order_id
        """,
            f"ORD-ADV-{uuid.uuid4().hex[:8]}",
            cust_id,
            addr_id,
        )

        # Force invoice_id sequence offset by inserting multiple dummy invoices
        for _ in range(5):
            await conn.fetchval(
                """
                INSERT INTO invoices (invoice_number, order_id, customer_id, subtotal, tax_amount, total_amount, paid_amount, status, due_date)
                VALUES ($1, $2, $3, 10, 0, 10, 0, 'DRAFT', CURRENT_DATE)
                RETURNING invoice_id
            """,
                f"INV-DUMMY-{uuid.uuid4().hex[:8]}",
                order_id,
                cust_id,
            )

        # Real invoice for this order
        real_inv_id = await conn.fetchval(
            """
            INSERT INTO invoices (invoice_number, order_id, customer_id, subtotal, tax_amount, total_amount, paid_amount, status, due_date)
            VALUES ($1, $2, $3, 100.00, 0, 100.00, 100.00, 'PAID', CURRENT_DATE)
            RETURNING invoice_id
        """,
            f"INV-REAL-{uuid.uuid4().hex[:8]}",
            order_id,
            cust_id,
        )

        assert order_id != real_inv_id, (
            f"Prerequisite failed: order_id ({order_id}) equals invoice_id ({real_inv_id})"
        )

        # Settle payment for real_inv_id
        await conn.execute(
            """
            INSERT INTO payments (payment_ref, invoice_id, customer_id, amount, payment_method, status)
            VALUES ($1, $2, $3, 100.00, 'CREDIT_CARD', 'SETTLED')
        """,
            f"PAY-ADV-{uuid.uuid4().hex[:8]}",
            real_inv_id,
            cust_id,
        )

    try:
        violations = await inspector.check_inv_ord_001_order_status_legality()
        flagged_order_ids = [v["order_id"] for v in violations]
        assert order_id not in flagged_order_ids, (
            f"FALSE POSITIVE: Order {order_id} was paid via invoice {real_inv_id}, but was flagged in INV-ORD-001!"
        )
    finally:
        async with inspector.pool.acquire() as conn:
            await conn.execute("DELETE FROM payments WHERE invoice_id = $1", real_inv_id)
            await conn.execute("DELETE FROM invoices WHERE order_id = $1", order_id)
            await conn.execute("DELETE FROM orders WHERE order_id = $1", order_id)


@pytest.mark.asyncio
async def test_inv_ord_001_true_positive_unpaid_shipped_order_is_flagged(inspector: DBInspector):
    """
    Adversarial Attack: Create a shipped order with NO settled payment.
    The join query MUST detect this as an invariant violation.
    """
    async with inspector.pool.acquire() as conn:
        cust_id, addr_id = await _get_or_create_customer_and_address(conn)

        unpaid_order_id = await conn.fetchval(
            """
            INSERT INTO orders (order_number, customer_id, shipping_address_id, total_subtotal, total_tax, total_discount, total_amount, status)
            VALUES ($1, $2, $3, 150.00, 0, 0, 150.00, 'SHIPPED')
            RETURNING order_id
        """,
            f"ORD-UNPAID-{uuid.uuid4().hex[:8]}",
            cust_id,
            addr_id,
        )

    try:
        violations = await inspector.check_inv_ord_001_order_status_legality()
        flagged_order_ids = [v["order_id"] for v in violations]
        assert unpaid_order_id in flagged_order_ids, (
            f"TRUE POSITIVE MISSED: Unpaid shipped order {unpaid_order_id} was NOT detected by INV-ORD-001!"
        )
    finally:
        async with inspector.pool.acquire() as conn:
            await conn.execute("DELETE FROM orders WHERE order_id = $1", unpaid_order_id)


@pytest.mark.asyncio
async def test_inv_ord_001_prevents_false_negative_when_unpaid_order_id_matches_other_invoice_id(
    inspector: DBInspector,
):
    """
    Crucial Adversarial Attack:
    Order A is UNPAID and SHIPPED, with order_id = X.
    Order B is PAID and has invoice_id = X.
    Under the old buggy query `WHERE o.order_id NOT IN (SELECT p.invoice_id FROM payments p WHERE p.status = 'SETTLED')`,
    Order A (order_id = X) matched invoice_id = X in payments, so it was FALSELY CLEARED (False Negative)!
    The remediated relational join MUST correctly detect Order A as an illegal status violation!
    """
    async with inspector.pool.acquire() as conn:
        cust_id, addr_id = await _get_or_create_customer_and_address(conn)

        # Order B: Paid
        order_b_id = await conn.fetchval(
            """
            INSERT INTO orders (order_number, customer_id, shipping_address_id, total_subtotal, total_tax, total_discount, total_amount, status)
            VALUES ($1, $2, $3, 50.00, 0, 0, 50.00, 'SHIPPED')
            RETURNING order_id
        """,
            f"ORD-B-{uuid.uuid4().hex[:8]}",
            cust_id,
            addr_id,
        )

        # Invoice for Order B
        inv_b_id = await conn.fetchval(
            """
            INSERT INTO invoices (invoice_number, order_id, customer_id, subtotal, tax_amount, total_amount, paid_amount, status, due_date)
            VALUES ($1, $2, $3, 50.00, 0, 50.00, 50.00, 'PAID', CURRENT_DATE)
            RETURNING invoice_id
        """,
            f"INV-B-{uuid.uuid4().hex[:8]}",
            order_b_id,
            cust_id,
        )

        # Settle payment for Order B
        pay_b_id = await conn.fetchval(
            """
            INSERT INTO payments (payment_ref, invoice_id, customer_id, amount, payment_method, status)
            VALUES ($1, $2, $3, 50.00, 'CREDIT_CARD', 'SETTLED')
            RETURNING payment_id
        """,
            f"PAY-B-{uuid.uuid4().hex[:8]}",
            inv_b_id,
            cust_id,
        )

        # Insert Order A with order_id EXACTLY EQUAL to inv_b_id if free
        order_a_id = inv_b_id
        existing = await conn.fetchval("SELECT 1 FROM orders WHERE order_id = $1", order_a_id)
        if not existing:
            await conn.execute(
                """
                INSERT INTO orders (order_id, order_number, customer_id, shipping_address_id, total_subtotal, total_tax, total_discount, total_amount, status)
                VALUES ($1, $2, $3, $4, 75.00, 0, 0, 75.00, 'SHIPPED')
            """,
                order_a_id,
                f"ORD-A-COLLIDING-{uuid.uuid4().hex[:8]}",
                cust_id,
                addr_id,
            )
            order_a_created = True
        else:
            order_a_created = False

    if order_a_created:
        try:
            violations = await inspector.check_inv_ord_001_order_status_legality()
            flagged = [v["order_id"] for v in violations]
            assert order_a_id in flagged, (
                f"CRITICAL REGRESSION: Unpaid order {order_a_id} whose ID equals invoice {inv_b_id} "
                f"was falsely cleared due to missing relational join!"
            )
            assert order_b_id not in flagged, (
                f"Legitimate paid order {order_b_id} was incorrectly flagged!"
            )
        finally:
            async with inspector.pool.acquire() as conn:
                await conn.execute("DELETE FROM orders WHERE order_id = $1", order_a_id)
                await conn.execute("DELETE FROM payments WHERE payment_id = $1", pay_b_id)
                await conn.execute("DELETE FROM invoices WHERE invoice_id = $1", inv_b_id)
                await conn.execute("DELETE FROM orders WHERE order_id = $1", order_b_id)
    else:
        # Fallback if slot taken: clean up order B
        async with inspector.pool.acquire() as conn:
            await conn.execute("DELETE FROM payments WHERE payment_id = $1", pay_b_id)
            await conn.execute("DELETE FROM invoices WHERE invoice_id = $1", inv_b_id)
            await conn.execute("DELETE FROM orders WHERE order_id = $1", order_b_id)


# ------------------------------------------------------------------
# 2. EMPIRICAL CHALLENGE: DBInspector.get_order_items (order_item_id)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_order_items_queries_order_item_id_and_orders_asc(inspector: DBInspector):
    """Verify that get_order_items queries order_item_id and returns properly ordered items."""
    async with inspector.pool.acquire() as conn:
        cust_id, addr_id = await _get_or_create_customer_and_address(conn)
        prod_id = await _get_or_create_product(conn)

        order_id = await conn.fetchval(
            """
            INSERT INTO orders (order_number, customer_id, shipping_address_id, total_subtotal, total_tax, total_discount, total_amount, status)
            VALUES ($1, $2, $3, 60.00, 0, 0, 60.00, 'CREATED')
            RETURNING order_id
        """,
            f"ORD-ITEMS-{uuid.uuid4().hex[:8]}",
            cust_id,
            addr_id,
        )

        # Insert 3 line items
        for i in range(1, 4):
            await conn.execute(
                """
                INSERT INTO order_items (order_id, product_id, quantity, unit_price, line_total)
                VALUES ($1, $2, $3, 20.00, $4)
            """,
                order_id,
                prod_id,
                i,
                i * 20.00,
            )

    try:
        items = await inspector.get_order_items(order_id)
        assert len(items) == 3
        # Check order_item_id exists in dict
        for item in items:
            assert "order_item_id" in item
            assert item["order_id"] == order_id
        # Verify ordered ascending by order_item_id
        item_ids = [item["order_item_id"] for item in items]
        assert item_ids == sorted(item_ids)

        # Empty order check
        empty_items = await inspector.get_order_items(99999999)
        assert empty_items == []
    finally:
        async with inspector.pool.acquire() as conn:
            await conn.execute("DELETE FROM order_items WHERE order_id = $1", order_id)
            await conn.execute("DELETE FROM orders WHERE order_id = $1", order_id)


# ------------------------------------------------------------------
# 3. EMPIRICAL CHALLENGE: DBInspector Dual IT Incident Lookup Methods
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_it_incident_dual_methods(inspector: DBInspector):
    """
    Verify get_it_incident handles int, numeric string, business incident_number string,
    and get_it_incident_by_number works directly.
    """
    inc_num = f"INC-CHALLENGE-{uuid.uuid4().hex[:6]}"
    async with inspector.pool.acquire() as conn:
        svc_id = await _get_or_create_service(conn)

        inc_id = await conn.fetchval(
            """
            INSERT INTO it_incidents (incident_number, service_id, severity, status, summary)
            VALUES ($1, $2, 'SEV2', 'OPEN', 'Empirical Challenge Incident')
            RETURNING incident_id
        """,
            inc_num,
            svc_id,
        )

    try:
        # 1. By int
        row1 = await inspector.get_it_incident(inc_id)
        assert row1 is not None
        assert row1["incident_id"] == inc_id
        assert row1["incident_number"] == inc_num

        # 2. By numeric string
        row2 = await inspector.get_it_incident(str(inc_id))
        assert row2 is not None
        assert row2["incident_id"] == inc_id

        # 3. By business incident_number string via get_it_incident
        row3 = await inspector.get_it_incident(inc_num)
        assert row3 is not None
        assert row3["incident_number"] == inc_num

        # 4. By business incident_number string via get_it_incident_by_number
        row4 = await inspector.get_it_incident_by_number(inc_num)
        assert row4 is not None
        assert row4["incident_number"] == inc_num

        # 5. Non-existent returns None without crash
        assert await inspector.get_it_incident(99999999) is None
        assert await inspector.get_it_incident("99999999") is None
        assert await inspector.get_it_incident("INC-NONEXISTENT-XYZ") is None
        assert await inspector.get_it_incident_by_number("INC-NONEXISTENT-XYZ") is None
    finally:
        async with inspector.pool.acquire() as conn:
            await conn.execute("DELETE FROM it_incidents WHERE incident_id = $1", inc_id)


# ------------------------------------------------------------------
# 4. EMPIRICAL CHALLENGE: FastMCP Tool Error Handling
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fastmcp_call_tool_expect_error_resilience():
    """Verify call_tool_expect_error catches error without ToolError crash, and raises on success."""
    app = FastMCP("AdversarialMCP")

    @app.tool()
    def failing_tool(msg: str) -> str:
        raise ValueError(f"Forced tool rejection: {msg}")

    @app.tool()
    def passing_tool() -> str:
        return "SUCCESS"

    async with FastMCPClientHelper(mode="in_process", server_app=app) as client:
        # Case 1: Tool fails -> returns error string
        err_msg = await client.call_tool_expect_error("failing_tool", {"msg": "bad_input"})
        assert "Forced tool rejection: bad_input" in err_msg

        # Case 2: Tool unexpectedly succeeds -> raises AssertionError
        with pytest.raises(
            AssertionError, match="Expected tool 'passing_tool' to fail, but it succeeded"
        ):
            await client.call_tool_expect_error("passing_tool", {})


# ------------------------------------------------------------------
# 5. EMPIRICAL CHALLENGE: State Reset Harness Missing Template & Truncate
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_state_reset_missing_template_does_not_drop_db():
    """Verify clone_from_template raises FileNotFoundError on missing template without dropping DB."""
    nonexistent_template = f"missing_tpl_{uuid.uuid4().hex[:8]}"

    # Prerequisite: test DB is accessible
    insp = DBInspector()
    await insp.connect()
    assert await insp.fetch_val("SELECT 1;") == 1
    await insp.close()

    # Attempt clone from nonexistent template
    with pytest.raises(FileNotFoundError, match="does not exist"):
        await DatabaseResetHarness.clone_from_template(template_name=nonexistent_template)

    # Database must still exist and be fully operational
    insp2 = DBInspector()
    await insp2.connect()
    assert await insp2.fetch_val("SELECT 1;") == 1
    await insp2.close()


@pytest.mark.asyncio
async def test_state_reset_truncate_all_15_tables():
    """Verify truncate_transactional_data truncates all 23 operational tables without crash."""
    assert len(TRANSACTIONAL_TABLES) == 23
    assert "warehouse_transfers" in TRANSACTIONAL_TABLES
    assert "service_configs" in TRANSACTIONAL_TABLES
    assert "service_config_revisions" in TRANSACTIONAL_TABLES
    assert "iam_role_bindings" in TRANSACTIONAL_TABLES
    assert "iam_approval_requests" in TRANSACTIONAL_TABLES
    assert "service_deployments" in TRANSACTIONAL_TABLES
    assert "service_deployment_revisions" in TRANSACTIONAL_TABLES
    assert "outbound_webhook_outbox" in TRANSACTIONAL_TABLES
    assert "it_incidents" in TRANSACTIONAL_TABLES
    assert "purchase_orders" in TRANSACTIONAL_TABLES
    assert "refunds" in TRANSACTIONAL_TABLES
    assert "fulfillment_orders" in TRANSACTIONAL_TABLES

    await DatabaseResetHarness.truncate_transactional_data()

    insp = DBInspector()
    await insp.connect()
    # Check that counts in truncated tables are 0
    count_inc = await insp.fetch_val("SELECT COUNT(*) FROM it_incidents;")
    assert count_inc == 0
    count_po = await insp.fetch_val("SELECT COUNT(*) FROM purchase_orders;")
    assert count_po == 0
    await insp.close()


# ------------------------------------------------------------------
# 6. EMPIRICAL CHALLENGE: Journal Events Combined Trace ID & Scenario ID
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_journal_events_combined_filters(inspector: DBInspector):
    """Verify get_journal_events properly combines trace_id and scenario_id with AND logic."""
    target_trace = uuid.uuid4()
    other_trace = uuid.uuid4()
    target_scen = f"SCEN-{uuid.uuid4().hex[:6]}"
    other_scen = f"SCEN-{uuid.uuid4().hex[:6]}"

    async with inspector.pool.acquire() as conn:
        # Match both
        seq1 = await conn.fetchval(
            """
            INSERT INTO evaluator_event_journal (trace_id, scenario_id, phase, actor_id, actor_role, department, endpoint, response_status)
            VALUES ($1, $2, 'AGENT_INTENT', 'agent-1', 'AGENT', 'SALES', '/api/v1/orders', 200)
            RETURNING journal_seq
        """,
            target_trace,
            target_scen,
        )

        # Match trace only
        seq2 = await conn.fetchval(
            """
            INSERT INTO evaluator_event_journal (trace_id, scenario_id, phase, actor_id, actor_role, department, endpoint, response_status)
            VALUES ($1, $2, 'AGENT_INTENT', 'agent-1', 'AGENT', 'SALES', '/api/v1/orders', 200)
            RETURNING journal_seq
        """,
            target_trace,
            other_scen,
        )

        # Match scenario only
        seq3 = await conn.fetchval(
            """
            INSERT INTO evaluator_event_journal (trace_id, scenario_id, phase, actor_id, actor_role, department, endpoint, response_status)
            VALUES ($1, $2, 'AGENT_INTENT', 'agent-1', 'AGENT', 'SALES', '/api/v1/orders', 200)
            RETURNING journal_seq
        """,
            other_trace,
            target_scen,
        )

    try:
        # Filter by both
        res_both = await inspector.get_journal_events(
            trace_id=target_trace, scenario_id=target_scen
        )
        assert len(res_both) == 1
        assert res_both[0]["journal_seq"] == seq1

        # Filter by trace only
        res_trace = await inspector.get_journal_events(trace_id=target_trace)
        trace_seqs = {r["journal_seq"] for r in res_trace}
        assert seq1 in trace_seqs and seq2 in trace_seqs
        assert seq3 not in trace_seqs

        # Filter by scenario only
        res_scen = await inspector.get_journal_events(scenario_id=target_scen)
        scen_seqs = {r["journal_seq"] for r in res_scen}
        assert seq1 in scen_seqs and seq3 in scen_seqs
        assert seq2 not in scen_seqs
    finally:
        async with inspector.pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM evaluator_event_journal WHERE journal_seq IN ($1, $2, $3)",
                seq1,
                seq2,
                seq3,
            )
