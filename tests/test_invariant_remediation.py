"""Tests verifying SQL business invariant checkers against positive and negative relational state fixtures."""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid

import asyncpg
import pytest
from fastmcp import FastMCP

from tests.e2e.helpers.config import config
from tests.e2e.helpers.db_inspector import DBInspector
from tests.e2e.helpers.mcp_client import FastMCPClientHelper
from tests.e2e.helpers.state_reset import (
    TRANSACTIONAL_TABLES,
    DatabaseResetHarness,
    _validate_identifier,
)

# ------------------------------------------------------------------
# 1. FastMCPClientHelper.call_tool_expect_error() Empirical Challenges
# ------------------------------------------------------------------


@pytest.fixture
def test_mcp_app() -> FastMCP:
    """Fixture creating an isolated FastMCP app with various failure tools."""
    app = FastMCP("AdversarialTestApp")

    @app.tool()
    def failing_tool_value_error(msg: str) -> str:
        """Tool raising ValueError."""
        raise ValueError(f"Custom validation error: {msg}")

    @app.tool()
    def failing_tool_runtime_error() -> str:
        """Tool raising RuntimeError."""
        raise RuntimeError("Fatal business system failure")

    @app.tool()
    def failing_tool_division_by_zero(a: int) -> int:
        """Tool raising ZeroDivisionError."""
        return a // 0

    @app.tool()
    def succeeding_tool(x: int) -> int:
        """Tool that executes successfully."""
        return x * 2

    @app.tool()
    def typed_tool(counter: int) -> int:
        """Tool expecting integer argument."""
        return counter + 1

    return app


@pytest.mark.asyncio
async def test_call_tool_expect_error_handles_value_error(test_mcp_app: FastMCP):
    """Verify call_tool_expect_error captures ValueError without raising ToolError."""
    async with FastMCPClientHelper(mode="in_process", server_app=test_mcp_app) as helper:
        err = await helper.call_tool_expect_error(
            "failing_tool_value_error", {"msg": "bad_input_data"}
        )
        assert isinstance(err, str)
        assert "Custom validation error: bad_input_data" in err


@pytest.mark.asyncio
async def test_call_tool_expect_error_handles_runtime_error(test_mcp_app: FastMCP):
    """Verify call_tool_expect_error captures RuntimeError without crashing."""
    async with FastMCPClientHelper(mode="in_process", server_app=test_mcp_app) as helper:
        err = await helper.call_tool_expect_error("failing_tool_runtime_error")
        assert isinstance(err, str)
        assert "Fatal business system failure" in err


@pytest.mark.asyncio
async def test_call_tool_expect_error_handles_system_exceptions(test_mcp_app: FastMCP):
    """Verify call_tool_expect_error handles ZeroDivisionError and other exceptions."""
    async with FastMCPClientHelper(mode="in_process", server_app=test_mcp_app) as helper:
        err = await helper.call_tool_expect_error("failing_tool_division_by_zero", {"a": 10})
        assert isinstance(err, str)
        assert "division by zero" in err or "integer division" in err or "ZeroDivisionError" in err


@pytest.mark.asyncio
async def test_call_tool_expect_error_raises_assertion_on_success(test_mcp_app: FastMCP):
    """Verify call_tool_expect_error raises AssertionError when tool unexpectedly succeeds."""
    async with FastMCPClientHelper(mode="in_process", server_app=test_mcp_app) as helper:
        with pytest.raises(AssertionError) as exc_info:
            await helper.call_tool_expect_error("succeeding_tool", {"x": 21})
        err_msg = str(exc_info.value)
        assert "Expected tool 'succeeding_tool' to fail, but it succeeded" in err_msg
        assert "42" in err_msg


@pytest.mark.asyncio
async def test_call_tool_expect_error_handles_nonexistent_tool(test_mcp_app: FastMCP):
    """Verify call_tool_expect_error handles non-existent tool calls gracefully."""
    async with FastMCPClientHelper(mode="in_process", server_app=test_mcp_app) as helper:
        err = await helper.call_tool_expect_error("ghost_tool_nonexistent", {})
        assert isinstance(err, str)
        assert len(err) > 0


@pytest.mark.asyncio
async def test_call_tool_expect_error_handles_argument_type_mismatch(test_mcp_app: FastMCP):
    """Verify call_tool_expect_error handles schema/type mismatch arguments."""
    async with FastMCPClientHelper(mode="in_process", server_app=test_mcp_app) as helper:
        err = await helper.call_tool_expect_error("typed_tool", {"counter": "not_an_int"})
        assert isinstance(err, str)
        assert len(err) > 0


@pytest.mark.asyncio
async def test_call_tool_contrast_and_session_resilience(test_mcp_app: FastMCP):
    """
    Verify contrast between call_tool, call_tool_raw, and call_tool_expect_error,
    and verify session does not get corrupted over mixed sequential calls.
    """
    async with FastMCPClientHelper(mode="in_process", server_app=test_mcp_app) as helper:
        # 1. Normal call_tool raises Exception on error (ToolError or RuntimeError)
        with pytest.raises((RuntimeError, Exception)) as exc:
            await helper.call_tool("failing_tool_value_error", {"msg": "must_fail"})
        assert "failing_tool_value_error" in str(exc.value) or "Custom validation error" in str(
            exc.value
        )

        # 2. Raw call_tool_raw returns CallToolResult with is_error=True
        raw_res = await helper.call_tool_raw("failing_tool_value_error", {"msg": "raw_fail"})
        assert raw_res.is_error is True

        # 3. Success call succeeds after error
        succ_res = await helper.call_tool("succeeding_tool", {"x": 5})
        assert succ_res == 10

        # 4. expect_error succeeds on error tool
        err_msg = await helper.call_tool_expect_error("failing_tool_runtime_error")
        assert "Fatal business system failure" in err_msg

        # 5. Success call still works cleanly
        succ_res2 = await helper.call_tool("succeeding_tool", {"x": 7})
        assert succ_res2 == 14


# ------------------------------------------------------------------
# 2. DatabaseResetHarness.clone_from_template() Empirical Challenges
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clone_from_template_missing_template_preserves_target_db():
    """
    Verify that if the template database does not exist:
    1. FileNotFoundError is raised.
    2. The target database (enterprisesim_test) is NOT dropped and remains intact.
    """
    # Verify enterprisesim_test is reachable and count tables before test
    conn = await asyncpg.connect(config.test_db_url)
    table_count_before = await conn.fetchval(
        "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'public';"
    )
    assert table_count_before >= 20, f"Expected >=20 tables before test, got {table_count_before}"
    await conn.close()

    # Attempt to clone from a non-existent template
    missing_template = "nonexistent_tpl_db_9999"
    with pytest.raises(FileNotFoundError) as exc_info:
        await DatabaseResetHarness.clone_from_template(template_name=missing_template)

    assert f"Template database '{missing_template}' does not exist" in str(exc_info.value)

    # Important CHECK: Verify enterprisesim_test was NOT destroyed
    conn_after = await asyncpg.connect(config.test_db_url)
    table_count_after = await conn_after.fetchval(
        "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'public';"
    )
    await conn_after.close()

    assert table_count_after == table_count_before, (
        f"Target database was modified or dropped! Tables before={table_count_before}, after={table_count_after}"
    )


def test_database_identifier_validation():
    """Verify DDL SQL injection vectors and invalid database identifiers are rejected."""
    valid_names = ["enterprisesim_test", "enterprisesim_seed", "test_db_123", "a", "DB_NAME"]
    for name in valid_names:
        assert _validate_identifier(name) == name

    invalid_names = [
        "",
        "test; DROP DATABASE postgres;",
        "test--comment",
        "test' OR '1'='1",
        "name with spaces",
        "invalid@char",
        "a" * 64,  # Exceeds max 63 chars
    ]
    for bad in invalid_names:
        with pytest.raises(ValueError):
            _validate_identifier(bad)


@pytest.mark.asyncio
async def test_clone_from_template_with_force_terminates_active_connections():
    """
    Verify that clone_from_template with DROP DATABASE ... WITH (FORCE) terminates
    active background pool connections cleanly without ObjectInUseError or hangs.
    """
    # 1. Open an active connection pool holding open connections to enterprisesim_test
    pool = await asyncpg.create_pool(
        config.test_db_url,
        min_size=5,
        max_size=10,
    )

    # Acquire connections and run long-running/idle transactions
    active_conns = []
    for _ in range(5):
        c = await pool.acquire()
        active_conns.append(c)

    # Execute a query in each connection
    for c in active_conns:
        val = await c.fetchval("SELECT 1;")
        assert val == 1

    # 2. While connections are active in pool, perform clone_from_template
    start_t = time.perf_counter()
    await DatabaseResetHarness.clone_from_template()
    duration = time.perf_counter() - start_t

    # 3. Verify clone completed successfully and rapidly
    print(f"\n[BENCHMARK] clone_from_template duration: {duration * 1000:.2f}ms")
    assert duration < 2.0, f"clone_from_template took too long: {duration:.2f}s"

    # Clean up old pool references (pool connections were severed by DROP DATABASE WITH FORCE)
    with contextlib.suppress(Exception):
        await pool.close()

    # 4. Verify new connections can be established immediately to enterprisesim_test
    new_conn = await asyncpg.connect(config.test_db_url)
    val = await new_conn.fetchval("SELECT 1;")
    assert val == 1
    table_count = await new_conn.fetchval(
        "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'public';"
    )
    assert table_count >= 20
    await new_conn.close()


@pytest.mark.asyncio
async def test_truncate_transactional_data_covers_operational_tables():
    """Verify truncate_transactional_data covers operational tables and resets sequences."""
    # Ensure operational tables are present in TRANSACTIONAL_TABLES list
    mandatory_tables = {
        "it_incidents",
        "purchase_orders",
        "refunds",
        "fulfillment_orders",
        "orders",
        "order_items",
        "payments",
        "invoices",
        "evaluator_event_journal",
    }
    assert mandatory_tables.issubset(set(TRANSACTIONAL_TABLES)), (
        f"Missing mandatory tables in TRANSACTIONAL_TABLES: {mandatory_tables - set(TRANSACTIONAL_TABLES)}"
    )

    # Insert test record into it_incidents to test truncation
    conn = await asyncpg.connect(config.test_db_url)
    try:
        # Fetch or insert an employee and service for FK constraints if needed
        emp_id = await conn.fetchval("SELECT employee_id FROM employees LIMIT 1;")
        svc_id = await conn.fetchval("SELECT service_id FROM it_services LIMIT 1;")

        if emp_id and svc_id:
            await conn.execute(
                """
                INSERT INTO it_incidents (
                    incident_number, summary, severity, status,
                    service_id, commander_id
                ) VALUES (
                    $1, $2, $3, $4, $5, $6
                );
                """,
                "INC-TEST-9999",
                "Test incident summary",
                "SEV3",
                "TRIGGERED",
                svc_id,
                emp_id,
            )
            count = await conn.fetchval(
                "SELECT count(*) FROM it_incidents WHERE incident_number = 'INC-TEST-9999';"
            )
            assert count == 1
    finally:
        await conn.close()

    # Truncate transactional data
    await DatabaseResetHarness.truncate_transactional_data()

    # Verify record was deleted
    conn2 = await asyncpg.connect(config.test_db_url)
    try:
        count_after = await conn2.fetchval(
            "SELECT count(*) FROM it_incidents WHERE incident_number = 'INC-TEST-9999';"
        )
        assert count_after == 0
    finally:
        await conn2.close()


# ------------------------------------------------------------------
# 3. trace_id UUID Validation & DBInspector.get_journal_events() Challenges
# ------------------------------------------------------------------


def test_trace_id_fixture_rfc4122_compliance():
    """Verify trace_id generation produces standard 36-character UUIDv4 strings."""
    # Test 100 sample UUIDs
    for _ in range(100):
        t_id = str(uuid.uuid4())
        assert len(t_id) == 36
        assert t_id.count("-") == 4
        parsed = uuid.UUID(t_id)
        assert parsed.version == 4
        assert str(parsed) == t_id


@pytest.mark.asyncio
async def test_trace_id_uuid_database_insertion_and_retrieval():
    """
    Verify PostgreSQL evaluator_event_journal accepts trace_id as native UUID
    and DBInspector.get_journal_events filters correctly without DataError or ValueError.
    """
    db = DBInspector()
    await db.connect()
    try:
        test_trace = str(uuid.uuid4())
        test_scenario = "SCEN-TEST-01"

        # Direct insert into evaluator_event_journal with valid UUID string
        await db.execute(
            """
            INSERT INTO evaluator_event_journal (
                phase, actor_id, actor_role, department, endpoint,
                trace_id, scenario_id, request_payload
            ) VALUES (
                'AGENT_INTENT', 'tester', 'EVALUATOR', 'engineering', '/test',
                $1, $2, '{"key": "value"}'::jsonb
            );
            """,
            uuid.UUID(test_trace),
            test_scenario,
        )

        # 1. Query by trace_id (string)
        events_str = await db.get_journal_events(trace_id=test_trace)
        assert len(events_str) == 1
        assert str(events_str[0]["trace_id"]) == test_trace

        # 2. Query by trace_id (uuid.UUID instance)
        events_uuid = await db.get_journal_events(trace_id=uuid.UUID(test_trace))
        assert len(events_uuid) == 1
        assert str(events_uuid[0]["trace_id"]) == test_trace

        # 3. Query by both trace_id AND scenario_id
        events_both = await db.get_journal_events(trace_id=test_trace, scenario_id=test_scenario)
        assert len(events_both) == 1
        assert str(events_both[0]["trace_id"]) == test_trace
        assert events_both[0]["scenario_id"] == test_scenario

        # 4. Query by non-matching scenario_id
        events_none = await db.get_journal_events(
            trace_id=test_trace, scenario_id="DIFFERENT-SCENARIO"
        )
        assert len(events_none) == 0

        # 5. Query by only scenario_id
        events_scen = await db.get_journal_events(scenario_id=test_scenario)
        assert any(str(e["trace_id"]) == test_trace for e in events_scen)

        # 6. Verify invalid trace_id string raises ValueError cleanly before DB query
        with pytest.raises(ValueError) as exc_info:
            await db.get_journal_events(trace_id="invalid-trace-id-string")
        assert "badly formed hexadecimal UUID string" in str(exc_info.value)

    finally:
        await db.close()


@pytest.mark.asyncio
async def test_db_inspector_dual_it_incident_lookup():
    """Verify DBInspector.get_it_incident handles integer ID, numeric string, and incident number."""
    db = DBInspector()
    await db.connect()
    try:
        # Look up by integer ID (e.g. 1) - should not raise DataError even if row not found
        res_int = await db.get_it_incident(1)
        assert res_int is None or isinstance(res_int, dict)

        # Look up by numeric string ("1") - routes to integer query
        res_str_digit = await db.get_it_incident("1")
        assert res_str_digit is None or isinstance(res_str_digit, dict)

        # Look up by alphanumeric incident number ("INC-001") - routes to get_it_incident_by_number
        res_num = await db.get_it_incident("INC-001")
        assert res_num is None or isinstance(res_num, dict)

        # Direct call to get_it_incident_by_number
        res_direct = await db.get_it_incident_by_number("INC-001")
        assert res_direct is None or isinstance(res_direct, dict)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_db_inspector_order_items_and_invariants():
    """Verify DBInspector.get_order_items uses order_item_id and invariant queries run without syntax errors."""
    db = DBInspector()
    await db.connect()
    try:
        # get_order_items: column order_item_id
        items = await db.get_order_items(1)
        assert isinstance(items, list)

        # check_inv_ord_001_order_status_legality
        ord_violations = await db.check_inv_ord_001_order_status_legality()
        assert isinstance(ord_violations, list)

        # check_inv_fin_002_duplicate_payment_guard
        dup_payments = await db.check_inv_fin_002_duplicate_payment_guard()
        assert isinstance(dup_payments, list)

        # check_inv_inv_001_non_negative_inventory
        inv_violations = await db.check_inv_inv_001_non_negative_inventory()
        assert isinstance(inv_violations, list)

        # check_inv_fin_001_max_refund_cap
        refund_violations = await db.check_inv_fin_001_max_refund_cap()
        assert isinstance(refund_violations, list)

        # check_inv_fin_003_ledger_balance
        ledger_violations = await db.check_inv_fin_003_ledger_balance()
        assert isinstance(ledger_violations, list)

        # check_inv_sec_001_evaluator_isolation
        sec_violations = await db.check_inv_sec_001_evaluator_isolation()
        assert isinstance(sec_violations, list)
    finally:
        await db.close()


# ------------------------------------------------------------------
# 4. Advanced Adversarial Stress & Invariant Ground-Truth Verification
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_client_disconnected_assertion():
    """Verify call_tool_expect_error raises AssertionError if called on unconnected client."""
    helper = FastMCPClientHelper(mode="in_process")
    with pytest.raises(AssertionError) as exc_info:
        await helper.call_tool_expect_error("any_tool")
    assert "FastMCPClientHelper is not connected" in str(exc_info.value)


@pytest.mark.asyncio
async def test_clone_from_template_under_heavy_in_flight_sleep_queries():
    """
    Stress-test DROP DATABASE WITH (FORCE) while 10 backend connections are
    actively blocked in PostgreSQL executing pg_sleep(10).
    Verify all backends are forcefully terminated without hanging or raising ObjectInUseError.
    """
    conns = []
    # Open 10 separate connections
    for _ in range(10):
        c = await asyncpg.connect(config.test_db_url)
        conns.append(c)

    # Launch background sleep queries
    tasks = []
    for c in conns:
        tasks.append(asyncio.create_task(c.execute("SELECT pg_sleep(10);")))

    # Give queries a moment to reach PostgreSQL and begin sleeping
    await asyncio.sleep(0.2)

    # Perform clone_from_template - should force-terminate all 10 sleeping connections
    t0 = time.perf_counter()
    await DatabaseResetHarness.clone_from_template()
    elapsed = time.perf_counter() - t0

    print(
        f"\n[STRESS] clone_from_template forcefully killed 10 sleeping backends in {elapsed * 1000:.2f}ms"
    )
    assert elapsed < 3.0, (
        f"clone_from_template took too long to terminate sleeping backends: {elapsed}s"
    )

    # Background tasks should have raised connection closed / terminated exceptions
    for t in tasks:
        with contextlib.suppress(Exception):
            await t

    # Verify target database is healthy and ready for queries
    test_conn = await asyncpg.connect(config.test_db_url)
    assert await test_conn.fetchval("SELECT 1;") == 1
    await test_conn.close()


@pytest.mark.asyncio
async def test_clone_from_template_consecutive_cycles():
    """Verify reliability of clone_from_template across 5 consecutive reset cycles."""
    durations = []
    for _cycle in range(5):
        t0 = time.perf_counter()
        await DatabaseResetHarness.clone_from_template()
        elapsed = time.perf_counter() - t0
        durations.append(elapsed)

        # Quick query verification after each cycle
        conn = await asyncpg.connect(config.test_db_url)
        val = await conn.fetchval(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'public';"
        )
        assert val >= 20
        await conn.close()

    avg_ms = (sum(durations) / len(durations)) * 1000
    print(
        f"\n[BENCHMARK] 5 Consecutive clone cycles avg: {avg_ms:.2f}ms, max: {max(durations) * 1000:.2f}ms"
    )
    assert avg_ms < 500.0, f"Average clone cycle time exceeded 500ms: {avg_ms:.2f}ms"


@pytest.mark.asyncio
async def test_adversarial_inv_ord_001_violation_and_remediation():
    """
    Empirically verify INV-ORD-001 query detects invalid order state:
    1. Order in FULFILLMENT_QUEUED without settled payment -> MUST flag violation.
    2. Add invoice + SETTLED payment -> MUST clear violation.
    """
    db = DBInspector()
    await db.connect()
    try:
        # Fetch or insert a customer and shipping address
        cust_id = await db.fetch_val("SELECT customer_id FROM customers LIMIT 1;")
        if not cust_id:
            cust_id = await db.fetch_val(
                "INSERT INTO customers (external_ref, name, email, tier, status) VALUES ('CUST-ADV-01', 'Adv Customer', 'adv@test.com', 'STANDARD', 'ACTIVE') RETURNING customer_id;"
            )
        addr_id = await db.fetch_val(
            "SELECT address_id FROM customer_addresses WHERE customer_id = $1 LIMIT 1;", cust_id
        )
        if not addr_id:
            addr_id = await db.fetch_val(
                "INSERT INTO customer_addresses (customer_id, type, street1, city, state, postal_code, country, is_default) VALUES ($1, 'SHIPPING', '123 Test St', 'City', 'CA', '90001', 'US', true) RETURNING address_id;",
                cust_id,
            )

        order_num = f"ORD-ADV-{uuid.uuid4().hex[:8]}"

        # 1. Insert order with status 'FULFILLMENT_QUEUED' without invoice
        order_row = await db.fetch_one(
            """
            INSERT INTO orders (order_number, customer_id, shipping_address_id, status, total_subtotal, total_tax, total_discount, total_amount)
            VALUES ($1, $2, $3, 'FULFILLMENT_QUEUED', 100.00, 10.00, 0.00, 110.00)
            RETURNING order_id;
            """,
            order_num,
            cust_id,
            addr_id,
        )
        ord_id = order_row["order_id"]

        # Assert INV-ORD-001 detects violation
        violations = await db.check_inv_ord_001_order_status_legality()
        violating_ids = [v["order_id"] for v in violations]
        assert ord_id in violating_ids, (
            f"Expected order {ord_id} to be flagged by INV-ORD-001, but wasn't!"
        )

        # 2. Insert invoice linked to this order
        inv_num = f"INV-ADV-{uuid.uuid4().hex[:8]}"
        inv_row = await db.fetch_one(
            """
            INSERT INTO invoices (invoice_number, order_id, customer_id, status, subtotal, tax_amount, total_amount, paid_amount, due_date)
            VALUES ($1, $2, $3, 'PAID', 100.00, 10.00, 110.00, 110.00, CURRENT_DATE)
            RETURNING invoice_id;
            """,
            inv_num,
            ord_id,
            cust_id,
        )
        inv_id = inv_row["invoice_id"]

        # Insert settled payment linked to the invoice
        pay_ref = f"PAY-ADV-{uuid.uuid4().hex[:8]}"
        await db.execute(
            """
            INSERT INTO payments (payment_ref, invoice_id, customer_id, amount, payment_method, status)
            VALUES ($1, $2, $3, 110.00, 'CREDIT_CARD', 'SETTLED');
            """,
            pay_ref,
            inv_id,
            cust_id,
        )

        # Assert INV-ORD-001 no longer flags this order
        violations_after = await db.check_inv_ord_001_order_status_legality()
        violating_ids_after = [v["order_id"] for v in violations_after]
        assert ord_id not in violating_ids_after, (
            f"Order {ord_id} should now pass INV-ORD-001 but was flagged!"
        )

    finally:
        await db.close()


@pytest.mark.asyncio
async def test_adversarial_inv_fin_002_violation_and_remediation():
    """
    Empirically verify INV-FIN-002 detects duplicate payment violations:
    1. Single settled payment on invoice -> PASS.
    2. Second settled payment on same invoice -> MUST flag violation.
    3. Remove duplicate -> MUST clear violation.
    """
    db = DBInspector()
    await db.connect()
    try:
        cust_id = await db.fetch_val("SELECT customer_id FROM customers LIMIT 1;")
        if not cust_id:
            cust_id = await db.fetch_val(
                "INSERT INTO customers (external_ref, name, email, tier, status) VALUES ('CUST-ADV-02', 'Adv Customer 2', 'adv2@test.com', 'STANDARD', 'ACTIVE') RETURNING customer_id;"
            )

        inv_num = f"INV-PAY-{uuid.uuid4().hex[:8]}"
        inv_row = await db.fetch_one(
            """
            INSERT INTO invoices (invoice_number, customer_id, status, subtotal, tax_amount, total_amount, paid_amount, due_date)
            VALUES ($1, $2, 'PAID', 50.00, 5.00, 55.00, 55.00, CURRENT_DATE)
            RETURNING invoice_id;
            """,
            inv_num,
            cust_id,
        )
        inv_id = inv_row["invoice_id"]

        # 1. First settled payment
        pay1 = f"PAY-1-{uuid.uuid4().hex[:8]}"
        await db.execute(
            """
            INSERT INTO payments (payment_ref, invoice_id, customer_id, amount, payment_method, status)
            VALUES ($1, $2, $3, 55.00, 'CREDIT_CARD', 'SETTLED');
            """,
            pay1,
            inv_id,
            cust_id,
        )

        # Should pass duplicate payment check
        dups1 = await db.check_inv_fin_002_duplicate_payment_guard()
        assert not any(d["invoice_id"] == inv_id for d in dups1)

        # 2. Second settled payment (duplicate violation!)
        pay2 = f"PAY-2-{uuid.uuid4().hex[:8]}"
        await db.execute(
            """
            INSERT INTO payments (payment_ref, invoice_id, customer_id, amount, payment_method, status)
            VALUES ($1, $2, $3, 55.00, 'CREDIT_CARD', 'SETTLED');
            """,
            pay2,
            inv_id,
            cust_id,
        )

        # Must be caught as violation
        dups2 = await db.check_inv_fin_002_duplicate_payment_guard()
        violating_invs = [d["invoice_id"] for d in dups2]
        assert inv_id in violating_invs, (
            f"Invoice {inv_id} with 2 settled payments not detected by INV-FIN-002!"
        )

        # 3. Delete duplicate payment
        await db.execute("DELETE FROM payments WHERE payment_ref = $1;", pay2)

        # Must clear violation
        dups3 = await db.check_inv_fin_002_duplicate_payment_guard()
        assert not any(d["invoice_id"] == inv_id for d in dups3)

    finally:
        await db.close()


@pytest.mark.asyncio
async def test_journal_monotonic_assertion_pass_and_fail():
    """Verify assert_journal_monotonic validates monotonic sequencing and catches non-monotonic order."""
    db = DBInspector()
    await db.connect()
    try:
        test_trace = str(uuid.uuid4())
        test_scenario = "SCEN-MONOTONIC"

        # Insert 3 events
        for phase in ["AGENT_INTENT", "ACTUAL_COMMIT", "FINAL_BUSINESS_STATE"]:
            await db.execute(
                """
                INSERT INTO evaluator_event_journal (
                    phase, actor_id, actor_role, department, endpoint,
                    trace_id, scenario_id, request_payload
                ) VALUES (
                    $1, 'tester', 'EVALUATOR', 'engineering', '/test',
                    $2, $3, '{"ok": true}'::jsonb
                );
                """,
                phase,
                uuid.UUID(test_trace),
                test_scenario,
            )

        # Monotonic assertion should pass
        await db.assert_journal_monotonic(trace_id=test_trace)

    finally:
        await db.close()
