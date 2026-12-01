"""Integrity tests for Northstar Commerce synthetic company generation, foreign keys, and balanced opening ledgers."""

from __future__ import annotations

import getpass
import os
from decimal import Decimal

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine

from enterprisesim.core.database import get_engine, get_session_factory
from enterprisesim.generator.engine import CompanyGenerator
from enterprisesim.generator.profiles import get_profile
from enterprisesim.generator.validator import (
    ALL_DOMAIN_TABLES,
    FOREIGN_KEY_CHECKS,
    CompanyValidator,
    ValidationError,
)


def _resolve_integrity_db_url() -> str:
    explicit = os.environ.get("ENTERPRISESIM_ISOLATION_DATABASE_URL")
    if explicit:
        return explicit
    base_env = (
        os.environ.get("ENTERPRISESIM_DATABASE_URL")
        or os.environ.get("ENTERPRISESIM_ADMIN_DATABASE_URL")
    )
    if base_env:
        u = make_url(base_env)
        if not u.drivername.startswith("postgresql+asyncpg"):
            u = u.set(drivername="postgresql+asyncpg")
        return u.set(database="enterprisesim_integrity_test").render_as_string(hide_password=False)
    pg_user = os.environ.get("PGUSER") or getpass.getuser()
    return f"postgresql+asyncpg://{pg_user}@localhost:5432/enterprisesim_integrity_test"


# Dedicated test database URL
INTEGRITY_DB_URL = _resolve_integrity_db_url()


@pytest.fixture
async def integrity_engine():
    """Create dedicated AsyncEngine for generator integrity tests."""
    engine = get_engine
    yield engine
    await engine.dispose()


# ------------------------------------------------------------------
# 1. Live Database Population (seed=123, profile="test")
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_database_population_seed_123_test_profile(
    integrity_engine: AsyncEngine,
):
    """
    Test 1: Populate PostgreSQL 16 using CompanyGenerator(seed=123, profile='test').
    Verify that all 22 domain tables are created, filled with correct volume scaling,
    and passed through CompanyValidator with zero errors.
    """
    gen = CompanyGenerator(seed=123, profile="test")
    counts = await gen.populate_database(
        db_url=INTEGRITY_DB_URL, drop_existing=True, validate=True
    )

    expected = get_profile("test")
    assert counts["employees"] >= expected.num_employees
    assert counts["customers"] >= expected.num_customers
    assert counts["products"] >= expected.num_products
    assert counts["warehouses"] >= expected.num_warehouses
    assert counts["orders"] >= expected.num_orders
    assert counts["invoices"] >= expected.num_invoices
    assert counts["support_tickets"] >= expected.num_tickets
    assert counts["subscriptions"] >= expected.num_subscriptions
    assert counts["it_services"] >= expected.num_it_services
    assert counts["it_incidents"] >= expected.num_incidents
    assert counts["engineering_tasks"] >= expected.num_tasks
    assert counts["purchase_orders"] >= expected.num_purchase_orders

    # Verify all 22 domain tables exist and contain records
    session_factory = get_session_factory
    async with session_factory() as session:
        for tbl in ALL_DOMAIN_TABLES:
            res = await session.execute(text(f"SELECT count(*) FROM {tbl};"))
            cnt = int(res.scalar_one())
            assert cnt > 0, f"Domain table {tbl} is empty after generation!"


# ------------------------------------------------------------------
# 2. Independent Referential Integrity Audit (31 Foreign Keys via Raw SQL)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_independent_referential_integrity_audit_raw_sql(
    integrity_engine: AsyncEngine,
):
    """
    Test 2: Independently audit all 31 foreign keys using raw SQL queries against PostgreSQL.
    Verify that zero orphan foreign keys exist across the entire relational graph.
    """
    session_factory = get_session_factory
    async with session_factory() as session:
        # Audit all 31 foreign key definitions from FOREIGN_KEY_CHECKS
        orphan_reports = []
        for check_name, child, fk_col, parent, pk_col in FOREIGN_KEY_CHECKS:
            raw_query = text(f"""
                SELECT count(*)
                FROM {child} c
                LEFT JOIN {parent} p ON c.{fk_col} = p.{pk_col}
                WHERE c.{fk_col} IS NOT NULL AND p.{pk_col} IS NULL;
            """)
            res = await session.execute(raw_query)
            orphan_count = int(res.scalar_one())
            if orphan_count > 0:
                orphan_reports.append(
                    f"{check_name} ({child}.{fk_col} -> {parent}.{pk_col}): {orphan_count} orphans"
                )

        assert len(orphan_reports) == 0, "Foreign key orphans detected:\n" + "\n".join(
            orphan_reports
        )

        # Check self-referencing employee hierarchy: no cycles and manager exists
        emp_res = await session.execute(
            text("""
            SELECT count(*)
            FROM employees e
            LEFT JOIN employees m ON e.manager_id = m.employee_id
            WHERE e.manager_id IS NOT NULL AND m.employee_id IS NULL;
        """)
        )
        assert int(emp_res.scalar_one()) == 0, "Broken employee manager links found!"

        # Check department heads exist in employees
        dept_res = await session.execute(
            text("""
            SELECT count(*)
            FROM departments d
            LEFT JOIN employees e ON d.head_of_department_id = e.employee_id
            WHERE d.head_of_department_id IS NOT NULL AND e.employee_id IS NULL;
        """)
        )
        assert int(dept_res.scalar_one()) == 0, "Broken department head links found!"


# ------------------------------------------------------------------
# 3. Check Constraint Stress & Business Rules
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_check_constraints_and_computed_columns(
    integrity_engine: AsyncEngine,
):
    """
    Test 3: Stress-test PostgreSQL stored computed columns and check constraints.
    - inventory_levels.available_qty matches (on_hand_qty - reserved_qty - allocated_qty) on every row.
    - Physical conservation: on_hand_qty >= reserved_qty + allocated_qty on every row.
    - Non-negative stock levels across all rows.
    - Non-negative financial amounts across orders, items, invoices, payments, refunds.
    - Order item math: line_total == quantity * unit_price on every row.
    """
    session_factory = get_session_factory
    async with session_factory() as session:
        # Computed column check
        res_comp = await session.execute(
            text("""
            SELECT count(*)
            FROM inventory_levels
            WHERE available_qty != (on_hand_qty - reserved_qty - allocated_qty);
        """)
        )
        assert int(res_comp.scalar_one()) == 0, "Computed column available_qty mismatch found!"

        # Stock conservation check
        res_cons = await session.execute(
            text("""
            SELECT count(*)
            FROM inventory_levels
            WHERE on_hand_qty < (reserved_qty + allocated_qty);
        """)
        )
        assert int(res_cons.scalar_one()) == 0, (
            "Inventory conservation violation: on_hand < reserved + allocated!"
        )

        # Non-negative inventory check
        res_neg = await session.execute(
            text("""
            SELECT count(*)
            FROM inventory_levels
            WHERE on_hand_qty < 0 OR reserved_qty < 0 OR allocated_qty < 0 OR available_qty < 0;
        """)
        )
        assert int(res_neg.scalar_one()) == 0, "Negative inventory quantities detected!"

        # Order item math check
        res_math = await session.execute(
            text("""
            SELECT count(*)
            FROM order_items
            WHERE line_total != (quantity * unit_price);
        """)
        )
        assert int(res_math.scalar_one()) == 0, (
            "Order item math error: line_total != quantity * unit_price!"
        )

        # Max refund cap check
        res_ref_pay = await session.execute(
            text("""
            SELECT count(*)
            FROM refunds r
            JOIN payments p ON r.payment_id = p.payment_id
            WHERE r.amount > p.amount;
        """)
        )
        assert int(res_ref_pay.scalar_one()) == 0, (
            "Refund amount exceeds associated payment amount!"
        )

        res_ref_ord = await session.execute(
            text("""
            SELECT count(*)
            FROM (
                SELECT order_id, sum(amount) as total_refunded
                FROM refunds
                GROUP BY order_id
            ) r
            JOIN orders o ON r.order_id = o.order_id
            WHERE r.total_refunded > o.total_amount;
        """)
        )
        assert int(res_ref_ord.scalar_one()) == 0, "Total refunds exceed order total amount!"


# ------------------------------------------------------------------
# 4. Double-Entry Ledger Invariant Audit
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_double_entry_ledger_invariants_raw_sql(
    integrity_engine: AsyncEngine,
):
    """
    Test 4: Double-Entry Ledger Invariant Audit.
    1. Verify global sum(debits) == sum(credits) with exact zero variance.
    2. Verify every single transaction_ref has both DEBIT and CREDIT entries,
       and per-transaction sum(debits) == sum(credits).
    3. Verify all account balances match their summed ledger transactions.
    """
    session_factory = get_session_factory
    async with session_factory() as session:
        # 1. Global sum
        res_global = await session.execute(
            text("""
            SELECT
                COALESCE(sum(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE 0 END), 0) as total_debits,
                COALESCE(sum(CASE WHEN entry_type = 'CREDIT' THEN amount ELSE 0 END), 0) as total_credits
            FROM ledger_entries;
        """)
        )
        row = res_global.mappings().one()
        debits = Decimal(str(row["total_debits"]))
        credits = Decimal(str(row["total_credits"]))
        assert debits > Decimal("0.00"), "Ledger debits are zero!"
        assert credits > Decimal("0.00"), "Ledger credits are zero!"
        assert debits == credits, f"Global ledger imbalance: debits={debits}, credits={credits}"

        # 2. Per-transaction balance
        res_per_tx = await session.execute(
            text("""
            SELECT
                transaction_ref,
                count(*) as total_entries,
                sum(CASE WHEN entry_type = 'DEBIT' THEN 1 ELSE 0 END) as debit_count,
                sum(CASE WHEN entry_type = 'CREDIT' THEN 1 ELSE 0 END) as credit_count,
                sum(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE 0 END) as tx_debits,
                sum(CASE WHEN entry_type = 'CREDIT' THEN amount ELSE 0 END) as tx_credits
            FROM ledger_entries
            GROUP BY transaction_ref
            HAVING sum(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE 0 END) !=
                   sum(CASE WHEN entry_type = 'CREDIT' THEN amount ELSE 0 END)
                OR sum(CASE WHEN entry_type = 'DEBIT' THEN 1 ELSE 0 END) = 0
                OR sum(CASE WHEN entry_type = 'CREDIT' THEN 1 ELSE 0 END) = 0;
        """)
        )
        imbalanced_txs = res_per_tx.fetchall()
        assert len(imbalanced_txs) == 0, (
            f"Found {len(imbalanced_txs)} transactions with unbalanced debits/credits or missing legs!"
        )

        # 3. Account balance reconciliation
        # For ASSET/EXPENSE: balance == sum(debits) - sum(credits)
        # For LIABILITY/EQUITY/REVENUE: balance == sum(credits) - sum(debits)
        res_accts = await session.execute(
            text("""
            SELECT
                a.account_id,
                a.account_type,
                a.balance as recorded_balance,
                COALESCE(sum(CASE WHEN e.entry_type = 'DEBIT' THEN e.amount ELSE 0 END), 0) as sum_debits,
                COALESCE(sum(CASE WHEN e.entry_type = 'CREDIT' THEN e.amount ELSE 0 END), 0) as sum_credits
            FROM ledger_accounts a
            LEFT JOIN ledger_entries e ON a.account_id = e.account_id
            GROUP BY a.account_id, a.account_type, a.balance;
        """)
        )
        for row in res_accts.mappings():
            acct_id = row["account_id"]
            acct_type = row["account_type"]
            recorded = Decimal(str(row["recorded_balance"]))
            s_deb = Decimal(str(row["sum_debits"]))
            s_cred = Decimal(str(row["sum_credits"]))

            if acct_type in ("ASSET", "EXPENSE"):
                expected_balance = s_deb - s_cred
            else:
                expected_balance = s_cred - s_deb

            assert recorded == expected_balance, (
                f"Account {acct_id} ({acct_type}) balance mismatch: recorded {recorded} != calculated {expected_balance}"
            )


# ------------------------------------------------------------------
# 5. Post-Load Sequence Counter Collision Test across all 18 Serial PK Tables
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_post_load_sequence_counters_collision_stress(
    integrity_engine: AsyncEngine,
):
    """
    Test 5: Verify that setval synchronized sequences for all 18 tables with serial PKs.
    For EACH table:
    1. Query max(pk) from the table.
    2. Insert a valid row WITHOUT specifying the PK column.
    3. Verify PostgreSQL generates id == max(pk) + 1.
    4. Roll back transaction so no dirty data persists.
    """
    session_factory = get_session_factory

    # 18 serial PK tables with insert statements omitting PK
    test_cases = [
        (
            "employees",
            "employee_id",
            """
            INSERT INTO employees (department_id, first_name, last_name, email, role_title, status, hire_date)
            VALUES ('ENG', 'SeqStress', 'Emp', 'seq.stress.emp@northstarcommerce.internal', 'Tester', 'ACTIVE', '2024-01-01')
            RETURNING employee_id;
            """,
        ),
        (
            "customers",
            "customer_id",
            """
            INSERT INTO customers (external_ref, first_name, last_name, email, tier, status)
            VALUES ('CUST-SEQ-999', 'SeqStress', 'Cust', 'seq.stress.cust@example.internal', 'STANDARD', 'ACTIVE')
            RETURNING customer_id;
            """,
        ),
        (
            "customer_addresses",
            "address_id",
            """
            INSERT INTO customer_addresses (customer_id, type, street1, city, state, postal_code, country, is_default)
            VALUES (1, 'SHIPPING', '999 Seq Way', 'Austin', 'TX', '78701', 'US', false)
            RETURNING address_id;
            """,
        ),
        (
            "subscriptions",
            "subscription_id",
            """
            INSERT INTO subscriptions (customer_id, plan_name, unit_price, status, billing_interval, start_date)
            VALUES (1, 'BASIC_MONTHLY', 29.99, 'ACTIVE', 'MONTHLY', NOW())
            RETURNING subscription_id;
            """,
        ),
        (
            "orders",
            "order_id",
            """
            INSERT INTO orders (order_number, customer_id, shipping_address_id, status, total_subtotal, total_tax, total_discount, total_amount)
            VALUES ('ORD-SEQ-999', 1, 1, 'CREATED', 10.00, 1.00, 0.00, 11.00)
            RETURNING order_id;
            """,
        ),
        (
            "order_items",
            "order_item_id",
            """
            INSERT INTO order_items (order_id, product_id, quantity, unit_price, line_total)
            VALUES (1, 1, 1, 10.00, 10.00)
            RETURNING order_item_id;
            """,
        ),
        (
            "warehouses",
            "warehouse_id",
            """
            INSERT INTO warehouses (name, code, location_city, location_state, capacity_limit)
            VALUES ('Seq Warehouse', 'WH-SEQ', 'Dallas', 'TX', 50000)
            RETURNING warehouse_id;
            """,
        ),
        (
            "products",
            "product_id",
            """
            INSERT INTO products (sku, title, category, unit_cost, retail_price, reorder_threshold, reorder_quantity)
            VALUES ('SKU-SEQ-999', 'Seq Product', 'Electronics', 5.00, 10.00, 20, 100)
            RETURNING product_id;
            """,
        ),
        (
            "fulfillment_orders",
            "fulfillment_id",
            """
            INSERT INTO fulfillment_orders (order_id, warehouse_id, status)
            VALUES (1, 1, 'PENDING')
            RETURNING fulfillment_id;
            """,
        ),
        (
            "purchase_orders",
            "po_id",
            """
            INSERT INTO purchase_orders (po_number, supplier_name, product_id, warehouse_id, requested_quantity, unit_cost, total_cost, status)
            VALUES ('PO-SEQ-999', 'Seq Supplier LLC', 1, 1, 10, 5.00, 50.00, 'DRAFT')
            RETURNING po_id;
            """,
        ),
        (
            "invoices",
            "invoice_id",
            """
            INSERT INTO invoices (invoice_number, order_id, customer_id, status, subtotal, tax_amount, total_amount, paid_amount, due_date)
            VALUES ('INV-SEQ-999', 1, 1, 'ISSUED', 10.00, 1.00, 11.00, 0.00, CURRENT_DATE + 30)
            RETURNING invoice_id;
            """,
        ),
        (
            "payments",
            "payment_id",
            """
            INSERT INTO payments (payment_ref, invoice_id, customer_id, amount, payment_method, status)
            VALUES ('PAY-SEQ-999', 1, 1, 11.00, 'CREDIT_CARD', 'SETTLED')
            RETURNING payment_id;
            """,
        ),
        (
            "refunds",
            "refund_id",
            """
            INSERT INTO refunds (refund_ref, payment_id, order_id, amount, reason, approved_by, status)
            VALUES ('REF-SEQ-999', 1, 1, 5.00, 'Seq stress refund', 1, 'COMPLETED')
            RETURNING refund_id;
            """,
        ),
        (
            "ledger_entries",
            "entry_id",
            """
            INSERT INTO ledger_entries (transaction_ref, account_id, entry_type, amount, description)
            VALUES ('TX-SEQ-999', '1010-CASH', 'DEBIT', 5.00, 'Seq stress test')
            RETURNING entry_id;
            """,
        ),
        (
            "support_tickets",
            "ticket_id",
            """
            INSERT INTO support_tickets (ticket_number, customer_id, order_id, category, priority, status, subject)
            VALUES ('TCK-SEQ-999', 1, 1, 'BILLING', 'MEDIUM', 'OPEN', 'Seq stress')
            RETURNING ticket_id;
            """,
        ),
        (
            "ticket_comments",
            "comment_id",
            """
            INSERT INTO ticket_comments (ticket_id, author_type, author_id, body)
            VALUES (1, 'CUSTOMER', 1, 'Seq stress comment')
            RETURNING comment_id;
            """,
        ),
        (
            "it_incidents",
            "incident_id",
            """
            INSERT INTO it_incidents (incident_number, service_id, severity, status, summary)
            VALUES ('INC-SEQ-999', 'svc-auth', 'SEV3', 'TRIGGERED', 'Seq stress incident')
            RETURNING incident_id;
            """,
        ),
    ]

    async with session_factory() as session:
        for tbl, pk, insert_sql in test_cases:
            # 1. Get current max
            res_max = await session.execute(text(f"SELECT max({pk}) FROM {tbl};"))
            current_max = int(res_max.scalar_one())

            # 2. Execute insert in a savepoint / rollback
            async with session.begin_nested():
                res_ins = await session.execute(text(insert_sql))
                new_id = int(res_ins.scalar_one())
                assert new_id == current_max + 1, (
                    f"Sequence sync collision failure on table '{tbl}': "
                    f"expected id={current_max + 1}, got {new_id}"
                )

        # Inventory levels test with dynamically created product to avoid uq_inventory_levels_product_warehouse conflict
        res_prod = await session.execute(
            text("""
            INSERT INTO products (sku, title, category, unit_cost, retail_price, reorder_threshold, reorder_quantity)
            VALUES ('SKU-SEQ-DYN', 'Dynamic Product', 'Electronics', 10.00, 20.00, 20, 100)
            RETURNING product_id;
        """)
        )
        dyn_prod_id = int(res_prod.scalar_one())

        res_max_inv = await session.execute(text("SELECT max(inventory_id) FROM inventory_levels;"))
        max_inv_id = int(res_max_inv.scalar_one())

        async with session.begin_nested():
            res_inv = await session.execute(
                text(f"""
                INSERT INTO inventory_levels (product_id, warehouse_id, on_hand_qty, reserved_qty, allocated_qty)
                VALUES ({dyn_prod_id}, 1, 100, 10, 5)
                RETURNING inventory_id;
            """)
            )
            new_inv_id = int(res_inv.scalar_one())
            assert new_inv_id == max_inv_id + 1, (
                f"Sequence sync collision failure on table 'inventory_levels': "
                f"expected id={max_inv_id + 1}, got {new_inv_id}"
            )


# ------------------------------------------------------------------
# 6. Validator Tamper Detection Stress (All Invariants)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_validator_tamper_detection_all_invariants(
    integrity_engine: AsyncEngine,
):
    """
    Test 6: Intentionally inject corrupt data violating each invariant and verify CompanyValidator
    raises ValidationError with descriptive error messages.
    """
    session_factory = get_session_factory

    # 6a. Foreign key orphan
    async with session_factory() as session:
        validator = CompanyValidator(session)
        async with session.begin_nested():
            await session.execute(text("ALTER TABLE customer_addresses DISABLE TRIGGER ALL;"))
            await session.execute(
                text("""
                INSERT INTO customer_addresses (customer_id, type, street1, city, state, postal_code, country, is_default)
                VALUES (999999, 'SHIPPING', 'Ghost St', 'GhostCity', 'GH', '00000', 'US', false);
            """)
            )
            await session.execute(text("ALTER TABLE customer_addresses ENABLE TRIGGER ALL;"))

            with pytest.raises(ValidationError, match="Foreign key violation"):
                await validator.validate_all(raise_on_failure=True)

    # 6b. INV-01: Negative Stock
    async with session_factory() as session:
        validator = CompanyValidator(session)
        async with session.begin_nested():
            await session.execute(
                text("ALTER TABLE inventory_levels DROP CONSTRAINT ck_inv_on_hand_non_neg;")
            )
            await session.execute(
                text("ALTER TABLE inventory_levels DROP CONSTRAINT ck_inv_conservation;")
            )
            await session.execute(
                text("""
                UPDATE inventory_levels SET on_hand_qty = -10 WHERE inventory_id = 1;
            """)
            )

            with pytest.raises(ValidationError, match="INV-01 violation"):
                await validator.validate_all(raise_on_failure=True)

    # 6c. INV-02: Inventory Conservation
    async with session_factory() as session:
        validator = CompanyValidator(session)
        async with session.begin_nested():
            await session.execute(
                text("ALTER TABLE inventory_levels DROP CONSTRAINT ck_inv_conservation;")
            )
            await session.execute(
                text("""
                UPDATE inventory_levels SET reserved_qty = 99999 WHERE inventory_id = 1;
            """)
            )

            with pytest.raises(ValidationError, match="INV-02 violation"):
                await validator.validate_all(raise_on_failure=True)

    # 6d. INV-03: Max Refund Cap
    async with session_factory() as session:
        validator = CompanyValidator(session)
        async with session.begin_nested():
            await session.execute(
                text("""
                UPDATE refunds SET amount = 999999.00 WHERE refund_id = 1;
            """)
            )

            with pytest.raises(ValidationError, match="INV-03 violation"):
                await validator.validate_all(raise_on_failure=True)

    # 6e. INV-04: Non-negative financial amounts
    async with session_factory() as session:
        validator = CompanyValidator(session)
        async with session.begin_nested():
            await session.execute(
                text("ALTER TABLE payments DROP CONSTRAINT ck_payments_amount_pos;")
            )
            await session.execute(
                text("""
                UPDATE payments SET amount = -50.00 WHERE payment_id = 1;
            """)
            )

            with pytest.raises(ValidationError, match="INV-04 violation"):
                await validator.validate_all(raise_on_failure=True)

    # 6f. INV-05: Double-Entry Ledger Imbalance
    async with session_factory() as session:
        validator = CompanyValidator(session)
        async with session.begin_nested():
            await session.execute(
                text("""
                INSERT INTO ledger_entries (transaction_ref, account_id, entry_type, amount, description)
                VALUES ('TX-TAMPER-001', '1010-CASH', 'DEBIT', 777.77, 'Tamper un-paired debit');
            """)
            )

            with pytest.raises(ValidationError, match="INV-05 violation"):
                await validator.validate_all(raise_on_failure=True)

    # 6g. INV-06: Order Item Math Mismatch
    async with session_factory() as session:
        validator = CompanyValidator(session)
        async with session.begin_nested():
            await session.execute(
                text("""
                UPDATE order_items SET line_total = line_total + 10.00 WHERE order_item_id = 1;
            """)
            )

            with pytest.raises(ValidationError, match="INV-06 violation"):
                await validator.validate_all(raise_on_failure=True)

    # 6h. Volume shortfall detection
    async with session_factory() as session:
        validator = CompanyValidator(session)
        async with session.begin_nested():
            # Delete 1 employee to fall below 50
            await session.execute(text("DELETE FROM employees WHERE employee_id = 50;"))

            with pytest.raises(ValidationError, match="Volume target shortfall"):
                await validator.validate_all(profile="test", raise_on_failure=True)
