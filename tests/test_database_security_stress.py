"""Stress tests for template database snapshot/restore latency, active connection termination, and SQL check constraints."""

from __future__ import annotations

import contextlib
import datetime
import statistics
import time
from decimal import Decimal

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from enterprisesim.config import get_settings
from enterprisesim.core.database import (
    ensure_database_exists,
    get_admin_url,
    get_session_factory,
    init_db,
    restore_from_template,
    restore_from_template_cli,
    snapshot_template_db,
    snapshot_template_db_cli,
    terminate_backends,
    validate_db_name,
)
from enterprisesim.core.models import (
    AddressType,
    Customer,
    CustomerAddress,
    Department,
    Employee,
    InventoryLevel,
    Invoice,
    LedgerAccount,
    LedgerEntry,
    Order,
    OrderItem,
    Payment,
    PaymentMethod,
    Product,
    Refund,
    Warehouse,
)


@pytest.fixture
async def admin_engine() -> AsyncEngine:
    """Administrative engine for setup and teardown, function-scoped."""
    settings = get_settings()
    engine = create_async_engine(settings.ADMIN_DATABASE_URL, isolation_level="AUTOCOMMIT")
    yield engine
    await engine.dispose()


# ------------------------------------------------------------------
# SECTION 1: Fast Reset SLA Benchmark & Dirty Connection Termination
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fast_reset_sla_benchmark_15_cycles(admin_engine: AsyncEngine):
    """
    Empirical Benchmark: Verify sub-200ms fast reset SLA across 15 consecutive cycles.
    Measures min, max, mean, and p95 latency.
    Asserts 100% of restore operations complete in < 200ms.
    """
    settings = get_settings()
    source_db = "enterprisesim_bench_src"
    template_name = "enterprisesim_bench_tpl"

    admin_url = settings.ADMIN_DATABASE_URL
    src_url = get_admin_url(settings.DATABASE_URL, admin_dbname=source_db)

    # 1. Prepare clean source database and seed base entity
    await ensure_database_exists(source_db, admin_url=admin_url)
    engine = create_async_engine(src_url)
    await init_db(drop_existing=True, engine=engine)

    session_factory = get_session_factory(engine)
    async with session_factory() as session:
        dept = Department(
            department_id="BENCH_DEPT",
            name="Benchmark Initial Department",
            budget_code="BENCH-001",
        )
        session.add(dept)
        await session.commit()
    await engine.dispose()

    # 2. Snapshot to template
    snap_ms = await snapshot_template_db(source_db, template_name, admin_url=admin_url)
    assert snap_ms > 0, "Snapshot creation failed"

    # Warmup cycle (initial catalog cache population)
    cold_start_ms = await restore_from_template(source_db, template_name, admin_url=admin_url)

    # 3. Execute 15 consecutive mutation -> restore cycles
    cycles = 15
    latencies: list[float] = []

    for i in range(cycles):
        # Mutate database with new records
        engine = create_async_engine(src_url)
        session_factory = get_session_factory(engine)
        async with session_factory() as session:
            mut_dept = Department(
                department_id=f"MUT_{i:03d}",
                name=f"Mutation Batch {i}",
                budget_code=f"MUT-{i:03d}",
            )
            session.add(mut_dept)
            await session.commit()

        # Dispose pool prior to restore
        await engine.dispose()

        # Timed restoration
        t0 = time.perf_counter()
        await restore_from_template(source_db, template_name, admin_url=admin_url)
        wall_ms = (time.perf_counter() - t0) * 1000
        latencies.append(wall_ms)

        # Assert state strictly reverted: only BENCH_DEPT remains
        engine = create_async_engine(src_url)
        session_factory = get_session_factory(engine)
        async with session_factory() as session:
            result = await session.execute(select(Department))
            depts = result.scalars().all()
            assert len(depts) == 1, (
                f"Cycle {i} failed state reversion; found {len(depts)} departments"
            )
            assert depts[0].department_id == "BENCH_DEPT"
        await engine.dispose()

    # Cleanup test databases
    async with admin_engine.connect() as conn:
        await conn.execute(text(f"DROP DATABASE IF EXISTS {source_db} WITH (FORCE)"))
        await conn.execute(text(f"DROP DATABASE IF EXISTS {template_name} WITH (FORCE)"))

    # 4. Statistical Analysis
    sorted_lat = sorted(latencies)
    min_lat = sorted_lat[0]
    mean_lat = statistics.fmean(latencies)
    max_lat = sorted_lat[-1]
    # Nearest rank p95
    p95_idx = int(0.95 * len(sorted_lat)) - 1
    p95_lat = sorted_lat[max(0, p95_idx)]

    print(
        f"\n[BENCHMARK] Fast Reset SLA (15 Cycles): "
        f"cold_start={cold_start_ms:.2f}ms, min={min_lat:.2f}ms, mean={mean_lat:.2f}ms, "
        f"max={max_lat:.2f}ms, p95={p95_lat:.2f}ms"
    )

    # Hard SLA Assertion: 100% of restore operations must be < 200ms
    assert max_lat < 200.0, (
        f"SLA violation: max restore latency was {max_lat:.2f}ms (threshold: 200.0ms). "
        f"Latencies: {latencies}"
    )
    assert p95_lat < 150.0, f"P95 latency exceeded 150ms: {p95_lat:.2f}ms"
    assert mean_lat < 120.0, f"Mean latency exceeded 120ms: {mean_lat:.2f}ms"


@pytest.mark.asyncio
async def test_restore_terminates_active_dirty_connections(admin_engine: AsyncEngine):
    """
    Adversarial Stress: Test fast restore while active client connections hold
    uncommitted transactions, write locks, and long queries.
    Assert that:
    1. restore_from_template does not hang or raise deadlock errors.
    2. Active dirty backend connections are forcibly terminated.
    3. The database is successfully restored to pristine template state.
    """
    settings = get_settings()
    source_db = "enterprisesim_dirty_src"
    template_name = "enterprisesim_dirty_tpl"
    admin_url = settings.ADMIN_DATABASE_URL
    src_url = get_admin_url(settings.DATABASE_URL, admin_dbname=source_db)

    # Setup base database with initial state
    await ensure_database_exists(source_db, admin_url=admin_url)
    engine = create_async_engine(src_url)
    await init_db(drop_existing=True, engine=engine)

    session_factory = get_session_factory(engine)
    async with session_factory() as session:
        dept = Department(
            department_id="PRISTINE_DEPT",
            name="Pristine Dept",
            budget_code="PRISTINE-001",
        )
        session.add(dept)
        await session.commit()
    await engine.dispose()

    # Snapshot to template
    await snapshot_template_db(source_db, template_name, admin_url=admin_url)

    # Create dirty backend engines holding active uncommitted transactions
    dirty_engine_1 = create_async_engine(src_url)
    dirty_engine_2 = create_async_engine(src_url)

    conn1 = await dirty_engine_1.connect()
    # Begin transaction, insert uncommitted row, do NOT commit
    await conn1.begin()
    await conn1.execute(
        text(
            "INSERT INTO departments (department_id, name, budget_code) VALUES ('UNCOMMITTED', 'Ghost', 'GHOST-01')"
        )
    )

    conn2 = await dirty_engine_2.connect()
    # Keep idle-in-transaction connection holding an exclusive advisory lock
    await conn2.begin()
    await conn2.execute(text("SELECT pg_advisory_xact_lock(12345)"))

    # Trigger restore_from_template while conn1 and conn2 are actively dirty!
    # restore_from_template must forcibly terminate backends and restore cleanly
    restore_ms = await restore_from_template(source_db, template_name, admin_url=admin_url)
    assert restore_ms > 0, "Restore under dirty connections failed"
    assert restore_ms < 200.0, f"Restore with dirty backends exceeded 200ms: {restore_ms:.2f}ms"

    # Verify that conn1 and conn2 have indeed been terminated
    with pytest.raises(DBAPIError):
        await conn1.execute(text("SELECT 1"))
    with pytest.raises(DBAPIError):
        await conn2.execute(text("SELECT 1"))

    # Cleanup dirty engine handles
    try:
        await dirty_engine_1.dispose()
        await dirty_engine_2.dispose()
    except Exception:
        pass

    # Verify restored state has only PRISTINE_DEPT
    fresh_engine = create_async_engine(src_url)
    session_factory = get_session_factory(fresh_engine)
    async with session_factory() as session:
        result = await session.execute(select(Department))
        depts = result.scalars().all()
        assert len(depts) == 1
        assert depts[0].department_id == "PRISTINE_DEPT"
    await fresh_engine.dispose()

    # Teardown
    async with admin_engine.connect() as conn:
        await conn.execute(text(f"DROP DATABASE IF EXISTS {source_db} WITH (FORCE)"))
        await conn.execute(text(f"DROP DATABASE IF EXISTS {template_name} WITH (FORCE)"))


@pytest.mark.asyncio
async def test_cli_snapshot_and_restore_with_dirty_connections(admin_engine: AsyncEngine):
    """Verify subprocess CLI implementation under active connection load."""
    settings = get_settings()
    source_db = "enterprisesim_cli_src"
    template_name = "enterprisesim_cli_tpl"
    admin_url = settings.ADMIN_DATABASE_URL
    src_url = get_admin_url(settings.DATABASE_URL, admin_dbname=source_db)

    await ensure_database_exists(source_db, admin_url=admin_url)
    engine = create_async_engine(src_url)
    await init_db(drop_existing=True, engine=engine)
    await engine.dispose()

    # CLI snapshot
    snap_ms = snapshot_template_db_cli(source_db, template_name)
    assert snap_ms > 0

    # Open dirty connection
    dirty_engine = create_async_engine(src_url)
    conn = await dirty_engine.connect()
    await conn.begin()
    await conn.execute(text("SELECT pg_sleep(0.1)"))

    # CLI restore (fork/exec subprocess overhead adds ~200ms; verify completes safely < 500ms)
    restore_ms = restore_from_template_cli(source_db, template_name)
    assert restore_ms > 0
    assert restore_ms < 500.0, f"CLI restore exceeded 500ms safety threshold: {restore_ms:.2f}ms"

    with contextlib.suppress(Exception):
        await dirty_engine.dispose()

    # Teardown
    async with admin_engine.connect() as conn:
        await conn.execute(text(f"DROP DATABASE IF EXISTS {source_db} WITH (FORCE)"))
        await conn.execute(text(f"DROP DATABASE IF EXISTS {template_name} WITH (FORCE)"))


# ------------------------------------------------------------------
# SECTION 2: Relational Constraints & Check Constraint Boundaries
# ------------------------------------------------------------------


@pytest.fixture
async def stress_db_engine() -> AsyncEngine:
    """Fixture providing an isolated database populated with full schema for constraint testing."""
    settings = get_settings()
    test_db = "enterprisesim_constraint_test"
    admin_url = settings.ADMIN_DATABASE_URL
    await ensure_database_exists(test_db, admin_url=admin_url)
    db_url = get_admin_url(settings.DATABASE_URL, admin_dbname=test_db)
    engine = create_async_engine(db_url)
    await init_db(drop_existing=True, engine=engine)
    yield engine
    await engine.dispose()
    admin_eng = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
    async with admin_eng.connect() as conn:
        await conn.execute(text(f"DROP DATABASE IF EXISTS {test_db} WITH (FORCE)"))
    await admin_eng.dispose()


@pytest.mark.asyncio
async def test_inventory_check_constraints_boundary(stress_db_engine: AsyncEngine):
    """
    Stress-test inventory check constraints:
    - on_hand_qty >= 0
    - reserved_qty >= 0
    - allocated_qty >= 0
    - on_hand_qty >= (reserved_qty + allocated_qty) [Conservation rule]
    """
    session_factory = get_session_factory(stress_db_engine)

    async with session_factory() as session:
        wh = Warehouse(
            code="WH-01",
            name="Main Warehouse",
            location_city="Seattle",
            location_state="WA",
            capacity_limit=1000,
        )
        prod = Product(
            sku="SKU-INV-01",
            title="Stress Test Widget",
            category="Hardware",
            unit_cost=Decimal("10.00"),
            retail_price=Decimal("20.00"),
        )
        session.add_all([wh, prod])
        await session.commit()
        wh_id = wh.warehouse_id
        prod_id = prod.product_id

    # 1. Negative on_hand_qty
    async with session_factory() as session:
        inv = InventoryLevel(
            product_id=prod_id,
            warehouse_id=wh_id,
            on_hand_qty=-1,
            reserved_qty=0,
            allocated_qty=0,
        )
        session.add(inv)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_inv_on_hand_non_neg" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 2. Negative reserved_qty
    async with session_factory() as session:
        inv = InventoryLevel(
            product_id=prod_id,
            warehouse_id=wh_id,
            on_hand_qty=10,
            reserved_qty=-1,
            allocated_qty=0,
        )
        session.add(inv)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_inv_reserved_non_neg" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 3. Negative allocated_qty
    async with session_factory() as session:
        inv = InventoryLevel(
            product_id=prod_id,
            warehouse_id=wh_id,
            on_hand_qty=10,
            reserved_qty=0,
            allocated_qty=-1,
        )
        session.add(inv)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_inv_allocated_non_neg" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 4. Conservation violation: reserved + allocated > on_hand
    async with session_factory() as session:
        inv = InventoryLevel(
            product_id=prod_id,
            warehouse_id=wh_id,
            on_hand_qty=10,
            reserved_qty=7,
            allocated_qty=4,  # 7 + 4 = 11 > 10
        )
        session.add(inv)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_inv_conservation" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 5. Boundary equality: reserved + allocated == on_hand (Valid!)
    async with session_factory() as session:
        inv = InventoryLevel(
            product_id=prod_id,
            warehouse_id=wh_id,
            on_hand_qty=10,
            reserved_qty=6,
            allocated_qty=4,  # 6 + 4 = 10 == 10
        )
        session.add(inv)
        await session.commit()
        assert inv.available_qty == 0


@pytest.mark.asyncio
async def test_product_pricing_and_reorder_constraints(stress_db_engine: AsyncEngine):
    """
    Stress-test product check constraints:
    - unit_cost >= 0
    - retail_price >= 0
    - reorder_threshold >= 0
    - reorder_quantity > 0
    """
    session_factory = get_session_factory(stress_db_engine)

    # 1. Negative unit_cost
    async with session_factory() as session:
        p = Product(
            sku="SKU-NEG-COST",
            title="Bad Cost Widget",
            category="Hardware",
            unit_cost=Decimal("-10.00"),
            retail_price=Decimal("15.00"),
        )
        session.add(p)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_products_unit_cost_non_neg" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 2. Negative retail_price
    async with session_factory() as session:
        p = Product(
            sku="SKU-NEG-PRICE",
            title="Bad Price Widget",
            category="Hardware",
            unit_cost=Decimal("10.00"),
            retail_price=Decimal("-5.00"),
        )
        session.add(p)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_products_retail_price_non_neg" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 3. Negative reorder_threshold
    async with session_factory() as session:
        p = Product(
            sku="SKU-NEG-THRESH",
            title="Bad Threshold Widget",
            category="Hardware",
            unit_cost=Decimal("10.00"),
            retail_price=Decimal("15.00"),
            reorder_threshold=-1,
        )
        session.add(p)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_products_reorder_threshold_non_neg" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 4. Zero reorder_quantity (must be > 0)
    async with session_factory() as session:
        p = Product(
            sku="SKU-ZERO-REORDER",
            title="Zero Reorder Widget",
            category="Hardware",
            unit_cost=Decimal("10.00"),
            retail_price=Decimal("15.00"),
            reorder_quantity=0,
        )
        session.add(p)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_products_reorder_quantity_pos" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()


@pytest.mark.asyncio
async def test_order_and_order_item_check_constraints(stress_db_engine: AsyncEngine):
    """
    Stress-test orders and order_items constraints:
    - orders: total_amount >= 0, total_tax >= 0, total_subtotal >= 0, total_discount >= 0
    - order_items: quantity > 0, unit_price >= 0, line_total >= 0
    """
    session_factory = get_session_factory(stress_db_engine)

    async with session_factory() as session:
        cust = Customer(
            external_ref="CUST-ORD-01",
            first_name="Order",
            last_name="Tester",
            email="ordertester@northstar.internal",
        )
        session.add(cust)
        await session.commit()
        cust_id = cust.customer_id

        addr = CustomerAddress(
            customer_id=cust_id,
            type=AddressType.SHIPPING,
            street1="123 Main",
            city="Seattle",
            state="WA",
            postal_code="98101",
        )
        prod = Product(
            sku="SKU-ORD-01",
            title="Order Product",
            category="Supplies",
            unit_cost=Decimal("5.00"),
            retail_price=Decimal("10.00"),
        )
        session.add_all([addr, prod])
        await session.commit()
        addr_id = addr.address_id
        prod_id = prod.product_id

    # 1. Negative total_amount on orders
    async with session_factory() as session:
        ord_obj = Order(
            order_number="ORD-NEG-001",
            customer_id=cust_id,
            shipping_address_id=addr_id,
            total_amount=Decimal("-1.00"),
        )
        session.add(ord_obj)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_orders_amount_non_neg" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 2. Negative total_tax on orders
    async with session_factory() as session:
        ord_obj = Order(
            order_number="ORD-NEG-TAX-001",
            customer_id=cust_id,
            shipping_address_id=addr_id,
            total_amount=Decimal("10.00"),
            total_tax=Decimal("-0.50"),
        )
        session.add(ord_obj)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_orders_tax_non_neg" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()

    # Create valid order for item testing
    async with session_factory() as session:
        valid_order = Order(
            order_number="ORD-VALID-001",
            customer_id=cust_id,
            shipping_address_id=addr_id,
            total_amount=Decimal("20.00"),
            total_subtotal=Decimal("20.00"),
        )
        session.add(valid_order)
        await session.commit()
        valid_order_id = valid_order.order_id

    # 3. Zero quantity in order_items (must be > 0)
    async with session_factory() as session:
        item = OrderItem(
            order_id=valid_order_id,
            product_id=prod_id,
            quantity=0,
            unit_price=Decimal("10.00"),
            line_total=Decimal("0.00"),
        )
        session.add(item)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_order_items_quantity_pos" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 4. Negative unit_price in order_items
    async with session_factory() as session:
        item = OrderItem(
            order_id=valid_order_id,
            product_id=prod_id,
            quantity=1,
            unit_price=Decimal("-5.00"),
            line_total=Decimal("-5.00"),
        )
        session.add(item)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_order_items_unit_price_non_neg" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()


@pytest.mark.asyncio
async def test_warehouse_capacity_check_constraint(stress_db_engine: AsyncEngine):
    """Stress-test warehouse capacity_limit > 0."""
    session_factory = get_session_factory(stress_db_engine)

    async with session_factory() as session:
        wh = Warehouse(
            code="WH-ZERO-CAP",
            name="Zero Cap WH",
            location_city="Denver",
            location_state="CO",
            capacity_limit=0,
        )
        session.add(wh)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_warehouses_capacity_pos" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()


@pytest.mark.asyncio
async def test_financial_models_check_constraints(stress_db_engine: AsyncEngine):
    """
    Stress-test financial check constraints:
    - invoices: total_amount >= 0, subtotal >= 0, tax_amount >= 0, paid_amount >= 0
    - payments: amount > 0
    - refunds: amount > 0
    - ledger_entries: amount > 0
    """
    session_factory = get_session_factory(stress_db_engine)

    async with session_factory() as session:
        dept = Department(department_id="FIN_DEPT", name="Finance", budget_code="FIN-001")
        session.add(dept)
        await session.commit()

        emp = Employee(
            department_id="FIN_DEPT",
            first_name="Fin",
            last_name="Manager",
            email="finman@northstar.internal",
            role_title="Billing Director",
            hire_date=datetime.date.today(),
        )
        cust = Customer(
            external_ref="CUST-FIN-01",
            first_name="Fin",
            last_name="Customer",
            email="fincust@northstar.internal",
        )
        acct = LedgerAccount(
            account_id="1010-CASH",
            account_name="Cash Accounts",
            account_type="ASSET",
        )
        session.add_all([emp, cust, acct])
        await session.commit()
        cust_id = cust.customer_id
        emp_id = emp.employee_id
        acct_id = acct.account_id

        addr = CustomerAddress(
            customer_id=cust_id,
            type=AddressType.SHIPPING,
            street1="123 Fin Street",
            city="New York",
            state="NY",
            postal_code="10001",
        )
        session.add(addr)
        await session.commit()
        addr_id = addr.address_id

        ord_obj = Order(
            order_number="ORD-FIN-001",
            customer_id=cust_id,
            shipping_address_id=addr_id,
            total_amount=Decimal("100.00"),
            total_subtotal=Decimal("100.00"),
        )
        session.add(ord_obj)
        await session.commit()
        ord_id = ord_obj.order_id

        # Valid invoice for payments/refunds
        inv = Invoice(
            invoice_number="INV-STRESS-001",
            customer_id=cust_id,
            order_id=ord_id,
            total_amount=Decimal("100.00"),
            subtotal=Decimal("100.00"),
            due_date=datetime.date.today(),
        )
        session.add(inv)
        await session.commit()
        inv_id = inv.invoice_id

    # 1. Negative total_amount on invoice
    async with session_factory() as session:
        bad_inv = Invoice(
            invoice_number="INV-NEG-001",
            customer_id=cust_id,
            total_amount=Decimal("-50.00"),
            subtotal=Decimal("0.00"),
            due_date=datetime.date.today(),
        )
        session.add(bad_inv)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_invoices_total_non_neg" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 2. Payment amount <= 0
    async with session_factory() as session:
        pmt = Payment(
            payment_ref="PMT-ZERO-001",
            invoice_id=inv_id,
            customer_id=cust_id,
            amount=Decimal("0.00"),
            payment_method=PaymentMethod.CREDIT_CARD,
        )
        session.add(pmt)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_payments_amount_pos" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 3. Create valid payment for refund testing
    async with session_factory() as session:
        valid_pmt = Payment(
            payment_ref="PMT-VALID-001",
            invoice_id=inv_id,
            customer_id=cust_id,
            amount=Decimal("50.00"),
            payment_method=PaymentMethod.CREDIT_CARD,
        )
        session.add(valid_pmt)
        await session.commit()
        pmt_id = valid_pmt.payment_id

    # 4. Refund amount <= 0
    async with session_factory() as session:
        ref = Refund(
            refund_ref="REF-ZERO-001",
            payment_id=pmt_id,
            order_id=ord_id,
            amount=Decimal("-10.00"),
            reason="Defective",
            approved_by=emp_id,
        )
        session.add(ref)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_refunds_amount_pos" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 5. LedgerEntry amount <= 0
    async with session_factory() as session:
        entry = LedgerEntry(
            transaction_ref="TX-ZERO-001",
            account_id=acct_id,
            entry_type="DEBIT",
            amount=Decimal("0.00"),
        )
        session.add(entry)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "ck_ledger_entries_amount_pos" in str(exc_info.value)
            or "check constraint" in str(exc_info.value).lower()
        )
        await session.rollback()


@pytest.mark.asyncio
async def test_foreign_key_constraints_enforcement(stress_db_engine: AsyncEngine):
    """
    Stress-test referential integrity:
    Verify foreign keys block commits referencing non-existent parent rows.
    """
    session_factory = get_session_factory(stress_db_engine)

    # 1. order_items referencing non-existent product_id
    async with session_factory() as session:
        cust = Customer(
            external_ref="CUST-FK-01",
            first_name="FK",
            last_name="Tester",
            email="fk@northstar.internal",
        )
        session.add(cust)
        await session.commit()
        cust_id = cust.customer_id

        addr = CustomerAddress(
            customer_id=cust_id,
            type=AddressType.SHIPPING,
            street1="1 FK Way",
            city="Seattle",
            state="WA",
            postal_code="98101",
        )
        session.add(addr)
        await session.commit()
        addr_id = addr.address_id

        ord_obj = Order(
            order_number="ORD-FK-001",
            customer_id=cust_id,
            shipping_address_id=addr_id,
            total_amount=Decimal("10.00"),
            total_subtotal=Decimal("10.00"),
        )
        session.add(ord_obj)
        await session.commit()
        ord_id = ord_obj.order_id

    async with session_factory() as session:
        # 999999 does not exist in products table
        bad_item = OrderItem(
            order_id=ord_id,
            product_id=999999,
            quantity=1,
            unit_price=Decimal("10.00"),
            line_total=Decimal("10.00"),
        )
        session.add(bad_item)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "foreign key constraint" in str(exc_info.value).lower()
            or "fk" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 2. orders referencing non-existent customer_id
    async with session_factory() as session:
        bad_ord = Order(
            order_number="ORD-BAD-CUST",
            customer_id=999999,  # Non-existent customer integer
            shipping_address_id=addr_id,
            total_amount=Decimal("10.00"),
        )
        session.add(bad_ord)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert "foreign key constraint" in str(exc_info.value).lower()
        await session.rollback()

    # 3. inventory_levels referencing non-existent warehouse_id
    async with session_factory() as session:
        prod = Product(
            sku="SKU-FK-PROD",
            title="Prod",
            category="Tools",
            unit_cost=Decimal("10.00"),
            retail_price=Decimal("20.00"),
        )
        session.add(prod)
        await session.commit()
        prod_id = prod.product_id

        bad_inv = InventoryLevel(
            product_id=prod_id,
            warehouse_id=999999,  # Non-existent warehouse
            on_hand_qty=10,
            reserved_qty=0,
            allocated_qty=0,
        )
        session.add(bad_inv)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert "foreign key constraint" in str(exc_info.value).lower()
        await session.rollback()


@pytest.mark.asyncio
async def test_unique_constraint_collisions(stress_db_engine: AsyncEngine):
    """
    Stress-test uniqueness collisions:
    - duplicate departments.department_id
    - duplicate customers.email
    - duplicate customers.external_ref
    - duplicate warehouses.code
    - duplicate products.sku
    - duplicate composite inventory_levels (product_id, warehouse_id)
    """
    session_factory = get_session_factory(stress_db_engine)

    # 1. Duplicate departments.department_id (PK collision)
    async with session_factory() as session:
        d1 = Department(department_id="ENG", name="Engineering", budget_code="ENG-01")
        session.add(d1)
        await session.commit()

    async with session_factory() as session:
        d2 = Department(department_id="ENG", name="Duplicate Eng", budget_code="ENG-02")
        session.add(d2)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "unique" in str(exc_info.value).lower()
            or "duplicate key" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 2. Duplicate customers.email
    async with session_factory() as session:
        c1 = Customer(
            external_ref="CUST-UNIQ-01",
            first_name="Jane",
            last_name="Doe",
            email="unique@northstar.internal",
        )
        session.add(c1)
        await session.commit()

    async with session_factory() as session:
        c2 = Customer(
            external_ref="CUST-UNIQ-02",
            first_name="John",
            last_name="Smith",
            email="unique@northstar.internal",  # Duplicate email
        )
        session.add(c2)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "unique" in str(exc_info.value).lower()
            or "duplicate key" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 3. Duplicate warehouses.code
    async with session_factory() as session:
        w1 = Warehouse(
            code="WH-SEA",
            name="Seattle Hub",
            location_city="Seattle",
            location_state="WA",
            capacity_limit=5000,
        )
        session.add(w1)
        await session.commit()

    async with session_factory() as session:
        w2 = Warehouse(
            code="WH-SEA",  # Duplicate code
            name="Seattle Alternate",
            location_city="Seattle",
            location_state="WA",
            capacity_limit=3000,
        )
        session.add(w2)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "unique" in str(exc_info.value).lower()
            or "duplicate key" in str(exc_info.value).lower()
        )
        await session.rollback()

    # 4. Duplicate composite inventory_levels (product_id, warehouse_id)
    async with session_factory() as session:
        prod = Product(
            sku="SKU-UNIQ-PROD",
            title="Uniq Prod",
            category="Toys",
            unit_cost=Decimal("5.00"),
            retail_price=Decimal("10.00"),
        )
        session.add(prod)
        await session.commit()
        prod_id = prod.product_id

        # Insert first inventory level for (prod_id, w1.warehouse_id)
        inv1 = InventoryLevel(
            product_id=prod_id,
            warehouse_id=w1.warehouse_id,
            on_hand_qty=50,
            reserved_qty=0,
            allocated_qty=0,
        )
        session.add(inv1)
        await session.commit()

    async with session_factory() as session:
        inv2 = InventoryLevel(
            product_id=prod_id,
            warehouse_id=w1.warehouse_id,  # Duplicate composite key
            on_hand_qty=25,
            reserved_qty=0,
            allocated_qty=0,
        )
        session.add(inv2)
        with pytest.raises(IntegrityError) as exc_info:
            await session.commit()
        assert (
            "uq_inventory_levels_product_warehouse" in str(exc_info.value)
            or "unique" in str(exc_info.value).lower()
            or "duplicate key" in str(exc_info.value).lower()
        )
        await session.rollback()


# ------------------------------------------------------------------
# SECTION 3: Database Identifier Injection & Protected DB Isolated Isolation
# ------------------------------------------------------------------


def test_validate_db_name_blocks_sql_injection():
    """Verify that validate_db_name raises ValueError on dangerous SQL injection vectors."""
    injection_payloads = [
        "test; DROP TABLE users;",
        "db' OR '1'='1",
        "db; --",
        "db/*comment*/",
        'db"quoted"',
        "db name with spaces",
        "db$special",
        "db-with-hyphen",
        "../../../etc/passwd",
        "db\x00nullbyte",
        "",  # Empty
        "a" * 64,  # Exceeds 63 characters
        "db\nnewline",
        "db;SELECT pg_sleep(10);",
    ]

    for payload in injection_payloads:
        with pytest.raises(ValueError, match="Invalid database name"):
            validate_db_name(payload)


def test_validate_db_name_protects_operant_and_system_databases():
    """
    Verify that validate_db_name strictly raises ValueError for production_db
    and PostgreSQL system databases across case variations.
    """
    protected_cases = [
        "production_db",
        "OPERANT_DB",
        "Operant_Db",
        "postgres",
        "POSTGRES",
        "template0",
        "TEMPLATE0",
        "template1",
        "Template1",
    ]

    for protected in protected_cases:
        with pytest.raises(ValueError, match="protected system database"):
            validate_db_name(protected)


def test_validate_db_name_accepts_valid_identifiers():
    """Verify safe identifiers are returned unmodified."""
    valid_names = [
        "enterprisesim",
        "enterprisesim_test",
        "enterprisesim_seed",
        "db_123",
        "my_company_prod_v2",
        "A" * 63,
    ]
    for valid in valid_names:
        assert validate_db_name(valid) == valid


@pytest.mark.asyncio
async def test_api_entrypoints_enforce_injection_and_operant_protection():
    """
    Verify that all database administrative entrypoints reject production_db
    and injection strings BEFORE attempting any database execution.
    """
    # 1. snapshot_template_db
    with pytest.raises(ValueError, match="protected system database"):
        await snapshot_template_db(source_db="production_db", template_name="safe_tmpl")
    with pytest.raises(ValueError, match="protected system database"):
        await snapshot_template_db(source_db="enterprisesim_test", template_name="production_db")
    with pytest.raises(ValueError, match="Invalid database name"):
        await snapshot_template_db(
            source_db="db; DROP DATABASE postgres;", template_name="safe_tmpl"
        )

    # 2. restore_from_template
    with pytest.raises(ValueError, match="protected system database"):
        await restore_from_template(target_db="production_db", template_name="safe_tmpl")
    with pytest.raises(ValueError, match="protected system database"):
        await restore_from_template(target_db="enterprisesim_test", template_name="production_db")
    with pytest.raises(ValueError, match="Invalid database name"):
        await restore_from_template(target_db="safe_target", template_name="db' OR '1'='1")

    # 3. terminate_backends
    with pytest.raises(ValueError, match="protected system database"):
        await terminate_backends(db_name="production_db")
    with pytest.raises(ValueError, match="Invalid database name"):
        await terminate_backends(db_name="db; --")

    # 4. ensure_database_exists
    with pytest.raises(ValueError, match="protected system database"):
        await ensure_database_exists(db_name="production_db")
    with pytest.raises(ValueError, match="Invalid database name"):
        await ensure_database_exists(db_name="test; DROP TABLE users;")

    # 5. CLI entrypoints
    with pytest.raises(ValueError, match="protected system database"):
        snapshot_template_db_cli(source_db="production_db", template_name="test")
    with pytest.raises(ValueError, match="protected system database"):
        restore_from_template_cli(target_db="production_db", template_name="test")
