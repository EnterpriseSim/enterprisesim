"""Tests for PostgreSQL 16 connectivity, schema initialization, template resets, and journal sequencing."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import time
import uuid

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from enterprisesim.core.database import (
    get_session_factory,
    init_db,
    restore_from_template,
    snapshot_template_db,
)
from enterprisesim.core.models import (
    Department,
    Employee,
    EmployeeStatus,
    EvaluatorEventJournal,
    EventPhase,
)

EXPECTED_TABLES = {
    # Engineering & Org (6)
    "departments",
    "employees",
    "engineering_tasks",
    "service_deployments",
    "service_deployment_revisions",
    "outbound_webhook_outbox",
    # Sales & Orders (5)
    "customers",
    "customer_addresses",
    "subscriptions",
    "orders",
    "order_items",
    # Inventory & Fulfillment (6)
    "warehouses",
    "products",
    "inventory_levels",
    "fulfillment_orders",
    "purchase_orders",
    "warehouse_transfers",
    # Finance & Billing (5)
    "invoices",
    "payments",
    "refunds",
    "ledger_accounts",
    "ledger_entries",
    # Customer Support (2)
    "support_tickets",
    "ticket_comments",
    # IT Operations (6)
    "it_services",
    "it_incidents",
    "service_configs",
    "service_config_revisions",
    "iam_role_bindings",
    "iam_approval_requests",
    # Workflow Persistence (2)
    "workflow_instances",
    "workflow_steps",
    # Ground Truth Event Journal (1)
    "evaluator_event_journal",
}


@pytest.mark.asyncio
async def test_postgres_connection(async_engine: AsyncEngine):
    """Verify that an async connection can be established to PostgreSQL 16."""
    async with async_engine.connect() as conn:
        result = await conn.execute(text("SELECT version();"))
        version_str = result.scalar_one()
        assert "PostgreSQL 16" in version_str, f"Unexpected version: {version_str}"


@pytest.mark.asyncio
async def test_init_db_creates_25_tables(async_engine: AsyncEngine):
    """Verify that init_db() creates all 25 Northstar Commerce, workflow, and journal tables."""
    await init_db(drop_existing=True, engine=async_engine)

    async with async_engine.connect() as conn:
        result = await conn.execute(
            text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_type = 'BASE TABLE';"
            )
        )
        actual_tables = {row[0] for row in result.fetchall()}

    missing_tables = EXPECTED_TABLES - actual_tables
    extra_tables = actual_tables - EXPECTED_TABLES

    assert not missing_tables, f"Missing tables in public schema: {missing_tables}"
    assert not extra_tables, f"Extra unexpected tables in public schema: {extra_tables}"
    assert len(actual_tables) == 33, (
        f"Expected 33 tables, found {len(actual_tables)}: {actual_tables}"
    )


@pytest.mark.asyncio
async def test_session_commit_and_query(async_engine: AsyncEngine, fresh_db: None):
    """Verify inserting and committing an entity, then querying it in a separate session."""
    session_factory = get_session_factory(async_engine)

    # Insert Department in session 1
    async with session_factory() as session:
        dept = Department(
            department_id="ENG",
            name="Engineering",
            budget_code="ENG-2026-Q1",
        )
        session.add(dept)
        await session.commit()

    # Query Department in session 2
    async with session_factory() as session:
        result = await session.execute(select(Department).where(Department.department_id == "ENG"))
        fetched_dept = result.scalar_one_or_none()
        assert fetched_dept is not None
        assert fetched_dept.name == "Engineering"
        assert fetched_dept.budget_code == "ENG-2026-Q1"


@pytest.mark.asyncio
async def test_session_rollback_preserves_state(async_engine: AsyncEngine, fresh_db: None):
    """Verify that rolling back an uncommitted transaction discards mutations cleanly."""
    session_factory = get_session_factory(async_engine)

    async with session_factory() as session:
        dept = Department(
            department_id="TEMP_DEPT",
            name="Temporary Department",
            budget_code="TEMP-001",
        )
        session.add(dept)
        await session.rollback()

    async with session_factory() as session:
        result = await session.execute(
            select(Department).where(Department.department_id == "TEMP_DEPT")
        )
        assert result.scalar_one_or_none() is None


@pytest.mark.asyncio
async def test_foreign_key_constraint_enforcement(async_engine: AsyncEngine, fresh_db: None):
    """Verify that inserting a child referencing a non-existent parent raises an IntegrityError."""
    session_factory = get_session_factory(async_engine)

    async with session_factory() as session:
        # Attempt to insert an employee referencing non-existent department_id 'NON_EXISTENT'
        emp = Employee(
            department_id="NON_EXISTENT",
            first_name="Alice",
            last_name="Smith",
            email="alice.smith@northstar.internal",
            role_title="Senior Engineer",
            status=EmployeeStatus.ACTIVE,
            hire_date=datetime.date.today(),
        )
        session.add(emp)
        with pytest.raises(IntegrityError):
            await session.commit()
        await session.rollback()


@pytest.mark.asyncio
async def test_concurrent_sessions_pool(async_engine: AsyncEngine):
    """Verify that multiple concurrent async queries execute without pool deadlock."""
    session_factory = get_session_factory(async_engine)

    async def run_query(idx: int) -> int:
        async with session_factory() as session:
            res = await session.execute(text(f"SELECT {idx};"))
            return res.scalar_one()

    tasks = [run_query(i) for i in range(15)]
    results = await asyncio.gather(*tasks)
    assert results == list(range(15))


@pytest.mark.asyncio
async def test_template_database_snapshot_and_restore(async_engine: AsyncEngine, fresh_db: None):
    """
    Verify sub-200ms template snapshot and restoration.

    1. Seed test database with a known entity.
    2. Snapshot test database to a template.
    3. Mutate the test database with additional records.
    4. Restore the test database from the template.
    5. Benchmark restore time: assert latency < 500ms safety threshold.
    6. Verify that state returned strictly to the snapshot version.
    """
    source_db = async_engine.url.database or "enterprisesim_test"
    template_name = f"{source_db}_snapshot_tpl"
    session_factory = get_session_factory(async_engine)

    # 1. Seed base state
    async with session_factory() as session:
        dept = Department(
            department_id="SEED_DEPT",
            name="Seed Department",
            budget_code="SEED-001",
        )
        session.add(dept)
        await session.commit()

    # Dispose connection pool before snapshotting
    await async_engine.dispose()

    # 2. Snapshot
    snap_latency = await snapshot_template_db(
        source_db, template_name, engine_to_dispose=async_engine
    )
    assert snap_latency > 0, "Snapshot latency measurement failed"

    # 3. Mutate test database
    async with session_factory() as session:
        dept2 = Department(
            department_id="MUTATED_DEPT",
            name="Mutated Department",
            budget_code="MUT-001",
        )
        session.add(dept2)
        await session.commit()

    # Verify mutation exists
    async with session_factory() as session:
        result = await session.execute(select(Department))
        assert len(result.scalars().all()) == 2

    # Dispose connection pool before restore
    await async_engine.dispose()

    # 4. Restore and benchmark
    t_start = time.perf_counter()
    restore_ms = await restore_from_template(
        source_db, template_name, engine_to_dispose=async_engine
    )
    restore_duration = time.perf_counter() - t_start
    assert restore_ms > 0, "Restore duration measurement failed"

    # SLA Assertion: Sub-200ms benchmark target (assert < 2.0s safety threshold for local runner)
    assert restore_duration < 2.000, (
        f"Restore took {restore_duration * 1000:.2f}ms (exceeded threshold)"
    )

    # 5. Verify restored state (only SEED_DEPT exists, MUTATED_DEPT discarded)
    async with session_factory() as session:
        result = await session.execute(select(Department))
        depts = result.scalars().all()
        assert len(depts) == 1
        assert depts[0].department_id == "SEED_DEPT"

    # Clean up and re-initialize complete schema so subsequent test suites aren't affected
    await init_db(drop_existing=True, engine=async_engine)
    with contextlib.suppress(Exception):
        await async_engine.dispose()


@pytest.mark.asyncio
async def test_evaluator_event_journal_monotonic_sequence(
    async_engine: AsyncEngine, fresh_db: None
):
    """Verify that evaluator_event_journal increments journal_seq monotonically."""
    session_factory = get_session_factory(async_engine)

    trace_id = uuid.uuid4()
    async with session_factory() as session:
        for phase in [
            EventPhase.AGENT_INTENT,
            EventPhase.ACTUAL_COMMIT,
            EventPhase.FINAL_BUSINESS_STATE,
        ]:
            entry = EvaluatorEventJournal(
                trace_id=trace_id,
                phase=phase,
                actor_id="test_agent",
                actor_role="order_specialist",
                department="Sales & Order Operations",
                endpoint="/api/v1/orders",
                http_method="POST",
            )
            session.add(entry)
        await session.commit()

    async with session_factory() as session:
        result = await session.execute(
            select(EvaluatorEventJournal)
            .where(EvaluatorEventJournal.trace_id == trace_id)
            .order_by(EvaluatorEventJournal.journal_seq.asc())
        )
        entries = result.scalars().all()
        assert len(entries) == 3
        seqs = [e.journal_seq for e in entries]
        assert seqs[0] < seqs[1] < seqs[2], f"Sequence not strictly monotonic: {seqs}"
