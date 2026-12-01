"""Pytest fixtures and configuration for EnterpriseSim tests."""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator

import pytest
from fastmcp import Client
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from enterprisesim.api.mcp_tools import mcp_app
from enterprisesim.api.rest import app as fastapi_app
from enterprisesim.config import get_settings, settings
from enterprisesim.core.database import (
    ensure_database_exists,
    get_admin_url,
    get_database_name,
    get_engine,
    get_session_factory,
    init_db,
)
from tests.e2e.helpers.db_inspector import DBInspector
from tests.e2e.helpers.state_reset import DatabaseResetHarness

ALL_DYNAMIC_TABLES = [
    "ticket_comments",
    "support_tickets",
    "it_incidents",
    "refunds",
    "payments",
    "invoices",
    "fulfillment_orders",
    "order_items",
    "orders",
    "purchase_orders",
    "warehouse_transfers",
    "inventory_levels",
    "ledger_entries",
    "subscriptions",
    "customer_addresses",
    "customers",
    "workflow_steps",
    "workflow_instances",
    "evaluator_event_journal",
]


# Configure test environment to point to test database
os.environ["ENTERPRISESIM_DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL",
    settings.test_database_url,
)

get_settings.cache_clear()


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register custom command-line options for EnterpriseSim test suite."""
    parser.addoption(
        "--assert-invariants",
        action="store_true",
        default=False,
        help="Assert composite business invariants across all 7 invariants at teardown.",
    )



@pytest.fixture(scope="session")
def test_db_url() -> str:
    """Return the PostgreSQL connection string for the test database."""
    return os.environ.get(
        "TEST_DATABASE_URL",
        settings.test_database_url,
    )


@pytest.fixture
async def async_engine(test_db_url: str) -> AsyncGenerator[AsyncEngine, None]:
    """Provide an AsyncEngine connected to the test database for the test."""
    await ensure_database_exists(
        get_database_name(test_db_url),
        admin_url=get_admin_url(test_db_url),
    )
    engine = get_engine(test_db_url)
    yield engine
    await engine.dispose()


@pytest.fixture
async def db_session(async_engine: AsyncEngine) -> AsyncGenerator[AsyncSession, None]:
    """
    Provide an isolated function-scoped AsyncSession.

    Automatically rolls back changes at fixture teardown to preserve test isolation.
    """
    session_factory = get_session_factory(async_engine)
    async with session_factory() as session:
        yield session
        await session.rollback()


@pytest.fixture
async def fresh_db(async_engine: AsyncEngine) -> AsyncGenerator[None, None]:
    """Cleanly re-create all database tables before a test that needs a clean slate."""
    await init_db(drop_existing=True, engine=async_engine)
    yield


@pytest.fixture(autouse=True)
async def reset_db_manager_per_test(test_db_url: str):
    """Ensure the global DatabaseSessionManager is recreated per test to avoid cross-loop errors."""
    from enterprisesim.config import get_settings, settings
    from enterprisesim.core import database

    settings.DATABASE_URL = test_db_url
    get_settings().DATABASE_URL = test_db_url

    if database._default_manager is not None:
        await database._default_manager.close()
    database._default_manager = database.DatabaseSessionManager(db_url=test_db_url)
    yield
    if database._default_manager is not None:
        await database._default_manager.close()
        database._default_manager = None
    settings.DATABASE_URL = test_db_url
    get_settings().DATABASE_URL = test_db_url


@pytest.fixture
async def clean_db(test_db_url: str) -> AsyncGenerator[None, None]:
    """
    Sub-25ms fast per-test table truncation isolation fixture.
    Truncates operational and customer tables with RESTART IDENTITY CASCADE
    while preserving static catalog reference data (departments, employees, products, accounts).
    """
    from enterprisesim.core import database

    if database._default_manager is not None:
        await database._default_manager.close()

    asyncpg_url = str(test_db_url).replace("postgresql+asyncpg://", "postgresql://")
    await DatabaseResetHarness.truncate_transactional_data(asyncpg_url, tables=ALL_DYNAMIC_TABLES)
    yield
    if database._default_manager is not None:
        await database._default_manager.close()
    await DatabaseResetHarness.truncate_transactional_data(asyncpg_url, tables=ALL_DYNAMIC_TABLES)


@pytest.fixture
async def db_inspector(test_db_url: str) -> AsyncGenerator[DBInspector, None]:
    """Provide an independent raw asyncpg DBInspector for ground truth assertions."""
    asyncpg_url = str(test_db_url).replace("postgresql+asyncpg://", "postgresql://")
    inspector = DBInspector(asyncpg_url)
    await inspector.connect()
    yield inspector
    await inspector.close()


@pytest.fixture
async def rest_client() -> AsyncGenerator[AsyncClient, None]:
    """Provide an in-memory httpx.AsyncClient using ASGITransport for sub-2ms REST calls."""
    transport = ASGITransport(app=fastapi_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture
async def mcp_client() -> AsyncGenerator[Client, None]:
    """Provide an in-process FastMCP Client for fast tool verification."""
    async with Client(mcp_app) as client:
        yield client


@pytest.fixture
async def seeded_catalog(clean_db):
    """Seed minimal warehouse, product, employee, department, and IT service."""
    import datetime
    from decimal import Decimal

    from sqlalchemy import select

    from enterprisesim.core.database import session_scope
    from enterprisesim.core.models import (
        Department,
        Employee,
        EmployeeStatus,
        InventoryLevel,
        ITService,
        Product,
        ServiceStatus,
        ServiceTier,
        Warehouse,
    )

    async with session_scope() as session:
        # Department
        dept = await session.scalar(select(Department).where(Department.department_id == "OPS"))
        if not dept:
            dept = Department(department_id="OPS", name="Operations", budget_code="OPS-001")
            session.add(dept)
            await session.flush()

        # Employee
        emp = await session.scalar(
            select(Employee).where(Employee.email == "agent01@northstar.com")
        )
        if not emp:
            emp = Employee(
                department_id=dept.department_id,
                first_name="Test",
                last_name="Agent",
                email="agent01@northstar.com",
                role_title="Support Lead",
                status=EmployeeStatus.ACTIVE,
                hire_date=datetime.date.today(),
            )
            session.add(emp)
            await session.flush()

        # Warehouse
        wh = await session.scalar(select(Warehouse).where(Warehouse.code == "WH-MAIN"))
        if not wh:
            wh = Warehouse(
                code="WH-MAIN",
                name="Main Distribution Center",
                location_city="Chicago",
                location_state="IL",
                capacity_limit=50000,
            )
            session.add(wh)
            await session.flush()

        # Product
        prod = await session.scalar(select(Product).where(Product.sku == "PROD-ALPHA"))
        if not prod:
            prod = Product(
                sku="PROD-ALPHA",
                title="Enterprise Laptop Pro",
                category="Electronics",
                unit_cost=Decimal("600.00"),
                retail_price=Decimal("999.00"),
                reorder_threshold=10,
                reorder_quantity=50,
            )
            session.add(prod)
            await session.flush()

        # Inventory level (on_hand=100)
        inv = await session.scalar(
            select(InventoryLevel).where(
                InventoryLevel.product_id == prod.product_id,
                InventoryLevel.warehouse_id == wh.warehouse_id,
            )
        )
        if not inv:
            inv = InventoryLevel(
                product_id=prod.product_id,
                warehouse_id=wh.warehouse_id,
                on_hand_qty=100,
                reserved_qty=0,
                allocated_qty=0,
            )
            session.add(inv)
            await session.flush()

        # IT Service
        svc = await session.scalar(
            select(ITService).where(ITService.service_id == "svc-checkout-api")
        )
        if not svc:
            svc = ITService(
                service_id="svc-checkout-api",
                name="Checkout API Gateway",
                tier=ServiceTier.TIER_1_CRITICAL,
                current_status=ServiceStatus.OPERATIONAL,
            )
            session.add(svc)
            await session.flush()
        else:
            svc.current_status = ServiceStatus.OPERATIONAL
            await session.flush()

        return {
            "department_id": dept.department_id,
            "employee_id": emp.employee_id,
            "warehouse_id": wh.warehouse_id,
            "product_id": prod.product_id,
            "service_id": svc.service_id,
        }
