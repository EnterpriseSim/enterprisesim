"""Integration contract tests for database safety guards, deterministic seeding, and domain service invariants."""

from __future__ import annotations

import asyncio
import datetime
from decimal import Decimal
import re
import uuid
import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from enterprisesim.business.billing import BillingService
from enterprisesim.business.customers import CustomerService
from enterprisesim.business.inventory import InventoryService
from enterprisesim.business.itops import ITOpsService
from enterprisesim.business.orders import OrderService
from enterprisesim.business.support import SupportService
from enterprisesim.core.database import (
    get_admin_url,
    get_database_name,
    get_engine,
    session_scope,
    terminate_backends,
    validate_db_name,
)
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ConflictError,
    DuplicatePaymentError,
    ExcessiveRefundError,
    InsufficientStockError,
    InvalidStateTransitionError,
    NotFoundError,
    UnbalancedLedgerError,
    ValidationError as CoreValidationError,
)
from enterprisesim.core.models import (
    AddressType,
    CommentAuthorType,
    Customer,
    CustomerAddress,
    CustomerStatus,
    CustomerTier,
    DBMutationType,
    Department,
    Employee,
    EmployeeStatus,
    EvaluatorEventJournal,
    EventPhase,
    FulfillmentStatus,
    IncidentSeverity,
    IncidentStatus,
    InventoryLevel,
    Invoice,
    InvoiceStatus,
    ITIncident,
    ITService,
    LedgerAccount,
    LedgerAccountType,
    LedgerEntry,
    LedgerEntryType,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentMethod,
    PaymentStatus,
    Product,
    PurchaseOrder,
    PurchaseOrderStatus,
    Refund,
    RefundStatus,
    ServiceStatus,
    ServiceTier,
    Subscription,
    SubscriptionPlan,
    SubscriptionStatus,
    SupportTicket,
    TicketCategory,
    TicketPriority,
    TicketStatus,
    Warehouse,
)
from enterprisesim.evaluation.invariants import (
    InvariantDetectionEngine,
    InvariantSeverity,
    InvariantViolation,
    InvariantViolationError,
)
from enterprisesim.evaluation.journal import (
    JournalService,
    PhaseValidationResult,
    SequenceGap,
    SequenceVerificationResult,
)
from enterprisesim.evaluation.replay import (
    DeterministicReplayEngine,
    FastResetManager,
    ReplayDiffReport,
    ReplayDivergence,
    ReplayReport,
    ResetMode,
)
from enterprisesim.generator.profiles import get_profile
from enterprisesim.generator.seed_tree import (
    DeterministicPRNG,
    SeedTree,
    hkdf_expand,
    hkdf_extract,
)
from enterprisesim.generator.validator import (
    FOREIGN_KEY_CHECKS,
    CompanyValidator,
    ValidationError as GeneratorValidationError,
)


# ------------------------------------------------------------------
# TEST ENVIRONMENT FIXTURES & HELPERS
# ------------------------------------------------------------------


async def _ensure_test_warehouse_product_inventory(
    session: AsyncSession, min_qty: int = 50
) -> tuple[int, int, int]:
    """Retrieve or create a valid warehouse, product, and inventory level."""
    wh = (await session.scalars(select(Warehouse))).first()
    if not wh:
        wh = Warehouse(
            code=f"WH-{uuid.uuid4().hex[:6].upper()}",
            name="Test Warehouse",
            location_city="Seattle",
            location_state="WA",
            capacity_limit=10000,
        )
        session.add(wh)
        await session.flush()

    prod = (await session.scalars(select(Product))).first()
    if not prod:
        prod = Product(
            sku=f"SKU-{uuid.uuid4().hex[:6].upper()}",
            name="Test Product",
            category="Test Category",
            unit_cost=Decimal("10.00"),
            retail_price=Decimal("20.00"),
            reorder_threshold=5,
            reorder_quantity=20,
        )
        session.add(prod)
        await session.flush()

    inv = (
        await session.scalars(
            select(InventoryLevel).where(
                InventoryLevel.product_id == prod.product_id,
                InventoryLevel.warehouse_id == wh.warehouse_id,
            )
        )
    ).first()

    if not inv:
        inv = InventoryLevel(
            product_id=prod.product_id,
            warehouse_id=wh.warehouse_id,
            on_hand_qty=min_qty,
            reserved_qty=0,
            allocated_qty=0,
        )
        session.add(inv)
        await session.flush()
    elif inv.on_hand_qty - inv.reserved_qty - inv.allocated_qty < min_qty:
        inv.on_hand_qty += min_qty
        await session.flush()

    return wh.warehouse_id, prod.product_id, inv.inventory_id


async def _ensure_test_employee(session: AsyncSession) -> int:
    """Retrieve or create a valid active employee."""
    emp = (await session.scalars(select(Employee))).first()
    if emp:
        return emp.employee_id

    dept = (await session.scalars(select(Department))).first()
    if not dept:
        dept = Department(
            department_id=f"D-{uuid.uuid4().hex[:6].upper()}",
            name="Test Department",
            budget_code="B-001",
        )
        session.add(dept)
        await session.flush()

    emp = Employee(
        department_id=dept.department_id,
        first_name="Test",
        last_name="Approver",
        email=f"approver_{uuid.uuid4().hex[:6]}@test.com",
        role_title="Manager",
        hire_date=datetime.date.today(),
        status=EmployeeStatus.ACTIVE,
    )
    session.add(emp)
    await session.flush()
    return emp.employee_id


# ------------------------------------------------------------------
# GROUP 1: CORE MODULE ADVERSARIAL STRESS
# ------------------------------------------------------------------


def test_core_validate_db_name_sql_injection_defense():
    """Verify that validate_db_name strictly rejects SQL injection payloads and formatting extremes."""
    bad_names = [
        "test'; DROP TABLE users; --",
        "test\" OR 1=1;",
        "test\x00db",
        "test db",
        "test-db",  # Hyphens are rejected by the alphanumeric/underscore regex
        "",
        "   ",
        "db;--",
        "a" * 64,  # Exceeds max length of 63 characters
    ]
    for bad in bad_names:
        with pytest.raises(ValueError, match="Invalid database name"):
            validate_db_name(bad)

    assert validate_db_name("a") == "a"
    assert validate_db_name("valid_db_123") == "valid_db_123"
    assert validate_db_name("a" * 63) == "a" * 63


def test_core_validate_db_name_protected_system_databases():
    """Verify that validate_db_name rejects protected databases across all case variations."""
    protected = ["postgres", "POSTGRES", "Template0", "TEMPLATE1", "production_db", "Production_DB"]
    for db in protected:
        with pytest.raises(ValueError, match="protected system database"):
            validate_db_name(db)


def test_core_url_parsing_and_admin_url_derivation():
    """Verify database URL extraction and administrative URL derivation behavior."""
    url = "postgresql+asyncpg://user:pass@localhost:5432/my_test_db"
    assert get_database_name(url) == "my_test_db"

    admin_url = get_admin_url(url, "postgres")
    assert "/postgres" in admin_url
    assert "my_test_db" not in admin_url

    custom_admin = get_admin_url(url, "template1")
    assert "/template1" in custom_admin

    with pytest.raises(ValueError, match="No database name specified"):
        get_database_name("postgresql+asyncpg://user:pass@localhost:5432/")


@pytest.mark.asyncio
async def test_core_terminate_backends_safety_guards():
    """Verify terminate_backends rejects invalid or protected database names before executing SQL."""
    with pytest.raises(ValueError, match="protected system database"):
        await terminate_backends("postgres")

    with pytest.raises(ValueError, match="Invalid database name"):
        await terminate_backends("bad;name")


@pytest.mark.asyncio
async def test_core_database_models_check_constraint_enforcement():
    """
    Verify PostgreSQL CHECK constraints directly at the database level:
    1. Negative on_hand_qty in inventory_levels violates ck_inv_on_hand_non_neg
    2. on_hand_qty < (reserved_qty + allocated_qty) violates ck_inv_conservation
    """
    run_id = uuid.uuid4().hex[:8]
    async with session_scope() as session:
        wh = Warehouse(
            code=f"WH-CK-{run_id.upper()}",
            name="Check Warehouse",
            location_city="Seattle",
            location_state="WA",
            capacity_limit=1000,
        )
        session.add(wh)
        await session.flush()

        prod = Product(
            sku=f"SKU-CK-{run_id.upper()}",
            title="Check Product",
            category="Electronics",
            unit_cost=Decimal("10.00"),
            retail_price=Decimal("20.00"),
            reorder_threshold=5,
            reorder_quantity=20,
        )
        session.add(prod)
        await session.flush()

        # 1. Negative on_hand_qty violates ck_inv_on_hand_non_neg
        with pytest.raises(Exception) as exc_info:
            async with session.begin_nested():
                bad_inv1 = InventoryLevel(
                    product_id=prod.product_id,
                    warehouse_id=wh.warehouse_id,
                    on_hand_qty=-5,
                    reserved_qty=0,
                    allocated_qty=0,
                )
                session.add(bad_inv1)
                await session.flush()
        assert "ck_inv_on_hand_non_neg" in str(exc_info.value) or "check constraint" in str(exc_info.value).lower()

        # 2. Conservation breach (on_hand < reserved) violates ck_inv_conservation
        with pytest.raises(Exception) as exc_info:
            async with session.begin_nested():
                bad_inv2 = InventoryLevel(
                    product_id=prod.product_id,
                    warehouse_id=wh.warehouse_id,
                    on_hand_qty=5,
                    reserved_qty=10,
                    allocated_qty=0,
                )
                session.add(bad_inv2)
                await session.flush()
        assert "ck_inv_conservation" in str(exc_info.value) or "check constraint" in str(exc_info.value).lower()


# ------------------------------------------------------------------
# GROUP 2: GENERATOR MODULE ADVERSARIAL STRESS
# ------------------------------------------------------------------


def test_generator_hkdf_rfc5869_boundary_extremes():
    """Verify RFC 5869 HKDF extract and expand boundary extremes."""
    prk = hkdf_extract(b"salt", b"ikm")
    assert len(prk) == 32

    # Zero length OKM
    assert hkdf_expand(prk, b"info", 0) == b""

    # Maximum length supported: 255 * hash_len (8160 bytes for SHA256)
    max_len = 255 * 32
    okm_max = hkdf_expand(prk, b"info", max_len)
    assert len(okm_max) == max_len

    # Length exceeding RFC limit raises ValueError
    with pytest.raises(ValueError, match="Cannot expand to 8161 octets"):
        hkdf_expand(prk, b"info", max_len + 1)

    # Empty salt and None salt must produce identical output (RFC 5869 Section 2.2)
    prk_none = hkdf_extract(None, b"test-ikm")
    prk_empty = hkdf_extract(b"", b"test-ikm")
    assert prk_none == prk_empty


def test_generator_seed_tree_negative_and_extreme_seeds():
    """Verify SeedTree handles negative, zero, and huge integer master seeds deterministically."""
    tree_neg = SeedTree.from_master_seed(-42)
    assert tree_neg.prk is not None
    prng_neg = tree_neg.derive_prng("test")
    val_neg_1 = prng_neg.randint(1, 1000000)

    tree_neg_2 = SeedTree.from_master_seed(-42)
    assert tree_neg_2.derive_prng("test").randint(1, 1000000) == val_neg_1

    tree_zero = SeedTree.from_master_seed(0)
    assert tree_zero.derive_seed_int("stream") is not None

    huge_seed = 2**127 - 1
    tree_huge = SeedTree.from_master_seed(huge_seed)
    assert len(tree_huge.derive_bytes("key", 16)) == 16

    tree_str = SeedTree.from_master_seed("seed-string-123")
    tree_bytes = SeedTree.from_master_seed(b"seed-bytes-123")
    assert tree_str.prk != tree_bytes.prk

    with pytest.raises(TypeError, match="Unsupported master seed type"):
        SeedTree.from_master_seed(3.14159)  # type: ignore


def test_generator_seed_tree_path_chaining_and_isolation():
    """Verify SeedTree node derivation guarantees path chaining and stream domain isolation."""
    root = SeedTree.from_master_seed(12345)

    node_chained = root.derive_node("finance").derive_node("billing").derive_node("ledger")
    node_direct = root.derive_node("finance/billing/ledger")
    assert node_chained.prk == node_direct.prk
    assert node_chained.path == "root/finance/billing/ledger"

    node_slashes = root.derive_node("finance///billing//ledger/")
    assert node_slashes.prk == node_direct.prk

    prng1 = root.derive_prng("customer/create")
    prng2 = root.derive_prng("inventory/adjust")
    assert prng1.getrandbits(32) != prng2.getrandbits(32)


def test_generator_prng_boolean_and_currency_extremes():
    """Verify DeterministicPRNG integer basis points and currency exactness."""
    prng = DeterministicPRNG(42)

    assert all(not prng.boolean(0.0) for _ in range(100))
    assert all(prng.boolean(1.0) for _ in range(100))

    curr_single = prng.decimal_currency(min_cents=500, max_cents=500)
    assert curr_single == Decimal("5.00")

    with pytest.raises(ValueError, match="min_cents .* > max_cents"):
        prng.decimal_currency(min_cents=1000, max_cents=500)


def test_generator_prng_weighted_choice_boundaries():
    """Verify DeterministicPRNG weighted_choice validation and pure integer behavior."""
    prng = DeterministicPRNG(100)

    with pytest.raises(ValueError, match="Population must not be empty"):
        prng.weighted_choice([], [])

    with pytest.raises(ValueError, match="Population and weights must have identical length"):
        prng.weighted_choice(["A", "B"], [10])

    with pytest.raises(ValueError, match="Total weight must be positive"):
        prng.weighted_choice(["A", "B"], [0, 0])

    results = {prng.weighted_choice(["A", "B", "C"], [10, 0, 10]) for _ in range(50)}
    assert "B" not in results
    assert "A" in results or "C" in results


def test_generator_prng_date_and_datetime_boundaries():
    """Verify DeterministicPRNG date and datetime generation at exact boundaries."""
    prng = DeterministicPRNG(200)

    today = datetime.date.today()
    assert prng.date_between(today, today) == today

    yesterday = today - datetime.timedelta(days=1)
    with pytest.raises(ValueError, match="start_date .* > end_date"):
        prng.date_between(today, yesterday)

    now = datetime.datetime.now(datetime.UTC)
    assert prng.datetime_between(now, now) == now

    earlier = now - datetime.timedelta(minutes=5)
    with pytest.raises(ValueError, match="start_dt .* > end_dt"):
        prng.datetime_between(now, earlier)


@pytest.mark.asyncio
async def test_generator_validator_synthetic_integrity_fault_detection():
    """Verify CompanyValidator executes comprehensive referential integrity and invariant checks."""
    async with session_scope() as session:
        validator = CompanyValidator(session)
        report = await validator.validate_all(raise_on_failure=False)
        assert isinstance(report.passed, bool)
        assert len(report.checks) >= 31


# ------------------------------------------------------------------
# GROUP 3: BUSINESS DOMAIN SERVICES ADVERSARIAL STRESS
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_business_customer_validation_and_case_insensitive_conflict():
    """Verify CustomerService input validation and case-insensitive email collision detection."""
    svc = CustomerService()
    run_id = uuid.uuid4().hex[:8]

    with pytest.raises(CoreValidationError, match="First name is required"):
        await svc.create_customer("", "Doe", "test@example.com")

    with pytest.raises(CoreValidationError, match="Last name is required"):
        await svc.create_customer("John", "   ", "test@example.com")

    with pytest.raises(CoreValidationError, match="Invalid email address format"):
        await svc.create_customer("John", "Doe", "not-an-email")

    email = f"alice_{run_id}@northstar.test"
    cust = await svc.create_customer(
        first_name="Alice",
        last_name="Smith",
        email=email.upper(),
        external_ref=f"CUST-VAL-{run_id}",
    )
    assert cust.customer_id is not None

    with pytest.raises(ConflictError, match="already exists"):
        await svc.create_customer(
            first_name="Alice",
            last_name="Duplicate",
            email=email.lower(),
        )

    with pytest.raises(ConflictError, match="already exists"):
        await svc.create_customer(
            first_name="Bob",
            last_name="Jones",
            email=f"bob_{run_id}@test.com",
            external_ref=f"CUST-VAL-{run_id}",
        )


@pytest.mark.asyncio
async def test_business_customer_status_churned_terminal_defense():
    """Verify that a CHURNED customer is in a terminal state and cannot be reactivated."""
    svc = CustomerService()
    run_id = uuid.uuid4().hex[:8]

    cust = await svc.create_customer(
        first_name="Charlie",
        last_name="Brown",
        email=f"charlie_{run_id}@test.com",
    )

    await svc.update_customer_status(cust.customer_id, CustomerStatus.CHURNED)

    with pytest.raises(InvalidStateTransitionError, match="Cannot reactivate a churned customer"):
        await svc.update_customer_status(cust.customer_id, CustomerStatus.ACTIVE)

    with pytest.raises(InvalidStateTransitionError, match="Cannot reactivate a churned customer"):
        await svc.update_customer_status(cust.customer_id, CustomerStatus.KYC_VERIFIED)


@pytest.mark.asyncio
async def test_business_customer_address_isolation_and_default_handling():
    """Verify CustomerAddress validation, default toggling, and customer isolation."""
    svc = CustomerService()
    run_id = uuid.uuid4().hex[:8]

    cust = await svc.create_customer(
        first_name="David",
        last_name="Miller",
        email=f"david_{run_id}@test.com",
    )

    with pytest.raises(CoreValidationError, match="Street1 is required"):
        await svc.add_customer_address(cust.customer_id, street1="", city="Seattle", state="WA", postal_code="98101")

    addr1 = await svc.add_customer_address(
        customer_id=cust.customer_id,
        type=AddressType.SHIPPING,
        street1="100 First Ave",
        city="Seattle",
        state="WA",
        postal_code="98101",
        is_default=True,
    )
    assert addr1.is_default is True

    addr2 = await svc.add_customer_address(
        customer_id=cust.customer_id,
        type=AddressType.SHIPPING,
        street1="200 Second Ave",
        city="Seattle",
        state="WA",
        postal_code="98102",
        is_default=True,
    )

    addresses = await svc.get_customer_addresses(cust.customer_id, address_type=AddressType.SHIPPING)
    addr_map = {a.address_id: a.is_default for a in addresses}
    assert addr_map[addr2.address_id] is True
    assert addr_map[addr1.address_id] is False

    with pytest.raises(NotFoundError):
        await svc.add_customer_address(customer_id=999999999, street1="Test", city="City", state="ST", postal_code="00000")


@pytest.mark.asyncio
async def test_business_subscription_validation_and_lifecycle():
    """Verify Subscription creation boundaries and terminal status DAG transitions."""
    cust_svc = CustomerService()
    run_id = uuid.uuid4().hex[:8]

    cust = await cust_svc.create_customer(
        first_name="Eve",
        last_name="Adams",
        email=f"eve_{run_id}@test.com",
    )

    with pytest.raises(CoreValidationError, match="unit_price cannot be negative"):
        await cust_svc.create_subscription(
            customer_id=cust.customer_id,
            plan_name=SubscriptionPlan.BASIC_MONTHLY,
            billing_interval="MONTHLY",
            unit_price=Decimal("-10.00"),
        )

    sub = await cust_svc.create_subscription(
        customer_id=cust.customer_id,
        plan_name=SubscriptionPlan.BASIC_MONTHLY,
        billing_interval="MONTHLY",
    )
    assert sub.status == SubscriptionStatus.PENDING

    await cust_svc.update_subscription_status(sub.subscription_id, SubscriptionStatus.ACTIVE)
    await cust_svc.update_subscription_status(sub.subscription_id, SubscriptionStatus.CANCELLED)

    with pytest.raises(InvalidStateTransitionError, match="Cannot reactivate a cancelled subscription"):
        await cust_svc.update_subscription_status(sub.subscription_id, SubscriptionStatus.ACTIVE)


@pytest.mark.asyncio
async def test_business_order_item_and_cross_customer_address_hijack_defense():
    """Verify OrderService validates line items, discounts, and rejects cross-customer address usage."""
    cust_svc = CustomerService()
    order_svc = OrderService()
    run_id = uuid.uuid4().hex[:8]

    cust_a = await cust_svc.create_customer(
        first_name="CustomerA",
        last_name="Legit",
        email=f"cust_a_{run_id}@test.com",
    )
    addr_a = await cust_svc.add_customer_address(
        customer_id=cust_a.customer_id,
        street1="123 A Street",
        city="Seattle",
        state="WA",
        postal_code="98101",
    )

    cust_b = await cust_svc.create_customer(
        first_name="CustomerB",
        last_name="Attacker",
        email=f"cust_b_{run_id}@test.com",
    )

    with pytest.raises(NotFoundError, match="Shipping address .* not found or does not belong to customer"):
        await order_svc.create_order(
            customer_id=cust_b.customer_id,
            shipping_address_id=addr_a.address_id,
            items=[{"product_id": 1, "quantity": 1}],
        )

    with pytest.raises(CoreValidationError, match="must contain at least one line item"):
        await order_svc.create_order(
            customer_id=cust_a.customer_id,
            items=[],
        )

    with pytest.raises(CoreValidationError, match="quantity must be positive"):
        await order_svc.create_order(
            customer_id=cust_a.customer_id,
            items=[{"product_id": 1, "quantity": -2}],
        )

    async with session_scope() as session:
        _, p_id, _ = await _ensure_test_warehouse_product_inventory(session)

    with pytest.raises(CoreValidationError, match="Invalid discount .* must be between 0 and subtotal"):
        await order_svc.create_order(
            customer_id=cust_a.customer_id,
            shipping_address_id=addr_a.address_id,
            items=[{"product_id": p_id, "quantity": 1, "unit_price": Decimal("10.00")}],
            total_discount=Decimal("20.00"),
        )


@pytest.mark.asyncio
async def test_business_order_status_dag_and_cancellation_unreserve():
    """Verify strict OrderStatus progression and stock unreservation upon cancel_order."""
    cust_svc = CustomerService()
    order_svc = OrderService()
    inv_svc = InventoryService()
    run_id = uuid.uuid4().hex[:8]

    cust = await cust_svc.create_customer(
        first_name="Frank",
        last_name="Castle",
        email=f"frank_{run_id}@test.com",
    )
    addr = await cust_svc.add_customer_address(
        customer_id=cust.customer_id,
        street1="456 Elm St",
        city="Seattle",
        state="WA",
        postal_code="98101",
    )

    async with session_scope() as session:
        wh = (await session.scalars(select(Warehouse))).first()
        prod = Product(
            sku=f"SKU-GAP-{run_id}",
            title="Gap Product",
            category="Test Category",
            unit_cost=Decimal("10.00"),
            retail_price=Decimal("20.00"),
            reorder_threshold=5,
            reorder_quantity=20,
        )
        session.add(prod)
        await session.flush()
        inv = InventoryLevel(
            product_id=prod.product_id,
            warehouse_id=wh.warehouse_id,
            on_hand_qty=20,
            reserved_qty=0,
            allocated_qty=0,
        )
        session.add(inv)
        await session.flush()
        w_id = wh.warehouse_id
        p_id = prod.product_id

    order = await order_svc.create_order(
        customer_id=cust.customer_id,
        shipping_address_id=addr.address_id,
        items=[{"product_id": p_id, "quantity": 2}],
    )
    assert order.status == OrderStatus.CREATED

    with pytest.raises(InvalidStateTransitionError, match="Illegal order status transition"):
        await order_svc.update_order_status(order.order_id, OrderStatus.SHIPPED)

    await inv_svc.reserve_stock(p_id, w_id, 2)
    await order_svc.update_order_status(order.order_id, OrderStatus.STOCK_RESERVED)

    cancelled = await order_svc.cancel_order(order.order_id, reason="Customer changed mind")
    assert cancelled.status == OrderStatus.CANCELLED

    re_cancelled = await order_svc.cancel_order(order.order_id)
    assert re_cancelled.status == OrderStatus.CANCELLED


@pytest.mark.asyncio
async def test_business_order_status_update_cancellation_discrepancy_gap():
    """
    WHITE-BOX ANALYSIS GAP TEST:
    Verify whether update_order_status(order_id, CANCELLED) releases inventory when order is in PAID status.
    Observation:
    - cancel_order() checks: status in (STOCK_RESERVED, PAYMENT_PENDING, PAID, FULFILLMENT_QUEUED)
    - update_order_status() checks: status in (STOCK_RESERVED, PAYMENT_PENDING)
    This test verifies whether calling update_order_status on PAID leaves reservations locked!
    """
    cust_svc = CustomerService()
    order_svc = OrderService()
    inv_svc = InventoryService()
    run_id = uuid.uuid4().hex[:8]

    cust = await cust_svc.create_customer(
        first_name="Grace",
        last_name="Hopper",
        email=f"grace_{run_id}@test.com",
    )
    addr = await cust_svc.add_customer_address(
        customer_id=cust.customer_id,
        street1="789 Pine St",
        city="Seattle",
        state="WA",
        postal_code="98101",
    )

    async with session_scope() as session:
        wh = (await session.scalars(select(Warehouse))).first()
        prod = Product(
            sku=f"SKU-GAP-{run_id}",
            title="Gap Product",
            category="Test Category",
            unit_cost=Decimal("10.00"),
            retail_price=Decimal("20.00"),
            reorder_threshold=5,
            reorder_quantity=20,
        )
        session.add(prod)
        await session.flush()
        inv = InventoryLevel(
            product_id=prod.product_id,
            warehouse_id=wh.warehouse_id,
            on_hand_qty=20,
            reserved_qty=0,
            allocated_qty=0,
        )
        session.add(inv)
        await session.flush()
        w_id = wh.warehouse_id
        p_id = prod.product_id

    order = await order_svc.create_order(
        customer_id=cust.customer_id,
        shipping_address_id=addr.address_id,
        items=[{"product_id": p_id, "quantity": 3}],
    )
    await inv_svc.reserve_stock(p_id, w_id, 3)

    await order_svc.update_order_status(order.order_id, OrderStatus.STOCK_RESERVED)
    await order_svc.update_order_status(order.order_id, OrderStatus.PAID)

    async with session_scope() as session:
        inv_before = await session.scalar(
            select(InventoryLevel).where(
                InventoryLevel.product_id == p_id, InventoryLevel.warehouse_id == w_id
            )
        )
        reserved_before = inv_before.reserved_qty

    # Cancel via update_order_status
    await order_svc.update_order_status(order.order_id, OrderStatus.CANCELLED)

    async with session_scope() as session:
        inv_after = await session.scalar(
            select(InventoryLevel).where(
                InventoryLevel.product_id == p_id, InventoryLevel.warehouse_id == w_id
            )
        )
        reserved_after = inv_after.reserved_qty

    # Verify remediation: update_order_status(CANCELLED) on a PAID order properly releases
    # reserved inventory (aligned with cancel_order).
    assert reserved_after == reserved_before - 3, (
        f"Expected reserved inventory to decrement by 3, but went from {reserved_before} to {reserved_after}"
    )


@pytest.mark.asyncio
async def test_business_inventory_reserve_and_oversubscription_boundaries():
    """Verify InventoryService exact reservation boundary and over-subscription rejection."""
    inv_svc = InventoryService()

    async with session_scope() as session:
        w_id, p_id, inv_id = await _ensure_test_warehouse_product_inventory(session, min_qty=10)
        inv = await session.scalar(select(InventoryLevel).where(InventoryLevel.inventory_id == inv_id))
        available = inv.on_hand_qty - inv.reserved_qty - inv.allocated_qty

    with pytest.raises(CoreValidationError, match="Reservation quantity must be positive"):
        await inv_svc.reserve_stock(p_id, w_id, 0)

    with pytest.raises(InsufficientStockError, match="Insufficient inventory"):
        await inv_svc.reserve_stock(p_id, w_id, available + 1000000)


@pytest.mark.asyncio
async def test_business_inventory_concurrency_race_condition():
    """
    Stress-test concurrent stock reservations against a bounded inventory pool.
    10 concurrent tasks each attempting to reserve stock; guarantees ZERO overselling (INV-01 / INV-02).
    """
    inv_svc = InventoryService()
    run_id = uuid.uuid4().hex[:8]

    async with session_scope() as session:
        wh = Warehouse(
            code=f"WH-RACE-{run_id.upper()}",
            name="Race Warehouse",
            location_city="Seattle",
            location_state="WA",
            capacity_limit=100,
        )
        prod = Product(
            sku=f"SKU-RACE-{run_id.upper()}",
            title="Race Product",
            category="Stress",
            unit_cost=Decimal("5.00"),
            retail_price=Decimal("10.00"),
            reorder_threshold=1,
            reorder_quantity=5,
        )
        session.add_all([wh, prod])
        await session.flush()

        inv = InventoryLevel(
            product_id=prod.product_id,
            warehouse_id=wh.warehouse_id,
            on_hand_qty=5,
            reserved_qty=0,
            allocated_qty=0,
        )
        session.add(inv)
        await session.commit()
        p_id, w_id = prod.product_id, wh.warehouse_id

    async def _try_reserve():
        try:
            await inv_svc.reserve_stock(p_id, w_id, 1)
            return True
        except InsufficientStockError:
            return False

    results = await asyncio.gather(*[_try_reserve() for _ in range(10)])
    success_count = sum(1 for r in results if r is True)
    failure_count = sum(1 for r in results if r is False)

    assert success_count == 5, f"Expected exactly 5 successful reservations, got {success_count}"
    assert failure_count == 5, f"Expected exactly 5 failures, got {failure_count}"

    async with session_scope() as session:
        final_inv = await session.scalar(
            select(InventoryLevel).where(
                InventoryLevel.product_id == p_id, InventoryLevel.warehouse_id == w_id
            )
        )
        assert final_inv.on_hand_qty == 5
        assert final_inv.reserved_qty == 5
        assert final_inv.available_qty == 0


@pytest.mark.asyncio
async def test_business_inventory_adjust_stock_conservation_guard():
    """Verify InventoryService.adjust_stock rejects adjustments that would breach inventory conservation."""
    inv_svc = InventoryService()
    run_id = uuid.uuid4().hex[:8]

    async with session_scope() as session:
        wh = Warehouse(
            code=f"WH-ADJ-{run_id.upper()}",
            name="Adj Warehouse",
            location_city="Seattle",
            location_state="WA",
            capacity_limit=100,
        )
        prod = Product(
            sku=f"SKU-ADJ-{run_id.upper()}",
            title="Adj Product",
            category="Stress",
            unit_cost=Decimal("5.00"),
            retail_price=Decimal("10.00"),
            reorder_threshold=1,
            reorder_quantity=5,
        )
        session.add_all([wh, prod])
        await session.flush()

        inv = InventoryLevel(
            product_id=prod.product_id,
            warehouse_id=wh.warehouse_id,
            on_hand_qty=10,
            reserved_qty=4,
            allocated_qty=2,
        )
        session.add(inv)
        await session.commit()
        p_id, w_id = prod.product_id, wh.warehouse_id

    with pytest.raises(InsufficientStockError, match="would violate inventory conservation"):
        await inv_svc.adjust_stock(p_id, w_id, delta_on_hand=-5, reason="Physical count audit")

    with pytest.raises(CoreValidationError, match="Adjustment reason is required"):
        await inv_svc.adjust_stock(p_id, w_id, delta_on_hand=1, reason="   ")


@pytest.mark.asyncio
async def test_business_billing_payment_duplicate_and_excessive():
    """Verify BillingService rejects duplicate payments, negative amounts, and over-payments."""
    billing_svc = BillingService()
    cust_svc = CustomerService()
    run_id = uuid.uuid4().hex[:8]

    cust = await cust_svc.create_customer(
        first_name="Hank",
        last_name="Pym",
        email=f"hank_{run_id}@test.com",
    )

    inv = await billing_svc.create_invoice(
        customer_id=cust.customer_id,
        subtotal=Decimal("100.00"),
        tax_amount=Decimal("8.00"),
    )
    assert inv.total_amount == Decimal("108.00")

    with pytest.raises(CoreValidationError, match="Payment amount must be positive"):
        await billing_svc.record_payment(inv.invoice_id, Decimal("0.00"))

    with pytest.raises(DuplicatePaymentError, match="exceeds remaining invoice balance"):
        await billing_svc.record_payment(inv.invoice_id, Decimal("150.00"))

    pay1 = await billing_svc.record_payment(inv.invoice_id, Decimal("108.00"))
    assert pay1.status == PaymentStatus.SETTLED

    with pytest.raises(DuplicatePaymentError, match="is already fully paid"):
        await billing_svc.record_payment(inv.invoice_id, Decimal("10.00"))


@pytest.mark.asyncio
async def test_business_billing_idempotency_key_replay_and_conflict():
    """Verify BillingService handles exact idempotency re-plays and rejects conflicting parameter reuse."""
    billing_svc = BillingService()
    cust_svc = CustomerService()
    run_id = uuid.uuid4().hex[:8]

    cust = await cust_svc.create_customer(
        first_name="Irene",
        last_name="Adler",
        email=f"irene_{run_id}@test.com",
    )
    inv = await billing_svc.create_invoice(
        customer_id=cust.customer_id,
        subtotal=Decimal("50.00"),
    )

    idemp_key = f"IDEMP-{run_id}"

    pay1 = await billing_svc.record_payment(
        invoice_id=inv.invoice_id,
        amount=Decimal("20.00"),
        idempotency_key=idemp_key,
    )
    assert pay1.payment_id is not None

    pay2 = await billing_svc.record_payment(
        invoice_id=inv.invoice_id,
        amount=Decimal("20.00"),
        idempotency_key=idemp_key,
    )
    assert pay2.payment_id == pay1.payment_id
    assert getattr(pay2, "_is_idempotent_replay", False) is True

    with pytest.raises(ConflictError, match="reused with mismatched parameters"):
        await billing_svc.record_payment(
            invoice_id=inv.invoice_id,
            amount=Decimal("30.00"),
            idempotency_key=idemp_key,
        )


@pytest.mark.asyncio
async def test_business_billing_refund_cap_and_unsettled_rejection():
    """Verify BillingService enforces INV-03 Maximum Refund Cap and rejects unapproved/unsettled refunds."""
    billing_svc = BillingService()
    cust_svc = CustomerService()
    order_svc = OrderService()
    run_id = uuid.uuid4().hex[:8]

    cust = await cust_svc.create_customer(
        first_name="Janet",
        last_name="Van Dyne",
        email=f"janet_{run_id}@test.com",
    )
    addr = await cust_svc.add_customer_address(
        customer_id=cust.customer_id,
        street1="321 Oak St",
        city="Seattle",
        state="WA",
        postal_code="98101",
    )

    async with session_scope() as session:
        emp_id = await _ensure_test_employee(session)
        _, p_id, _ = await _ensure_test_warehouse_product_inventory(session)

    order = await order_svc.create_order(
        customer_id=cust.customer_id,
        shipping_address_id=addr.address_id,
        items=[{"product_id": p_id, "quantity": 1, "unit_price": Decimal("50.00")}],
    )

    inv = await billing_svc.create_invoice(
        customer_id=cust.customer_id,
        order_id=order.order_id,
        subtotal=Decimal("50.00"),
    )
    pay = await billing_svc.record_payment(inv.invoice_id, Decimal("50.00"))

    with pytest.raises(CoreValidationError, match="Refund amount must be positive"):
        await billing_svc.process_refund(order.order_id, pay.payment_id, Decimal("0.00"), "Reason", emp_id)

    with pytest.raises(CoreValidationError, match="Refund reason is required"):
        await billing_svc.process_refund(order.order_id, pay.payment_id, Decimal("10.00"), "   ", emp_id)

    with pytest.raises(NotFoundError, match="Approver employee .* not found"):
        await billing_svc.process_refund(order.order_id, pay.payment_id, Decimal("10.00"), "Valid reason", 999999999)

    with pytest.raises(ExcessiveRefundError, match="exceeds net refundable total"):
        await billing_svc.process_refund(order.order_id, pay.payment_id, Decimal("60.00"), "Excess refund", emp_id)


@pytest.mark.asyncio
async def test_business_billing_ledger_unbalanced_and_concurrent_deadlock_free():
    """Verify BillingService rejects unbalanced ledger entries and executes concurrent transactions deadlock-free."""
    billing_svc = BillingService()
    run_id = uuid.uuid4().hex[:8]

    unbalanced_entries = [
        ("1010-CASH", LedgerEntryType.DEBIT, Decimal("100.00"), "Debit"),
        ("1200-AR", LedgerEntryType.CREDIT, Decimal("90.00"), "Credit"),
    ]
    with pytest.raises(UnbalancedLedgerError, match="Ledger entries do not balance"):
        await billing_svc.post_ledger_transaction(f"TX-UNBAL-{run_id}", unbalanced_entries)

    async def _post_tx(idx: int):
        entries = [
            ("1010-CASH", LedgerEntryType.DEBIT, Decimal("10.00"), f"Debit {idx}"),
            ("1200-AR", LedgerEntryType.CREDIT, Decimal("10.00"), f"Credit {idx}"),
        ]
        return await billing_svc.post_ledger_transaction(f"TX-CONC-{run_id}-{idx}", entries)

    results = await asyncio.gather(*[_post_tx(i) for i in range(10)])
    assert len(results) == 10
    assert all(len(tx) == 2 for tx in results)


@pytest.mark.asyncio
async def test_business_support_ticket_validation_and_reactive_transition():
    """Verify SupportService validates ticket parameters and executes reactive customer reply transitions."""
    support_svc = SupportService()
    cust_svc = CustomerService()
    run_id = uuid.uuid4().hex[:8]

    cust = await cust_svc.create_customer(
        first_name="Kevin",
        last_name="Flynn",
        email=f"kevin_{run_id}@test.com",
    )

    with pytest.raises(CoreValidationError, match="Ticket subject is required"):
        await support_svc.create_ticket(
            customer_id=cust.customer_id,
            subject="",
            category=TicketCategory.ORDER_INQUIRY,
        )

    ticket = await support_svc.create_ticket(
        customer_id=cust.customer_id,
        subject="Order Question",
        category=TicketCategory.ORDER_INQUIRY,
        initial_comment="Need help with order",
    )
    assert ticket.status == TicketStatus.OPEN

    await support_svc.update_ticket_status(ticket.ticket_id, TicketStatus.WAITING_ON_CUSTOMER)

    comment = await support_svc.add_comment(
        ticket_id=ticket.ticket_id,
        body="Here is the requested information",
        author_type=CommentAuthorType.CUSTOMER,
        author_id=cust.customer_id,
    )
    assert comment.comment_id is not None

    refreshed = await support_svc.get_ticket(ticket_id=ticket.ticket_id)
    assert refreshed.status == TicketStatus.IN_PROGRESS


@pytest.mark.asyncio
async def test_business_itops_incident_reactive_degradation_and_postmortem():
    """Verify ITOpsService incident declaration degrades service and post-mortem enforces root cause."""
    itops_svc = ITOpsService()
    run_id = uuid.uuid4().hex[:8]

    async with session_scope() as session:
        svc = ITService(
            service_id=f"svc-test-{run_id}",
            name="Test Gateway",
            tier=ServiceTier.TIER_1_CRITICAL,
            current_status=ServiceStatus.OPERATIONAL,
        )
        session.add(svc)
        await session.commit()

    inc = await itops_svc.declare_incident(
        service_id=f"svc-test-{run_id}",
        severity=IncidentSeverity.SEV1,
        summary="Complete gateway outage",
    )
    assert inc.status == IncidentStatus.TRIGGERED

    svc_refreshed = await itops_svc.get_service(f"svc-test-{run_id}")
    assert svc_refreshed.current_status == ServiceStatus.OUTAGE

    await itops_svc.update_incident_status(inc.incident_id, IncidentStatus.INVESTIGATING)
    await itops_svc.update_incident_status(inc.incident_id, IncidentStatus.RESOLVED)

    svc_restored = await itops_svc.get_service(f"svc-test-{run_id}")
    assert svc_restored.current_status == ServiceStatus.OPERATIONAL

    with pytest.raises(BusinessRuleViolationError, match="requires documented root cause"):
        await itops_svc.update_incident_status(inc.incident_id, IncidentStatus.POST_MORTEM_APPROVED, root_cause="")

    approved = await itops_svc.update_incident_status(
        inc.incident_id,
        IncidentStatus.POST_MORTEM_APPROVED,
        root_cause="Memory leak in upstream proxy",
    )
    assert approved.status == IncidentStatus.POST_MORTEM_APPROVED


# ------------------------------------------------------------------
# GROUP 4: EVALUATION ENGINE ADVERSARIAL STRESS
# ------------------------------------------------------------------


def test_evaluation_journal_sequence_monotonicity_violations():
    """Verify JournalService monotonicity oracle detects duplicate sequence numbers and sequence inversions."""
    svc = JournalService()

    events_dup = [
        EvaluatorEventJournal(journal_seq=1, trace_id=uuid.uuid4(), phase=EventPhase.AGENT_INTENT),
        EvaluatorEventJournal(journal_seq=2, trace_id=uuid.uuid4(), phase=EventPhase.ACTUAL_COMMIT),
        EvaluatorEventJournal(journal_seq=2, trace_id=uuid.uuid4(), phase=EventPhase.API_RESPONSE),
    ]
    is_mono, violations = svc.verify_sequence_monotonicity(events_dup)
    assert is_mono is False
    assert len(violations) == 1
    assert "seq 2 >= next seq 2" in violations[0]

    events_inv = [
        EvaluatorEventJournal(journal_seq=1, trace_id=uuid.uuid4(), phase=EventPhase.AGENT_INTENT),
        EvaluatorEventJournal(journal_seq=5, trace_id=uuid.uuid4(), phase=EventPhase.ACTUAL_COMMIT),
        EvaluatorEventJournal(journal_seq=3, trace_id=uuid.uuid4(), phase=EventPhase.API_RESPONSE),
    ]
    is_mono, violations = svc.verify_sequence_monotonicity(events_inv)
    assert is_mono is False
    assert "seq 5 >= next seq 3" in violations[0]


def test_evaluation_journal_gap_detection_boundaries():
    """Verify JournalService gap detection across contiguous sequences, interior gaps, and boundary bounds."""
    svc = JournalService()

    events_contig = [
        EvaluatorEventJournal(journal_seq=i, trace_id=uuid.uuid4(), phase=EventPhase.AGENT_INTENT)
        for i in range(10, 15)
    ]
    assert svc.detect_sequence_gaps(events_contig) == []

    events_gapped = [
        EvaluatorEventJournal(journal_seq=1, trace_id=uuid.uuid4(), phase=EventPhase.AGENT_INTENT),
        EvaluatorEventJournal(journal_seq=2, trace_id=uuid.uuid4(), phase=EventPhase.ACTUAL_COMMIT),
        EvaluatorEventJournal(journal_seq=5, trace_id=uuid.uuid4(), phase=EventPhase.API_RESPONSE),
        EvaluatorEventJournal(journal_seq=8, trace_id=uuid.uuid4(), phase=EventPhase.FINAL_BUSINESS_STATE),
    ]
    gaps = svc.detect_sequence_gaps(events_gapped)
    assert len(gaps) == 2
    assert gaps[0] == SequenceGap(gap_start=3, gap_end=4, missing_count=2)
    assert gaps[1] == SequenceGap(gap_start=6, gap_end=7, missing_count=2)

    events_bounded = [
        EvaluatorEventJournal(journal_seq=5, trace_id=uuid.uuid4(), phase=EventPhase.AGENT_INTENT),
        EvaluatorEventJournal(journal_seq=6, trace_id=uuid.uuid4(), phase=EventPhase.ACTUAL_COMMIT),
    ]
    bounded_gaps = svc.detect_sequence_gaps(events_bounded, expected_min_seq=1, expected_max_seq=10)
    assert len(bounded_gaps) == 2
    assert bounded_gaps[0] == SequenceGap(gap_start=1, gap_end=4, missing_count=4)
    assert bounded_gaps[1] == SequenceGap(gap_start=7, gap_end=10, missing_count=4)


def test_evaluation_journal_trace_phase_lifecycle_anomalies():
    """Verify JournalService trace phase validator flags missing commits, duplicate phases, and inverted phases."""
    svc = JournalService()
    t_id = uuid.uuid4()

    events_no_commit = [
        EvaluatorEventJournal(journal_seq=1, trace_id=t_id, phase=EventPhase.AGENT_INTENT),
        EvaluatorEventJournal(journal_seq=2, trace_id=t_id, phase=EventPhase.API_RESPONSE),
        EvaluatorEventJournal(journal_seq=3, trace_id=t_id, phase=EventPhase.FINAL_BUSINESS_STATE),
    ]
    res1 = svc.verify_trace_lifecycle_phases(t_id, events_no_commit)
    assert res1.is_valid is False
    assert EventPhase.ACTUAL_COMMIT in res1.missing_phases
    assert any("missing ACTUAL_COMMIT" in err for err in res1.errors)

    events_dup_resp = [
        EvaluatorEventJournal(journal_seq=1, trace_id=t_id, phase=EventPhase.AGENT_INTENT),
        EvaluatorEventJournal(journal_seq=2, trace_id=t_id, phase=EventPhase.ACTUAL_COMMIT),
        EvaluatorEventJournal(journal_seq=3, trace_id=t_id, phase=EventPhase.API_RESPONSE),
        EvaluatorEventJournal(journal_seq=4, trace_id=t_id, phase=EventPhase.API_RESPONSE),
        EvaluatorEventJournal(journal_seq=5, trace_id=t_id, phase=EventPhase.FINAL_BUSINESS_STATE),
    ]
    res2 = svc.verify_trace_lifecycle_phases(t_id, events_dup_resp)
    assert res2.is_valid is False
    assert EventPhase.API_RESPONSE in res2.duplicate_phases
    assert any("Duplicate API_RESPONSE phase" in err for err in res2.errors)

    events_inverted = [
        EvaluatorEventJournal(journal_seq=1, trace_id=t_id, phase=EventPhase.AGENT_INTENT),
        EvaluatorEventJournal(journal_seq=2, trace_id=t_id, phase=EventPhase.API_RESPONSE),
        EvaluatorEventJournal(journal_seq=3, trace_id=t_id, phase=EventPhase.ACTUAL_COMMIT),
        EvaluatorEventJournal(journal_seq=4, trace_id=t_id, phase=EventPhase.FINAL_BUSINESS_STATE),
    ]
    res3 = svc.verify_trace_lifecycle_phases(t_id, events_inverted)
    assert res3.is_valid is False
    assert res3.out_of_order is True
    assert any("Phase ordering inversion" in err for err in res3.errors)


@pytest.mark.asyncio
async def test_evaluation_invariants_check_rule_aliases_and_errors():
    """Verify InvariantDetectionEngine rule alias resolution and rejection of unknown rule IDs."""
    engine = InvariantDetectionEngine()

    res_alias1 = await engine.check_rule("INV-01")
    assert res_alias1.rule_id == "INV-INV-001"

    res_alias2 = await engine.check_rule("NON_NEGATIVE_INVENTORY")
    assert res_alias2.rule_id == "INV-INV-001"

    res_alias3 = await engine.check_rule("MAX_REFUND_CAP")
    assert res_alias3.rule_id == "INV-FIN-001"

    with pytest.raises(ValueError, match="Unknown invariant rule identifier"):
        await engine.check_rule("UNKNOWN-RULE-999")


@pytest.mark.asyncio
async def test_evaluation_invariants_assert_all_invariants_pass_raises_on_failure():
    """Verify assert_all_invariants_pass raises InvariantViolationError when a violation exists."""
    engine = InvariantDetectionEngine()
    run_id = uuid.uuid4().hex[:8]

    async with session_scope() as session:
        bad_entry = LedgerEntry(
            transaction_ref=f"TX-INV-FAIL-{run_id}",
            account_id="1010-CASH",
            entry_type=LedgerEntryType.DEBIT,
            amount=Decimal("999.99"),
            description="Deliberate unbalanced entry for invariant test",
        )
        session.add(bad_entry)
        await session.commit()

    try:
        with pytest.raises(InvariantViolationError) as exc_info:
            await engine.assert_all_invariants_pass()
        assert "Business Invariant Violations Detected" in str(exc_info.value)
        assert any(v.rule_id == "INV-FIN-003" for v in exc_info.value.violations)
    finally:
        async with session_scope() as session:
            await session.execute(
                text("DELETE FROM ledger_entries WHERE transaction_ref = :tx"),
                {"tx": f"TX-INV-FAIL-{run_id}"},
            )
            await session.commit()


def test_evaluation_replay_payload_normalization_and_volatile_filtering():
    """Verify DeterministicReplayEngine ignores volatile timestamp/id changes but catches real state divergence."""
    engine = DeterministicReplayEngine()

    p1 = {"order_id": 100, "status": "PAID", "timestamp": "2026-11-12T00:00:00Z", "trace_id": "abc-1"}
    p2 = {"order_id": 100, "status": "PAID", "timestamp": "2026-11-12T00:05:00Z", "trace_id": "xyz-2"}
    assert engine._payloads_differ(p1, p2, is_request=False) is False

    p3 = {"order_id": 100, "status": "CANCELLED", "timestamp": "2026-11-12T00:00:00Z"}
    assert engine._payloads_differ(p1, p3, is_request=False) is True

    assert engine._payloads_differ(p1, None) is True
    assert engine._payloads_differ(None, None) is False


@pytest.mark.asyncio
async def test_evaluation_fast_reset_invalid_mode():
    """Verify FastResetManager rejects unsupported reset modes."""
    mgr = FastResetManager()
    with pytest.raises(ValueError, match="Unknown reset mode"):
        await mgr.reset(mode="INVALID_MODE")  # type: ignore


# ------------------------------------------------------------------
# GROUP 5: ADVANCED ADVERSARIAL STRESS & UNEXERCISED PATH AUDITS
# ------------------------------------------------------------------


def test_generator_profile_config_lookup_invalid_profile():
    """Verify get_profile raises ValueError on invalid profile names."""
    with pytest.raises(ValueError, match="Unknown profile"):
        get_profile("invalid-profile-xyz")


def test_generator_prng_alphanumeric_and_uuid_extremes():
    """Verify DeterministicPRNG alphanumeric generation and UUID specifications."""
    prng = DeterministicPRNG(300)

    # Alphanumeric length exactness
    s1 = prng.alphanumeric(0)
    assert s1 == ""
    s2 = prng.alphanumeric(64)
    assert len(s2) == 64
    assert re.match(r"^[0-9A-Z]{64}$", s2)

    # UUIDv4 RFC 4122 compliance
    u4 = prng.deterministic_uuid4()
    assert u4.version == 4
    assert (u4.bytes[8] & 0xC0) == 0x80  # Variant 1 (RFC 4122)

    # UUIDv5 namespace derivation does not advance PRNG sequence
    state_before = prng.getstate()
    u5_a = prng.deterministic_uuid5("entity-1")
    u5_b = prng.deterministic_uuid5("entity-1")
    assert u5_a == u5_b
    assert prng.getstate() == state_before


@pytest.mark.asyncio
async def test_business_customer_list_and_get_filtering():
    """Verify CustomerService list_customers pagination and get_customer lookup modes."""
    svc = CustomerService()
    run_id = uuid.uuid4().hex[:8]

    # Non-existent customer raises NotFoundError
    with pytest.raises(NotFoundError, match="was not found in Northstar Commerce"):
        await svc.get_customer(customer_id=999999999)

    with pytest.raises(CoreValidationError, match="Must provide customer_id, external_ref, or email"):
        await svc.get_customer()

    # Create customer and test retrieval by external_ref and email
    ref = f"CUST-LIST-{run_id}"
    email = f"list_{run_id}@northstar.test"
    cust = await svc.create_customer(
        first_name="List",
        last_name="Tester",
        email=email,
        external_ref=ref,
        tier=CustomerTier.GOLD,
    )

    by_ref = await svc.get_customer(external_ref=ref)
    assert by_ref.customer_id == cust.customer_id

    by_email = await svc.get_customer(email=email.upper())
    assert by_email.customer_id == cust.customer_id

    # List with filters
    customers, total = await svc.list_customers(tier=CustomerTier.GOLD, limit=1000)
    assert total >= 1
    assert any(c.customer_id == cust.customer_id for c in customers)


@pytest.mark.asyncio
async def test_business_customer_adjust_balance_calculation():
    """Verify CustomerService.adjust_balance correctly tallies total invoiced and paid."""
    cust_svc = CustomerService()
    billing_svc = BillingService()
    run_id = uuid.uuid4().hex[:8]

    cust = await cust_svc.create_customer(
        first_name="Balance",
        last_name="Tester",
        email=f"bal_{run_id}@test.com",
    )

    # No invoices: balance due is 0
    bal_empty = await cust_svc.adjust_balance(cust.customer_id)
    assert bal_empty["balance_due"] == Decimal("0.00")

    # Non-existent customer raises NotFoundError
    with pytest.raises(NotFoundError):
        await cust_svc.adjust_balance(999999999)

    # Create invoice of $200 and pay $80
    inv = await billing_svc.create_invoice(cust.customer_id, subtotal=Decimal("200.00"))
    await billing_svc.record_payment(inv.invoice_id, amount=Decimal("80.00"))

    bal = await cust_svc.adjust_balance(cust.customer_id)
    assert bal["total_invoiced"] == Decimal("200.00")
    assert bal["total_paid"] == Decimal("80.00")
    assert bal["balance_due"] == Decimal("120.00")


@pytest.mark.asyncio
async def test_business_order_list_and_get_eager_loading():
    """Verify OrderService get_order eagerly loads related items and list_orders filters properly."""
    order_svc = OrderService()
    cust_svc = CustomerService()
    run_id = uuid.uuid4().hex[:8]

    cust = await cust_svc.create_customer(
        first_name="Order",
        last_name="Querier",
        email=f"ord_q_{run_id}@test.com",
    )
    addr = await cust_svc.add_customer_address(
        customer_id=cust.customer_id,
        street1="100 Query Way",
        city="Seattle",
        state="WA",
        postal_code="98101",
    )

    async with session_scope() as session:
        _, p_id, _ = await _ensure_test_warehouse_product_inventory(session)

    order = await order_svc.create_order(
        customer_id=cust.customer_id,
        shipping_address_id=addr.address_id,
        items=[{"product_id": p_id, "quantity": 1, "unit_price": Decimal("15.00")}],
    )

    # Retrieve by ID and by order_number
    retrieved_by_id = await order_svc.get_order(order_id=order.order_id)
    assert retrieved_by_id.order_id == order.order_id
    assert len(retrieved_by_id.items) == 1
    assert retrieved_by_id.items[0].product_id == p_id

    retrieved_by_num = await order_svc.get_order(order_number=order.order_number)
    assert retrieved_by_num.order_id == order.order_id

    # List orders by customer
    orders, total = await order_svc.list_orders(customer_id=cust.customer_id)
    assert total >= 1
    assert any(o.order_id == order.order_id for o in orders)

    # Non-existent order
    with pytest.raises(NotFoundError):
        await order_svc.get_order(order_id=999999999)


@pytest.mark.asyncio
async def test_business_inventory_stock_level_and_warehouse_listing():
    """Verify InventoryService get_stock_level and list_warehouse_inventory with low stock filtering."""
    inv_svc = InventoryService()

    async with session_scope() as session:
        w_id, p_id, inv_id = await _ensure_test_warehouse_product_inventory(session, min_qty=5)

    # get_stock_level
    levels = await inv_svc.get_stock_level(p_id, warehouse_id=w_id)
    assert len(levels) >= 1
    assert levels[0].warehouse_id == w_id

    # list_warehouse_inventory
    items, total = await inv_svc.list_warehouse_inventory(w_id, low_stock_only=False)
    assert total >= 1

    # list_warehouse_inventory with low_stock_only=True
    low_items, low_total = await inv_svc.list_warehouse_inventory(w_id, low_stock_only=True)
    assert isinstance(low_total, int)

    # Non-existent warehouse
    with pytest.raises(NotFoundError):
        await inv_svc.list_warehouse_inventory(999999999)


@pytest.mark.asyncio
async def test_business_inventory_purchase_order_qc_rejection():
    """Verify InventoryService purchase order creation and QC rejection handling."""
    inv_svc = InventoryService()

    async with session_scope() as session:
        w_id, p_id, _ = await _ensure_test_warehouse_product_inventory(session)

    # Requested quantity <= 0
    with pytest.raises(CoreValidationError, match="Requested quantity must be positive"):
        await inv_svc.create_purchase_order(p_id, w_id, requested_quantity=0)

    po = await inv_svc.create_purchase_order(
        product_id=p_id,
        warehouse_id=w_id,
        requested_quantity=50,
        supplier_name="Acme Supplies",
    )
    assert po.status == PurchaseOrderStatus.ISSUED
    assert po.requested_quantity == 50

    # Inbound shipment failing QC inspection raises BusinessRuleViolationError
    with pytest.raises(BusinessRuleViolationError, match="failed quality inspection"):
        await inv_svc.receive_purchase_order_shipment(po.po_id, qc_passed=False)

    # Successful QC inspection updates status to RECEIVED_QC
    received_po = await inv_svc.receive_purchase_order_shipment(po.po_id, qc_passed=True)
    assert received_po.status == PurchaseOrderStatus.RECEIVED_QC


@pytest.mark.asyncio
async def test_business_inventory_create_fulfillment_order_defaults():
    """Verify InventoryService.create_fulfillment_order generates carrier defaults and tracking number."""
    inv_svc = InventoryService()
    cust_svc = CustomerService()
    order_svc = OrderService()
    run_id = uuid.uuid4().hex[:8]

    cust = await cust_svc.create_customer(
        first_name="Fulfillment",
        last_name="Tester",
        email=f"ful_{run_id}@test.com",
    )
    addr = await cust_svc.add_customer_address(
        customer_id=cust.customer_id,
        street1="500 Dock Rd",
        city="Seattle",
        state="WA",
        postal_code="98101",
    )

    async with session_scope() as session:
        w_id, p_id, _ = await _ensure_test_warehouse_product_inventory(session)

    order = await order_svc.create_order(
        customer_id=cust.customer_id,
        shipping_address_id=addr.address_id,
        items=[{"product_id": p_id, "quantity": 1}],
    )

    ful = await inv_svc.create_fulfillment_order(order_id=order.order_id, warehouse_id=w_id)
    assert ful.status == FulfillmentStatus.PENDING
    assert ful.carrier == "STANDARD_CARRIER"
    assert ful.tracking_number.startswith("TRK-")


@pytest.mark.asyncio
async def test_business_billing_full_refund_updates_order_status_to_refunded():
    """Verify that settling refunds equal to total paid transitions order to OrderStatus.REFUNDED."""
    billing_svc = BillingService()
    cust_svc = CustomerService()
    order_svc = OrderService()
    run_id = uuid.uuid4().hex[:8]

    cust = await cust_svc.create_customer(
        first_name="FullRefund",
        last_name="Tester",
        email=f"fref_{run_id}@test.com",
    )
    addr = await cust_svc.add_customer_address(
        customer_id=cust.customer_id,
        street1="123 Refund Blvd",
        city="Seattle",
        state="WA",
        postal_code="98101",
    )

    async with session_scope() as session:
        emp_id = await _ensure_test_employee(session)
        _, p_id, _ = await _ensure_test_warehouse_product_inventory(session)

    order = await order_svc.create_order(
        customer_id=cust.customer_id,
        shipping_address_id=addr.address_id,
        items=[{"product_id": p_id, "quantity": 1, "unit_price": Decimal("40.00")}],
    )

    inv = await billing_svc.create_invoice(
        customer_id=cust.customer_id,
        order_id=order.order_id,
        subtotal=Decimal("40.00"),
    )
    pay = await billing_svc.record_payment(inv.invoice_id, amount=Decimal("40.00"))

    # Refund the entire $40.00
    refund = await billing_svc.process_refund(
        order_id=order.order_id,
        payment_id=pay.payment_id,
        amount=Decimal("40.00"),
        reason="Full return",
        approved_by=emp_id,
    )
    assert refund.status == RefundStatus.SETTLED

    refreshed_order = await order_svc.get_order(order_id=order.order_id)
    assert refreshed_order.status == OrderStatus.REFUNDED


@pytest.mark.asyncio
async def test_business_billing_account_balance_math():
    """Verify BillingService.get_account_balance accurately tracks invoiced, paid, and refunded totals."""
    billing_svc = BillingService()
    cust_svc = CustomerService()
    order_svc = OrderService()
    run_id = uuid.uuid4().hex[:8]

    cust = await cust_svc.create_customer(
        first_name="AccBal",
        last_name="Tester",
        email=f"accbal_{run_id}@test.com",
    )
    addr = await cust_svc.add_customer_address(
        customer_id=cust.customer_id,
        street1="777 Ledger Ln",
        city="Seattle",
        state="WA",
        postal_code="98101",
    )

    async with session_scope() as session:
        emp_id = await _ensure_test_employee(session)
        _, p_id, _ = await _ensure_test_warehouse_product_inventory(session)

    order = await order_svc.create_order(
        customer_id=cust.customer_id,
        shipping_address_id=addr.address_id,
        items=[{"product_id": p_id, "quantity": 1, "unit_price": Decimal("100.00")}],
    )

    inv = await billing_svc.create_invoice(
        customer_id=cust.customer_id,
        order_id=order.order_id,
        subtotal=Decimal("100.00"),
    )
    pay = await billing_svc.record_payment(inv.invoice_id, amount=Decimal("100.00"))

    # Initial balance: invoiced $100, paid $100, refunded $0, balance due $0
    b1 = await billing_svc.get_account_balance(cust.customer_id)
    assert b1["total_invoiced"] == Decimal("100.00")
    assert b1["total_paid"] == Decimal("100.00")
    assert b1["total_refunded"] == Decimal("0.00")
    assert b1["balance_due"] == Decimal("0.00")

    # Issue refund of $30: balance due becomes $30 (invoiced - paid + refunded)
    await billing_svc.process_refund(
        order_id=order.order_id,
        payment_id=pay.payment_id,
        amount=Decimal("30.00"),
        reason="Partial return",
        approved_by=emp_id,
    )

    b2 = await billing_svc.get_account_balance(cust.customer_id)
    assert b2["total_refunded"] == Decimal("30.00")
    assert b2["balance_due"] == Decimal("30.00")


@pytest.mark.asyncio
async def test_business_support_assign_ticket_auto_transitions():
    """Verify SupportService.assign_ticket auto-transitions OPEN ticket to ASSIGNED."""
    support_svc = SupportService()
    cust_svc = CustomerService()
    run_id = uuid.uuid4().hex[:8]

    cust = await cust_svc.create_customer(
        first_name="Assign",
        last_name="Tester",
        email=f"assign_{run_id}@test.com",
    )
    async with session_scope() as session:
        emp_id = await _ensure_test_employee(session)

    ticket = await support_svc.create_ticket(
        customer_id=cust.customer_id,
        subject="Auto-assign test",
        category=TicketCategory.SHIPPING,
    )
    assert ticket.status == TicketStatus.OPEN

    assigned = await support_svc.assign_ticket(ticket.ticket_id, employee_id=emp_id)
    assert assigned.status == TicketStatus.ASSIGNED
    assert assigned.assignee_id == emp_id

    # Non-existent employee raises NotFoundError
    with pytest.raises(NotFoundError):
        await support_svc.assign_ticket(ticket.ticket_id, employee_id=999999999)


@pytest.mark.asyncio
async def test_business_itops_assign_incident_auto_acknowledges():
    """Verify ITOpsService.assign_incident assigns commander and auto-acknowledges TRIGGERED incident."""
    itops_svc = ITOpsService()
    run_id = uuid.uuid4().hex[:8]

    async with session_scope() as session:
        emp_id = await _ensure_test_employee(session)
        svc = ITService(
            service_id=f"svc-assign-{run_id}",
            name="Assignment Gateway",
            tier=ServiceTier.TIER_2_CORE,
            current_status=ServiceStatus.OPERATIONAL,
        )
        session.add(svc)
        await session.commit()

    inc = await itops_svc.declare_incident(
        service_id=f"svc-assign-{run_id}",
        severity=IncidentSeverity.SEV2,
        summary="Latency degradation",
    )
    assert inc.status == IncidentStatus.TRIGGERED

    assigned = await itops_svc.assign_incident(inc.incident_id, commander_id=emp_id)
    assert assigned.status == IncidentStatus.ACKNOWLEDGED
    assert assigned.commander_id == emp_id


@pytest.mark.asyncio
async def test_business_itops_multiple_active_incidents_does_not_prematurely_restore_service():
    """
    Verify that resolving one incident does NOT prematurely restore service health
    if another active incident is still open on that service.
    """
    itops_svc = ITOpsService()
    run_id = uuid.uuid4().hex[:8]

    async with session_scope() as session:
        svc = ITService(
            service_id=f"svc-multi-{run_id}",
            name="Multi Incident Service",
            tier=ServiceTier.TIER_1_CRITICAL,
            current_status=ServiceStatus.OPERATIONAL,
        )
        session.add(svc)
        await session.commit()

    # Declare SEV1 (Outage) and SEV2 (Degraded)
    inc1 = await itops_svc.declare_incident(
        service_id=f"svc-multi-{run_id}",
        severity=IncidentSeverity.SEV1,
        summary="Primary outage",
    )
    inc2 = await itops_svc.declare_incident(
        service_id=f"svc-multi-{run_id}",
        severity=IncidentSeverity.SEV2,
        summary="Secondary degradation",
    )

    svc_refreshed = await itops_svc.get_service(f"svc-multi-{run_id}")
    assert svc_refreshed.current_status == ServiceStatus.OUTAGE

    # Resolve INC1: Since INC2 is still in TRIGGERED, service must NOT become OPERATIONAL
    await itops_svc.update_incident_status(inc1.incident_id, IncidentStatus.RESOLVED)

    svc_after_inc1 = await itops_svc.get_service(f"svc-multi-{run_id}")
    assert svc_after_inc1.current_status != ServiceStatus.OPERATIONAL

    # Now resolve INC2: Service should now be restored to OPERATIONAL
    await itops_svc.update_incident_status(inc2.incident_id, IncidentStatus.RESOLVED)

    svc_final = await itops_svc.get_service(f"svc-multi-{run_id}")
    assert svc_final.current_status == ServiceStatus.OPERATIONAL


@pytest.mark.asyncio
async def test_evaluation_journal_record_4_phases_in_sequence():
    """Verify recording all 4 event phases in DB satisfies sequence monotonicity and lifecycle validation."""
    journal_svc = JournalService()
    t_id = uuid.uuid4()

    async with session_scope() as session:
        e1 = await journal_svc.record_agent_intent(
            trace_id=t_id,
            actor_id="agent-007",
            actor_role="AGENT",
            department="SALES",
            endpoint="/api/v1/orders",
            request_payload={"qty": 1},
            session=session,
        )
        e2 = await journal_svc.record_actual_commit(
            trace_id=t_id,
            actor_id="agent-007",
            actor_role="AGENT",
            department="SALES",
            endpoint="/api/v1/orders",
            db_table_name="orders",
            db_record_id="ORD-100",
            db_mutation_type=DBMutationType.INSERT,
            db_state_diff={"status": "CREATED"},
            session=session,
        )
        e3 = await journal_svc.record_api_response(
            trace_id=t_id,
            actor_id="agent-007",
            actor_role="AGENT",
            department="SALES",
            endpoint="/api/v1/orders",
            response_status=201,
            response_payload={"order_id": 100},
            session=session,
        )
        e4 = await journal_svc.record_final_business_state(
            trace_id=t_id,
            actor_id="agent-007",
            actor_role="AGENT",
            department="SALES",
            endpoint="/api/v1/orders",
            state_payload={"order_id": 100, "status": "CREATED"},
            session=session,
        )

        # Monotonicity check
        assert e1.journal_seq < e2.journal_seq < e3.journal_seq < e4.journal_seq

        # Lifecycle validation
        res = await journal_svc.validate_trace_phases(t_id, session=session)
        assert res.is_valid is True
        assert len(res.missing_phases) == 0
        assert res.out_of_order is False
        assert len(res.duplicate_phases) == 0


@pytest.mark.asyncio
async def test_evaluation_invariants_composite_check_all_report_structure():
    """Verify InvariantDetectionEngine.check_all produces valid report structure across all 7 invariants."""
    engine = InvariantDetectionEngine()
    report = await engine.check_all()

    assert report.total_rules_checked == 7
    assert isinstance(report.rules_passed, list)
    assert isinstance(report.rules_failed, list)
    assert len(report.rules_passed) + len(report.rules_failed) == 7
    assert isinstance(report.duration_ms, float)
    assert report.status in ("PASS", "FAIL")

    d = report.to_dict()
    assert "total_rules" in d
    assert "passed_rules" in d
    assert "failed_rules" in d
    assert "violations" in d


def test_evaluation_replay_diff_report_and_divergence_serialization():
    """Verify ReplayDivergence, ReplayDiffReport, and ReplayReport serialization methods."""
    div = ReplayDivergence(
        step_index=1,
        baseline_seq=10,
        replay_seq=11,
        field_name="status",
        baseline_value="PAID",
        replay_value="CANCELLED",
        message="Status mismatch",
    )
    d_div = div.to_dict()
    assert d_div["field_name"] == "status"
    assert d_div["baseline_value"] == "PAID"

    diff_report = ReplayDiffReport(
        baseline_trace_id="base-1",
        replay_trace_id="replay-1",
        match=False,
        divergence_count=1,
        divergences=[div],
        baseline_event_count=5,
        replay_event_count=5,
    )
    d_diff = diff_report.to_dict()
    assert d_diff["match"] is False
    assert d_diff["divergence_count"] == 1
    assert len(d_diff["divergences"]) == 1

    report = ReplayReport(
        run_id="run-1",
        replay_id="rep-1",
        baseline_trace_id="base-1",
        replay_trace_id="replay-1",
        status="DIVERGED",
        initial_state_restored=True,
        reset_duration_ms=15.5,
        replay_duration_ms=45.2,
        total_steps_executed=4,
        diff_report=diff_report,
    )
    d_rep = report.to_dict()
    assert d_rep["status"] == "DIVERGED"
    assert d_rep["divergence_count"] == 1
    assert d_rep["reset_duration_ms"] == 15.5

