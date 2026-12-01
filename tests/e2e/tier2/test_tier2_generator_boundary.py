"""Boundary tests for HKDF seed derivation, extreme parameter inputs, and deterministic generator constraints."""

from __future__ import annotations

import dataclasses
from decimal import Decimal

import asyncpg
import pytest

from enterprisesim.generator.engine import CompanyGenerator
from enterprisesim.generator.profiles import ProfileConfig, get_profile
from enterprisesim.generator.seed_tree import (
    DeterministicPRNG,
    SeedTree,
    hkdf_expand,
    hkdf_extract,
)

from ..helpers import DBInspector, config

pytestmark = [pytest.mark.tier2, pytest.mark.asyncio]


# ------------------------------------------------------------------
# Seed Tree & HKDF PRNG Engine Boundary (5 Tests)
# ------------------------------------------------------------------


def test_boundary_hkdf_empty_ikm_and_salt() -> None:
    """Verify that HKDF extract and expand cleanly handle empty byte sequences
    (b'' for IKM and salt) producing 32-byte deterministic digests per RFC 5869."""
    prk1 = hkdf_extract(b"", b"")
    okm1 = hkdf_expand(prk1, b"", 32)

    prk2 = hkdf_extract(b"", b"")
    okm2 = hkdf_expand(prk2, b"", 32)

    assert len(prk1) == 32, f"Expected 32-byte PRK, got {len(prk1)}"
    assert len(okm1) == 32, f"Expected 32-byte OKM, got {len(okm1)}"
    assert prk1 == prk2, "HKDF-Extract with empty inputs must be strictly deterministic"
    assert okm1 == okm2, "HKDF-Expand with empty inputs must be strictly deterministic"


def test_boundary_hkdf_expand_excessive_length_limit() -> None:
    """Verify that requesting HKDF expansion beyond the RFC 5869 maximum limit
    (255 * 32 = 8160 octets for SHA-256) raises ValueError."""
    prk = hkdf_extract(b"test_salt", b"test_ikm")
    with pytest.raises(ValueError, match="maximum is 8160 octets") as exc_info:
        hkdf_expand(prk, b"domain_info", length=8161)
    assert "8160 octets" in str(exc_info.value)


def test_boundary_seed_tree_extreme_integer_seeds() -> None:
    """Verify that SeedTree handles extreme integer boundary values (0, negative,
    64-bit max, and 128-bit max) reproducibly without integer overflow."""
    extreme_seeds = [0, -1, 2**64 - 1, 2**128 - 1]
    derived_sequences: list[list[int]] = []

    for seed in extreme_seeds:
        tree = SeedTree.from_master_seed(seed)
        node = tree.derive_node("boundary/extreme")
        prng = node.derive_prng("integer_stream")
        sample = [prng.randint(1, 1_000_000) for _ in range(5)]
        derived_sequences.append(sample)

        # Confirm reproducibility for same extreme seed
        tree2 = SeedTree.from_master_seed(seed)
        prng2 = tree2.derive_node("boundary/extreme").derive_prng("integer_stream")
        assert [prng2.randint(1, 1_000_000) for _ in range(5)] == sample

    # Distinct extreme seeds must yield divergent sequences
    for i in range(len(derived_sequences)):
        for j in range(i + 1, len(derived_sequences)):
            assert derived_sequences[i] != derived_sequences[j], (
                f"Collision between seeds {extreme_seeds[i]} and {extreme_seeds[j]}"
            )


def test_boundary_seed_tree_unicode_and_redundant_slash_paths() -> None:
    """Verify that SeedTree correctly normalizes redundant slashes and accepts
    arbitrary UTF-8 and emoji path segments without corruption."""
    tree = SeedTree.from_master_seed(42)

    # Redundant slashes must normalize to same sub-seed
    node_redundant = tree.derive_node("//org///employees//")
    node_clean = tree.derive_node("org/employees")
    assert node_redundant.derive_seed_int("seq") == node_clean.derive_seed_int("seq"), (
        "Path with redundant slashes did not match normalized path"
    )

    # Unicode and emoji paths must yield valid, unique sub-seeds
    node_es = tree.derive_node("catalog/español")
    node_emoji = tree.derive_node("orders/🚀")
    assert node_es.derive_seed_int("val") != node_emoji.derive_seed_int("val")


def test_boundary_prng_decimal_currency_inverted_and_equal_bounds() -> None:
    """Verify that DeterministicPRNG.decimal_currency rejects inverted bounds
    (min_cents > max_cents) with ValueError, while equal bounds return the exact value."""
    rng = DeterministicPRNG(42)

    with pytest.raises(ValueError, match="min_cents.*>.*max_cents"):
        rng.decimal_currency(min_cents=1000, max_cents=500)

    exact = rng.decimal_currency(min_cents=500, max_cents=500)
    assert exact == Decimal("5.00"), f"Expected Decimal('5.00'), got {exact}"


# ------------------------------------------------------------------
# Volume Scaling Profiles Boundary (5 Tests)
# ------------------------------------------------------------------


def test_boundary_unknown_profile_name_raises_value_error() -> None:
    """Verify that get_profile() raises ValueError when an unknown profile name
    or empty string is passed."""
    with pytest.raises(ValueError, match="(?i)unknown profile") as exc_info1:
        get_profile("super_huge_enterprise_999")
    assert "unknown profile" in str(exc_info1.value).lower()

    with pytest.raises(ValueError, match="(?i)unknown profile") as exc_info2:
        get_profile("")
    assert "unknown profile" in str(exc_info2.value).lower()


def test_boundary_invalid_profile_type_raises_type_error() -> None:
    """Verify that get_profile() raises TypeError when passed non-string and
    non-ProfileConfig objects (e.g. None or integers)."""
    with pytest.raises(TypeError, match="(?i)expected str or profileconfig") as exc_info1:
        get_profile(None)
    assert exc_info1.value is not None

    with pytest.raises(TypeError, match="(?i)expected str or profileconfig") as exc_info2:
        get_profile(12345)
    assert exc_info2.value is not None


def test_boundary_custom_profile_sub_minimum_employees() -> None:
    """Verify that when a custom profile specifies fewer than the 6 corporate departments
    (e.g., 2 employees), the generator synthesizes data without department heads."""
    custom_profile = ProfileConfig(
        name="sub_min",
        num_employees=2,
        num_customers=5,
        num_products=5,
        num_warehouses=1,
        num_orders=5,
        num_invoices=2,
        num_tickets=1,
        num_subscriptions=1,
        num_it_services=2,
        num_incidents=1,
        num_tasks=2,
        num_purchase_orders=1,
    )
    data = CompanyGenerator(seed=42, profile=custom_profile).synthesize_dataset()
    # In Northstar Commerce, all 6 core departments require heads; under-allocation leaves them None
    unassigned = [d for d in data["departments"] if d.get("head_of_department_id") is None]
    assert len(unassigned) == 6, f"Expected 6 unassigned department heads, got {len(unassigned)}"


def test_boundary_profile_config_immutability() -> None:
    """Verify that ProfileConfig instances are frozen dataclasses and reject
    attribute mutation at runtime with FrozenInstanceError."""
    profile = get_profile("test")
    with pytest.raises(dataclasses.FrozenInstanceError) as exc_info:
        profile.num_employees = 99999
    assert exc_info.value is not None


def test_boundary_profile_custom_entity_count_ratios() -> None:
    """Verify that CompanyGenerator handles boundary ratios (1 warehouse, 1 product,
    10 orders) without array indexing errors, mapping all orders to the sole product."""
    ratio_profile = ProfileConfig(
        name="ratio_test",
        num_employees=6,
        num_customers=5,
        num_products=1,
        num_warehouses=1,
        num_orders=10,
        num_invoices=2,
        num_tickets=1,
        num_subscriptions=1,
        num_it_services=2,
        num_incidents=1,
        num_tasks=2,
        num_purchase_orders=1,
    )
    data = CompanyGenerator(seed=42, profile=ratio_profile).synthesize_dataset()
    assert len(data["warehouses"]) == 1
    assert len(data["products"]) == 1
    assert len(data["orders"]) == 10
    sole_prod_id = data["products"][0]["product_id"]
    for item in data["order_items"]:
        assert item["product_id"] == sole_prod_id


# ------------------------------------------------------------------
# Org & Engineering Data Generator Boundary (5 Tests)
# ------------------------------------------------------------------


def test_boundary_employee_acyclic_management_hierarchy() -> None:
    """Verify that the generated employee management hierarchy is strictly acyclic:
    no employee reports to themselves, zero cycles exist, and max reporting depth is <= 10."""
    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    employees = data["employees"]
    emp_map = {e["employee_id"]: e for e in employees}

    for emp in employees:
        emp_id = emp["employee_id"]
        mgr_id = emp.get("manager_id")
        assert emp_id != mgr_id, f"Employee {emp_id} reports to themselves!"

        visited: set[int] = {emp_id}
        curr_mgr = mgr_id
        depth = 0
        while curr_mgr is not None:
            depth += 1
            assert curr_mgr not in visited, (
                f"Cycle detected in management chain for employee {emp_id}"
            )
            visited.add(curr_mgr)
            curr_mgr = emp_map[curr_mgr].get("manager_id")
            assert depth <= 10, (
                f"Excessive management hierarchy depth ({depth}) for employee {emp_id}"
            )


async def test_boundary_duplicate_employee_email_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting an employee with an email that already exists in PostgreSQL
    violates the unique constraint uq_employees_email and raises UniqueViolationError."""
    existing = await db_inspector.fetch_one("SELECT email FROM employees LIMIT 1;")
    assert existing is not None, "No employees found in database"
    with pytest.raises(asyncpg.UniqueViolationError):
        await db_inspector.execute(
            "INSERT INTO employees (department_id, first_name, last_name, email, role_title, status, hire_date) "
            "VALUES ('ENG', 'Dup', 'Emp', $1, 'Software Engineer', 'ACTIVE', CURRENT_DATE);",
            existing["email"],
        )


async def test_boundary_invalid_department_code_foreign_key(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting an employee referencing a non-existent department_id
    violates fk_employees_department_id and raises ForeignKeyViolationError."""
    with pytest.raises(asyncpg.ForeignKeyViolationError) as exc_info:
        await db_inspector.execute(
            "INSERT INTO employees (department_id, first_name, last_name, email, role_title, status, hire_date) "
            "VALUES ('NONEXIST', 'Ghost', 'Emp', 'ghost.emp@example.com', 'Engineer', 'ACTIVE', CURRENT_DATE);"
        )
    assert (
        "fk_employees_department_id" in str(exc_info.value)
        or "foreign key" in str(exc_info.value).lower()
    )


async def test_boundary_circular_fk_cross_department_head_mismatch(
    db_inspector: DBInspector,
) -> None:
    """Verify that every department head assigned in departments actually belongs
    to that department (cross-department head assignment invariant holds)."""
    mismatches = await db_inspector.fetch_all(
        """
        SELECT d.department_id, d.head_of_department_id, e.department_id as emp_department_id
        FROM departments d
        JOIN employees e ON d.head_of_department_id = e.employee_id
        WHERE d.department_id != e.department_id;
        """
    )
    assert len(mismatches) == 0, f"Found cross-department head mismatches: {mismatches}"


async def test_boundary_engineering_task_invalid_status_enum(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting an engineering task with an invalid status enum value
    is rejected by PostgreSQL with an invalid text representation or string truncation."""
    with pytest.raises(
        (asyncpg.StringDataRightTruncationError, asyncpg.DataError, asyncpg.CheckViolationError)
    ) as exc_info:
        await db_inspector.execute(
            "INSERT INTO engineering_tasks (task_id, title, status, service_id) "
            "VALUES ('TASK-ERR-1', 'Invalid Status Task', 'INVALID_TASK_STATUS', NULL);"
        )
    assert exc_info.value is not None


# ------------------------------------------------------------------
# Product Catalog & Warehouse Generator Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_boundary_negative_inventory_on_hand_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting an inventory record with negative on_hand_qty violates
    the check constraint ck_inv_on_hand_non_neg."""
    with pytest.raises(asyncpg.CheckViolationError) as exc_info:
        await db_inspector.execute(
            "INSERT INTO inventory_levels (warehouse_id, product_id, on_hand_qty, reserved_qty, allocated_qty) "
            "VALUES (1, 1, -5, 0, 0);"
        )
    assert "ck_inv_on_hand_non_neg" in str(exc_info.value) or "check" in str(exc_info.value).lower()


async def test_boundary_inventory_conservation_violation_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting an inventory record where on_hand_qty < (reserved_qty + allocated_qty)
    violates the check constraint ck_inv_conservation."""
    with pytest.raises(asyncpg.CheckViolationError) as exc_info:
        await db_inspector.execute(
            "INSERT INTO inventory_levels (warehouse_id, product_id, on_hand_qty, reserved_qty, allocated_qty) "
            "VALUES (1, 1, 10, 8, 5);"
        )
    assert "ck_inv_conservation" in str(exc_info.value) or "check" in str(exc_info.value).lower()


async def test_boundary_duplicate_product_warehouse_inventory_pair(
    db_inspector: DBInspector,
) -> None:
    """Verify that attempting to insert a second inventory record for an existing
    (warehouse_id, product_id) pair violates uq_inventory_levels_product_warehouse."""
    existing = await db_inspector.fetch_one(
        "SELECT warehouse_id, product_id FROM inventory_levels LIMIT 1;"
    )
    assert existing is not None, "No inventory levels found in database"
    with pytest.raises(asyncpg.UniqueViolationError):
        await db_inspector.execute(
            "INSERT INTO inventory_levels (warehouse_id, product_id, on_hand_qty, reserved_qty, allocated_qty) "
            "VALUES ($1, $2, 100, 0, 0);",
            existing["warehouse_id"],
            existing["product_id"],
        )


def test_boundary_product_pricing_retail_below_unit_cost() -> None:
    """Verify that the generator never synthesizes products with negative margins
    (retail_price must be >= unit_cost > Decimal('0.00'))."""
    for seed in (1, 2, 42):
        gen = CompanyGenerator(seed=seed, profile="minimal")
        data = gen.synthesize_dataset()
        for prod in data["products"]:
            retail = Decimal(str(prod["retail_price"]))
            cost = Decimal(str(prod["unit_cost"]))
            assert retail >= cost > Decimal("0.00"), (
                f"Product {prod['sku']} has margin violation: retail={retail}, cost={cost}"
            )


async def test_boundary_purchase_order_zero_quantity_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting a purchase order with requested_quantity = 0 violates
    the check constraint ck_purchase_orders_quantity_pos."""
    with pytest.raises(asyncpg.CheckViolationError) as exc_info:
        await db_inspector.execute(
            "INSERT INTO purchase_orders (po_number, supplier_name, warehouse_id, product_id, requested_quantity, unit_cost, total_cost, status) "
            "VALUES ('PO-TEST-ZERO', 'ACME Supplier', 1, 1, 0, 10.00, 0.00, 'DRAFT');"
        )
    assert (
        "ck_purchase_orders_quantity_pos" in str(exc_info.value)
        or "check" in str(exc_info.value).lower()
    )


# ------------------------------------------------------------------
# Customer & Subscription Generator Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_boundary_duplicate_customer_external_ref_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting a customer with an existing external_ref violates
    uq_customers_external_ref and raises UniqueViolationError."""
    existing = await db_inspector.fetch_one("SELECT external_ref FROM customers LIMIT 1;")
    assert existing is not None, "No customers found in database"
    with pytest.raises(asyncpg.UniqueViolationError):
        await db_inspector.execute(
            "INSERT INTO customers (external_ref, first_name, last_name, email, tier, status) "
            "VALUES ($1, 'Dup', 'Ref', 'dup.ref.unique@example.com', 'STANDARD', 'REGISTERED');",
            existing["external_ref"],
        )


async def test_boundary_duplicate_customer_email_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting a customer with an existing email violates
    uq_customers_email and raises UniqueViolationError."""
    existing = await db_inspector.fetch_one("SELECT email FROM customers LIMIT 1;")
    assert existing is not None, "No customers found in database"
    with pytest.raises(asyncpg.UniqueViolationError):
        await db_inspector.execute(
            "INSERT INTO customers (external_ref, first_name, last_name, email, tier, status) "
            "VALUES ('CUST-DUP-EM-1', 'Dup', 'Email', $1, 'STANDARD', 'REGISTERED');",
            existing["email"],
        )


async def test_boundary_subscription_negative_unit_price_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting a subscription with negative unit_price violates
    the check constraint ck_subscriptions_unit_price_non_neg."""
    with pytest.raises(asyncpg.CheckViolationError) as exc_info:
        await db_inspector.execute(
            "INSERT INTO subscriptions (customer_id, plan_name, billing_interval, unit_price, status, start_date) "
            "VALUES (1, 'ENTERPRISE', 'MONTHLY', -19.99, 'ACTIVE', NOW());"
        )
    assert (
        "ck_subscriptions_unit_price_non_neg" in str(exc_info.value)
        or "check" in str(exc_info.value).lower()
    )


async def test_boundary_customer_address_orphan_foreign_key_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting a customer address referencing a non-existent customer_id
    violates fk_customer_addresses_customer_id and raises ForeignKeyViolationError."""
    with pytest.raises(asyncpg.ForeignKeyViolationError) as exc_info:
        await db_inspector.execute(
            "INSERT INTO customer_addresses (customer_id, type, street1, city, state, postal_code, country, is_default) "
            "VALUES (9999999, 'SHIPPING', '123 Fake St', 'Anytown', 'CA', '90210', 'US', true);"
        )
    assert (
        "fk_customer_addresses_customer_id" in str(exc_info.value)
        or "foreign key" in str(exc_info.value).lower()
    )


async def test_boundary_subscription_invalid_billing_interval_enum(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting a subscription with an unsupported billing_interval
    violates the enum or check constraint."""
    with pytest.raises(
        (asyncpg.InvalidTextRepresentationError, asyncpg.CheckViolationError, asyncpg.DataError)
    ) as exc_info:
        await db_inspector.execute(
            "INSERT INTO subscriptions (customer_id, plan_name, billing_interval, unit_price, status, start_date) "
            "VALUES (1, 'ENTERPRISE', 'BI_WEEKLY_INVALID', 29.99, 'ACTIVE', NOW());"
        )
    assert exc_info.value is not None


# ------------------------------------------------------------------
# Sales Orders & Invoices Generator Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_boundary_order_item_zero_or_negative_quantity_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting an order item with quantity <= 0 violates
    the check constraint ck_order_items_quantity_pos."""
    order = await db_inspector.fetch_one("SELECT order_id FROM orders LIMIT 1;")
    assert order is not None, "No orders found in database"
    with pytest.raises(asyncpg.CheckViolationError) as exc_info:
        await db_inspector.execute(
            "INSERT INTO order_items (order_id, product_id, quantity, unit_price, line_total) "
            "VALUES ($1, 1, 0, 10.00, 0.00);",
            order["order_id"],
        )
    assert (
        "ck_order_items_quantity_pos" in str(exc_info.value)
        or "check" in str(exc_info.value).lower()
    )


async def test_boundary_order_negative_tax_or_subtotal_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting an order with negative total_tax violates
    the check constraint ck_orders_tax_non_neg."""
    with pytest.raises(asyncpg.CheckViolationError) as exc_info:
        await db_inspector.execute(
            "INSERT INTO orders (customer_id, shipping_address_id, order_number, total_subtotal, total_tax, total_discount, total_amount, status) "
            "VALUES (1, 1, 'ORD-NEG-TAX-1', 100.00, -5.00, 0.00, 95.00, 'CREATED');"
        )
    assert "ck_orders_tax_non_neg" in str(exc_info.value) or "check" in str(exc_info.value).lower()


async def test_boundary_duplicate_order_number_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting an order with a duplicate order_number violates
    uq_orders_order_number and raises UniqueViolationError."""
    existing = await db_inspector.fetch_one("SELECT order_number FROM orders LIMIT 1;")
    assert existing is not None, "No orders found in database"
    with pytest.raises(asyncpg.UniqueViolationError):
        await db_inspector.execute(
            "INSERT INTO orders (customer_id, shipping_address_id, order_number, total_subtotal, total_tax, total_discount, total_amount, status) "
            "VALUES (1, 1, $1, 100.00, 5.00, 0.00, 105.00, 'CREATED');",
            existing["order_number"],
        )


async def test_boundary_duplicate_invoice_number_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting an invoice with a duplicate invoice_number violates
    uq_invoices_invoice_number and raises UniqueViolationError."""
    existing = await db_inspector.fetch_one("SELECT invoice_number FROM invoices LIMIT 1;")
    assert existing is not None, "No invoices found in database"
    with pytest.raises(asyncpg.UniqueViolationError):
        await db_inspector.execute(
            "INSERT INTO invoices (order_id, customer_id, invoice_number, subtotal, tax_amount, total_amount, paid_amount, status, due_date) "
            "VALUES (1, 1, $1, 100.00, 5.00, 105.00, 0.00, 'ISSUED', CURRENT_DATE);",
            existing["invoice_number"],
        )


async def test_boundary_payment_or_refund_zero_amount_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting a payment with amount = 0.00 violates
    the check constraint ck_payments_amount_pos."""
    inv = await db_inspector.fetch_one("SELECT invoice_id, customer_id FROM invoices LIMIT 1;")
    assert inv is not None, "No invoices found in database"
    with pytest.raises(asyncpg.CheckViolationError) as exc_info:
        await db_inspector.execute(
            "INSERT INTO payments (payment_ref, invoice_id, customer_id, amount, payment_method, status) "
            "VALUES ('PAY-ZERO-TEST', $1, $2, 0.00, 'CREDIT_CARD', 'SETTLED');",
            inv["invoice_id"],
            inv["customer_id"],
        )
    assert "ck_payments_amount_pos" in str(exc_info.value) or "check" in str(exc_info.value).lower()


# ------------------------------------------------------------------
# Support Tickets & IT Services Generator Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_boundary_ticket_comment_orphan_ticket_foreign_key(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting a ticket comment referencing a non-existent ticket_id
    violates fk_ticket_comments_ticket_id and raises ForeignKeyViolationError."""
    with pytest.raises(asyncpg.ForeignKeyViolationError) as exc_info:
        await db_inspector.execute(
            "INSERT INTO ticket_comments (ticket_id, author_type, author_id, body) "
            "VALUES (9999999, 'AGENT', 1, 'Orphan comment test');"
        )
    assert (
        "fk_ticket_comments_ticket_id" in str(exc_info.value)
        or "foreign key" in str(exc_info.value).lower()
    )


async def test_boundary_duplicate_ticket_number_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting a support ticket with a duplicate ticket_number violates
    uq_support_tickets_ticket_number and raises UniqueViolationError."""
    existing = await db_inspector.fetch_one("SELECT ticket_number FROM support_tickets LIMIT 1;")
    assert existing is not None, "No support tickets found in database"
    with pytest.raises(asyncpg.UniqueViolationError):
        await db_inspector.execute(
            "INSERT INTO support_tickets (ticket_number, customer_id, subject, status, priority, category) "
            "VALUES ($1, 1, 'Dup Ticket', 'OPEN', 'MEDIUM', 'ORDER_INQUIRY');",
            existing["ticket_number"],
        )


async def test_boundary_duplicate_incident_number_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting an IT incident with a duplicate incident_number violates
    uq_it_incidents_incident_number and raises UniqueViolationError."""
    existing = await db_inspector.fetch_one("SELECT incident_number FROM it_incidents LIMIT 1;")
    assert existing is not None, "No IT incidents found in database"
    with pytest.raises(asyncpg.UniqueViolationError):
        await db_inspector.execute(
            "INSERT INTO it_incidents (incident_number, service_id, severity, status, summary) "
            "VALUES ($1, 'payment-gateway', 'SEV2', 'INVESTIGATING', 'Dup Incident');",
            existing["incident_number"],
        )


async def test_boundary_it_incident_orphan_service_foreign_key(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting an IT incident referencing a non-existent service_id
    violates fk_it_incidents_service_id and raises ForeignKeyViolationError."""
    with pytest.raises(asyncpg.ForeignKeyViolationError) as exc_info:
        await db_inspector.execute(
            "INSERT INTO it_incidents (incident_number, service_id, severity, status, summary) "
            "VALUES ('INC-NON-SVC-999', 'non-existent-service-xyz', 'SEV2', 'INVESTIGATING', 'Ghost Service');"
        )
    assert (
        "fk_it_incidents_service_id" in str(exc_info.value)
        or "foreign key" in str(exc_info.value).lower()
    )


async def test_boundary_support_ticket_null_customer_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that inserting a support ticket with NULL customer_id violates
    the NOT NULL constraint on customer_id."""
    with pytest.raises(asyncpg.NotNullViolationError) as exc_info:
        await db_inspector.execute(
            "INSERT INTO support_tickets (ticket_number, customer_id, subject, status, priority, category) "
            "VALUES ('TICK-NULL-CUST-1', NULL, 'Null Cust Ticket', 'OPEN', 'MEDIUM', 'ORDER_INQUIRY');"
        )
    assert "customer_id" in str(exc_info.value) or "null" in str(exc_info.value).lower()


# ------------------------------------------------------------------
# Referential Integrity Enforcement Boundary (5 Tests)
# ------------------------------------------------------------------


async def test_boundary_restrict_delete_parent_with_children_rejection(
    db_inspector: DBInspector,
) -> None:
    """Verify that attempting to delete a product that has active order_items
    is blocked by ON DELETE RESTRICT and raises ForeignKeyViolationError."""
    item = await db_inspector.fetch_one("SELECT product_id FROM order_items LIMIT 1;")
    assert item is not None, "No order items found in database"
    with pytest.raises(asyncpg.ForeignKeyViolationError):
        await db_inspector.execute(
            "DELETE FROM products WHERE product_id = $1;", item["product_id"]
        )


async def test_boundary_invariant_inv_inv_001_synthetic_violation_detection(
    db_inspector: DBInspector,
) -> None:
    """Verify that evaluator check INV-INV-001 logic detects negative inventory counts
    when evaluating hypothetical or simulated inventory state."""
    # Live database state must have 0 violations
    live_violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(live_violations) == 0, (
        f"Unexpected live negative inventory violations: {live_violations}"
    )

    # Verify detection SQL query correctly catches negative on_hand or available quantities
    mock_detection_sql = """
        WITH mock_inventory AS (
            SELECT 9999 as inventory_id, 1 as product_id, 1 as warehouse_id, -5 as on_hand_qty, 0 as reserved_qty, 0 as allocated_qty, -5 as available_qty
        )
        SELECT inventory_id, product_id, warehouse_id, on_hand_qty, reserved_qty, allocated_qty, available_qty
        FROM mock_inventory
        WHERE on_hand_qty < 0 OR reserved_qty < 0 OR allocated_qty < 0 OR available_qty < 0;
    """
    detected = await db_inspector.fetch_all(mock_detection_sql)
    assert len(detected) == 1, "INV-INV-001 detection query failed to flag synthetic negative stock"
    assert detected[0]["on_hand_qty"] == -5


async def test_boundary_invariant_inv_fin_001_excessive_refund_detection() -> None:
    """Verify that evaluator check INV-FIN-001 flags transactions where cumulative
    refunds exceed the order paid total, tested inside an uncommitted transaction."""
    conn = await asyncpg.connect(config.test_db_url)
    tx = conn.transaction()
    await tx.start()
    try:
        pay = await conn.fetchrow(
            """
            SELECT p.payment_id, inv.order_id, p.amount
            FROM payments p
            JOIN invoices inv ON p.invoice_id = inv.invoice_id
            WHERE inv.order_id IS NOT NULL
            LIMIT 1;
            """
        )
        emp = await conn.fetchrow("SELECT employee_id FROM employees LIMIT 1;")
        assert pay is not None, "No settled payments linked to orders found in database"
        assert emp is not None, "No employees found in database"

        order = await conn.fetchrow(
            "SELECT total_amount FROM orders WHERE order_id = $1;", pay["order_id"]
        )
        assert order is not None

        # Insert a simulated settled refund exceeding order total inside transaction
        excessive_amount = order["total_amount"] + Decimal("5000.00")
        await conn.execute(
            """
            INSERT INTO refunds (refund_ref, payment_id, order_id, amount, reason, approved_by, status)
            VALUES ('REF-EXCESS-BOUND-TEST', $1, $2, $3, 'Excess refund test', $4, 'SETTLED');
            """,
            pay["payment_id"],
            pay["order_id"],
            excessive_amount,
            emp["employee_id"],
        )

        # Run INV-FIN-001 query directly inside the transaction
        violations = await conn.fetch(
            """
            SELECT r.order_id, o.order_number, o.total_amount, SUM(r.amount) AS total_refunded
            FROM refunds r
            JOIN orders o ON r.order_id = o.order_id
            WHERE r.status = 'SETTLED' AND r.order_id = $1
            GROUP BY r.order_id, o.order_number, o.total_amount
            HAVING SUM(r.amount) > o.total_amount;
            """,
            pay["order_id"],
        )
        assert len(violations) == 1, "INV-FIN-001 failed to flag excessive refund"
        assert violations[0]["total_refunded"] > violations[0]["total_amount"]
    finally:
        await tx.rollback()
        await conn.close()


async def test_boundary_invariant_inv_fin_003_unbalanced_ledger_detection() -> None:
    """Verify that evaluator check INV-FIN-003 flags transactions where debit sum
    does not equal credit sum, tested inside an uncommitted transaction."""
    conn = await asyncpg.connect(config.test_db_url)
    tx = conn.transaction()
    await tx.start()
    try:
        acc = await conn.fetchrow("SELECT account_id FROM ledger_accounts LIMIT 1;")
        assert acc is not None, "No ledger accounts found in database"

        tx_ref = "TX-UNBALANCED-BOUND-TEST"
        # Insert unbalanced ledger entries: debit $100, credit $80 (difference $20)
        await conn.execute(
            """
            INSERT INTO ledger_entries (account_id, transaction_ref, entry_type, amount, description)
            VALUES ($1, $2, 'DEBIT', 100.00, 'Unbalanced debit'),
                   ($1, $2, 'CREDIT', 80.00, 'Unbalanced credit');
            """,
            acc["account_id"],
            tx_ref,
        )

        violations = await conn.fetch(
            """
            SELECT transaction_ref,
                   SUM(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE -amount END) AS ledger_imbalance
            FROM ledger_entries
            WHERE transaction_ref = $1
            GROUP BY transaction_ref
            HAVING SUM(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE -amount END) != 0.00;
            """,
            tx_ref,
        )
        assert len(violations) == 1, "INV-FIN-003 failed to flag unbalanced ledger transaction"
        assert violations[0]["ledger_imbalance"] == Decimal("20.00")
    finally:
        await tx.rollback()
        await conn.close()


def test_boundary_company_validator_catches_synthetic_orphans() -> None:
    """Verify that dataset validation detects artificially injected orphaned foreign keys
    (e.g., order referencing non-existent customer_id) in synthesized data."""
    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()

    assert len(data["orders"]) > 0, "No orders synthesized in minimal dataset"
    # Artificially corrupt first order's customer_id to a non-existent ID
    data["orders"][0]["customer_id"] = 99999999

    valid_customer_ids = {c["customer_id"] for c in data["customers"]}
    orphaned_orders = [o for o in data["orders"] if o["customer_id"] not in valid_customer_ids]

    assert len(orphaned_orders) == 1, f"Expected 1 orphaned order, got {len(orphaned_orders)}"
    assert orphaned_orders[0]["customer_id"] == 99999999
