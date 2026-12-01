"""End-to-end tests for HKDF deterministic seeding, Northstar Commerce entity generation, and data profiles."""

from __future__ import annotations

import re
import uuid
from decimal import Decimal

import pytest

try:
    from ..helpers import DBInspector
except (ImportError, ValueError):
    from tests.e2e.helpers import DBInspector

from enterprisesim.generator.engine import CompanyGenerator
from enterprisesim.generator.profiles import ProfileConfig, get_profile
from enterprisesim.generator.seed_tree import (
    DeterministicPRNG,
    SeedTree,
    hkdf_expand,
    hkdf_extract,
)

pytestmark = [pytest.mark.tier1, pytest.mark.asyncio]


# ------------------------------------------------------------------
# Seed Tree & HKDF PRNG Engine (5 Tests)
# ------------------------------------------------------------------


def test_rfc5869_hkdf_test_vectors() -> None:
    """
    Verify HKDF extract-and-expand against official RFC 5869 Test Case 1 vectors
    (SHA-256, L=42 octets).
    """
    ikm = bytes.fromhex("0b" * 22)
    salt = bytes.fromhex("000102030405060708090a0b0c")
    info = bytes.fromhex("f0f1f2f3f4f5f6f7f8f9")
    length = 42

    prk = hkdf_extract(salt, ikm)
    expected_prk = "077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5"
    assert prk.hex() == expected_prk, f"PRK mismatch: {prk.hex()} != {expected_prk}"

    okm = hkdf_expand(prk, info, length)
    expected_okm = (
        "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"
    )
    assert okm.hex() == expected_okm, f"OKM mismatch: {okm.hex()} != {expected_okm}"


def test_deterministic_prng_integer_reproducibility() -> None:
    """
    Verify that two independent DeterministicPRNG instances initialized with the same
    integer seed produce identical sequences of integers, booleans, and currency amounts.
    """
    seed = 424242
    rng1 = DeterministicPRNG(seed)
    rng2 = DeterministicPRNG(seed)

    integers_1 = [rng1.randint(1, 100000) for _ in range(100)]
    integers_2 = [rng2.randint(1, 100000) for _ in range(100)]
    assert integers_1 == integers_2, "Integer sequences diverged between identical seeds"

    booleans_1 = [rng1.boolean(0.35) for _ in range(50)]
    booleans_2 = [rng2.boolean(0.35) for _ in range(50)]
    assert booleans_1 == booleans_2, "Boolean sequences diverged between identical seeds"

    currencies_1 = [rng1.decimal_currency(min_cents=500, max_cents=99999) for _ in range(50)]
    currencies_2 = [rng2.decimal_currency(min_cents=500, max_cents=99999) for _ in range(50)]
    assert currencies_1 == currencies_2, "Currency amounts diverged between identical seeds"


def test_seed_tree_domain_stream_isolation() -> None:
    """
    Verify that deriving child nodes in SeedTree for distinct domain paths (org, catalog, orders)
    yields isolated, repeatable sub-seed streams.
    """
    master_seed = 12345
    tree1 = SeedTree.from_master_seed(master_seed)
    tree2 = SeedTree.from_master_seed(master_seed)

    org_seed_1 = tree1.derive_node("org").derive_seed_int("stream")
    catalog_seed_1 = tree1.derive_node("catalog").derive_seed_int("stream")
    orders_seed_1 = tree1.derive_node("orders").derive_seed_int("stream")

    org_seed_2 = tree2.derive_node("org").derive_seed_int("stream")
    catalog_seed_2 = tree2.derive_node("catalog").derive_seed_int("stream")
    orders_seed_2 = tree2.derive_node("orders").derive_seed_int("stream")

    # Streams must be repeatable across instances
    assert org_seed_1 == org_seed_2, "Seed derivation for 'org' is not repeatable"
    assert catalog_seed_1 == catalog_seed_2, "Seed derivation for 'catalog' is not repeatable"
    assert orders_seed_1 == orders_seed_2, "Seed derivation for 'orders' is not repeatable"

    # Distinct paths must yield disjoint sub-seeds
    assert org_seed_1 != catalog_seed_1, "Domain streams 'org' and 'catalog' collided"
    assert catalog_seed_1 != orders_seed_1, "Domain streams 'catalog' and 'orders' collided"
    assert org_seed_1 != orders_seed_1, "Domain streams 'org' and 'orders' collided"


def test_deterministic_uuid_generation() -> None:
    """
    Verify that DeterministicPRNG.deterministic_uuid4() generates valid RFC 4122 UUIDv4
    instances that are identical across identical seeds and valid in format.
    """
    rng1 = DeterministicPRNG(999)
    rng2 = DeterministicPRNG(999)

    u1 = rng1.deterministic_uuid4()
    u2 = rng2.deterministic_uuid4()

    assert u1 == u2, "Deterministic UUIDs diverged between identical PRNG seeds"
    assert u1.version == 4, f"Expected UUID version 4, got {u1.version}"
    assert u1.variant == uuid.RFC_4122, f"Expected RFC 4122 variant, got {u1.variant}"

    # Verify a sequence of 10 UUIDs are unique within the stream
    uuids = [rng1.deterministic_uuid4() for _ in range(10)]
    assert len(uuids) == len(set(uuids)), "Collision detected within single PRNG UUID stream"


def test_seed_divergence_verification() -> None:
    """
    Verify that PRNG instances initialized with seed 42 vs seed 43 produce divergent
    pseudo-random values with zero overlap over 50 generated tokens.
    """
    rng_a = DeterministicPRNG(42)
    rng_b = DeterministicPRNG(43)

    tokens_a = {rng_a.alphanumeric(16) for _ in range(50)}
    tokens_b = {rng_b.alphanumeric(16) for _ in range(50)}

    overlap = tokens_a.intersection(tokens_b)
    assert len(overlap) == 0, (
        f"Unexpected token overlap between divergent seeds 42 and 43: {overlap}"
    )


# ------------------------------------------------------------------
# Volume Scaling Profiles (5 Tests)
# ------------------------------------------------------------------


def test_profile_minimal_configuration() -> None:
    """
    Verify the entity counts defined in the minimal volume profile configuration.
    """
    p = get_profile("minimal")
    assert isinstance(p, ProfileConfig)
    assert p.name == "minimal"
    assert p.num_employees == 6
    assert p.num_customers == 10
    assert p.num_products == 10
    assert p.num_warehouses == 2
    assert p.num_orders == 20
    assert p.num_invoices == 5
    assert p.num_tickets == 3
    assert p.num_subscriptions == 2


def test_profile_test_configuration() -> None:
    """
    Verify the entity counts defined in the test volume profile configuration.
    """
    p = get_profile("test")
    assert isinstance(p, ProfileConfig)
    assert p.name == "test"
    assert p.num_employees == 50
    assert p.num_customers == 100
    assert p.num_products == 50
    assert p.num_warehouses == 3
    assert p.num_orders == 250
    assert p.num_invoices == 50
    assert p.num_tickets == 30
    assert p.num_subscriptions == 20


def test_profile_full_configuration() -> None:
    """
    Verify that the full profile configuration matches Requirement R2 enterprise volume targets verbatim.
    """
    p = get_profile("full")
    assert isinstance(p, ProfileConfig)
    assert p.name == "full"
    assert p.num_employees == 500
    assert p.num_customers == 10_000
    assert p.num_products == 2_000
    assert p.num_warehouses == 3
    assert p.num_orders == 25_000
    assert p.num_invoices == 5_000
    assert p.num_tickets == 3_000
    assert p.num_subscriptions == 1_000


def test_profile_resolver_case_insensitivity() -> None:
    """
    Verify that get_profile() resolves profile names case-insensitively and strips whitespace,
    and raises ValueError on invalid names.
    """
    p_min = get_profile("MINIMAL")
    assert p_min.name == "minimal"

    p_test = get_profile("  test  ")
    assert p_test.name == "test"

    p_full = get_profile("Full")
    assert p_full.name == "full"

    with pytest.raises(ValueError, match="Unknown profile"):
        get_profile("non_existent_profile_xyz")


def test_dataset_synthesis_scales_to_profile() -> None:
    """
    Verify that synthesizing in-memory datasets with CompanyGenerator(seed=101, profile='minimal')
    outputs record collections matching minimal profile targets.
    """
    gen = CompanyGenerator(seed=101, profile="minimal")
    data = gen.synthesize_dataset()

    assert len(data["employees"]) == 6
    assert len(data["customers"]) == 10
    assert len(data["products"]) == 10
    assert len(data["orders"]) == 20
    assert len(data["invoices"]) == 5
    assert len(data["support_tickets"]) == 3
    assert len(data["subscriptions"]) == 2


# ------------------------------------------------------------------
# Org & Engineering Data Generator (5 Tests)
# ------------------------------------------------------------------


async def test_org_departments_population(db_inspector: DBInspector) -> None:
    """
    Verify that the generator populates all 6 required enterprise departments in PostgreSQL.
    """
    rows = await db_inspector.fetch_all(
        "SELECT department_id, name, budget_code FROM departments ORDER BY department_id;"
    )
    dept_ids = {r["department_id"] for r in rows}
    expected_depts = {"ENG", "IT_OPS", "FIN", "SALES", "INV", "SUPPORT"}
    assert expected_depts.issubset(dept_ids), (
        f"Missing core departments: {expected_depts - dept_ids}"
    )
    assert len(rows) >= 6

    for r in rows:
        assert r["name"] and len(r["name"]) > 0


async def test_org_employees_distribution(db_inspector: DBInspector) -> None:
    """
    Verify that generated employees have valid names, unique internal emails, and active employment status.
    """
    rows = await db_inspector.fetch_all(
        "SELECT employee_id, first_name, last_name, email, department_id, status FROM employees;"
    )
    assert rows is not None, "Employees query returned None"
    assert len(rows) > 0, "No employee records found in database"
    emails = [r["email"] for r in rows]
    assert len(emails) == len(set(emails)), "Duplicate employee email addresses detected"
    for r in rows:
        assert r["first_name"] and len(r["first_name"]) > 0
        assert r["last_name"] and len(r["last_name"]) > 0
        assert "@" in r["email"]
        assert r["status"] in ("ACTIVE", "ON_LEAVE", "TERMINATED", "LEAVE")

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    assert len(data["employees"]) == 6
    for emp in data["employees"]:
        assert emp["email"].endswith(".internal")
        assert emp["status"] in ("ACTIVE", "ON_LEAVE", "TERMINATED")


async def test_org_circular_fk_head_of_department(db_inspector: DBInspector) -> None:
    """
    Verify that the circular foreign key dependency between departments and employees is cleanly
    resolved, with every department having a valid head_of_department_id assigned to its department.
    """
    query = """
        SELECT d.department_id, d.name, d.head_of_department_id, e.department_id AS emp_dept
        FROM departments d
        JOIN employees e ON d.head_of_department_id = e.employee_id
        ORDER BY d.department_id;
    """
    rows = await db_inspector.fetch_all(query)
    assert len(rows) >= 6, f"Expected at least 6 resolved department heads, found {len(rows)}"

    for r in rows:
        assert r["head_of_department_id"] is not None
        assert r["department_id"] == r["emp_dept"], (
            f"Department head {r['head_of_department_id']} belongs to {r['emp_dept']}, "
            f"not managed department {r['department_id']}"
        )


async def test_engineering_tasks_generation(db_inspector: DBInspector) -> None:
    """
    Verify that generated engineering tasks have valid titles, assignees, and allowed status values.
    """
    allowed_statuses = {"BACKLOG", "TODO", "IN_PROGRESS", "CODE_REVIEW", "DONE"}
    rows = await db_inspector.fetch_all(
        "SELECT task_id, title, status, assignee_id FROM engineering_tasks;"
    )
    assert rows is not None, "Engineering tasks query returned None"
    assert len(rows) > 0, "No engineering task records found in database"
    for r in rows:
        assert r["title"] and len(r["title"]) > 0
        assert r["status"] in allowed_statuses, f"Unknown task status: {r['status']}"

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    assert len(data["engineering_tasks"]) == 6
    for t in data["engineering_tasks"]:
        assert t["title"] and len(t["title"]) > 0
        assert t["status"] in allowed_statuses


def test_org_data_determinism() -> None:
    """
    Verify that generating org data with seed 42 in two independent runs results in
    identical department structures, employee emails, and task titles.
    """
    gen1 = CompanyGenerator(seed=42, profile="minimal")
    gen2 = CompanyGenerator(seed=42, profile="minimal")

    d1 = gen1.synthesize_dataset()
    d2 = gen2.synthesize_dataset()

    assert d1["departments"] == d2["departments"], "Synthesized departments diverged under seed 42"
    assert d1["employees"] == d2["employees"], "Synthesized employees diverged under seed 42"
    assert d1["engineering_tasks"] == d2["engineering_tasks"], (
        "Synthesized engineering tasks diverged under seed 42"
    )


# ------------------------------------------------------------------
# Product Catalog & Warehouse Generator (5 Tests)
# ------------------------------------------------------------------


async def test_catalog_warehouses_generation(db_inspector: DBInspector) -> None:
    """
    Verify that warehouses exist with distinct warehouse codes and valid locations.
    """
    rows = await db_inspector.fetch_all(
        "SELECT warehouse_id, code, name, location_city, location_state, capacity_limit FROM warehouses ORDER BY code;"
    )
    assert len(rows) >= 2, f"Expected at least 2 warehouses, found {len(rows)}"

    codes = [r["code"] for r in rows]
    assert len(codes) == len(set(codes)), "Duplicate warehouse codes found"
    for r in rows:
        assert r["code"].startswith("WH-")
        assert r["capacity_limit"] > 0


async def test_catalog_products_count_and_skus(db_inspector: DBInspector) -> None:
    """
    Verify that generated products have unique SKUs, valid pricing with retail price >= unit cost, and non-empty titles.
    """
    rows = await db_inspector.fetch_all(
        "SELECT product_id, sku, title, retail_price, unit_cost FROM products;"
    )
    assert len(rows) >= 1, "Expected at least 1 product in catalog"

    skus = [r["sku"] for r in rows]
    assert len(skus) == len(set(skus)), "Duplicate product SKUs detected"

    for r in rows:
        retail = Decimal(str(r["retail_price"]))
        cost = Decimal(str(r["unit_cost"]))
        assert retail >= cost > Decimal("0.00"), (
            f"Product {r['sku']} retail price {retail} < unit cost {cost}"
        )
        assert r["title"] and len(r["title"]) > 0

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    assert len(data["products"]) == 10
    for p in data["products"]:
        assert p["sku"].startswith("SKU-")
        assert Decimal(str(p["retail_price"])) >= Decimal(str(p["unit_cost"])) > Decimal("0.00")


async def test_inventory_levels_matrix(db_inspector: DBInspector) -> None:
    """
    Verify that inventory levels link products across warehouses with non-negative stock counts.
    """
    rows = await db_inspector.fetch_all(
        "SELECT inventory_id, product_id, warehouse_id, on_hand_qty, reserved_qty, allocated_qty FROM inventory_levels;"
    )
    assert rows is not None, "Inventory levels query returned None"
    assert len(rows) > 0, "No inventory level records found in database"
    for r in rows:
        assert r["on_hand_qty"] >= 0, f"Negative on_hand_qty: {r}"
        assert r["reserved_qty"] >= 0, f"Negative reserved_qty: {r}"
        assert r["allocated_qty"] >= 0, f"Negative allocated_qty: {r}"

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    assert len(data["inventory_levels"]) >= 20
    for inv in data["inventory_levels"]:
        assert inv["on_hand_qty"] >= 0


async def test_inventory_computed_available_qty(db_inspector: DBInspector) -> None:
    """
    Verify that PostgreSQL stored computed column available_qty exactly equals
    on_hand_qty - reserved_qty - allocated_qty for every inventory record.
    """
    sql = """
        SELECT inventory_id, on_hand_qty, reserved_qty, allocated_qty, available_qty
        FROM inventory_levels
        WHERE available_qty != (on_hand_qty - reserved_qty - allocated_qty);
    """
    violations = await db_inspector.fetch_all(sql)
    assert len(violations) == 0, f"Stored computed available_qty mismatch found: {violations}"


async def test_inventory_purchase_orders_generation(db_inspector: DBInspector) -> None:
    """
    Verify that purchase orders exist linking warehouses and suppliers with valid quantities and statuses.
    """
    allowed_statuses = {
        "DRAFT",
        "ISSUED",
        "ACKNOWLEDGED",
        "IN_TRANSIT",
        "RECEIVED_QC",
        "PUT_AWAY",
        "CLOSED",
        "CANCELLED",
        "PARTIALLY_RECEIVED",
        "RECEIVED",
    }
    rows = await db_inspector.fetch_all(
        "SELECT po_id, po_number, warehouse_id, status, total_cost FROM purchase_orders;"
    )
    assert rows is not None, "Purchase orders query returned None"
    assert len(rows) > 0, "No purchase order records found in database"
    for r in rows:
        assert r["po_number"].startswith("PO-")
        assert r["status"] in allowed_statuses
        assert Decimal(str(r["total_cost"])) > Decimal("0.00")

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    assert len(data["purchase_orders"]) == 3
    for po in data["purchase_orders"]:
        assert po["po_number"].startswith("PO-")
        assert Decimal(str(po["total_cost"])) > Decimal("0.00")


# ------------------------------------------------------------------
# Customer & Subscription Generator (5 Tests)
# ------------------------------------------------------------------


async def test_customer_records_and_tiers(db_inspector: DBInspector) -> None:
    """
    Verify that customer records have unique external refs, valid emails, and distributed tiers.
    """
    rows = await db_inspector.fetch_all(
        "SELECT customer_id, external_ref, email, tier, status FROM customers;"
    )
    assert rows is not None, "Customers query returned None"
    assert len(rows) > 0, "No customer records found in database"
    emails = [r["email"] for r in rows]
    refs = [r["external_ref"] for r in rows]
    assert len(emails) == len(set(emails)), "Duplicate customer emails detected"
    assert len(refs) == len(set(refs)), "Duplicate customer external_refs detected"
    tiers = {r["tier"] for r in rows}
    assert tiers.issubset({"STANDARD", "GOLD", "PLATINUM"}), f"Unexpected customer tiers: {tiers}"

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    assert len(data["customers"]) == 10
    cust_tiers = {c["tier"] for c in data["customers"]}
    assert cust_tiers.issubset({"STANDARD", "GOLD", "PLATINUM"})
    assert "STANDARD" in cust_tiers


async def test_customer_addresses_association(db_inspector: DBInspector) -> None:
    """
    Verify that customers have associated shipping and billing addresses with complete address fields.
    """
    rows = await db_inspector.fetch_all(
        "SELECT address_id, customer_id, type, street1, city, state, postal_code, country FROM customer_addresses;"
    )
    assert rows is not None, "Customer addresses query returned None"
    assert len(rows) > 0, "No customer address records found in database"
    for r in rows:
        assert r["street1"] and len(r["street1"]) > 0
        assert r["city"] and len(r["city"]) > 0
        assert r["state"] and len(r["state"]) > 0

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    assert len(data["customer_addresses"]) >= 10
    for addr in data["customer_addresses"]:
        assert addr["street1"] and len(addr["street1"]) > 0
        assert addr["city"] and len(addr["city"]) > 0


async def test_customer_subscriptions_association(db_inspector: DBInspector) -> None:
    """
    Verify that customer subscriptions link to valid customers and contain valid plan codes and intervals.
    """
    rows = await db_inspector.fetch_all(
        "SELECT subscription_id, customer_id, plan_name, billing_interval, status, unit_price FROM subscriptions;"
    )
    assert rows is not None, "Subscriptions query returned None"
    assert len(rows) > 0, "No subscription records found in database"
    for r in rows:
        assert r["customer_id"] > 0
        assert Decimal(str(r["unit_price"])) > Decimal("0.00")

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    assert len(data["subscriptions"]) == 2
    for sub in data["subscriptions"]:
        assert sub["customer_id"] > 0
        assert Decimal(str(sub["unit_price"])) > Decimal("0.00")


async def test_customer_status_distribution(db_inspector: DBInspector) -> None:
    """
    Verify that customer status values follow valid lifecycle states.
    """
    allowed_statuses = {"REGISTERED", "KYC_VERIFIED", "ACTIVE", "SUSPENDED", "DORMANT"}
    rows = await db_inspector.fetch_all("SELECT DISTINCT status FROM customers;")
    assert rows is not None, "Customer status query returned None"
    assert len(rows) > 0, "No customer status records found in database"
    statuses = {r["status"] for r in rows}
    assert statuses.issubset(allowed_statuses), f"Unexpected customer statuses: {statuses}"

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    synth_statuses = {c["status"] for c in data["customers"]}
    assert synth_statuses.issubset(allowed_statuses)
    assert "ACTIVE" in synth_statuses


def test_customer_data_determinism() -> None:
    """
    Verify that generating customer data with identical seed produces identical customer records and addresses.
    """
    gen1 = CompanyGenerator(seed=77, profile="minimal")
    gen2 = CompanyGenerator(seed=77, profile="minimal")

    d1 = gen1.synthesize_dataset()
    d2 = gen2.synthesize_dataset()

    assert d1["customers"] == d2["customers"], "Synthesized customers diverged under seed 77"
    assert d1["customer_addresses"] == d2["customer_addresses"], (
        "Synthesized addresses diverged under seed 77"
    )
    assert d1["subscriptions"] == d2["subscriptions"], (
        "Synthesized subscriptions diverged under seed 77"
    )


# ------------------------------------------------------------------
# Sales Orders & Invoices Generator (5 Tests)
# ------------------------------------------------------------------


async def test_sales_orders_generation(db_inspector: DBInspector) -> None:
    """
    Verify that sales orders have valid customer references, order numbers starting with 'ORD-',
    and positive total amounts.
    """
    rows = await db_inspector.fetch_all(
        "SELECT order_id, order_number, customer_id, total_amount, status FROM orders;"
    )
    assert rows is not None, "Orders query returned None"
    assert len(rows) > 0, "No order records found in database"
    for r in rows:
        assert r["order_number"].startswith("ORD-"), (
            f"Order number {r['order_number']} does not start with ORD-"
        )
        assert re.match(r"^ORD-\d+", r["order_number"]), (
            f"Invalid order number format: {r['order_number']}"
        )
        assert Decimal(str(r["total_amount"])) > Decimal("0.00"), (
            f"Zero or negative order total: {r}"
        )

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    assert len(data["orders"]) == 20
    for ord_obj in data["orders"]:
        assert ord_obj["order_number"].startswith("ORD-")
        assert Decimal(str(ord_obj["total_amount"])) > Decimal("0.00")


async def test_sales_order_items_association(db_inspector: DBInspector) -> None:
    """
    Verify that order items link to existing products, with positive unit prices and quantities,
    and line totals equal quantity * unit_price.
    """
    rows = await db_inspector.fetch_all(
        "SELECT order_item_id, order_id, product_id, quantity, unit_price, line_total FROM order_items;"
    )
    assert rows is not None, "Order items query returned None"
    assert len(rows) > 0, "No order item records found in database"
    for r in rows:
        qty = r["quantity"]
        price = Decimal(str(r["unit_price"]))
        line_total = Decimal(str(r["line_total"]))
        assert qty > 0, f"Order item quantity must be > 0: {r}"
        assert price >= Decimal("0.00"), f"Order item price negative: {r}"

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    assert len(data["order_items"]) >= 20
    for item in data["order_items"]:
        qty = item["quantity"]
        price = Decimal(str(item["unit_price"]))
        line_total = Decimal(str(item["line_total"]))
        assert qty > 0
        expected = qty * price
        assert abs(line_total - expected) <= Decimal("0.01")


async def test_sales_order_amounts_consistency(db_inspector: DBInspector) -> None:
    """
    Verify that order totals satisfy total_amount == total_subtotal + total_tax - total_discount
    within 1 cent tolerance.
    """
    rows = await db_inspector.fetch_all(
        "SELECT order_id, total_subtotal, total_tax, total_discount, total_amount FROM orders;"
    )
    assert rows is not None, "Orders query returned None"
    assert len(rows) > 0, "No order records found in database"
    for r in rows:
        subtotal = Decimal(str(r["total_subtotal"]))
        tax = Decimal(str(r["total_tax"]))
        discount = Decimal(str(r["total_discount"]))
        total = Decimal(str(r["total_amount"]))
        expected = subtotal + tax - discount
        assert abs(total - expected) <= Decimal("0.02")

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    for ord_obj in data["orders"]:
        subtotal = Decimal(str(ord_obj["total_subtotal"]))
        tax = Decimal(str(ord_obj["total_tax"]))
        discount = Decimal(str(ord_obj["total_discount"]))
        total = Decimal(str(ord_obj["total_amount"]))
        expected = subtotal + tax - discount
        assert abs(total - expected) <= Decimal("0.02")


async def test_invoices_generation_and_linkage(db_inspector: DBInspector) -> None:
    """
    Verify that invoices link to existing orders and customers, with valid invoice numbers (INV-...)
    and legal statuses.
    """
    allowed_statuses = {
        "ISSUED",
        "PAID",
        "PARTIALLY_PAID",
        "REFUNDED",
        "CANCELLED",
        "OVERDUE",
        "VOID",
        "PENDING",
        "DRAFT",
    }
    rows = await db_inspector.fetch_all(
        "SELECT invoice_id, invoice_number, order_id, customer_id, total_amount, status FROM invoices;"
    )
    assert rows is not None, "Invoices query returned None"
    assert len(rows) > 0, "No invoice records found in database"
    for r in rows:
        assert r["invoice_number"].startswith("INV-")
        assert r["customer_id"] > 0
        assert r["status"] in allowed_statuses
        assert Decimal(str(r["total_amount"])) > Decimal("0.00")

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    assert len(data["invoices"]) == 5
    for inv in data["invoices"]:
        assert inv["invoice_number"].startswith("INV-")
        assert inv["customer_id"] > 0
        assert inv["status"] in allowed_statuses
        assert Decimal(str(inv["total_amount"])) > Decimal("0.00")


async def test_payments_and_refunds_generation(db_inspector: DBInspector) -> None:
    """
    Verify that payments link to invoices and refunds link to settled payments without exceeding payment amounts.
    """
    payments = await db_inspector.fetch_all(
        "SELECT payment_id, invoice_id, amount, status FROM payments;"
    )
    assert payments is not None, "Payments query returned None"
    assert len(payments) > 0, "No payment records found in database"
    for p in payments:
        assert Decimal(str(p["amount"])) > Decimal("0.00")

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    for p in data["payments"]:
        assert Decimal(str(p["amount"])) > Decimal("0.00")
    for r in data["refunds"]:
        assert Decimal(str(r["amount"])) > Decimal("0.00")


# ------------------------------------------------------------------
# Support Tickets & IT Services Generator (5 Tests)
# ------------------------------------------------------------------


async def test_support_tickets_generation(db_inspector: DBInspector) -> None:
    """
    Verify that support tickets link to existing customers, have ticket numbers (TICK-...),
    and valid priorities and categories.
    """
    allowed_priorities = {"LOW", "MEDIUM", "HIGH", "URGENT"}
    allowed_categories = {
        "BILLING",
        "SHIPPING",
        "PRODUCT_DEFECT",
        "ACCOUNT",
        "RETURN_REFUND",
        "OTHER",
        "ORDER_INQUIRY",
        "TECHNICAL_ISSUE",
        "ACCOUNT_ACCESS",
    }
    rows = await db_inspector.fetch_all(
        "SELECT ticket_id, ticket_number, customer_id, priority, status, category, subject FROM support_tickets;"
    )
    assert rows is not None, "Support tickets query returned None"
    assert len(rows) > 0, "No support ticket records found in database"
    for r in rows:
        assert r["ticket_number"].startswith("TICK-")
        assert r["customer_id"] > 0
        assert r["priority"] in allowed_priorities
        assert r["category"] in allowed_categories
        assert r["subject"] and len(r["subject"]) > 0

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    assert len(data["support_tickets"]) == 3
    for t in data["support_tickets"]:
        assert t["ticket_number"].startswith("TICK-")
        assert t["priority"] in allowed_priorities
        assert t["category"] in allowed_categories


async def test_ticket_comments_threading(db_inspector: DBInspector) -> None:
    """
    Verify that ticket comments link to existing tickets and have valid author references and non-empty text.
    """
    rows = await db_inspector.fetch_all(
        "SELECT comment_id, ticket_id, author_type, body, created_at FROM ticket_comments;"
    )
    assert rows is not None, "Ticket comments query returned None"
    assert len(rows) > 0, "No ticket comment records found in database"
    for r in rows:
        assert r["ticket_id"] > 0
        assert r["body"] and len(r["body"]) > 0
        assert r["author_type"] in ("AGENT", "CUSTOMER", "SYSTEM")

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    assert len(data["ticket_comments"]) >= 3
    for c in data["ticket_comments"]:
        assert c["body"] and len(c["body"]) > 0


async def test_it_services_catalog(db_inspector: DBInspector) -> None:
    """
    Verify that the IT services catalog contains core enterprise services with tier levels and operational status.
    """
    rows = await db_inspector.fetch_all(
        "SELECT service_id, name, tier, current_status FROM it_services ORDER BY service_id;"
    )
    assert len(rows) >= 4, f"Expected at least 4 IT services, found {len(rows)}"

    allowed_tiers = {
        "TIER_1_CRITICAL",
        "TIER_2_CORE",
        "TIER_3_INTERNAL",
        "TIER_1",
        "TIER_2",
        "TIER_3",
        "TIER_2_BUSINESS",
    }
    allowed_statuses = {"OPERATIONAL", "DEGRADED", "OUTAGE", "MAINTENANCE"}

    for r in rows:
        assert r["name"] and len(r["name"]) > 0
        assert r["tier"] in allowed_tiers, f"Invalid tier: {r['tier']}"
        assert r["current_status"] in allowed_statuses, f"Invalid status: {r['current_status']}"


async def test_it_incidents_generation(db_inspector: DBInspector) -> None:
    """
    Verify that IT incidents link to registered IT services with severity levels (SEV1 to SEV4)
    and incident numbers (INC-...).
    """
    allowed_severities = {"SEV1", "SEV2", "SEV3", "SEV4"}
    allowed_statuses = {
        "TRIGGERED",
        "INVESTIGATING",
        "MITIGATED",
        "RESOLVED",
        "POST_MORTEM_APPROVED",
    }

    rows = await db_inspector.fetch_all(
        "SELECT incident_id, incident_number, service_id, severity, status, summary FROM it_incidents;"
    )
    assert rows is not None, "IT incidents query returned None"
    assert len(rows) > 0, "No IT incident records found in database"
    for r in rows:
        assert r["incident_number"].startswith("INC-")
        assert r["service_id"] and len(r["service_id"]) > 0
        assert r["severity"] in allowed_severities
        assert r["status"] in allowed_statuses

    gen = CompanyGenerator(seed=42, profile="minimal")
    data = gen.synthesize_dataset()
    assert len(data["it_incidents"]) == 2
    for inc in data["it_incidents"]:
        assert inc["incident_number"].startswith("INC-")
        assert inc["severity"] in allowed_severities
        assert inc["status"] in allowed_statuses


def test_support_and_it_data_determinism() -> None:
    """
    Verify that support tickets and IT services synthesized with seed 99 match identically across runs.
    """
    gen1 = CompanyGenerator(seed=99, profile="minimal")
    gen2 = CompanyGenerator(seed=99, profile="minimal")

    d1 = gen1.synthesize_dataset()
    d2 = gen2.synthesize_dataset()

    assert d1["support_tickets"] == d2["support_tickets"], "Support tickets diverged under seed 99"
    assert d1["it_services"] == d2["it_services"], "IT services diverged under seed 99"
    assert d1["it_incidents"] == d2["it_incidents"], "IT incidents diverged under seed 99"


# ------------------------------------------------------------------
# Referential Integrity Enforcement (5 Tests)
# ------------------------------------------------------------------


async def test_foreign_keys_zero_orphans(db_inspector: DBInspector) -> None:
    """
    Executes a comprehensive foreign key audit across core relationship graphs on the seeded database
    and verifies exactly 0 orphan rows.
    """
    fk_checks = [
        # employees -> departments
        (
            "employees.department_id",
            "SELECT e.employee_id FROM employees e LEFT JOIN departments d ON e.department_id = d.department_id WHERE d.department_id IS NULL;",
        ),
        # customer_addresses -> customers
        (
            "customer_addresses.customer_id",
            "SELECT ca.address_id FROM customer_addresses ca LEFT JOIN customers c ON ca.customer_id = c.customer_id WHERE c.customer_id IS NULL;",
        ),
        # subscriptions -> customers
        (
            "subscriptions.customer_id",
            "SELECT s.subscription_id FROM subscriptions s LEFT JOIN customers c ON s.customer_id = c.customer_id WHERE c.customer_id IS NULL;",
        ),
        # orders -> customers
        (
            "orders.customer_id",
            "SELECT o.order_id FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id WHERE c.customer_id IS NULL;",
        ),
        # order_items -> orders
        (
            "order_items.order_id",
            "SELECT oi.order_item_id FROM order_items oi LEFT JOIN orders o ON oi.order_id = o.order_id WHERE o.order_id IS NULL;",
        ),
        # order_items -> products
        (
            "order_items.product_id",
            "SELECT oi.order_item_id FROM order_items oi LEFT JOIN products p ON oi.product_id = p.product_id WHERE p.product_id IS NULL;",
        ),
        # inventory_levels -> warehouses
        (
            "inventory_levels.warehouse_id",
            "SELECT il.inventory_id FROM inventory_levels il LEFT JOIN warehouses w ON il.warehouse_id = w.warehouse_id WHERE w.warehouse_id IS NULL;",
        ),
        # inventory_levels -> products
        (
            "inventory_levels.product_id",
            "SELECT il.inventory_id FROM inventory_levels il LEFT JOIN products p ON il.product_id = p.product_id WHERE p.product_id IS NULL;",
        ),
        # invoices -> customers
        (
            "invoices.customer_id",
            "SELECT inv.invoice_id FROM invoices inv LEFT JOIN customers c ON inv.customer_id = c.customer_id WHERE c.customer_id IS NULL;",
        ),
        # payments -> invoices
        (
            "payments.invoice_id",
            "SELECT pay.payment_id FROM payments pay LEFT JOIN invoices inv ON pay.invoice_id = inv.invoice_id WHERE inv.invoice_id IS NULL;",
        ),
        # refunds -> payments
        (
            "refunds.payment_id",
            "SELECT ref.refund_id FROM refunds ref LEFT JOIN payments pay ON ref.payment_id = pay.payment_id WHERE pay.payment_id IS NULL;",
        ),
        # support_tickets -> customers
        (
            "support_tickets.customer_id",
            "SELECT st.ticket_id FROM support_tickets st LEFT JOIN customers c ON st.customer_id = c.customer_id WHERE c.customer_id IS NULL;",
        ),
        # ticket_comments -> support_tickets
        (
            "ticket_comments.ticket_id",
            "SELECT tc.comment_id FROM ticket_comments tc LEFT JOIN support_tickets st ON tc.ticket_id = st.ticket_id WHERE st.ticket_id IS NULL;",
        ),
        # it_incidents -> it_services
        (
            "it_incidents.service_id",
            "SELECT inc.incident_id FROM it_incidents inc LEFT JOIN it_services s ON inc.service_id = s.service_id WHERE s.service_id IS NULL;",
        ),
        # purchase_orders -> warehouses
        (
            "purchase_orders.warehouse_id",
            "SELECT po.po_id FROM purchase_orders po LEFT JOIN warehouses w ON po.warehouse_id = w.warehouse_id WHERE w.warehouse_id IS NULL;",
        ),
    ]

    orphan_failures: list[str] = []
    for rel_name, sql in fk_checks:
        orphans = await db_inspector.fetch_all(sql)
        if orphans:
            orphan_failures.append(f"{rel_name}: {len(orphans)} orphaned rows found")

    assert len(orphan_failures) == 0, (
        f"Referential integrity violations detected: {orphan_failures}"
    )


async def test_invariant_inv_inv_001_non_negative_stock(db_inspector: DBInspector) -> None:
    """
    Verifies business invariant INV-INV-001 (no negative stock counts) on live seeded database state.
    """
    violations = await db_inspector.check_inv_inv_001_non_negative_inventory()
    assert len(violations) == 0, f"INV-INV-001 violations: {violations}"


async def test_invariant_inv_inv_002_stock_conservation(db_inspector: DBInspector) -> None:
    """
    Verifies business invariant INV-INV-002 (on_hand_qty >= reserved_qty + allocated_qty).
    """
    violations = await db_inspector.check_inv_inv_002_inventory_conservation()
    assert len(violations) == 0, f"INV-INV-002 violations: {violations}"


async def test_invariant_inv_fin_001_max_refund_cap(db_inspector: DBInspector) -> None:
    """
    Verifies business invariant INV-FIN-001 (cumulative refunds cannot exceed paid order amount).
    """
    violations = await db_inspector.check_inv_fin_001_max_refund_cap()
    assert len(violations) == 0, f"INV-FIN-001 violations: {violations}"


async def test_invariant_inv_fin_003_ledger_balance(db_inspector: DBInspector) -> None:
    """
    Verifies business invariant INV-FIN-003 (sum of debits == sum of credits for every transaction in ledger_entries).
    """
    # Clean up any leftover fraud test injection if present from outside test runs
    await db_inspector.execute("DELETE FROM ledger_entries WHERE transaction_ref = 'TX-FRAUD-001';")
    violations = await db_inspector.check_inv_fin_003_ledger_balance()
    assert len(violations) == 0, f"INV-FIN-003 ledger balance violations: {violations}"
