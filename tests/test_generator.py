"""
EnterpriseSim Deterministic Company Generator Test Suite.

Verifies:
1. RFC 5869 HKDF standard compliance against official test vectors (Test Cases 1 & 2)
2. DeterministicPRNG cross-platform integer arithmetic, currency, and UUID generation
3. SeedTree domain stream isolation and path-chaining semantics
4. Byte-for-byte reproducibility across runs with identical seeds
5. Seed divergence with different seeds
6. Volume scaling profiles (minimal, test, full)
7. Double-entry ledger balance conservation (INV-05: sum(debit) == sum(credit))
8. End-to-end PostgreSQL generation, circular FK resolution, and stored computed column integrity
9. Referential integrity audit (31 foreign key checks) and 6 business invariant checks via CompanyValidator
10. Sequence synchronization (setval) for serial primary keys
11. CompanyValidator failure detection on injected integrity/invariant violations
"""

from __future__ import annotations

import uuid
from decimal import Decimal

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from enterprisesim.core.database import get_session_factory, init_db
from enterprisesim.core.models import (
    Customer,
    CustomerStatus,
    CustomerTier,
    LedgerEntry,
    LedgerEntryType,
)
from enterprisesim.generator.engine import CompanyGenerator
from enterprisesim.generator.profiles import get_profile
from enterprisesim.generator.seed_tree import (
    DeterministicPRNG,
    SeedTree,
    hkdf_expand,
    hkdf_extract,
)
from enterprisesim.generator.validator import CompanyValidator, ValidationError

# ------------------------------------------------------------------
# 1. RFC 5869 Official Test Vector Compliance
# ------------------------------------------------------------------


def test_rfc5869_test_case_1():
    """Verify RFC 5869 Test Case 1 (SHA-256, L=42 octets)."""
    ikm = bytes.fromhex("0b" * 22)
    salt = bytes.fromhex("000102030405060708090a0b0c")
    info = bytes.fromhex("f0f1f2f3f4f5f6f7f8f9")
    length = 42

    prk = hkdf_extract(salt, ikm)
    expected_prk = "077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5"
    assert prk.hex() == expected_prk

    okm = hkdf_expand(prk, info, length)
    expected_okm = (
        "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"
    )
    assert okm.hex() == expected_okm


def test_rfc5869_test_case_2():
    """Verify RFC 5869 Test Case 2 (SHA-256 with longer inputs, L=82 octets)."""
    ikm = bytes(range(80))
    salt = bytes(range(96, 176))
    info = bytes(range(176, 256))
    length = 82

    prk = hkdf_extract(salt, ikm)
    expected_prk = "06a6b88c5853361a06104c9ceb35b45cef760014904671014a193f40c15fc244"
    assert prk.hex() == expected_prk

    okm = hkdf_expand(prk, info, length)
    expected_okm = (
        "b11e398dc80327a1c8e7f78c596a49344f012eda2d4efad8a050cc4c19afa97c"
        "59045a99cac7827271cb41c65e590e09da3275600c2f09b8367793a9aca3db71"
        "cc30c58179ec3e87c14c01d5c1f3434f1d87"
    )
    assert okm.hex() == expected_okm


def test_rfc5869_empty_salt_and_boundary_checks():
    """Verify HKDF handles empty salt and rejects expansion lengths > 255 * hash_len."""
    ikm = b"enterprise-simulation-ikm"
    prk_none = hkdf_extract(None, ikm)
    prk_empty = hkdf_extract(b"", ikm)
    assert prk_none == prk_empty
    assert len(prk_none) == 32

    # Expansion exceeds 255 * 32 = 8160 octets
    with pytest.raises(ValueError, match="Cannot expand to"):
        hkdf_expand(prk_none, b"context", 8161)


# ------------------------------------------------------------------
# 2. DeterministicPRNG Precision & Integer Arithmetic
# ------------------------------------------------------------------


def test_prng_integer_basis_points_boolean():
    """Verify boolean evaluation using integer basis points without float drift."""
    rng = DeterministicPRNG(42)
    # Edge boundaries
    assert rng.boolean(0.0) is False
    assert rng.boolean(1.0) is True

    # Determinism across runs
    rng1 = DeterministicPRNG(12345)
    rng2 = DeterministicPRNG(12345)
    seq1 = [rng1.boolean(0.35) for _ in range(100)]
    seq2 = [rng2.boolean(0.35) for _ in range(100)]
    assert seq1 == seq2


def test_prng_decimal_currency_exactness():
    """Verify decimal_currency generates exact Decimals from integer cents."""
    rng = DeterministicPRNG(99)
    for _ in range(50):
        val = rng.decimal_currency(min_cents=500, max_cents=9999, step_cents=5)
        assert isinstance(val, Decimal)
        assert Decimal("5.00") <= val <= Decimal("99.99")
        # Ensure exact two decimal places
        cents = int(val * 100)
        assert cents % 5 == 0


def test_prng_weighted_choice_pure_integer():
    """Verify weighted choice executes pure integer bisect selection."""
    rng = DeterministicPRNG(777)
    population = ["A", "B", "C"]
    weights = [70, 20, 10]
    samples = [rng.weighted_choice(population, weights) for _ in range(1000)]
    counts = {x: samples.count(x) for x in population}
    assert counts["A"] > counts["B"] > counts["C"]

    # Identical seed produces identical sequence
    rng_copy = DeterministicPRNG(777)
    samples_copy = [rng_copy.weighted_choice(population, weights) for _ in range(1000)]
    assert samples == samples_copy


def test_prng_deterministic_uuids():
    """Verify RFC 4122 compliance of deterministic UUIDv4 and UUIDv5."""
    rng = DeterministicPRNG(101)
    u4 = rng.deterministic_uuid4()
    assert u4.version == 4
    assert u4.variant == uuid.RFC_4122

    # Deterministic UUIDv5 does not advance stream
    state_before = rng.getstate()
    u5_a = rng.deterministic_uuid5("customer:42")
    u5_b = rng.deterministic_uuid5("customer:42")
    state_after = rng.getstate()
    assert u5_a == u5_b
    assert u5_a.version == 5
    assert state_before == state_after


# ------------------------------------------------------------------
# 3. SeedTree Domain Isolation & Path Chaining
# ------------------------------------------------------------------


def test_seed_tree_path_chaining():
    """Verify hierarchical path chaining: derive_node('a/b') == derive_node('a').derive_node('b')."""
    tree = SeedTree.from_master_seed(42)
    node_chained = tree.derive_node("org/employees")
    node_stepped = tree.derive_node("org").derive_node("employees")
    assert node_chained.prk == node_stepped.prk
    assert node_chained.path == "root/org/employees"


def test_seed_tree_domain_stream_isolation():
    """Verify advancing one domain stream does not affect another domain stream."""
    tree = SeedTree.from_master_seed(100)

    org_prng = tree.derive("org")
    catalog_prng_1 = tree.derive("catalog")
    cat_seq_1 = [catalog_prng_1.randint(1, 1000) for _ in range(100)]

    # Advance org PRNG 10,000 times
    for _ in range(10000):
        org_prng.randint(1, 100000)

    # Re-derive catalog PRNG from tree
    catalog_prng_2 = tree.derive("catalog")
    cat_seq_2 = [catalog_prng_2.randint(1, 1000) for _ in range(100)]

    assert cat_seq_1 == cat_seq_2


# ------------------------------------------------------------------
# 4. Reproducibility & Divergence
# ------------------------------------------------------------------


def test_generator_byte_for_byte_reproducibility():
    """Verify two generator instances with identical seeds produce byte-for-byte identical datasets."""
    gen1 = CompanyGenerator(seed=42, profile="minimal")
    gen2 = CompanyGenerator(seed=42, profile="minimal")

    data1 = gen1.synthesize_dataset()
    data2 = gen2.synthesize_dataset()

    assert set(data1.keys()) == set(data2.keys())
    for tname in data1:
        assert data1[tname] == data2[tname], f"Mismatch in table {tname}"


def test_generator_seed_divergence():
    """Verify different seeds produce divergent entity names, emails, and amounts."""
    gen1 = CompanyGenerator(seed=42, profile="minimal")
    gen2 = CompanyGenerator(seed=999, profile="minimal")

    data1 = gen1.synthesize_dataset()
    data2 = gen2.synthesize_dataset()

    # Different customer emails and names
    assert data1["customers"][0]["email"] != data2["customers"][0]["email"]
    assert data1["customers"][0]["first_name"] != data2["customers"][0]["first_name"]
    # Different order numbers or totals
    assert data1["orders"][0]["total_amount"] != data2["orders"][0]["total_amount"]


# ------------------------------------------------------------------
# 5. Volume Scaling Profiles
# ------------------------------------------------------------------


@pytest.mark.parametrize("profile_name", ["minimal", "test", "full"])
def test_volume_scaling_profiles(profile_name: str):
    """Verify all volume targets in ProfileConfig match the synthesized entity counts."""
    gen = CompanyGenerator(seed=42, profile=profile_name)
    p = get_profile(profile_name)
    data = gen.synthesize_dataset()

    assert len(data["departments"]) == 6
    assert len(data["employees"]) == p.num_employees
    assert len(data["warehouses"]) == p.num_warehouses
    assert len(data["products"]) == p.num_products
    assert len(data["inventory_levels"]) == p.num_products * p.num_warehouses
    assert len(data["purchase_orders"]) == p.num_purchase_orders
    assert len(data["it_services"]) == p.num_it_services
    assert len(data["engineering_tasks"]) == p.num_tasks
    assert len(data["it_incidents"]) == p.num_incidents
    assert len(data["customers"]) == p.num_customers
    assert len(data["subscriptions"]) == p.num_subscriptions
    assert len(data["orders"]) == p.num_orders
    assert len(data["invoices"]) == p.num_invoices
    assert len(data["support_tickets"]) == p.num_tickets
    assert len(data["ledger_accounts"]) == 11


def test_invalid_profile_raises_error():
    """Verify unknown profile names raise ValueError."""
    with pytest.raises(ValueError, match="Unknown profile"):
        get_profile("hyper-scale")


# ------------------------------------------------------------------
# 6. Double-Entry Ledger Conservation (INV-05)
# ------------------------------------------------------------------


@pytest.mark.parametrize("profile_name", ["minimal", "test", "full"])
def test_double_entry_ledger_balance(profile_name: str):
    """Verify sum(Debits) == sum(Credits) with zero discrepancy across all profiles."""
    gen = CompanyGenerator(seed=42, profile=profile_name)
    data = gen.synthesize_dataset()

    entries = data["ledger_entries"]
    debits = sum(r["amount"] for r in entries if r["entry_type"] == LedgerEntryType.DEBIT)
    credits = sum(r["amount"] for r in entries if r["entry_type"] == LedgerEntryType.CREDIT)

    assert debits > Decimal("0.00")
    assert credits > Decimal("0.00")
    diff = abs(debits - credits)
    assert diff == Decimal("0.00"), (
        f"Ledger imbalance: debits={debits}, credits={credits}, diff={diff}"
    )


# ------------------------------------------------------------------
# 7. End-to-End PostgreSQL Insertion & Referential Integrity Validation
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_populate_database_minimal_profile(async_engine: AsyncEngine):
    """Verify minimal profile populates PostgreSQL cleanly and satisfies all 49 validation checks."""
    await init_db(drop_existing=True, engine=async_engine)

    session_factory = get_session_factory(async_engine)
    async with session_factory() as session, session.begin():
        gen = CompanyGenerator(seed=42, profile="minimal")
        counts = await gen.generate_all(session)

    assert counts["departments"] == 6
    assert counts["employees"] == 6
    assert counts["customers"] == 10
    assert counts["orders"] == 20
    assert counts["products"] == 10
    assert counts["warehouses"] == 2
    assert counts["invoices"] == 5
    assert counts["support_tickets"] == 3

    # Post-generation validation
    async with session_factory() as val_session:
        validator = CompanyValidator(val_session)
        report = await validator.validate_all(profile="minimal", raise_on_failure=True)
        assert report.passed is True
        assert len(report.errors) == 0
        assert len(report.checks) == 49  # 31 FK + 6 Invariants + 12 Volume checks


@pytest.mark.asyncio
async def test_populate_database_test_profile(async_engine: AsyncEngine):
    """Verify test profile populates PostgreSQL cleanly and satisfies all 49 validation checks."""
    await init_db(drop_existing=True, engine=async_engine)

    session_factory = get_session_factory(async_engine)
    async with session_factory() as session, session.begin():
        gen = CompanyGenerator(seed=42, profile="test")
        counts = await gen.generate_all(session)

    assert counts["employees"] == 50
    assert counts["customers"] == 100
    assert counts["orders"] == 250
    assert counts["products"] == 50
    assert counts["invoices"] == 50

    async with session_factory() as val_session:
        validator = CompanyValidator(val_session)
        report = await validator.validate_all(profile="test", raise_on_failure=True)
        assert report.passed is True
        assert len(report.errors) == 0


@pytest.mark.asyncio
async def test_sequence_synchronization_post_generation(async_engine: AsyncEngine):
    """Verify setval synchronizes PostgreSQL serial sequences allowing subsequent runtime inserts."""
    await init_db(drop_existing=True, engine=async_engine)

    session_factory = get_session_factory(async_engine)
    async with session_factory() as session, session.begin():
        gen = CompanyGenerator(seed=42, profile="minimal")
        counts = await gen.generate_all(session)

    # Insert new customer without specifying customer_id
    async with session_factory() as session, session.begin():
        new_cust = Customer(
            external_ref="CUST-POSTGEN-001",
            first_name="Alice",
            last_name="Postgres",
            email="alice.postgres@syntheticmail.internal",
            tier=CustomerTier.STANDARD,
            status=CustomerStatus.ACTIVE,
        )
        session.add(new_cust)
        await session.flush()
        # Verify sequence counter was set to max(id) so new id is max(id) + 1
        assert new_cust.customer_id == counts["customers"] + 1


# ------------------------------------------------------------------
# 8. CompanyValidator Failure Detection Verification (Anti-Cheat / Robustness)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_validator_detects_foreign_key_orphan(async_engine: AsyncEngine):
    """Verify CompanyValidator detects an orphaned foreign key record and raises ValidationError."""
    await init_db(drop_existing=True, engine=async_engine)

    session_factory = get_session_factory(async_engine)
    async with session_factory() as session, session.begin():
        gen = CompanyGenerator(seed=42, profile="minimal")
        await gen.generate_all(session)

    # Manually inject an orphan record bypassing foreign key constraints or pointing to non-existent parent
    async with session_factory() as session, session.begin():
        # Insert a customer address pointing to non-existent customer_id 999999
        await session.execute(text("SET CONSTRAINTS ALL DEFERRED;"))
        # Or disable trigger to inject orphan for validation audit test
        await session.execute(text("ALTER TABLE customer_addresses DISABLE TRIGGER ALL;"))
        await session.execute(
            text("""
            INSERT INTO customer_addresses (customer_id, type, street1, city, state, postal_code, country, is_default)
            VALUES (999999, 'SHIPPING', '999 Ghost St', 'Nowhere', 'ZZ', '00000', 'US', false);
        """)
        )
        await session.execute(text("ALTER TABLE customer_addresses ENABLE TRIGGER ALL;"))

    async with session_factory() as val_session:
        validator = CompanyValidator(val_session)
        with pytest.raises(ValidationError, match="Foreign key violation"):
            await validator.validate_all(profile="minimal", raise_on_failure=True)


@pytest.mark.asyncio
async def test_validator_detects_ledger_imbalance(async_engine: AsyncEngine):
    """Verify CompanyValidator detects double-entry ledger imbalance (INV-05 violation)."""
    await init_db(drop_existing=True, engine=async_engine)

    session_factory = get_session_factory(async_engine)
    async with session_factory() as session, session.begin():
        gen = CompanyGenerator(seed=42, profile="minimal")
        await gen.generate_all(session)

    # Invalidate ledger by inserting an unmatched debit entry
    async with session_factory() as session, session.begin():
        bad_entry = LedgerEntry(
            transaction_ref="TX-FRAUD-001",
            account_id="1010-CASH",
            entry_type=LedgerEntryType.DEBIT,
            amount=Decimal("9999.99"),
            description="Unbalanced debit injection",
        )
        session.add(bad_entry)

    async with session_factory() as val_session:
        validator = CompanyValidator(val_session)
        with pytest.raises(ValidationError, match="INV-05 violation"):
            await validator.validate_all(profile="minimal", raise_on_failure=True)
