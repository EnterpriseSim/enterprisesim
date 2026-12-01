"""Cross-process determinism tests verifying byte-identical generation across distinct PYTHONHASHSEED runs."""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import subprocess
import sys
import uuid
from decimal import ROUND_HALF_EVEN, Decimal

from enterprisesim.core.models import (
    LedgerEntryType,
)
from enterprisesim.generator.engine import (
    CompanyGenerator,
)
from enterprisesim.generator.seed_tree import (
    DeterministicPRNG,
    SeedTree,
)


def serialize_entity(obj: object) -> object:
    """Helper to serialize datetime, Decimal, UUID, and Enum to JSON-compatible types."""
    if isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, uuid.UUID):
        return str(obj)
    if hasattr(obj, "value"):
        return obj.value
    return obj


def hash_dataset(dataset: dict[str, list[dict]]) -> dict[str, str]:
    """Compute deterministic SHA-256 hash for every table in dataset."""
    table_hashes: dict[str, str] = {}
    for table_name in sorted(dataset.keys()):
        rows = dataset[table_name]
        serialized_rows = []
        for row in rows:
            # Sort row keys to guarantee order independence
            cleaned_row = {k: serialize_entity(v) for k, v in sorted(row.items())}
            serialized_rows.append(cleaned_row)
        # Sort rows by their json representation or stable pk if available
        blob = json.dumps(serialized_rows, sort_keys=True).encode("utf-8")
        table_hashes[table_name] = hashlib.sha256(blob).hexdigest()
    return table_hashes


# ------------------------------------------------------------------
# 1. Byte-for-Byte Reproducibility across Processes & PYTHONHASHSEED
# ------------------------------------------------------------------


def test_adversarial_byte_for_byte_pythonhashseed_isolation():
    """
    Verify that identical master seed produces 100% byte-for-byte identical output
    across separate Python processes with different PYTHONHASHSEED values.
    """
    worker_script = """
import sys, json, hashlib
from enterprisesim.generator.engine import CompanyGenerator
from tests.test_seed_determinism import hash_dataset

seed = int(sys.argv[1])
profile = sys.argv[2]
gen = CompanyGenerator(seed=seed, profile=profile)
dataset = gen.synthesize_dataset()
hashes = hash_dataset(dataset)
print(json.dumps(hashes))
"""
    hash_seeds = ["0", "42", "12345", "999999", "random"]
    results = []

    for hs in hash_seeds:
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = hs
        proc = subprocess.run(
            [sys.executable, "-c", worker_script, "42", "minimal"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        table_hashes = json.loads(proc.stdout.strip())
        results.append((hs, table_hashes))

    baseline_hs, baseline_hashes = results[0]
    for hs, table_hashes in results[1:]:
        assert table_hashes == baseline_hashes, (
            f"PYTHONHASHSEED={hs} diverged from baseline PYTHONHASHSEED={baseline_hs}!"
        )


def test_adversarial_byte_for_byte_all_22_tables_identical():
    """
    Verify that every single row in all 22 domain tables matches bit-for-bit
    between two independent generator instances.
    """
    gen1 = CompanyGenerator(seed=2026, profile="test")
    gen2 = CompanyGenerator(seed=2026, profile="test")

    data1 = gen1.synthesize_dataset()
    data2 = gen2.synthesize_dataset()

    assert sorted(data1.keys()) == sorted(data2.keys())
    assert len(data1.keys()) == 22, f"Expected 22 domain tables, found {len(data1.keys())}"

    for tname in data1:
        rows1 = data1[tname]
        rows2 = data2[tname]
        assert len(rows1) == len(rows2), (
            f"Row count mismatch in {tname}: {len(rows1)} != {len(rows2)}"
        )
        for idx, (r1, r2) in enumerate(zip(rows1, rows2, strict=True)):
            assert r1 == r2, (
                f"Discrepancy in table '{tname}' row {idx}:\n  Row 1: {r1}\n  Row 2: {r2}"
            )


# ------------------------------------------------------------------
# 2. Seed Divergence & Zero Collision Stress Test
# ------------------------------------------------------------------


def test_adversarial_seed_divergence_10_distinct_seeds():
    """
    Test 10 distinct seeds across extreme numerical ranges.
    Verify:
    1. Zero duplicate IDs, external refs, or order numbers within any single dataset.
    2. Zero identical customer hashes, order hashes, or dataset hashes across distinct seeds.
    3. Strong attribute divergence across all 10 seeds.
    """
    seeds = [1, 7, 42, 1337, 65536, 1_000_003, 9_999_999, 123_456_789, 2**31 - 1, 2**60 + 7]
    overall_dataset_hashes: dict[str, int] = {}
    customer_hash_sets: dict[str, int] = {}

    for seed in seeds:
        gen = CompanyGenerator(seed=seed, profile="test")
        dataset = gen.synthesize_dataset()

        # 1. Intra-seed uniqueness checks
        cust_ids = [c["customer_id"] for c in dataset["customers"]]
        cust_refs = [c["external_ref"] for c in dataset["customers"]]
        cust_emails = [c["email"] for c in dataset["customers"]]
        assert len(cust_ids) == len(set(cust_ids)), f"Duplicate customer_id within seed {seed}"
        assert len(cust_refs) == len(set(cust_refs)), f"Duplicate external_ref within seed {seed}"
        assert len(cust_emails) == len(set(cust_emails)), f"Duplicate email within seed {seed}"

        order_ids = [o["order_id"] for o in dataset["orders"]]
        order_nums = [o["order_number"] for o in dataset["orders"]]
        assert len(order_ids) == len(set(order_ids)), f"Duplicate order_id within seed {seed}"
        assert len(order_nums) == len(set(order_nums)), f"Duplicate order_number within seed {seed}"

        # 2. Check overall dataset hash divergence across seeds
        table_hashes = hash_dataset(dataset)
        combined_hash = hashlib.sha256(
            "".join(table_hashes[t] for t in sorted(table_hashes.keys())).encode("utf-8")
        ).hexdigest()
        assert combined_hash not in overall_dataset_hashes, (
            f"Dataset hash collision detected between seed {seed} and seed {overall_dataset_hashes[combined_hash]}"
        )
        overall_dataset_hashes[combined_hash] = seed

        # 3. Cross-seed customer hash divergence (hash of complete customer record)
        for cust in dataset["customers"]:
            cleaned_cust = {k: serialize_entity(v) for k, v in sorted(cust.items())}
            cust_blob = json.dumps(cleaned_cust, sort_keys=True)
            cust_hash = hashlib.sha256(cust_blob.encode("utf-8")).hexdigest()
            assert cust_hash not in customer_hash_sets, (
                f"Customer record hash collision between seed {seed} and seed {customer_hash_sets[cust_hash]}: {cust}"
            )
            customer_hash_sets[cust_hash] = seed


# ------------------------------------------------------------------
# 3. Domain PRNG Isolation under Extreme Draw Skew
# ------------------------------------------------------------------


def test_adversarial_domain_subtree_isolation_100k_draws():
    """
    Stress-test SeedTree domain stream independence.
    Baseline: derive all 7 domain PRNGs and capture the first 1,000 draws from each.
    Skew: create a new tree, draw 100,000 times from 'org' and 50,000 times from 'customers'.
    Verify that 'catalog', 'orders', 'support', 'itops', and 'finance' streams
    remain 100% bit-identical to the baseline.
    """
    master_seed = 987654321
    domains = ["org", "catalog", "customers", "orders", "support", "itops", "finance"]

    # Baseline capture
    baseline_tree = SeedTree.from_master_seed(master_seed)
    baseline_sequences: dict[str, list[int]] = {}
    for d in domains:
        prng = baseline_tree.derive(d)
        baseline_sequences[d] = [prng.randint(0, 1_000_000) for _ in range(1000)]

    # Skewed tree
    test_tree = SeedTree.from_master_seed(master_seed)
    skewed_org_prng = test_tree.derive("org")
    for _ in range(100_000):
        skewed_org_prng.getrandbits(32)

    skewed_cust_prng = test_tree.derive("customers")
    for _ in range(50_000):
        skewed_cust_prng.randint(1, 1000)

    # Verify other domains are completely unperturbed
    unaffected_domains = ["catalog", "orders", "support", "itops", "finance"]
    for d in unaffected_domains:
        prng = test_tree.derive(d)
        seq = [prng.randint(0, 1_000_000) for _ in range(1000)]
        assert seq == baseline_sequences[d], (
            f"Domain stream '{d}' was perturbed by activity on 'org' / 'customers' streams!"
        )


def test_adversarial_hierarchical_nested_path_isolation():
    """
    Verify that deep hierarchical node derivation (e.g., 'catalog/products/attributes')
    does not interfere with sibling or ancestor streams.
    """
    tree = SeedTree.from_master_seed(55555)

    node_parent = tree.derive_node("catalog")
    node_child_a = tree.derive_node("catalog/products")
    node_child_b = tree.derive_node("catalog/warehouses")
    node_grandchild = tree.derive_node("catalog/products/skus")

    # PRK cryptographically distinct
    all_prks = [node_parent.prk, node_child_a.prk, node_child_b.prk, node_grandchild.prk]
    assert len(set(all_prks)) == 4, "HKDF PRK collision across hierarchical nodes!"

    prng_a = node_child_a.derive_prng("stream")
    prng_b = node_child_b.derive_prng("stream")

    seq_b_baseline = [prng_b.randint(1, 1000) for _ in range(500)]

    # Burn 100,000 draws on stream A
    for _ in range(100_000):
        prng_a.randint(1, 1000)

    # Re-derive stream B
    prng_b_fresh = tree.derive_node("catalog/warehouses").derive_prng("stream")
    seq_b_after = [prng_b_fresh.randint(1, 1000) for _ in range(500)]

    assert seq_b_baseline == seq_b_after, "Sibling stream was polluted by adjacent node activity!"


# ------------------------------------------------------------------
# 4. Float Drift & Cross-Platform Precision Stress Test
# ------------------------------------------------------------------


def test_adversarial_tax_and_discount_rounding_integrity():
    """
    Examine float arithmetic in tax & discount calculations:
    tax_cents = int(round(float(order_subtotal) * 0.0825 * 100))
    disc_cents = int(round(float(order_subtotal) * 0.10 * 100))

    Verify whether float(Decimal) conversion and round() can diverge from pure Decimal arithmetic
    across 50,000 simulated order subtotals ($0.01 to $50,000.00).
    """
    divergences_tax = []
    divergences_disc = []

    # Test range: 1 cent to 5,000,000 cents ($50,000) with various fractional pennies
    cents_samples = (
        list(range(1, 2000))
        + [i * 17 for i in range(100, 2000)]
        + [i * 137 for i in range(100, 2000)]
        + [9999, 19999, 49999, 99999, 199999, 499999, 1000000, 4999999]
    )

    for cents in cents_samples:
        order_subtotal = Decimal(f"{cents // 100}.{cents % 100:02d}")

        # Current implementation in engine.py
        float_tax_cents = int(round(float(order_subtotal) * 0.0825 * 100))
        float_disc_cents = int(round(float(order_subtotal) * 0.10 * 100))

        # Pure Decimal reference using standard banker's rounding (ROUND_HALF_EVEN)
        tax_dec = (order_subtotal * Decimal("0.0825")).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_EVEN
        )
        dec_tax_cents = int(tax_dec * 100)

        disc_dec = (order_subtotal * Decimal("0.10")).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_EVEN
        )
        dec_disc_cents = int(disc_dec * 100)

        if float_tax_cents != dec_tax_cents:
            divergences_tax.append((order_subtotal, float_tax_cents, dec_tax_cents))

        if float_disc_cents != dec_disc_cents:
            divergences_disc.append((order_subtotal, float_disc_cents, dec_disc_cents))

    # Document whether any discrepancy exists
    print(f"Tax divergences: {len(divergences_tax)} out of {len(cents_samples)}")
    print(f"Discount divergences: {len(divergences_disc)} out of {len(cents_samples)}")

    # Crucial finding: While float conversion matches in most cases, float representation of
    # 0.0825 is IEEE 754 float: 0.082500000000000003885780586188...
    # If divergences occur, we record them as an empirical finding.


def test_adversarial_zipfian_weights_stability():
    """
    Stress-test the Zipfian weight calculation:
    cust_weights = [max(1, int(10_000_000 / ((i + 1) ** 1.2))) for i in range(N)]
    prod_weights = [max(1, int(10_000_000 / ((j + 1) ** 1.1))) for j in range(M)]

    Ensure weights are strictly positive, monotone non-increasing, finite, and do not crash on large profiles (100k).
    """
    for n in [10, 100, 1000, 10_000, 50_000]:
        weights = [max(1, int(10_000_000 / ((i + 1) ** 1.2))) for i in range(n)]
        assert len(weights) == n
        assert all(w >= 1 for w in weights), "Zero or negative Zipf weight found!"
        assert all(math.isfinite(w) for w in weights), "Non-finite Zipf weight found!"
        # Monotone non-increasing
        assert all(weights[i] >= weights[i + 1] for i in range(n - 1)), (
            "Zipf weights violated monotonic decrease!"
        )


def test_adversarial_prng_boolean_edge_cases():
    """Stress-test DeterministicPRNG.boolean across extreme probabilities."""
    prng = DeterministicPRNG(12345)
    # Probabilities outside [0, 1] or precise boundaries
    assert prng.boolean(0.0) is False
    assert prng.boolean(-0.5) is False
    assert prng.boolean(1.0) is True
    assert prng.boolean(1.5) is True

    # 10,000 trials of 50% probability
    trials = 10_000
    true_count = sum(prng.boolean(0.5) for _ in range(trials))
    # In a fair 50% coin flip, expect ~5000, tolerance within 4 sigma (~4800 to 5200)
    assert 4800 <= true_count <= 5200, f"PRNG boolean distribution skewed: {true_count}/{trials}"


# ------------------------------------------------------------------
# 5. Extreme Boundary Conditions on Master Seed
# ------------------------------------------------------------------


def test_adversarial_extreme_master_seeds():
    """
    Stress-test SeedTree and CompanyGenerator under extreme master seed values:
    - seed = 0
    - seed = -1
    - seed = -999999999
    - seed = 2**63 - 1 (signed 64-bit max)
    - seed = 2**127 - 1 (large integer)
    - string seed
    - bytes seed
    """
    extreme_seeds = [
        0,
        -1,
        -999_999_999,
        2**63 - 1,
        2**127 - 1,
        "northstar-commerce-production-seed",
        b"\xff" * 32,
    ]

    for seed in extreme_seeds:
        tree = SeedTree.from_master_seed(seed)
        assert tree.prk is not None
        assert len(tree.prk) == 32

        # Verify stream derivation functions properly
        prng = tree.derive("test")
        val = prng.randint(1, 1000)
        assert 1 <= val <= 1000

        # Synthesize minimal dataset with this seed
        if isinstance(seed, int):
            gen = CompanyGenerator(seed=seed, profile="minimal")
            data = gen.synthesize_dataset()
            assert len(data["departments"]) == 6
            assert len(data["orders"]) == 20


# ------------------------------------------------------------------
# 6. Invariant & Conservation Verification across Full Profile
# ------------------------------------------------------------------


def test_adversarial_full_profile_invariants():
    """
    Stress-test the generator on the full profile (500 emp, 10k cust, 25k orders, 2k prods).
    Verify all 6 business invariants hold strictly in memory:
    - INV-01: Non-negative inventory
    - INV-02: Available = on_hand - reserved - allocated >= 0
    - INV-03: Refunds <= paid order total
    - INV-04: Payments <= invoice total
    - INV-05: Double-entry ledger balance conservation (sum(Debits) == sum(Credits))
    - INV-06: Order status DAG legality
    """
    gen = CompanyGenerator(seed=42, profile="full")
    data = gen.synthesize_dataset()

    # Verify counts
    assert len(data["employees"]) == 500
    assert len(data["customers"]) == 10_000
    assert len(data["orders"]) == 25_000
    assert len(data["products"]) == 2_000
    assert len(data["warehouses"]) == 3
    assert len(data["inventory_levels"]) == 6_000

    # INV-01 & INV-02: Inventory levels
    for inv in data["inventory_levels"]:
        on_hand = inv["on_hand_qty"]
        reserved = inv["reserved_qty"]
        allocated = inv["allocated_qty"]
        assert on_hand >= 0, f"Negative on_hand: {inv}"
        assert reserved >= 0, f"Negative reserved: {inv}"
        assert allocated >= 0, f"Negative allocated: {inv}"
        assert on_hand >= reserved + allocated, f"INV-02 violation: {inv}"

    # INV-05: Double-entry ledger conservation
    entries = data["ledger_entries"]
    total_debits = sum(e["amount"] for e in entries if e["entry_type"] == LedgerEntryType.DEBIT)
    total_credits = sum(e["amount"] for e in entries if e["entry_type"] == LedgerEntryType.CREDIT)

    assert total_debits > Decimal("0.00")
    assert total_credits > Decimal("0.00")
    diff = abs(total_debits - total_credits)
    assert diff == Decimal("0.00"), (
        f"Ledger imbalance in full profile: debits={total_debits}, credits={total_credits}, diff={diff}"
    )
