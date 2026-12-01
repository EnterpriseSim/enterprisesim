"""
EnterpriseSim Company Validator.

Performs comprehensive referential integrity checks (31 foreign key relationships)
and business invariant verifications (INV-01 through INV-06) on the generated Northstar Commerce database.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from decimal import Decimal

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from enterprisesim.generator.profiles import ProfileConfig, get_profile


class ValidationError(Exception):
    """Raised when referential integrity or invariant validation fails."""

    def __init__(self, message: str, errors: list[str] | None = None):
        super().__init__(message)
        self.errors = errors or []


@dataclass
class CheckDetail:
    """Detailed result of an individual integrity or invariant check."""

    check_name: str
    category: str  # "FOREIGN_KEY", "INVARIANT", "VOLUME"
    passed: bool
    details: str


@dataclass
class ValidationReport:
    """Comprehensive validation report summarizing all checks and table counts."""

    profile: str
    passed: bool
    table_counts: dict[str, int]
    checks: list[CheckDetail] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    duration_ms: float = 0.0


# 31 Foreign Key relationships across Northstar Commerce domain models
FOREIGN_KEY_CHECKS: list[tuple[str, str, str, str, str]] = [
    # (check_name, child_table, fk_col, parent_table, pk_col)
    ("fk_departments_head_id", "departments", "head_of_department_id", "employees", "employee_id"),
    ("fk_employees_department_id", "employees", "department_id", "departments", "department_id"),
    ("fk_employees_manager_id", "employees", "manager_id", "employees", "employee_id"),
    (
        "fk_engineering_tasks_service_id",
        "engineering_tasks",
        "service_id",
        "it_services",
        "service_id",
    ),
    (
        "fk_engineering_tasks_assignee_id",
        "engineering_tasks",
        "assignee_id",
        "employees",
        "employee_id",
    ),
    (
        "fk_customer_addresses_customer_id",
        "customer_addresses",
        "customer_id",
        "customers",
        "customer_id",
    ),
    ("fk_subscriptions_customer_id", "subscriptions", "customer_id", "customers", "customer_id"),
    ("fk_orders_customer_id", "orders", "customer_id", "customers", "customer_id"),
    (
        "fk_orders_shipping_address_id",
        "orders",
        "shipping_address_id",
        "customer_addresses",
        "address_id",
    ),
    ("fk_order_items_order_id", "order_items", "order_id", "orders", "order_id"),
    ("fk_order_items_product_id", "order_items", "product_id", "products", "product_id"),
    ("fk_inventory_levels_product_id", "inventory_levels", "product_id", "products", "product_id"),
    (
        "fk_inventory_levels_warehouse_id",
        "inventory_levels",
        "warehouse_id",
        "warehouses",
        "warehouse_id",
    ),
    ("fk_fulfillment_orders_order_id", "fulfillment_orders", "order_id", "orders", "order_id"),
    (
        "fk_fulfillment_orders_warehouse_id",
        "fulfillment_orders",
        "warehouse_id",
        "warehouses",
        "warehouse_id",
    ),
    ("fk_purchase_orders_product_id", "purchase_orders", "product_id", "products", "product_id"),
    (
        "fk_purchase_orders_warehouse_id",
        "purchase_orders",
        "warehouse_id",
        "warehouses",
        "warehouse_id",
    ),
    ("fk_invoices_order_id", "invoices", "order_id", "orders", "order_id"),
    ("fk_invoices_customer_id", "invoices", "customer_id", "customers", "customer_id"),
    ("fk_payments_invoice_id", "payments", "invoice_id", "invoices", "invoice_id"),
    ("fk_payments_customer_id", "payments", "customer_id", "customers", "customer_id"),
    ("fk_refunds_payment_id", "refunds", "payment_id", "payments", "payment_id"),
    ("fk_refunds_order_id", "refunds", "order_id", "orders", "order_id"),
    ("fk_refunds_approved_by", "refunds", "approved_by", "employees", "employee_id"),
    (
        "fk_ledger_entries_account_id",
        "ledger_entries",
        "account_id",
        "ledger_accounts",
        "account_id",
    ),
    (
        "fk_support_tickets_customer_id",
        "support_tickets",
        "customer_id",
        "customers",
        "customer_id",
    ),
    ("fk_support_tickets_order_id", "support_tickets", "order_id", "orders", "order_id"),
    (
        "fk_support_tickets_assignee_id",
        "support_tickets",
        "assignee_id",
        "employees",
        "employee_id",
    ),
    (
        "fk_ticket_comments_ticket_id",
        "ticket_comments",
        "ticket_id",
        "support_tickets",
        "ticket_id",
    ),
    ("fk_it_incidents_service_id", "it_incidents", "service_id", "it_services", "service_id"),
    ("fk_it_incidents_commander_id", "it_incidents", "commander_id", "employees", "employee_id"),
]

ALL_DOMAIN_TABLES: list[str] = [
    "departments",
    "employees",
    "engineering_tasks",
    "customers",
    "customer_addresses",
    "subscriptions",
    "orders",
    "order_items",
    "warehouses",
    "products",
    "inventory_levels",
    "fulfillment_orders",
    "purchase_orders",
    "invoices",
    "payments",
    "refunds",
    "ledger_accounts",
    "ledger_entries",
    "support_tickets",
    "ticket_comments",
    "it_services",
    "it_incidents",
]


class CompanyValidator:
    """Validates relational integrity, constraints, and business invariants in PostgreSQL."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_table_counts(self) -> dict[str, int]:
        """Query row count for all 22 Northstar Commerce domain tables."""
        counts: dict[str, int] = {}
        for table in ALL_DOMAIN_TABLES:
            res = await self.session.execute(text(f"SELECT count(*) FROM {table}"))
            counts[table] = int(res.scalar_one())
        return counts

    async def validate_all(
        self,
        profile: str | ProfileConfig | None = None,
        raise_on_failure: bool = True,
    ) -> ValidationReport:
        """
        Execute full validation suite:
        1. 31 foreign key orphan checks
        2. 6 business invariant checks (INV-01 through INV-06)
        3. Volume checks (if profile is specified)
        """
        start_time = time.perf_counter()
        checks: list[CheckDetail] = []
        errors: list[str] = []

        table_counts = await self.get_table_counts()

        # --------------------------------------------------------------------
        # 1. Foreign Key Orphan Checks (31 checks)
        # --------------------------------------------------------------------
        for check_name, child, fk_col, parent, pk_col in FOREIGN_KEY_CHECKS:
            query = text(f"""
                SELECT count(*)
                FROM {child} c
                LEFT JOIN {parent} p ON c.{fk_col} = p.{pk_col}
                WHERE c.{fk_col} IS NOT NULL AND p.{pk_col} IS NULL
            """)
            res = await self.session.execute(query)
            orphan_count = int(res.scalar_one())
            passed = orphan_count == 0
            detail = f"{child}.{fk_col} -> {parent}.{pk_col}: {orphan_count} orphans"
            checks.append(
                CheckDetail(
                    check_name=check_name,
                    category="FOREIGN_KEY",
                    passed=passed,
                    details=detail,
                )
            )
            if not passed:
                errors.append(f"Foreign key violation [{check_name}]: {detail}")

        # --------------------------------------------------------------------
        # 2. Invariant Checks (INV-01 to INV-06)
        # --------------------------------------------------------------------
        # INV-01: Non-negative inventory
        res = await self.session.execute(
            text("""
            SELECT count(*) FROM inventory_levels
            WHERE on_hand_qty < 0 OR reserved_qty < 0 OR allocated_qty < 0
        """)
        )
        inv1_count = int(res.scalar_one())
        inv1_passed = inv1_count == 0
        checks.append(
            CheckDetail(
                check_name="INV-01: Non-Negative Inventory",
                category="INVARIANT",
                passed=inv1_passed,
                details=f"Violations: {inv1_count}",
            )
        )
        if not inv1_passed:
            errors.append(f"INV-01 violation: {inv1_count} negative inventory records found")

        # INV-02: Inventory conservation & computed column integrity
        res_cons = await self.session.execute(
            text("""
            SELECT count(*) FROM inventory_levels
            WHERE on_hand_qty < (reserved_qty + allocated_qty)
        """)
        )
        cons_count = int(res_cons.scalar_one())

        res_avail = await self.session.execute(
            text("""
            SELECT count(*) FROM inventory_levels
            WHERE available_qty != (on_hand_qty - reserved_qty - allocated_qty)
        """)
        )
        avail_count = int(res_avail.scalar_one())

        inv2_passed = cons_count == 0 and avail_count == 0
        checks.append(
            CheckDetail(
                check_name="INV-02: Inventory Conservation & Computed Column",
                category="INVARIANT",
                passed=inv2_passed,
                details=f"Conservation violations: {cons_count}, Computed column mismatches: {avail_count}",
            )
        )
        if not inv2_passed:
            errors.append(
                f"INV-02 violation: {cons_count} conservation errors, {avail_count} computed column errors"
            )

        # INV-03: Max refund cap
        res_ref_pay = await self.session.execute(
            text("""
            SELECT count(*) FROM refunds r
            JOIN payments p ON r.payment_id = p.payment_id
            WHERE r.amount > p.amount
        """)
        )
        ref_pay_violations = int(res_ref_pay.scalar_one())

        res_ref_ord = await self.session.execute(
            text("""
            SELECT count(*) FROM (
                SELECT order_id, sum(amount) as total_refunded
                FROM refunds GROUP BY order_id
            ) r
            JOIN orders o ON r.order_id = o.order_id
            WHERE r.total_refunded > o.total_amount
        """)
        )
        ref_ord_violations = int(res_ref_ord.scalar_one())

        inv3_passed = ref_pay_violations == 0 and ref_ord_violations == 0
        checks.append(
            CheckDetail(
                check_name="INV-03: Max Refund Cap",
                category="INVARIANT",
                passed=inv3_passed,
                details=f"Refund > Payment: {ref_pay_violations}, Total Refunds > Order: {ref_ord_violations}",
            )
        )
        if not inv3_passed:
            errors.append(
                f"INV-03 violation: {ref_pay_violations} refunds exceeded payment, {ref_ord_violations} exceeded order total"
            )

        # INV-04: Non-negative financial amounts
        q_nonneg = """
            SELECT
                (SELECT count(*) FROM payments WHERE amount <= 0) as invalid_payments,
                (SELECT count(*) FROM refunds WHERE amount <= 0) as invalid_refunds,
                (SELECT count(*) FROM orders WHERE total_subtotal < 0 OR total_tax < 0 OR total_amount < 0) as invalid_orders,
                (SELECT count(*) FROM order_items WHERE quantity <= 0 OR unit_price < 0 OR line_total < 0) as invalid_items
        """
        row = (await self.session.execute(text(q_nonneg))).mappings().one()
        total_nonneg_errs = (
            row["invalid_payments"]
            + row["invalid_refunds"]
            + row["invalid_orders"]
            + row["invalid_items"]
        )
        inv4_passed = total_nonneg_errs == 0
        checks.append(
            CheckDetail(
                check_name="INV-04: Non-Negative Financial Amounts",
                category="INVARIANT",
                passed=inv4_passed,
                details=(
                    f"Payments<=0: {row['invalid_payments']}, "
                    f"Refunds<=0: {row['invalid_refunds']}, "
                    f"Orders<0: {row['invalid_orders']}, "
                    f"Items<=0: {row['invalid_items']}"
                ),
            )
        )
        if not inv4_passed:
            errors.append(
                f"INV-04 violation: {total_nonneg_errs} non-positive financial amounts found"
            )

        # INV-05: Double-Entry Ledger Balance Conservation
        q_ledger = """
            SELECT
                COALESCE(sum(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE 0 END), 0) as total_debits,
                COALESCE(sum(CASE WHEN entry_type = 'CREDIT' THEN amount ELSE 0 END), 0) as total_credits
            FROM ledger_entries
        """
        lrow = (await self.session.execute(text(q_ledger))).mappings().one()
        total_debits = Decimal(str(lrow["total_debits"]))
        total_credits = Decimal(str(lrow["total_credits"]))
        ledger_diff = abs(total_debits - total_credits)
        inv5_passed = ledger_diff < Decimal("0.001")
        checks.append(
            CheckDetail(
                check_name="INV-05: Double-Entry Ledger Conservation",
                category="INVARIANT",
                passed=inv5_passed,
                details=f"Debits: {total_debits}, Credits: {total_credits}, Diff: {ledger_diff}",
            )
        )
        if not inv5_passed:
            errors.append(
                f"INV-05 violation: Ledger imbalance detected. Debits={total_debits}, Credits={total_credits}, Diff={ledger_diff}"
            )

        # INV-06: Order Math & Line Total Integrity
        res_item_math = await self.session.execute(
            text("""
            SELECT count(*) FROM order_items
            WHERE line_total != (quantity * unit_price)
        """)
        )
        math_count = int(res_item_math.scalar_one())
        inv6_passed = math_count == 0
        checks.append(
            CheckDetail(
                check_name="INV-06: Order Math & Line Total Integrity",
                category="INVARIANT",
                passed=inv6_passed,
                details=f"Mismatches: {math_count}",
            )
        )
        if not inv6_passed:
            errors.append(
                f"INV-06 violation: {math_count} order items have line_total != quantity * unit_price"
            )

        # --------------------------------------------------------------------
        # 3. Volume Scaling Verification (Optional)
        # --------------------------------------------------------------------
        profile_name = "unspecified"
        if profile is not None:
            pconfig = get_profile(profile)
            profile_name = pconfig.name

            volume_checks = [
                ("employees", table_counts.get("employees", 0), pconfig.num_employees),
                ("customers", table_counts.get("customers", 0), pconfig.num_customers),
                ("products", table_counts.get("products", 0), pconfig.num_products),
                ("warehouses", table_counts.get("warehouses", 0), pconfig.num_warehouses),
                ("orders", table_counts.get("orders", 0), pconfig.num_orders),
                ("invoices", table_counts.get("invoices", 0), pconfig.num_invoices),
                ("support_tickets", table_counts.get("support_tickets", 0), pconfig.num_tickets),
                ("subscriptions", table_counts.get("subscriptions", 0), pconfig.num_subscriptions),
                ("it_services", table_counts.get("it_services", 0), pconfig.num_it_services),
                ("it_incidents", table_counts.get("it_incidents", 0), pconfig.num_incidents),
                ("engineering_tasks", table_counts.get("engineering_tasks", 0), pconfig.num_tasks),
                (
                    "purchase_orders",
                    table_counts.get("purchase_orders", 0),
                    pconfig.num_purchase_orders,
                ),
            ]

            for tname, actual, expected in volume_checks:
                passed = actual >= expected
                checks.append(
                    CheckDetail(
                        check_name=f"Volume Target: {tname}",
                        category="VOLUME",
                        passed=passed,
                        details=f"Actual: {actual}, Expected: {expected}",
                    )
                )
                if not passed:
                    errors.append(
                        f"Volume target shortfall for {tname}: found {actual}, expected >= {expected}"
                    )

        duration_ms = (time.perf_counter() - start_time) * 1000.0
        overall_passed = len(errors) == 0

        report = ValidationReport(
            profile=profile_name,
            passed=overall_passed,
            table_counts=table_counts,
            checks=checks,
            errors=errors,
            duration_ms=duration_ms,
        )

        if not overall_passed and raise_on_failure:
            raise ValidationError(
                f"Validation failed with {len(errors)} error(s): {'; '.join(errors[:5])}",
                errors=errors,
            )

        return report
