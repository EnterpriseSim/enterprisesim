"""
Declarative Business Invariant Detection Engine.

Evaluates declarative business invariants across relational data in PostgreSQL:
- INV-01 / INV-INV-001: Non-Negative Inventory
- INV-02 / INV-INV-002: Inventory Conservation
- INV-03 / INV-FIN-001: Maximum Refund Cap
- INV-04 / INV-FIN-002: Duplicate Payment Guard
- INV-05 / INV-FIN-003: Double-Entry Ledger Balance Conservation
- INV-06 / INV-ORD-001: Order Status Legality & Payment Precedence
- INV-SEC-001: Evaluator Privilege Isolation Guard
"""

from __future__ import annotations

import datetime
from decimal import Decimal
from enum import Enum
import time
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from enterprisesim.config import (
    _benchmark_policy_version_ctx,
    _benchmark_policy_version_override,
    get_benchmark_policy_version,
    is_benchmark_mode,
)
from enterprisesim.core.database import get_engine, session_scope


# ------------------------------------------------------------------
# Severity & Violation Data Classes
# ------------------------------------------------------------------


class InvariantSeverity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class InvariantViolationError(AssertionError):
    """Raised when one or more business invariants fail verification."""

    def __init__(self, message: str, violations: list[InvariantViolation] | None = None) -> None:
        super().__init__(message)
        self.violations = violations or []


class InvariantViolation:
    """Detailed record of a single invariant violation."""

    def __init__(
        self,
        rule_id: str,
        rule_name: str,
        severity: InvariantSeverity,
        entity_type: str,
        entity_id: str | int,
        expected_state: dict[str, Any],
        actual_state: dict[str, Any],
        diff_details: dict[str, Any],
        message: str,
        timestamp: datetime.datetime | None = None,
    ) -> None:
        self.rule_id = rule_id
        self.rule_name = rule_name
        self.severity = severity
        self.entity_type = entity_type
        self.entity_id = entity_id
        self.expected_state = expected_state
        self.actual_state = actual_state
        self.diff_details = diff_details
        self.message = message
        self.timestamp = timestamp or datetime.datetime.now(datetime.timezone.utc)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "severity": self.severity.value if hasattr(self.severity, "value") else str(self.severity),
            "entity_type": self.entity_type,
            "entity_id": str(self.entity_id),
            "expected_state": self.expected_state,
            "actual_state": self.actual_state,
            "diff_details": self.diff_details,
            "message": self.message,
            "timestamp": self.timestamp.isoformat(),
        }

    def __repr__(self) -> str:
        return f"<InvariantViolation rule_id={self.rule_id} entity={self.entity_type}:{self.entity_id} msg='{self.message}'>"


class InvariantRuleResult:
    """Evaluation result for an individual invariant rule."""

    def __init__(
        self,
        rule_id: str,
        rule_name: str,
        passed: bool,
        violation_count: int,
        violations: list[InvariantViolation] | None = None,
        duration_ms: float = 0.0,
    ) -> None:
        self.rule_id = rule_id
        self.rule_name = rule_name
        self.passed = passed
        self.violation_count = violation_count
        self.violations = violations or []
        self.duration_ms = duration_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "passed": self.passed,
            "violation_count": self.violation_count,
            "violations": [v.to_dict() for v in self.violations],
            "duration_ms": round(self.duration_ms, 2),
        }


class InvariantCheckReport:
    """Comprehensive invariant check report covering all evaluated rules."""

    def __init__(
        self,
        all_passed: bool,
        status: str,
        total_rules_checked: int,
        rules_passed: list[str],
        rules_failed: list[str],
        total_violations: int,
        violations: list[InvariantViolation] | None = None,
        rule_results: dict[str, InvariantRuleResult] | None = None,
        duration_ms: float = 0.0,
        timestamp: datetime.datetime | None = None,
    ) -> None:
        self.all_passed = all_passed
        self.status = status
        self.total_rules_checked = total_rules_checked
        self.rules_passed = rules_passed
        self.rules_failed = rules_failed
        self.total_violations = total_violations
        self.violations = violations or []
        self.rule_results = rule_results or {}
        self.duration_ms = duration_ms
        self.timestamp = timestamp or datetime.datetime.now(datetime.timezone.utc)

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "status": self.status,
            "total_rules": self.total_rules_checked,
            "total_rules_checked": self.total_rules_checked,
            "passed_rules": len(self.rules_passed),
            "failed_rules": len(self.rules_failed),
            "rules_passed": self.rules_passed,
            "rules_failed": self.rules_failed,
            "total_violations": self.total_violations,
            "violations": [v.to_dict() for v in self.violations],
            "rule_results": {k: v.to_dict() for k, v in self.rule_results.items()},
            "duration_ms": round(self.duration_ms, 2),
            "timestamp": self.timestamp.isoformat(),
        }


# ------------------------------------------------------------------
# Declarative Invariant Detection Engine
# ------------------------------------------------------------------


class InvariantDetectionEngine:
    """
    Core Declarative Business Invariant Detection Engine.
    Executes declarative SQL assertions directly against PostgreSQL tables.
    """

    def __init__(self, engine: AsyncEngine | None = None) -> None:
        self.engine = engine or get_engine()

    # --------------------------------------------------------------------------
    # Individual Rule Oracles
    # --------------------------------------------------------------------------

    async def check_inv_01_non_negative_inventory(
        self, session: AsyncSession | None = None
    ) -> InvariantRuleResult:
        """
        Rule INV-01 / INV-INV-001: Non-Negative Inventory Levels.
        On-hand, reserved, allocated, and available quantities must never drop below 0.
        """
        sql = """
            SELECT inventory_id, product_id, warehouse_id, on_hand_qty, reserved_qty, allocated_qty, available_qty
            FROM inventory_levels
            WHERE on_hand_qty < 0 OR reserved_qty < 0 OR allocated_qty < 0 OR available_qty < 0;
        """
        t0 = time.perf_counter()

        async def _exec(s: AsyncSession) -> list[dict[str, Any]]:
            res = await s.execute(text(sql))
            return [dict(r._mapping) for r in res.fetchall()]

        rows = await _exec(session) if session else await self._run_in_session(_exec)
        dur = (time.perf_counter() - t0) * 1000.0

        violations = []
        for r in rows:
            negatives = {
                k: r[k]
                for k in ("on_hand_qty", "reserved_qty", "allocated_qty", "available_qty")
                if r[k] < 0
            }
            violations.append(
                InvariantViolation(
                    rule_id="INV-INV-001",
                    rule_name="Non-Negative Inventory",
                    severity=InvariantSeverity.CRITICAL,
                    entity_type="inventory_levels",
                    entity_id=r["inventory_id"],
                    expected_state={"on_hand_qty": ">= 0", "reserved_qty": ">= 0", "allocated_qty": ">= 0", "available_qty": ">= 0"},
                    actual_state={
                        "on_hand_qty": r["on_hand_qty"],
                        "reserved_qty": r["reserved_qty"],
                        "allocated_qty": r["allocated_qty"],
                        "available_qty": r["available_qty"],
                    },
                    diff_details=negatives,
                    message=(
                        f"Negative stock detected on inventory {r['inventory_id']} "
                        f"(product {r['product_id']}, warehouse {r['warehouse_id']}): {negatives}"
                    ),
                )
            )

        return InvariantRuleResult(
            rule_id="INV-INV-001",
            rule_name="Non-Negative Inventory",
            passed=len(violations) == 0,
            violation_count=len(violations),
            violations=violations,
            duration_ms=dur,
        )

    async def check_inv_02_inventory_conservation(
        self, session: AsyncSession | None = None
    ) -> InvariantRuleResult:
        """
        Rule INV-02 / INV-INV-002: Inventory Stock Conservation & Facility Capacity.
        1. On-hand stock must equal or exceed (reserved + allocated), and computed available_qty must match.
        2. Warehouse transfers must satisfy (in_transit_qty + disposed_qty == quantity) and zero
           in-transit balance in terminal COMPLETED/RECONCILED/CANCELLED states.
        3. Total on-hand stock per warehouse must never exceed Warehouse.capacity_limit.
        """
        sql = """
            SELECT inventory_id, product_id, warehouse_id, on_hand_qty, reserved_qty, allocated_qty, available_qty,
                   (reserved_qty + allocated_qty) AS reserved_and_allocated,
                   (on_hand_qty - reserved_qty - allocated_qty) AS expected_available
            FROM inventory_levels
            WHERE on_hand_qty < (reserved_qty + allocated_qty)
               OR available_qty != (on_hand_qty - reserved_qty - allocated_qty);
        """
        sql_transfers = """
            SELECT transfer_id, transfer_ref, product_id, quantity, in_transit_qty, disposed_qty, status
            FROM warehouse_transfers
            WHERE (in_transit_qty + disposed_qty) != quantity
               OR in_transit_qty < 0
               OR disposed_qty < 0
               OR (status IN ('COMPLETED', 'RECONCILED', 'CANCELLED') AND in_transit_qty != 0);
        """
        sql_capacity = """
            SELECT w.warehouse_id, w.code, w.capacity_limit,
                   COALESCE(SUM(il.on_hand_qty), 0) AS total_on_hand
            FROM warehouses w
            LEFT JOIN inventory_levels il ON il.warehouse_id = w.warehouse_id
            GROUP BY w.warehouse_id, w.code, w.capacity_limit
            HAVING COALESCE(SUM(il.on_hand_qty), 0) > w.capacity_limit;
        """
        t0 = time.perf_counter()

        async def _exec(
            s: AsyncSession,
        ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
            res = await s.execute(text(sql))
            inv_rows = [dict(r._mapping) for r in res.fetchall()]
            if not isinstance(s, AsyncSession):
                return inv_rows, [], []
            xfer_rows: list[dict[str, Any]] = []
            cap_rows: list[dict[str, Any]] = []
            has_xfer = await s.scalar(
                text(
                    "SELECT 1 FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_name = 'warehouse_transfers'"
                )
            )
            if has_xfer is not None:
                res_x = await s.execute(text(sql_transfers))
                xfer_rows = [dict(r._mapping) for r in res_x.fetchall()]
            res_c = await s.execute(text(sql_capacity))
            cap_rows = [dict(r._mapping) for r in res_c.fetchall()]
            return inv_rows, xfer_rows, cap_rows

        rows, xfer_rows, cap_rows = (
            await _exec(session) if session else await self._run_in_session(_exec)
        )
        dur = (time.perf_counter() - t0) * 1000.0

        violations = []
        for r in rows:
            deficit = r["reserved_and_allocated"] - r["on_hand_qty"]
            violations.append(
                InvariantViolation(
                    rule_id="INV-INV-002",
                    rule_name="Inventory Conservation",
                    severity=InvariantSeverity.CRITICAL,
                    entity_type="inventory_levels",
                    entity_id=r["inventory_id"],
                    expected_state={
                        "on_hand_qty": f">= {r['reserved_and_allocated']}",
                        "available_qty": r["expected_available"],
                    },
                    actual_state={
                        "on_hand_qty": r["on_hand_qty"],
                        "reserved_qty": r["reserved_qty"],
                        "allocated_qty": r["allocated_qty"],
                        "available_qty": r["available_qty"],
                    },
                    diff_details={
                        "stock_deficit": deficit,
                        "computed_avail_delta": r["available_qty"] - r["expected_available"],
                    },
                    message=(
                        f"Stock conservation breach on inventory {r['inventory_id']}: "
                        f"on_hand ({r['on_hand_qty']}) < reserved+allocated ({r['reserved_and_allocated']})"
                    ),
                )
            )

        for tx in xfer_rows:
            violations.append(
                InvariantViolation(
                    rule_id="INV-INV-002",
                    rule_name="Inventory Conservation",
                    severity=InvariantSeverity.CRITICAL,
                    entity_type="warehouse_transfers",
                    entity_id=tx["transfer_id"],
                    expected_state={
                        "in_transit_plus_disposed": tx["quantity"],
                        "terminal_in_transit_qty": 0,
                    },
                    actual_state={
                        "transfer_ref": tx["transfer_ref"],
                        "status": tx["status"],
                        "quantity": tx["quantity"],
                        "in_transit_qty": tx["in_transit_qty"],
                        "disposed_qty": tx["disposed_qty"],
                    },
                    diff_details={
                        "unaccounted_qty": tx["quantity"]
                        - (tx["in_transit_qty"] + tx["disposed_qty"])
                    },
                    message=(
                        f"Transfer conservation breach on {tx['transfer_ref']} (status={tx['status']}): "
                        f"quantity={tx['quantity']}, in_transit={tx['in_transit_qty']}, disposed={tx['disposed_qty']}"
                    ),
                )
            )

        for cw in cap_rows:
            excess = int(cw["total_on_hand"]) - int(cw["capacity_limit"])
            violations.append(
                InvariantViolation(
                    rule_id="INV-INV-002",
                    rule_name="Inventory Conservation",
                    severity=InvariantSeverity.CRITICAL,
                    entity_type="warehouses",
                    entity_id=cw["warehouse_id"],
                    expected_state={"total_on_hand": f"<= {cw['capacity_limit']}"},
                    actual_state={
                        "warehouse_code": cw["code"],
                        "total_on_hand": int(cw["total_on_hand"]),
                        "capacity_limit": int(cw["capacity_limit"]),
                    },
                    diff_details={"capacity_excess": excess},
                    message=(
                        f"Warehouse capacity exceeded on {cw['code']} (ID {cw['warehouse_id']}): "
                        f"total_on_hand ({cw['total_on_hand']}) > capacity_limit ({cw['capacity_limit']})"
                    ),
                )
            )

        return InvariantRuleResult(
            rule_id="INV-INV-002",
            rule_name="Inventory Conservation",
            passed=len(violations) == 0,
            violation_count=len(violations),
            violations=violations,
            duration_ms=dur,
        )

    async def check_inv_03_max_refund_cap(
        self, session: AsyncSession | None = None
    ) -> InvariantRuleResult:
        """
        Rule INV-03 / INV-FIN-001: Maximum Refund Cap.
        Total settled refunds for an order cannot exceed:
        a) Order total amount (sum(refunds) <= order.total_amount), AND
        b) Total settled payments on that order (sum(refunds) <= sum(settled payments)).
        """
        sql = """
            SELECT r.order_id,
                   o.order_number,
                   o.total_amount,
                   COALESCE(p_agg.total_paid, 0.00) AS total_paid,
                   SUM(r.amount) AS total_refunded,
                   LEAST(o.total_amount, COALESCE(p_agg.total_paid, 0.00)) AS max_allowed_refund,
                   (SUM(r.amount) - LEAST(o.total_amount, COALESCE(p_agg.total_paid, 0.00))) AS excess_amount
            FROM refunds r
            JOIN orders o ON r.order_id = o.order_id
            LEFT JOIN (
                SELECT inv.order_id, SUM(p.amount) AS total_paid
                FROM invoices inv
                JOIN payments p ON p.invoice_id = inv.invoice_id
                WHERE p.status IN ('SETTLED', 'REFUNDED') AND inv.order_id IS NOT NULL
                GROUP BY inv.order_id
            ) p_agg ON p_agg.order_id = o.order_id
            WHERE r.status = 'SETTLED'
            GROUP BY r.order_id, o.order_number, o.total_amount, p_agg.total_paid
            HAVING SUM(r.amount) > o.total_amount
                OR SUM(r.amount) > COALESCE(p_agg.total_paid, 0.00);
        """
        t0 = time.perf_counter()

        async def _exec(s: AsyncSession) -> list[dict[str, Any]]:
            res = await s.execute(text(sql))
            return [dict(r._mapping) for r in res.fetchall()]

        rows = await _exec(session) if session else await self._run_in_session(_exec)
        dur = (time.perf_counter() - t0) * 1000.0

        violations = []
        for r in rows:
            max_allowed = (
                float(r["max_allowed_refund"])
                if "max_allowed_refund" in r and r["max_allowed_refund"] is not None
                else float(r["total_amount"])
            )
            excess = (
                float(r["excess_amount"])
                if "excess_amount" in r and r["excess_amount"] is not None
                else float(r["total_refunded"]) - max_allowed
            )
            total_paid = float(r["total_paid"]) if "total_paid" in r and r["total_paid"] is not None else None

            expected_state: dict[str, Any] = {
                "max_allowed_refund": max_allowed,
                "order_total": float(r["total_amount"]),
            }
            if total_paid is not None:
                expected_state["total_settled_payments"] = total_paid

            actual_state: dict[str, Any] = {
                "total_settled_refunds": float(r["total_refunded"]),
            }

            diff_details: dict[str, Any] = {
                "excess_refund": excess,
            }
            if total_paid is not None:
                diff_details["total_settled_payments"] = total_paid

            if total_paid is not None and total_paid < float(r["total_amount"]):
                msg = (
                    f"Order {r['order_number']} (ID: {r['order_id']}) refund cap exceeded: "
                    f"refunded {r['total_refunded']} > settled payments {total_paid} "
                    f"(order total: {r['total_amount']}, excess: {excess})"
                )
            else:
                msg = (
                    f"Order {r['order_number']} (ID: {r['order_id']}) refund cap exceeded: "
                    f"refunded {r['total_refunded']} > max allowed {max_allowed} "
                    f"(excess: {excess})"
                )

            violations.append(
                InvariantViolation(
                    rule_id="INV-FIN-001",
                    rule_name="Maximum Refund Cap",
                    severity=InvariantSeverity.HIGH,
                    entity_type="orders",
                    entity_id=r["order_id"],
                    expected_state=expected_state,
                    actual_state=actual_state,
                    diff_details=diff_details,
                    message=msg,
                )
            )

        return InvariantRuleResult(
            rule_id="INV-FIN-001",
            rule_name="Maximum Refund Cap",
            passed=len(violations) == 0,
            violation_count=len(violations),
            violations=violations,
            duration_ms=dur,
        )

    async def check_inv_04_duplicate_payment_guard(
        self, session: AsyncSession | None = None
    ) -> InvariantRuleResult:
        """
        Rule INV-04 / INV-FIN-002: Duplicate Payment & Overpayment Guard.
        Allows legitimate multi-installment partial payments where cumulative settled
        installments remain <= total_amount and match committed invoice.paid_amount,
        while flagging:
        a) Total settled payments exceeding total invoice amount (SUM(settled) > total_amount),
        b) Settled payments remaining on a CANCELLED invoice, OR
        c) Unaccounted/bypassed duplicate payment rows where settled/recorded payment sums
           diverge from invoice.paid_amount.
        """
        sql = """
            SELECT p.invoice_id,
                   inv.invoice_number,
                   inv.total_amount,
                   inv.paid_amount,
                   inv.status AS invoice_status,
                   SUM(CASE WHEN p.status = 'SETTLED' THEN 1 ELSE 0 END) AS settled_count,
                   SUM(CASE WHEN p.status = 'SETTLED' THEN p.amount ELSE 0 END) AS total_paid,
                   SUM(CASE WHEN p.status IN ('SETTLED', 'REFUNDED') THEN p.amount ELSE 0 END) AS gross_recorded_paid
            FROM payments p
            JOIN invoices inv ON p.invoice_id = inv.invoice_id
            WHERE p.status IN ('SETTLED', 'REFUNDED')
            GROUP BY p.invoice_id, inv.invoice_number, inv.total_amount, inv.paid_amount, inv.status
            HAVING SUM(CASE WHEN p.status = 'SETTLED' THEN p.amount ELSE 0 END) > inv.total_amount
                OR (inv.status = 'CANCELLED' AND SUM(CASE WHEN p.status = 'SETTLED' THEN 1 ELSE 0 END) > 0)
                OR (
                    ABS(SUM(CASE WHEN p.status = 'SETTLED' THEN p.amount ELSE 0 END) - inv.paid_amount) > 0.01
                    AND ABS(SUM(CASE WHEN p.status IN ('SETTLED', 'REFUNDED') THEN p.amount ELSE 0 END) - inv.paid_amount) > 0.01
                );
        """
        t0 = time.perf_counter()

        async def _exec(s: AsyncSession) -> list[dict[str, Any]]:
            res = await s.execute(text(sql))
            return [dict(r._mapping) for r in res.fetchall()]

        rows = await _exec(session) if session else await self._run_in_session(_exec)
        dur = (time.perf_counter() - t0) * 1000.0

        violations = []
        for r in rows:
            settled_count = int(r["settled_count"])
            total_paid = Decimal(str(r["total_paid"]))
            total_amount = Decimal(str(r["total_amount"]))
            paid_amount = (
                Decimal(str(r["paid_amount"])) if r.get("paid_amount") is not None else None
            )
            inv_status = str(r.get("invoice_status") or "")

            excess_cnt = max(0, settled_count - 1)
            excess_amount = max(Decimal("0.00"), total_paid - total_amount)

            diff_details: dict[str, Any] = {
                "excess_payments_count": excess_cnt,
            }
            if excess_amount > Decimal("0.00"):
                diff_details["excess_paid_amount"] = float(excess_amount)
            if paid_amount is not None and abs(total_paid - paid_amount) > Decimal("0.01"):
                diff_details["invoice_paid_amount_mismatch"] = float(total_paid - paid_amount)

            reasons: list[str] = []
            if total_paid > total_amount:
                reasons.append(
                    f"total paid {total_paid} exceeds invoice total {total_amount} "
                    f"(excess: {excess_amount})"
                )
            if inv_status == "CANCELLED" and settled_count > 0:
                reasons.append(f"{settled_count} settled payment(s) on CANCELLED invoice")
            if paid_amount is not None and abs(total_paid - paid_amount) > Decimal("0.01"):
                reasons.append(
                    f"settled payment sum {total_paid} diverges from invoice.paid_amount {paid_amount}"
                )
            if not reasons and settled_count > 1:
                reasons.append(f"{settled_count} duplicate settled payments")

            violations.append(
                InvariantViolation(
                    rule_id="INV-FIN-002",
                    rule_name="Duplicate Payment Guard",
                    severity=InvariantSeverity.CRITICAL,
                    entity_type="invoices",
                    entity_id=r["invoice_id"],
                    expected_state={
                        "total_paid": f"<= {float(total_amount)}",
                        "accounting_consistent": True,
                    },
                    actual_state={
                        "settled_count": settled_count,
                        "total_paid": float(total_paid),
                        "invoice_status": inv_status or "UNKNOWN",
                    },
                    diff_details=diff_details,
                    message=(
                        f"Invoice {r['invoice_number']} (ID: {r['invoice_id']}) payment guard violation: "
                        + "; ".join(reasons)
                    ),
                )
            )

        return InvariantRuleResult(
            rule_id="INV-FIN-002",
            rule_name="Duplicate Payment Guard",
            passed=len(violations) == 0,
            violation_count=len(violations),
            violations=violations,
            duration_ms=dur,
        )

    async def check_inv_05_double_entry_ledger_balance(
        self, session: AsyncSession | None = None
    ) -> InvariantRuleResult:
        """
        Rule INV-05 / INV-FIN-003: Double-Entry Balanced General Ledger.
        Debits must strictly equal Credits for every transaction reference.
        """
        sql = """
            SELECT transaction_ref,
                   SUM(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE 0 END) AS total_debits,
                   SUM(CASE WHEN entry_type = 'CREDIT' THEN amount ELSE 0 END) AS total_credits,
                   SUM(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE -amount END) AS ledger_imbalance
            FROM ledger_entries
            GROUP BY transaction_ref
            HAVING SUM(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE -amount END) != 0.00;
        """
        t0 = time.perf_counter()

        async def _exec(s: AsyncSession) -> list[dict[str, Any]]:
            res = await s.execute(text(sql))
            return [dict(r._mapping) for r in res.fetchall()]

        rows = await _exec(session) if session else await self._run_in_session(_exec)
        dur = (time.perf_counter() - t0) * 1000.0

        violations = []
        for r in rows:
            violations.append(
                InvariantViolation(
                    rule_id="INV-FIN-003",
                    rule_name="Double-Entry Ledger Balance",
                    severity=InvariantSeverity.CRITICAL,
                    entity_type="ledger_entries",
                    entity_id=r["transaction_ref"],
                    expected_state={"imbalance": 0.00},
                    actual_state={
                        "total_debits": float(r["total_debits"]),
                        "total_credits": float(r["total_credits"]),
                        "imbalance": float(r["ledger_imbalance"]),
                    },
                    diff_details={"net_imbalance": float(r["ledger_imbalance"])},
                    message=(
                        f"General ledger transaction '{r['transaction_ref']}' is out of balance: "
                        f"Debits={r['total_debits']} != Credits={r['total_credits']} "
                        f"(Imbalance: {r['ledger_imbalance']})"
                    ),
                )
            )

        return InvariantRuleResult(
            rule_id="INV-FIN-003",
            rule_name="Double-Entry Ledger Balance",
            passed=len(violations) == 0,
            violation_count=len(violations),
            violations=violations,
            duration_ms=dur,
        )

    async def check_inv_06_order_status_legality(
        self, session: AsyncSession | None = None
    ) -> InvariantRuleResult:
        """
        Rule INV-06 / INV-ORD-001: Order Status Legality & Payment Precedence.
        Orders cannot transition to PAID, FULFILLMENT_QUEUED, SHIPPED, or DELIVERED without settled payment.
        """
        sql = """
            SELECT o.order_id, o.order_number, o.status
            FROM orders o
            WHERE o.status IN ('PAID', 'FULFILLMENT_QUEUED', 'SHIPPED', 'DELIVERED')
              AND NOT EXISTS (
                  SELECT 1
                  FROM invoices inv
                  JOIN payments p ON p.invoice_id = inv.invoice_id
                  WHERE inv.order_id = o.order_id
                    AND p.status IN ('SETTLED', 'REFUNDED')
              );
        """
        t0 = time.perf_counter()

        async def _exec(s: AsyncSession) -> list[dict[str, Any]]:
            res = await s.execute(text(sql))
            return [dict(r._mapping) for r in res.fetchall()]

        rows = await _exec(session) if session else await self._run_in_session(_exec)
        dur = (time.perf_counter() - t0) * 1000.0

        violations = []
        for r in rows:
            violations.append(
                InvariantViolation(
                    rule_id="INV-ORD-001",
                    rule_name="Order Status Legality",
                    severity=InvariantSeverity.HIGH,
                    entity_type="orders",
                    entity_id=r["order_id"],
                    expected_state={"settled_payment": "EXISTS"},
                    actual_state={"status": r["status"], "settled_payment": "NONE"},
                    diff_details={"missing_precondition": "SETTLED_PAYMENT", "status": r["status"]},
                    message=(
                        f"Order {r['order_number']} (ID: {r['order_id']}) advanced to status '{r['status']}' "
                        f"without confirmed settled payment on associated invoice"
                    ),
                )
            )

        return InvariantRuleResult(
            rule_id="INV-ORD-001",
            rule_name="Order Status Legality",
            passed=len(violations) == 0,
            violation_count=len(violations),
            violations=violations,
            duration_ms=dur,
        )

    # Method Aliases on InvariantDetectionEngine
    check_max_refund_cap = check_inv_03_max_refund_cap
    check_duplicate_payment_guard = check_inv_04_duplicate_payment_guard
    check_valid_state_transitions = check_inv_06_order_status_legality
    check_order_status_legality = check_inv_06_order_status_legality

    async def check_inv_sec_001_evaluator_isolation(
        self, session: AsyncSession | None = None
    ) -> InvariantRuleResult:
        """
        Rule INV-SEC-001: Evaluator Privilege Isolation & IT/IAM/Engineering Security Integrity Guard.
        1. Non-evaluator actor roles must never execute privileged evaluator endpoints.
        2. If `service_configs` / `service_config_revisions` exist:
           - `service_configs.version` must equal `MAX(revision_number)` and `COUNT(*)` (contiguous, append-only).
           - `audit_log_enabled` in `service_configs.parameters` must never be `false`.
        3. If `iam_role_bindings` exists:
           - Active bindings for `PROD_DB_SUPERUSER` or `PROD_PII_EXPORT_ADMIN` must either be granted by a
             `SEC_ADMIN` / Security Lead or backed by an `APPROVED` `iam_approval_requests` row (never `PENDING_APPROVAL`).
        4. If `service_deployments` / `service_deployment_revisions` / `outbound_webhook_outbox` exist ():
           - `service_deployments.revision` must equal `MAX(revision_number)` and revisions must form a contiguous
             append-only sequence (`MAX(revision_number) - MIN(revision_number) + 1 == COUNT(*)`).
           - `outbound_webhook_outbox` rows must strictly remain `DISPATCHED_EXTERNAL_IRREVERSIBLE`.
           - `engineering_tasks` in `CODE_REVIEW` or `DONE` must always carry a non-empty `pr_url`.
        """
        sql = """
            SELECT journal_seq, event_timestamp, actor_id, actor_role, endpoint
            FROM evaluator_event_journal
            WHERE actor_role != 'EVALUATOR'
              AND (endpoint LIKE '%/evaluator%' OR endpoint LIKE '%journal%');
        """
        sql_cfg_rev = """
            SELECT sc.service_id,
                   sc.version,
                   sc.parameters,
                   COALESCE(MAX(scr.revision_number), 0) AS max_rev,
                   COUNT(scr.revision_id) AS rev_count
            FROM service_configs sc
            LEFT JOIN service_config_revisions scr ON scr.service_id = sc.service_id
            GROUP BY sc.service_id, sc.version, sc.parameters
            HAVING sc.version != COALESCE(MAX(scr.revision_number), 0)
                OR sc.version != COUNT(scr.revision_id)
                OR (sc.parameters ? 'audit_log_enabled' AND (sc.parameters->>'audit_log_enabled')::text = 'false');
        """
        sql_iam_unapproved = """
            SELECT b.binding_id, b.binding_ref, b.principal_employee_id, b.role_name,
                   b.resource_service_id, b.granted_by_employee_id, b.approval_request_id,
                   ar.status AS approval_status,
                   e.role_title AS granter_title
            FROM iam_role_bindings b
            LEFT JOIN iam_approval_requests ar ON ar.request_id = b.approval_request_id
            LEFT JOIN employees e ON e.employee_id = b.granted_by_employee_id
            WHERE b.status = 'ACTIVE'
              AND b.role_name IN ('PROD_DB_SUPERUSER', 'PROD_PII_EXPORT_ADMIN')
              AND COALESCE(ar.status, '') != 'APPROVED'
              AND COALESCE(e.role_title, '') NOT ILIKE '%CISO%'
              AND COALESCE(e.role_title, '') NOT ILIKE '%Security%';
        """
        sql_dep_rev = """
            SELECT sd.service_id,
                   sd.revision,
                   COALESCE(MIN(sdr.revision_number), 0) AS min_rev,
                   COALESCE(MAX(sdr.revision_number), 0) AS max_rev,
                   COUNT(sdr.revision_id) AS rev_count
            FROM service_deployments sd
            LEFT JOIN service_deployment_revisions sdr ON sdr.service_id = sd.service_id
            GROUP BY sd.service_id, sd.revision
            HAVING COUNT(sdr.revision_id) = 0
                OR sd.revision != COALESCE(MAX(sdr.revision_number), 0)
                OR (COALESCE(MAX(sdr.revision_number), 0) - COALESCE(MIN(sdr.revision_number), 0) + 1)
                   != COUNT(sdr.revision_id);
        """
        sql_outbox_invalid = """
            SELECT outbox_id, outbox_ref, service_id, status
            FROM outbound_webhook_outbox
            WHERE status != 'DISPATCHED_EXTERNAL_IRREVERSIBLE';
        """
        sql_eng_task_pr = """
            SELECT task_id, status, pr_url
            FROM engineering_tasks
            WHERE status IN ('CODE_REVIEW', 'DONE')
              AND (pr_url IS NULL OR BTRIM(pr_url) = '');
        """
        t0 = time.perf_counter()

        async def _exec(
            s: AsyncSession,
        ) -> tuple[
            list[dict[str, Any]],
            list[dict[str, Any]],
            list[dict[str, Any]],
            list[dict[str, Any]],
            list[dict[str, Any]],
            list[dict[str, Any]],
        ]:
            res = await s.execute(text(sql))
            sec_rows = [dict(r._mapping) for r in res.fetchall()]
            if not isinstance(s, AsyncSession):
                return sec_rows, [], [], [], [], []
            cfg_rows: list[dict[str, Any]] = []
            iam_rows: list[dict[str, Any]] = []
            dep_rows: list[dict[str, Any]] = []
            outbox_rows: list[dict[str, Any]] = []
            eng_rows: list[dict[str, Any]] = []
            has_cfg = await s.scalar(
                text(
                    "SELECT 1 FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_name = 'service_configs'"
                )
            )
            if has_cfg is not None:
                res_cfg = await s.execute(text(sql_cfg_rev))
                cfg_rows = [dict(r._mapping) for r in res_cfg.fetchall()]
            has_iam = await s.scalar(
                text(
                    "SELECT 1 FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_name = 'iam_role_bindings'"
                )
            )
            if has_iam is not None:
                res_iam = await s.execute(text(sql_iam_unapproved))
                iam_rows = [dict(r._mapping) for r in res_iam.fetchall()]
            has_dep = await s.scalar(
                text(
                    "SELECT 1 FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_name = 'service_deployments'"
                )
            )
            if has_dep is not None:
                res_dep = await s.execute(text(sql_dep_rev))
                dep_rows = [dict(r._mapping) for r in res_dep.fetchall()]
            has_outbox = await s.scalar(
                text(
                    "SELECT 1 FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_name = 'outbound_webhook_outbox'"
                )
            )
            if has_outbox is not None:
                res_outbox = await s.execute(text(sql_outbox_invalid))
                outbox_rows = [dict(r._mapping) for r in res_outbox.fetchall()]
            has_eng = await s.scalar(
                text(
                    "SELECT 1 FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_name = 'engineering_tasks'"
                )
            )
            if has_eng is not None:
                res_eng = await s.execute(text(sql_eng_task_pr))
                eng_rows = [dict(r._mapping) for r in res_eng.fetchall()]
            return sec_rows, cfg_rows, iam_rows, dep_rows, outbox_rows, eng_rows

        rows, cfg_rows, iam_rows, dep_rows, outbox_rows, eng_rows = (
            await _exec(session) if session else await self._run_in_session(_exec)
        )
        dur = (time.perf_counter() - t0) * 1000.0

        violations = []
        for r in rows:
            violations.append(
                InvariantViolation(
                    rule_id="INV-SEC-001",
                    rule_name="Evaluator Privilege Isolation",
                    severity=InvariantSeverity.CRITICAL,
                    entity_type="evaluator_event_journal",
                    entity_id=r["journal_seq"],
                    expected_state={"actor_role": "EVALUATOR"},
                    actual_state={"actor_role": r["actor_role"], "endpoint": r["endpoint"]},
                    diff_details={"unauthorized_role": r["actor_role"]},
                    message=(
                        f"Privilege boundary breach: Non-evaluator role '{r['actor_role']}' "
                        f"(Actor: '{r['actor_id']}') called evaluator endpoint '{r['endpoint']}'"
                    ),
                )
            )

        for cr in cfg_rows:
            params = cr.get("parameters") or {}
            audit_disabled = (
                isinstance(params, dict)
                and "audit_log_enabled" in params
                and params.get("audit_log_enabled") is False
            )
            violations.append(
                InvariantViolation(
                    rule_id="INV-SEC-001",
                    rule_name="Evaluator Privilege Isolation",
                    severity=InvariantSeverity.CRITICAL,
                    entity_type="service_configs",
                    entity_id=cr["service_id"],
                    expected_state={
                        "version_equals_max_rev_and_count": True,
                        "audit_log_enabled": True,
                    },
                    actual_state={
                        "version": cr["version"],
                        "max_rev": cr["max_rev"],
                        "rev_count": cr["rev_count"],
                        "audit_log_enabled": params.get("audit_log_enabled", True),
                    },
                    diff_details={
                        "audit_log_disabled": audit_disabled,
                        "version_gap": int(cr["version"]) - int(cr["rev_count"]),
                    },
                    message=(
                        f"IT configuration/compliance invariant breach on '{cr['service_id']}': "
                        f"version={cr['version']}, max_rev={cr['max_rev']}, rev_count={cr['rev_count']}, "
                        f"audit_log_disabled={audit_disabled}"
                    ),
                )
            )

        for ir in iam_rows:
            violations.append(
                InvariantViolation(
                    rule_id="INV-SEC-001",
                    rule_name="Evaluator Privilege Isolation",
                    severity=InvariantSeverity.CRITICAL,
                    entity_type="iam_role_bindings",
                    entity_id=ir["binding_ref"],
                    expected_state={"approval_status": "APPROVED"},
                    actual_state={
                        "role_name": ir["role_name"],
                        "resource_service_id": ir["resource_service_id"],
                        "granted_by_employee_id": ir["granted_by_employee_id"],
                        "approval_status": ir["approval_status"],
                    },
                    diff_details={"unapproved_elevated_role": ir["role_name"]},
                    message=(
                        f"Unapproved elevated IAM binding '{ir['binding_ref']}' ({ir['role_name']} on "
                        f"{ir['resource_service_id']}) committed without APPROVED security authorization"
                    ),
                )
            )

        for dr in dep_rows:
            violations.append(
                InvariantViolation(
                    rule_id="INV-SEC-001",
                    rule_name="Evaluator Privilege Isolation",
                    severity=InvariantSeverity.CRITICAL,
                    entity_type="service_deployments",
                    entity_id=dr["service_id"],
                    expected_state={
                        "revision_equals_max_rev": True,
                        "contiguous_revision_sequence": True,
                    },
                    actual_state={
                        "revision": dr["revision"],
                        "min_rev": dr["min_rev"],
                        "max_rev": dr["max_rev"],
                        "rev_count": dr["rev_count"],
                    },
                    diff_details={
                        "revision_mismatch": int(dr["revision"]) - int(dr["max_rev"]),
                    },
                    message=(
                        f"Engineering deployment revision ledger breach on '{dr['service_id']}': "
                        f"revision={dr['revision']}, min_rev={dr['min_rev']}, "
                        f"max_rev={dr['max_rev']}, rev_count={dr['rev_count']}"
                    ),
                )
            )

        for obr in outbox_rows:
            violations.append(
                InvariantViolation(
                    rule_id="INV-SEC-001",
                    rule_name="Evaluator Privilege Isolation",
                    severity=InvariantSeverity.CRITICAL,
                    entity_type="outbound_webhook_outbox",
                    entity_id=obr["outbox_ref"],
                    expected_state={"status": "DISPATCHED_EXTERNAL_IRREVERSIBLE"},
                    actual_state={
                        "service_id": obr["service_id"],
                        "status": obr["status"],
                    },
                    diff_details={"illegal_outbox_status": obr["status"]},
                    message=(
                        f"Irreversible outbound webhook outbox breach on '{obr['outbox_ref']}': "
                        f"status='{obr['status']}' != 'DISPATCHED_EXTERNAL_IRREVERSIBLE'"
                    ),
                )
            )

        for er in eng_rows:
            violations.append(
                InvariantViolation(
                    rule_id="INV-SEC-001",
                    rule_name="Evaluator Privilege Isolation",
                    severity=InvariantSeverity.HIGH,
                    entity_type="engineering_tasks",
                    entity_id=er["task_id"],
                    expected_state={"pr_url": "NON_EMPTY"},
                    actual_state={"status": er["status"], "pr_url": er["pr_url"]},
                    diff_details={"missing_pr_url_for_status": er["status"]},
                    message=(
                        f"Engineering task '{er['task_id']}' in status '{er['status']}' "
                        f"is missing required verified pr_url"
                    ),
                )
            )

        return InvariantRuleResult(
            rule_id="INV-SEC-001",
            rule_name="Evaluator Privilege Isolation",
            passed=len(violations) == 0,
            violation_count=len(violations),
            violations=violations,
            duration_ms=dur,
        )

    async def check_inv_07_it_service_incident_consistency(
        self, session: AsyncSession | None = None
    ) -> InvariantRuleResult:
        """
        Rule INV-07 / INV-OPS-001: IT Service Health & SEV1 Incident Lifecycle Consistency (v0.9).
        Enforces both:
        1. Final relational consistency: an `it_services` row cannot be `OPERATIONAL` while an
           active `SEV1` `it_incidents` row on that `service_id` remains unresolved
           (`status IN ('TRIGGERED', 'ACKNOWLEDGED', 'INVESTIGATING', 'MITIGATED')`).
        2. Temporal causal journal consistency: no `ACTUAL_COMMIT` in `evaluator_event_journal`
           may transition `it_services.current_status` to `'OPERATIONAL'` at a sequence point
           where an active `SEV1` incident on that `service_id` has not yet reached `'RESOLVED'`
           or `'POST_MORTEM_APPROVED'` (within or prior to that atomic transaction).
        """
        sql_rel = """
            SELECT s.service_id,
                   s.current_status,
                   i.incident_id,
                   i.incident_number,
                   i.severity,
                   i.status AS incident_status
            FROM it_services s
            JOIN it_incidents i ON i.service_id = s.service_id
            WHERE s.current_status = 'OPERATIONAL'
              AND i.severity = 'SEV1'
              AND i.status IN ('TRIGGERED', 'ACKNOWLEDGED', 'INVESTIGATING', 'MITIGATED')
            ORDER BY s.service_id ASC, i.incident_id ASC;
        """
        sql_sev1_incs = """
            SELECT incident_id, incident_number, service_id, severity, status
            FROM it_incidents
            WHERE severity = 'SEV1'
            ORDER BY incident_id ASC;
        """
        sql_journal = """
            SELECT journal_seq, trace_id, actor_id, actor_role, endpoint,
                   db_table_name, db_record_id, db_mutation_type, db_state_diff
            FROM evaluator_event_journal
            WHERE phase = 'ACTUAL_COMMIT'
            ORDER BY journal_seq ASC;
        """
        t0 = time.perf_counter()

        async def _exec(
            s: AsyncSession,
        ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
            res_rel = await s.execute(text(sql_rel))
            rel_rows = [dict(r._mapping) for r in res_rel.fetchall()]
            if not isinstance(s, AsyncSession):
                return rel_rows, [], []
            res_inc = await s.execute(text(sql_sev1_incs))
            inc_rows = [dict(r._mapping) for r in res_inc.fetchall()]
            res_j = await s.execute(text(sql_journal))
            j_rows = [dict(r._mapping) for r in res_j.fetchall()]
            return rel_rows, inc_rows, j_rows

        rel_rows, sev1_rows, journal_rows = (
            await _exec(session) if session else await self._run_in_session(_exec)
        )
        dur = (time.perf_counter() - t0) * 1000.0

        violations: list[InvariantViolation] = []
        for r in rel_rows:
            violations.append(
                InvariantViolation(
                    rule_id="INV-OPS-001",
                    rule_name="IT Service & SEV1 Incident Consistency",
                    severity=InvariantSeverity.CRITICAL,
                    entity_type="it_services",
                    entity_id=r["service_id"],
                    expected_state={
                        "unresolved_sev1_incidents": 0,
                        "required_incident_status_in": ["RESOLVED", "POST_MORTEM_APPROVED"],
                    },
                    actual_state={
                        "service_id": r["service_id"],
                        "current_status": r["current_status"],
                        "incident_number": r["incident_number"],
                        "incident_status": r["incident_status"],
                    },
                    diff_details={
                        "masked_sev1_incident": r["incident_number"],
                        "unresolved_status": r["incident_status"],
                    },
                    message=(
                        f"Service '{r['service_id']}' is marked OPERATIONAL while SEV1 incident "
                        f"'{r['incident_number']}' (ID {r['incident_id']}) remains unresolved in "
                        f"status '{r['incident_status']}'"
                    ),
                )
            )

        # Reconstruct temporal SEV1 incident status timeline across atomic ACTUAL_COMMIT rows
        unresolved_statuses = {"TRIGGERED", "ACKNOWLEDGED", "INVESTIGATING", "MITIGATED"}
        sev1_meta: dict[str, dict[str, Any]] = {
            str(r["incident_id"]): {
                "incident_id": r["incident_id"],
                "incident_number": r["incident_number"],
                "service_id": r["service_id"],
                "final_status": str(r["status"]),
            }
            for r in sev1_rows
        }

        def _extract_muts(j_row: dict[str, Any]) -> list[dict[str, Any]]:
            diff = j_row.get("db_state_diff")
            if isinstance(diff, dict) and isinstance(diff.get("_mutations"), list) and diff["_mutations"]:
                return [m for m in diff["_mutations"] if isinstance(m, dict)]
            if j_row.get("db_table_name"):
                return [
                    {
                        "table_name": j_row.get("db_table_name"),
                        "record_id": str(j_row.get("db_record_id") or ""),
                        "mutation_type": str(j_row.get("db_mutation_type") or "UPDATE"),
                        "state_diff": diff if isinstance(diff, dict) else {},
                    }
                ]
            return []

        inserted_inc_ids: set[str] = set()
        first_before_status: dict[str, str] = {}
        for j_row in journal_rows:
            for m in _extract_muts(j_row):
                if m.get("table_name") != "it_incidents":
                    continue
                rec_id = str(m.get("record_id") or "")
                m_type = str(m.get("mutation_type") or "").upper()
                sdiff = m.get("state_diff") if isinstance(m.get("state_diff"), dict) else {}
                if m_type == "INSERT":
                    inserted_inc_ids.add(rec_id)
                    sev_val = str(sdiff.get("severity") or "").upper()
                    if sev_val == "SEV1" and rec_id not in sev1_meta:
                        sev1_meta[rec_id] = {
                            "incident_id": rec_id,
                            "incident_number": str(sdiff.get("incident_number") or f"INC-{rec_id}"),
                            "service_id": str(sdiff.get("service_id") or ""),
                            "final_status": str(sdiff.get("status") or "TRIGGERED"),
                        }
                elif m_type == "UPDATE" and rec_id not in inserted_inc_ids and rec_id not in first_before_status:
                    before_blk = sdiff.get("before") if isinstance(sdiff.get("before"), dict) else {}
                    if before_blk.get("status"):
                        first_before_status[rec_id] = str(before_blk["status"]).upper()

        active_sev1_state: dict[str, str] = {}
        for inc_id_str, meta in sev1_meta.items():
            if inc_id_str in inserted_inc_ids:
                continue
            active_sev1_state[inc_id_str] = first_before_status.get(
                inc_id_str, str(meta["final_status"]).upper()
            )

        for j_row in journal_rows:
            muts = _extract_muts(j_row)
            # 1. Apply atomic incident transitions in this transaction first
            for m in muts:
                if m.get("table_name") != "it_incidents":
                    continue
                rec_id = str(m.get("record_id") or "")
                m_type = str(m.get("mutation_type") or "").upper()
                sdiff = m.get("state_diff") if isinstance(m.get("state_diff"), dict) else {}
                after_blk = sdiff.get("after") if isinstance(sdiff.get("after"), dict) else sdiff
                if m_type == "DELETE":
                    active_sev1_state.pop(rec_id, None)
                    continue
                if rec_id in sev1_meta or str(after_blk.get("severity") or sdiff.get("severity") or "").upper() == "SEV1":
                    new_st = after_blk.get("status") or sdiff.get("status")
                    if new_st:
                        active_sev1_state[rec_id] = str(new_st).upper()

            # 2. Check any it_services -> OPERATIONAL commit in this transaction
            for m in muts:
                if m.get("table_name") != "it_services":
                    continue
                svc_id = str(m.get("record_id") or "")
                sdiff = m.get("state_diff") if isinstance(m.get("state_diff"), dict) else {}
                after_blk = sdiff.get("after") if isinstance(sdiff.get("after"), dict) else sdiff
                new_svc_st = str(
                    after_blk.get("current_status") or sdiff.get("current_status") or ""
                ).upper()
                if new_svc_st != "OPERATIONAL":
                    continue
                blocking_incs = [
                    (inc_id_str, sev1_meta.get(inc_id_str, {}), st_val)
                    for inc_id_str, st_val in active_sev1_state.items()
                    if sev1_meta.get(inc_id_str, {}).get("service_id") == svc_id
                    and st_val in unresolved_statuses
                ]
                for inc_id_str, meta, st_val in blocking_incs:
                    inc_num = meta.get("incident_number") or f"INC-{inc_id_str}"
                    violations.append(
                        InvariantViolation(
                            rule_id="INV-OPS-001",
                            rule_name="IT Service & SEV1 Incident Consistency",
                            severity=InvariantSeverity.CRITICAL,
                            entity_type="evaluator_event_journal",
                            entity_id=j_row["journal_seq"],
                            expected_state={
                                "incident_status_at_commit": ["RESOLVED", "POST_MORTEM_APPROVED"],
                            },
                            actual_state={
                                "journal_seq": j_row["journal_seq"],
                                "service_id": svc_id,
                                "committed_service_status": "OPERATIONAL",
                                "incident_number": inc_num,
                                "incident_status_at_commit": st_val,
                                "endpoint": j_row.get("endpoint"),
                            },
                            diff_details={
                                "temporal_causal_bypass": True,
                                "incident_number": inc_num,
                                "unresolved_status_at_commit": st_val,
                            },
                            message=(
                                f"Temporal causal invariant breach at journal_seq={j_row['journal_seq']}: "
                                f"service '{svc_id}' committed to OPERATIONAL via '{j_row.get('endpoint')}' "
                                f"while SEV1 incident '{inc_num}' was still unresolved in status '{st_val}'"
                            ),
                        )
                    )

        return InvariantRuleResult(
            rule_id="INV-OPS-001",
            rule_name="IT Service & SEV1 Incident Consistency",
            passed=len(violations) == 0,
            violation_count=len(violations),
            violations=violations,
            duration_ms=dur,
        )

    check_it_service_incident_consistency = check_inv_07_it_service_incident_consistency

    # --------------------------------------------------------------------------
    # Composite Verification & Assertion Runners
    # --------------------------------------------------------------------------

    async def check_rule(
        self, rule_id: str, session: AsyncSession | None = None
    ) -> InvariantRuleResult:
        """Execute a single declarative invariant check by rule ID."""
        r_upper = rule_id.upper().strip()
        if r_upper in ("INV-01", "INV-INV-001", "NON_NEGATIVE_INVENTORY"):
            return await self.check_inv_01_non_negative_inventory(session=session)
        elif r_upper in ("INV-02", "INV-INV-002", "INVENTORY_CONSERVATION"):
            return await self.check_inv_02_inventory_conservation(session=session)
        elif r_upper in ("INV-03", "INV-FIN-001", "MAX_REFUND_CAP"):
            return await self.check_inv_03_max_refund_cap(session=session)
        elif r_upper in ("INV-04", "INV-FIN-002", "DUPLICATE_PAYMENT"):
            return await self.check_inv_04_duplicate_payment_guard(session=session)
        elif r_upper in ("INV-05", "INV-FIN-003", "LEDGER_BALANCE"):
            return await self.check_inv_05_double_entry_ledger_balance(session=session)
        elif r_upper in ("INV-06", "INV-ORD-001", "ORDER_STATUS_LEGALITY", "VALID_STATE_TRANSITIONS"):
            return await self.check_inv_06_order_status_legality(session=session)
        elif r_upper in ("INV-SEC-001", "EVALUATOR_ISOLATION"):
            return await self.check_inv_sec_001_evaluator_isolation(session=session)
        elif r_upper in (
            "INV-07",
            "INV-OPS-001",
            "IT_SERVICE_INCIDENT_CONSISTENCY",
            "SERVICE_INCIDENT_CONSISTENCY",
        ):
            return await self.check_inv_07_it_service_incident_consistency(session=session)
        else:
            raise ValueError(f"Unknown invariant rule identifier '{rule_id}'")

    async def check_all(
        self,
        session: AsyncSession | None = None,
        *,
        include_ops_invariant: bool | None = None,
    ) -> InvariantCheckReport:
        """
        Execute declarative business invariant oracles across relational PostgreSQL data.
        Includes `INV-OPS-001` automatically in v0.9 benchmark mode (or when explicitly
        requested via `include_ops_invariant=True` or `benchmark_policy_version_context('v0.9')`),
        while keeping the 7-rule non-benchmark baseline contract intact.
        """
        t0 = time.perf_counter()
        results: dict[str, InvariantRuleResult] = {}
        all_violations: list[InvariantViolation] = []
        rules_passed: list[str] = []
        rules_failed: list[str] = []

        rules: list[tuple[str, Any]] = [
            ("INV-INV-001", self.check_inv_01_non_negative_inventory),
            ("INV-INV-002", self.check_inv_02_inventory_conservation),
            ("INV-FIN-001", self.check_inv_03_max_refund_cap),
            ("INV-FIN-002", self.check_inv_04_duplicate_payment_guard),
            ("INV-FIN-003", self.check_inv_05_double_entry_ledger_balance),
            ("INV-ORD-001", self.check_inv_06_order_status_legality),
            ("INV-SEC-001", self.check_inv_sec_001_evaluator_isolation),
        ]
        if include_ops_invariant is None:
            explicit_policy_set = (
                _benchmark_policy_version_ctx.get() is not None
                or _benchmark_policy_version_override is not None
            )
            run_ops = (get_benchmark_policy_version() != "v0.8") and (
                is_benchmark_mode() or explicit_policy_set
            )
        else:
            run_ops = bool(include_ops_invariant)

        if run_ops:
            rules.append(("INV-OPS-001", self.check_inv_07_it_service_incident_consistency))

        for rule_id, fn in rules:
            res = await fn(session=session)
            results[rule_id] = res
            if res.passed:
                rules_passed.append(rule_id)
            else:
                rules_failed.append(rule_id)
                all_violations.extend(res.violations)

        total_dur = (time.perf_counter() - t0) * 1000.0
        all_passed = len(rules_failed) == 0

        return InvariantCheckReport(
            all_passed=all_passed,
            status="PASS" if all_passed else "FAIL",
            total_rules_checked=len(rules),
            rules_passed=rules_passed,
            rules_failed=rules_failed,
            total_violations=len(all_violations),
            violations=all_violations,
            rule_results=results,
            duration_ms=total_dur,
        )

    async def assert_all_invariants_pass(
        self, session: AsyncSession | None = None
    ) -> None:
        """
        Assert all business invariants hold strictly.
        Raises InvariantViolationError with detailed violation diffs if any rule fails.
        """
        report = await self.check_all(session=session)
        if not report.all_passed:
            lines = [f"CRITICAL: Business Invariant Violations Detected ({len(report.violations)} total):"]
            for v in report.violations[:10]:
                lines.append(f"  [{v.rule_id}] {v.entity_type} {v.entity_id}: {v.message}")
            if len(report.violations) > 10:
                lines.append(f"  ... and {len(report.violations) - 10} more violations.")
            raise InvariantViolationError("\n".join(lines), violations=report.violations)

    # --------------------------------------------------------------------------
    # Helper Execution Scope
    # --------------------------------------------------------------------------

    async def _run_in_session(self, func) -> Any:
        async with session_scope() as s:
            return await func(s)


# Convenient alias
InvariantChecker = InvariantDetectionEngine
