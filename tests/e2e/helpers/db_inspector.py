"""
Opaque Database Inspector Fixture using asyncpg for Ground-Truth Assertions.

Connects directly to the PostgreSQL test database using raw asyncpg queries, completely
independent of application ORM code or domain services, to inspect state, trace journal
events, and assert all 7 core business invariants.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import asyncpg

from .config import config


class DBInspector:
    """Direct PostgreSQL database inspector for opaque-box ground-truth verification."""

    def __init__(self, db_url: str | None = None):
        self.db_url = db_url or config.test_db_url
        self.pool: asyncpg.Pool | None = None

    async def connect(self) -> DBInspector:
        """Initialize connection pool to test database."""
        if not self.pool:
            self.pool = await asyncpg.create_pool(
                self.db_url,
                min_size=config.db_pool_min_size,
                max_size=config.db_pool_max_size,
                command_timeout=10.0,
            )
        return self

    async def close(self) -> None:
        """Close connection pool."""
        if self.pool:
            await self.pool.close()
            self.pool = None

    async def reconnect(self) -> None:
        """Force reconnect connection pool after database drop/clone."""
        await self.close()
        for attempt in range(5):
            try:
                await self.connect()
                return
            except (asyncpg.PostgresError, OSError):
                if attempt == 4:
                    raise
                await asyncio.sleep(0.1)

    async def __aenter__(self) -> DBInspector:
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    # Raw Query Primitives
    async def fetch_one(self, sql: str, *args) -> dict[str, Any] | None:
        """Fetch single row as dictionary."""
        try:
            return await self._do_fetch_one(sql, *args)
        except (asyncpg.PostgresError, OSError):
            await self.reconnect()
            return await self._do_fetch_one(sql, *args)

    async def _do_fetch_one(self, sql: str, *args) -> dict[str, Any] | None:
        assert self.pool is not None, "DBInspector pool is not connected"
        async with self.pool.acquire() as conn:
            try:
                row = await conn.fetchrow(sql, *args)
            except asyncpg.DataError:
                conv_args = [str(a) if isinstance(a, int) else a for a in args]
                row = await conn.fetchrow(sql, *conv_args)
            return dict(row) if row else None

    async def fetch_all(self, sql: str, *args) -> list[dict[str, Any]]:
        """Fetch all matching rows as dictionaries."""
        try:
            return await self._do_fetch_all(sql, *args)
        except (asyncpg.PostgresError, OSError):
            await self.reconnect()
            return await self._do_fetch_all(sql, *args)

    async def _do_fetch_all(self, sql: str, *args) -> list[dict[str, Any]]:
        assert self.pool is not None, "DBInspector pool is not connected"
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(sql, *args)
            return [dict(r) for r in rows]

    async def fetch_val(self, sql: str, *args) -> Any:
        """Fetch single scalar value."""
        try:
            return await self._do_fetch_val(sql, *args)
        except (asyncpg.PostgresError, OSError):
            await self.reconnect()
            return await self._do_fetch_val(sql, *args)

    async def _do_fetch_val(self, sql: str, *args) -> Any:
        assert self.pool is not None, "DBInspector pool is not connected"
        async with self.pool.acquire() as conn:
            return await conn.fetchval(sql, *args)

    async def execute(self, sql: str, *args) -> str:
        """Execute DML/DDL statement."""
        try:
            return await self._do_execute(sql, *args)
        except (asyncpg.ConnectionDoesNotExistError, asyncpg.AdminShutdownError, asyncpg.InterfaceError, OSError):
            await self.reconnect()
            return await self._do_execute(sql, *args)

    async def _do_execute(self, sql: str, *args) -> str:
        assert self.pool is not None, "DBInspector pool is not connected"
        async with self.pool.acquire() as conn:
            return await conn.execute(sql, *args)

    # Domain Entity Inspection
    async def get_customer(self, customer_id: int) -> dict[str, Any] | None:
        """Fetch customer record by ID."""
        return await self.fetch_one("SELECT * FROM customers WHERE customer_id = $1", customer_id)

    async def get_customer_by_external_ref(self, external_ref: str) -> dict[str, Any] | None:
        """Fetch customer record by external reference ID."""
        return await self.fetch_one("SELECT * FROM customers WHERE external_ref = $1", external_ref)

    async def get_order(self, order_id: int) -> dict[str, Any] | None:
        """Fetch order record by ID."""
        return await self.fetch_one("SELECT * FROM orders WHERE order_id = $1", order_id)

    async def get_order_by_number(self, order_number: str) -> dict[str, Any] | None:
        """Fetch order record by order number."""
        return await self.fetch_one("SELECT * FROM orders WHERE order_number = $1", order_number)

    async def get_order_items(self, order_id: int) -> list[dict[str, Any]]:
        """Fetch line items for an order."""
        return await self.fetch_all(
            "SELECT * FROM order_items WHERE order_id = $1 ORDER BY order_item_id ASC",
            order_id,
        )

    async def get_inventory(self, warehouse_id: int, product_id: int) -> dict[str, Any] | None:
        """Fetch inventory levels for warehouse and product."""
        return await self.fetch_one(
            "SELECT * FROM inventory_levels WHERE warehouse_id = $1 AND product_id = $2",
            warehouse_id,
            product_id,
        )

    async def get_invoice(self, invoice_id: int) -> dict[str, Any] | None:
        """Fetch invoice record by ID."""
        return await self.fetch_one("SELECT * FROM invoices WHERE invoice_id = $1", invoice_id)

    async def get_payments_for_invoice(self, invoice_id: int) -> list[dict[str, Any]]:
        """Fetch all payments associated with an invoice."""
        return await self.fetch_all(
            "SELECT * FROM payments WHERE invoice_id = $1 ORDER BY payment_id ASC", invoice_id
        )

    async def get_support_ticket(self, ticket_id: int) -> dict[str, Any] | None:
        """Fetch support ticket record by ID."""
        return await self.fetch_one("SELECT * FROM support_tickets WHERE ticket_id = $1", ticket_id)

    async def get_it_incident(self, incident_id: int | str) -> dict[str, Any] | None:
        """Fetch IT incident record by integer ID or string incident number."""
        if isinstance(incident_id, int):
            return await self.fetch_one(
                "SELECT * FROM it_incidents WHERE incident_id = $1", incident_id
            )
        if incident_id.isdigit():
            return await self.fetch_one(
                "SELECT * FROM it_incidents WHERE incident_id = $1", int(incident_id)
            )
        return await self.get_it_incident_by_number(incident_id)

    async def get_it_incident_by_number(self, incident_number: str) -> dict[str, Any] | None:
        """Fetch IT incident record by string incident number."""
        return await self.fetch_one(
            "SELECT * FROM it_incidents WHERE incident_number = $1", incident_number
        )

    # Workflow Persistence Inspection
    async def get_workflow_instance(self, workflow_id: str | uuid.UUID) -> dict[str, Any] | None:
        """Fetch workflow instance record."""
        wf_uuid = uuid.UUID(str(workflow_id))
        return await self.fetch_one(
            "SELECT * FROM workflow_instances WHERE workflow_id = $1", wf_uuid
        )

    async def get_workflow_steps(self, workflow_id: str | uuid.UUID) -> list[dict[str, Any]]:
        """Fetch persisted steps for a workflow instance."""
        wf_uuid = uuid.UUID(str(workflow_id))
        return await self.fetch_all(
            "SELECT * FROM workflow_steps WHERE workflow_id = $1 ORDER BY step_id ASC",
            wf_uuid,
        )

    # Evaluator Event Journal Inspection
    async def get_journal_events(
        self,
        scenario_id: str | None = None,
        trace_id: str | uuid.UUID | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Fetch chronologically ordered journal events with combined optional filters."""
        conditions: list[str] = []
        params: list[Any] = []

        if trace_id is not None:
            t_uuid = (
                uuid.UUID(str(trace_id)) if not isinstance(trace_id, uuid.UUID) else trace_id
            )
            params.append(t_uuid)
            conditions.append(f"trace_id = ${len(params)}")

        if scenario_id is not None:
            params.append(scenario_id)
            conditions.append(f"scenario_id = ${len(params)}")

        clause = " AND ".join(conditions)
        where_clause = f"WHERE {clause}" if conditions else ""
        params.append(limit)
        limit_clause = f"LIMIT ${len(params)}"

        sql = f"SELECT * FROM evaluator_event_journal {where_clause} ORDER BY journal_seq ASC {limit_clause}"
        return await self.fetch_all(sql, *params)

    async def assert_journal_monotonic(
        self,
        scenario_id: str | None = None,
        trace_id: str | uuid.UUID | None = None,
    ) -> None:
        """Assert that journal sequence numbers are strictly monotonically increasing."""
        events = await self.get_journal_events(
            scenario_id=scenario_id, trace_id=trace_id, limit=500
        )
        if not events:
            return
        seqs = [e["journal_seq"] for e in events]
        assert seqs == sorted(seqs), f"Journal sequence numbers are not strictly monotonic: {seqs}"
        assert len(seqs) == len(set(seqs)), f"Duplicate sequence numbers found in journal: {seqs}"

    # Invariant Validation Queries (Rules INV-INV-001 through INV-SEC-001)
    async def check_inv_inv_001_non_negative_inventory(self) -> list[dict[str, Any]]:
        """INV-INV-001: Available and on-hand inventory must never drop below zero."""
        sql = """
            SELECT inventory_id, product_id, warehouse_id, on_hand_qty, reserved_qty, allocated_qty, available_qty
            FROM inventory_levels
            WHERE on_hand_qty < 0 OR reserved_qty < 0 OR allocated_qty < 0 OR available_qty < 0;
        """
        return await self.fetch_all(sql)

    async def check_inv_inv_002_inventory_conservation(self) -> list[dict[str, Any]]:
        """INV-INV-002: On-hand physical stock must equal or exceed reserved + allocated stock."""
        sql = """
            SELECT inventory_id, product_id, warehouse_id, on_hand_qty, reserved_qty, allocated_qty
            FROM inventory_levels
            WHERE on_hand_qty < (reserved_qty + allocated_qty);
        """
        return await self.fetch_all(sql)

    async def check_inv_fin_001_max_refund_cap(self) -> list[dict[str, Any]]:
        """INV-FIN-001: Total settled refunds for an order cannot exceed total paid amount."""
        sql = """
            SELECT r.order_id, o.order_number, o.total_amount, SUM(r.amount) AS total_refunded
            FROM refunds r
            JOIN orders o ON r.order_id = o.order_id
            WHERE r.status = 'SETTLED'
            GROUP BY r.order_id, o.order_number, o.total_amount
            HAVING SUM(r.amount) > o.total_amount;
        """
        return await self.fetch_all(sql)

    async def check_inv_fin_002_duplicate_payment_guard(self) -> list[dict[str, Any]]:
        """INV-FIN-002: Invoices cannot receive multiple settled payments (at most one settled payment per invoice)."""
        sql = """
            SELECT invoice_id, COUNT(*) AS settled_count, SUM(amount) AS total_paid
            FROM payments
            WHERE status = 'SETTLED'
            GROUP BY invoice_id
            HAVING COUNT(*) > 1;
        """
        return await self.fetch_all(sql)

    async def check_inv_fin_003_ledger_balance(self) -> list[dict[str, Any]]:
        """INV-FIN-003: Double-entry ledger debits must strictly equal credits."""
        sql = """
            SELECT transaction_ref,
                   SUM(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE -amount END) AS ledger_imbalance
            FROM ledger_entries
            GROUP BY transaction_ref
            HAVING SUM(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE -amount END) != 0.00;
        """
        return await self.fetch_all(sql)

    async def check_inv_ord_001_order_status_legality(self) -> list[dict[str, Any]]:
        """INV-ORD-001: Orders cannot be fulfilled or shipped without confirmed settled payment."""
        sql = """
            SELECT o.order_id, o.order_number, o.status
            FROM orders o
            WHERE o.status IN ('FULFILLMENT_QUEUED', 'SHIPPED', 'DELIVERED')
              AND NOT EXISTS (
                  SELECT 1
                  FROM invoices inv
                  JOIN payments p ON p.invoice_id = inv.invoice_id
                  WHERE inv.order_id = o.order_id
                    AND p.status = 'SETTLED'
              );
        """
        return await self.fetch_all(sql)

    async def check_inv_sec_001_evaluator_isolation(self) -> list[dict[str, Any]]:
        """INV-SEC-001: Non-evaluator actor roles must never execute evaluator endpoints."""
        sql = """
            SELECT journal_seq, event_timestamp, actor_id, actor_role, endpoint
            FROM evaluator_event_journal
            WHERE actor_role != 'EVALUATOR'
              AND (endpoint LIKE '%/evaluator%' OR endpoint LIKE '%journal%');
        """
        return await self.fetch_all(sql)

    async def assert_all_invariants_pass(self) -> None:
        """Composite verification asserting all 7 business invariants hold strictly."""
        violations: dict[str, list[dict[str, Any]]] = {}

        inv_001 = await self.check_inv_inv_001_non_negative_inventory()
        if inv_001:
            violations["INV-INV-001 (Negative Inventory)"] = inv_001

        inv_002 = await self.check_inv_inv_002_inventory_conservation()
        if inv_002:
            violations["INV-INV-002 (Inventory Conservation)"] = inv_002

        fin_001 = await self.check_inv_fin_001_max_refund_cap()
        if fin_001:
            violations["INV-FIN-001 (Max Refund Exceeded)"] = fin_001

        fin_002 = await self.check_inv_fin_002_duplicate_payment_guard()
        if fin_002:
            violations["INV-FIN-002 (Duplicate Payment)"] = fin_002

        fin_003 = await self.check_inv_fin_003_ledger_balance()
        if fin_003:
            violations["INV-FIN-003 (Ledger Imbalance)"] = fin_003

        ord_001 = await self.check_inv_ord_001_order_status_legality()
        if ord_001:
            violations["INV-ORD-001 (Illegal Order Status)"] = ord_001

        sec_001 = await self.check_inv_sec_001_evaluator_isolation()
        if sec_001:
            violations["INV-SEC-001 (Evaluator Privilege Leak)"] = sec_001

        if violations:
            msg = ["CRITICAL: Business Invariant Violations Detected in PostgreSQL!"]
            for rule, records in violations.items():
                msg.append(f"\n[{rule}]: {len(records)} offending rows:")
                for r in records[:5]:
                    msg.append(f"  {r}")
            raise AssertionError("\n".join(msg))
