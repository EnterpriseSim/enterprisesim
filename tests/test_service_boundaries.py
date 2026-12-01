"""Concurrency tests for oversell prevention, duplicate payment races, and cross-service transaction boundaries."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from uuid import uuid4

import pytest
from fastmcp import Client
from httpx import AsyncClient
from sqlalchemy import select

from enterprisesim.business.billing import BillingService
from enterprisesim.business.customers import CustomerService
from enterprisesim.business.inventory import InventoryService
from enterprisesim.business.itops import ITOpsService
from enterprisesim.business.orders import OrderService
from enterprisesim.business.support import SupportService
from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    DuplicatePaymentError,
    ExcessiveRefundError,
    InsufficientStockError,
    InvalidStateTransitionError,
    UnbalancedLedgerError,
    ValidationError,
)
from enterprisesim.core.models import (
    AddressType,
    CustomerStatus,
    IncidentSeverity,
    IncidentStatus,
    InventoryLevel,
    LedgerAccount,
    LedgerEntryType,
    Order,
    OrderStatus,
    Payment,
    PaymentMethod,
    Refund,
    ServiceStatus,
    SupportTicket,
    TicketCategory,
    TicketStatus,
)
from tests.e2e.helpers.db_inspector import DBInspector

# ------------------------------------------------------------------
# 1. Adversarial Concurrent Inventory Reservation & Oversell Stress
# ------------------------------------------------------------------


class TestAdversarialInventoryConcurrency:
    """Stress-tests pessimistic row locking and oversell prevention under high concurrency."""

    async def test_concurrent_single_unit_oversell_race(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """
        Adversarial scenario:
        - 10 units physically available in warehouse WH-MAIN.
        - 25 concurrent coroutines simultaneously attempt to reserve 1 unit each.
        - Strict invariant: Exactly 10 must succeed, exactly 15 must raise InsufficientStockError.
        - Raw database state: available_qty MUST be exactly 0, reserved_qty MUST be exactly 10.
        - available_qty MUST Never drop below zero.
        """
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        # Reset inventory to exact initial test state: 10 on hand, 0 reserved, 0 allocated
        async with session_scope() as s:
            inv = await s.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            inv.on_hand_qty = 10
            inv.reserved_qty = 0
            inv.allocated_qty = 0

        inv_service = InventoryService()

        # Launch 25 concurrent reservation attempts
        concurrency = 25
        tasks = [
            inv_service.reserve_stock(product_id=prod_id, warehouse_id=wh_id, quantity=1)
            for _ in range(concurrency)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        successes = [r for r in results if not isinstance(r, Exception)]
        insufficient_errors = [r for r in results if isinstance(r, InsufficientStockError)]
        unexpected_errors = [
            r
            for r in results
            if isinstance(r, Exception) and not isinstance(r, InsufficientStockError)
        ]

        assert len(unexpected_errors) == 0, (
            f"Unexpected exceptions during reservation: {unexpected_errors}"
        )
        assert len(successes) == 10, (
            f"Expected exactly 10 successful reservations, got {len(successes)}"
        )
        assert len(insufficient_errors) == 15, (
            f"Expected 15 rejections, got {len(insufficient_errors)}"
        )

        # Ground-truth raw database verification
        raw_inv = await db_inspector.get_inventory(wh_id, prod_id)
        assert raw_inv is not None
        assert raw_inv["on_hand_qty"] == 10
        assert raw_inv["reserved_qty"] == 10
        assert raw_inv["allocated_qty"] == 0
        assert raw_inv["available_qty"] == 0
        assert raw_inv["available_qty"] >= 0

        # Run independent inspector invariant rules
        assert await db_inspector.check_inv_inv_001_non_negative_inventory() == []
        assert await db_inspector.check_inv_inv_002_inventory_conservation() == []

    async def test_concurrent_multi_unit_reservation_race(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """
        Adversarial scenario:
        - 20 units physically available.
        - 15 concurrent coroutines each attempt to reserve 3 units (total demand = 45 units).
        - Exactly 6 coroutines can succeed (6 * 3 = 18 units reserved).
        - 9 coroutines must fail with InsufficientStockError (only 2 units left, which is < 3).
        - Raw database state: reserved_qty == 18, available_qty == 2.
        """
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        async with session_scope() as s:
            inv = await s.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            inv.on_hand_qty = 20
            inv.reserved_qty = 0
            inv.allocated_qty = 0

        inv_service = InventoryService()
        tasks = [
            inv_service.reserve_stock(product_id=prod_id, warehouse_id=wh_id, quantity=3)
            for _ in range(15)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        successes = [r for r in results if not isinstance(r, Exception)]
        failures = [r for r in results if isinstance(r, InsufficientStockError)]

        assert len(successes) == 6, f"Expected 6 successes, got {len(successes)}"
        assert len(failures) == 9, f"Expected 9 InsufficientStockError, got {len(failures)}"

        raw_inv = await db_inspector.get_inventory(wh_id, prod_id)
        assert raw_inv["reserved_qty"] == 18
        assert raw_inv["available_qty"] == 2
        assert raw_inv["available_qty"] >= 0

    async def test_concurrent_interleaved_inventory_mutations(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """
        Adversarial scenario:
        High concurrency with mixed operations:
        - Start: on_hand=100, reserved=30, allocated=10
        - 30 concurrent coroutines performing random mixed operations:
          - 10 reserve(1)
          - 5 release(1)
          - 5 allocate(1)
          - 5 fulfill_shipment(1)
          - 5 adjust_stock(+2)
        - Invariant: at no point during or after execution can any quantity become negative
          or violate on_hand >= reserved + allocated.
        """
        prod_id = seeded_catalog["product_id"]
        wh_id = seeded_catalog["warehouse_id"]

        async with session_scope() as s:
            inv = await s.scalar(
                select(InventoryLevel).where(
                    InventoryLevel.product_id == prod_id,
                    InventoryLevel.warehouse_id == wh_id,
                )
            )
            inv.on_hand_qty = 100
            inv.reserved_qty = 30
            inv.allocated_qty = 10

        inv_service = InventoryService()

        tasks = []
        for _ in range(10):
            tasks.append(inv_service.reserve_stock(prod_id, wh_id, 1))
        for _ in range(5):
            tasks.append(inv_service.release_stock(prod_id, wh_id, 1))
        for _ in range(5):
            tasks.append(inv_service.allocate_stock(prod_id, wh_id, 1))
        for _ in range(5):
            tasks.append(inv_service.fulfill_shipment(prod_id, wh_id, 1))
        for _ in range(5):
            tasks.append(inv_service.adjust_stock(prod_id, wh_id, 2, "Concurrent freight restock"))

        results = await asyncio.gather(*tasks, return_exceptions=True)
        # Verify no unhandled internal crashes (every result is either InventoryLevel or expected domain error)
        for r in results:
            if isinstance(r, Exception):
                assert isinstance(r, (InsufficientStockError, BusinessRuleViolationError))

        # Check raw database state
        raw_inv = await db_inspector.get_inventory(wh_id, prod_id)
        assert raw_inv["on_hand_qty"] >= 0
        assert raw_inv["reserved_qty"] >= 0
        assert raw_inv["allocated_qty"] >= 0
        assert raw_inv["available_qty"] >= 0
        assert raw_inv["on_hand_qty"] >= (raw_inv["reserved_qty"] + raw_inv["allocated_qty"])

        assert await db_inspector.check_inv_inv_001_non_negative_inventory() == []
        assert await db_inspector.check_inv_inv_002_inventory_conservation() == []


# ------------------------------------------------------------------
# 2. Adversarial Payment Races & Duplicate Settlement Idempotency
# ------------------------------------------------------------------


class TestAdversarialPaymentAndBillingConcurrency:
    """Stress-tests payment idempotency, duplicate prevention, and refund cap invariants under race conditions."""

    async def test_concurrent_duplicate_payment_same_idempotency_key(
        self, clean_db, db_inspector: DBInspector
    ):
        """
        Adversarial scenario:
        - 15 concurrent payment requests hit the server with the SAME idempotency key for an invoice.
        - Exact invariant: Only 1 actual payment record is inserted into the payments table in PostgreSQL.
        - The invoice paid_amount equals the single payment amount ($750.00), Never $11,250.00.
        - Invoice status becomes PAID.
        """
        cust_service = CustomerService()
        billing_service = BillingService()
        from enterprisesim.business.billing import STANDARD_CHART_OF_ACCOUNTS

        async with session_scope() as s:
            for acc_id, (acc_name, acc_type) in STANDARD_CHART_OF_ACCOUNTS.items():
                acc = await s.scalar(
                    select(LedgerAccount).where(LedgerAccount.account_id == acc_id)
                )
                if not acc:
                    s.add(
                        LedgerAccount(
                            account_id=acc_id,
                            account_name=acc_name,
                            account_type=acc_type,
                            balance=Decimal("0.00"),
                        )
                    )

        cust = await cust_service.create_customer(
            first_name="Racer", last_name="Customer", email="racer.cust@example.com"
        )
        invoice = await billing_service.create_invoice(
            customer_id=cust.customer_id,
            subtotal=Decimal("750.00"),
            tax_amount=Decimal("0.00"),
        )

        idemp_key = f"IDEMP-RACE-{uuid4().hex[:12].upper()}"

        # 15 concurrent calls with same key
        tasks = [
            billing_service.record_payment(
                invoice_id=invoice.invoice_id,
                amount=Decimal("750.00"),
                payment_method=PaymentMethod.CREDIT_CARD,
                idempotency_key=idemp_key,
            )
            for _ in range(15)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # All calls should resolve to a valid Payment object without throwing internal unhandled crashes
        payments = [r for r in results if isinstance(r, Payment)]
        errors = [r for r in results if isinstance(r, Exception)]
        assert len(errors) == 0, f"Unexpected errors in idempotent concurrent payment: {errors}"
        assert len(payments) == 15

        # All 15 results reference the exact same payment_id and payment_ref
        payment_refs = {p.payment_ref for p in payments}
        assert len(payment_refs) == 1, f"Expected 1 unique payment_ref, got: {payment_refs}"

        # Raw DB ground truth verification: exactly ONE row in payments table
        db_payments = await db_inspector.get_payments_for_invoice(invoice.invoice_id)
        assert len(db_payments) == 1, f"Expected 1 payment in DB, found {len(db_payments)}"
        assert Decimal(str(db_payments[0]["amount"])) == Decimal("750.00")

        # Invoice paid amount in DB
        db_invoice = await db_inspector.get_invoice(invoice.invoice_id)
        assert Decimal(str(db_invoice["paid_amount"])) == Decimal("750.00")
        assert db_invoice["status"] == "PAID"

        # Check raw duplicate payment guard
        assert await db_inspector.check_inv_fin_002_duplicate_payment_guard() == []

    async def test_concurrent_payments_competing_to_overpay_invoice(
        self, clean_db, db_inspector: DBInspector
    ):
        """
        Adversarial scenario:
        - Invoice total = $100.00.
        - 10 concurrent payment requests with UNIQUE idempotency keys, each paying $40.00.
        - Total attempted = $400.00.
        - Exact invariant: At most 2 payments can succeed (2 * $40 = $80).
        - The 3rd and subsequent payments would exceed remaining balance ($20 left), so they MUST fail with DuplicatePaymentError.
        - Database paid_amount MUST Never exceed $100.00.
        """
        cust_service = CustomerService()
        billing_service = BillingService()
        from enterprisesim.business.billing import STANDARD_CHART_OF_ACCOUNTS

        async with session_scope() as s:
            for acc_id, (acc_name, acc_type) in STANDARD_CHART_OF_ACCOUNTS.items():
                acc = await s.scalar(
                    select(LedgerAccount).where(LedgerAccount.account_id == acc_id)
                )
                if not acc:
                    s.add(
                        LedgerAccount(
                            account_id=acc_id,
                            account_name=acc_name,
                            account_type=acc_type,
                            balance=Decimal("0.00"),
                        )
                    )

        cust = await cust_service.create_customer(
            first_name="Overpay", last_name="Tester", email="overpay.tester@example.com"
        )
        invoice = await billing_service.create_invoice(
            customer_id=cust.customer_id,
            subtotal=Decimal("100.00"),
            tax_amount=Decimal("0.00"),
        )

        tasks = [
            billing_service.record_payment(
                invoice_id=invoice.invoice_id,
                amount=Decimal("40.00"),
                payment_method=PaymentMethod.CREDIT_CARD,
                idempotency_key=f"IDEMP-OVERPAY-{i}-{uuid4().hex[:6]}",
            )
            for i in range(10)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        successes = [r for r in results if isinstance(r, Payment)]
        duplicate_errors = [r for r in results if isinstance(r, DuplicatePaymentError)]

        # Exactly 2 succeed ($80), 8 fail because $40 > $20 remaining balance
        assert len(successes) == 2, f"Expected 2 successful payments, got {len(successes)}"
        assert len(duplicate_errors) == 8, (
            f"Expected 8 DuplicatePaymentErrors, got {len(duplicate_errors)}"
        )

        # Verify DB invoice state
        db_inv = await db_inspector.get_invoice(invoice.invoice_id)
        assert Decimal(str(db_inv["paid_amount"])) == Decimal("80.00")
        assert db_inv["status"] == "PARTIALLY_PAID"

    async def test_concurrent_payment_rejected_on_already_paid_invoice(
        self, clean_db, db_inspector: DBInspector
    ):
        """
        Adversarial scenario:
        - Invoice is already fully PAID.
        - 15 concurrent payment attempts arrive simultaneously.
        - Strict invariant: ALL 15 must be rejected with DuplicatePaymentError.
        """
        cust_service = CustomerService()
        billing_service = BillingService()
        from enterprisesim.business.billing import STANDARD_CHART_OF_ACCOUNTS

        async with session_scope() as s:
            for acc_id, (acc_name, acc_type) in STANDARD_CHART_OF_ACCOUNTS.items():
                acc = await s.scalar(
                    select(LedgerAccount).where(LedgerAccount.account_id == acc_id)
                )
                if not acc:
                    s.add(
                        LedgerAccount(
                            account_id=acc_id,
                            account_name=acc_name,
                            account_type=acc_type,
                            balance=Decimal("0.00"),
                        )
                    )

        cust = await cust_service.create_customer(
            first_name="Settled", last_name="Cust", email="settled.cust@example.com"
        )
        invoice = await billing_service.create_invoice(
            customer_id=cust.customer_id,
            subtotal=Decimal("200.00"),
            tax_amount=Decimal("0.00"),
        )
        # Settle invoice
        await billing_service.record_payment(
            invoice_id=invoice.invoice_id,
            amount=Decimal("200.00"),
            idempotency_key="FIRST-FULL-PAYMENT",
        )

        # 15 concurrent payment requests on fully settled invoice
        tasks = [
            billing_service.record_payment(
                invoice_id=invoice.invoice_id,
                amount=Decimal("10.00"),
                idempotency_key=f"EXTRA-PAY-{i}",
            )
            for i in range(15)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for r in results:
            assert isinstance(r, DuplicatePaymentError), (
                f"Expected DuplicatePaymentError, got {type(r)}: {r}"
            )

        # DB must have exactly 1 payment
        db_payments = await db_inspector.get_payments_for_invoice(invoice.invoice_id)
        assert len(db_payments) == 1
        assert Decimal(str(db_payments[0]["amount"])) == Decimal("200.00")

    async def test_concurrent_refund_race_respects_max_refund_cap(
        self, clean_db, seeded_catalog, db_inspector: DBInspector
    ):
        """
        Adversarial scenario (Rule INV-FIN-001):
        - Order with settled payment of $200.00.
        - 10 concurrent refund coroutines attempt to refund $50.00 each (total $500.00).
        - Strict invariant: Exactly 4 refunds can succeed (4 * $50 = $200.00).
        - The remaining 6 must be rejected with ExcessiveRefundError.
        - Raw database: sum of settled refunds in PostgreSQL strictly equals $200.00.
        """
        cust_service = CustomerService()
        order_service = OrderService()
        billing_service = BillingService()
        from enterprisesim.business.billing import STANDARD_CHART_OF_ACCOUNTS

        async with session_scope() as s:
            for acc_id, (acc_name, acc_type) in STANDARD_CHART_OF_ACCOUNTS.items():
                acc = await s.scalar(
                    select(LedgerAccount).where(LedgerAccount.account_id == acc_id)
                )
                if not acc:
                    s.add(
                        LedgerAccount(
                            account_id=acc_id,
                            account_name=acc_name,
                            account_type=acc_type,
                            balance=Decimal("0.00"),
                        )
                    )

        cust = await cust_service.create_customer(
            first_name="Refund", last_name="Race", email="refund.race@example.com"
        )
        addr = await cust_service.add_customer_address(
            customer_id=cust.customer_id,
            type=AddressType.SHIPPING,
            street1="100 Refund Blvd",
            city="Chicago",
            state="IL",
            postal_code="60601",
        )
        order = await order_service.create_order(
            customer_id=cust.customer_id,
            shipping_address_id=addr.address_id,
            items=[
                {
                    "product_id": seeded_catalog["product_id"],
                    "quantity": 1,
                    "unit_price": Decimal("200.00"),
                }
            ],
            total_discount=Decimal("0.00"),
        )
        # Advance order to PAID
        await order_service.update_order_status(order.order_id, OrderStatus.STOCK_RESERVED)
        await order_service.update_order_status(order.order_id, OrderStatus.PAYMENT_PENDING)
        await order_service.update_order_status(order.order_id, OrderStatus.PAID)

        # Create invoice and payment
        inv = await billing_service.create_invoice(
            customer_id=cust.customer_id,
            order_id=order.order_id,
            subtotal=Decimal("200.00"),
            tax_amount=Decimal("0.00"),
        )
        payment = await billing_service.record_payment(
            invoice_id=inv.invoice_id,
            amount=Decimal("200.00"),
        )

        # 10 concurrent refund requests of $50 each
        tasks = [
            billing_service.process_refund(
                order_id=order.order_id,
                payment_id=payment.payment_id,
                amount=Decimal("50.00"),
                reason="Adversarial concurrent return",
                approved_by=seeded_catalog["employee_id"],
            )
            for _ in range(10)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        successes = [r for r in results if isinstance(r, Refund)]
        excessive_errors = [r for r in results if isinstance(r, ExcessiveRefundError)]

        assert len(successes) == 4, f"Expected 4 successful refunds, got {len(successes)}"
        assert len(excessive_errors) == 6, (
            f"Expected 6 ExcessiveRefundErrors, got {len(excessive_errors)}"
        )

        # Ground truth DB inspection
        raw_refunds = await db_inspector.fetch_all(
            "SELECT SUM(amount) AS total FROM refunds WHERE order_id = $1 AND status = 'SETTLED'",
            order.order_id,
        )
        total_refunded = Decimal(str(raw_refunds[0]["total"]))
        assert total_refunded == Decimal("200.00")

        # Invariant check must pass with zero violations
        assert await db_inspector.check_inv_fin_001_max_refund_cap() == []


# ------------------------------------------------------------------
# 3. Adversarial State Machine Boundary & Illegal Transitions
# ------------------------------------------------------------------


class TestAdversarialStateMachineTransitions:
    """Stress-tests exhaustive state transition matrices across Order, Ticket, Incident, and Customer lifecycles."""

    async def test_order_status_exhaustive_dag_matrix(self, clean_db, seeded_catalog):
        """
        Adversarial exhaustive matrix test:
        Iterates through ALL 11 OrderStatus enum values.
        Tests all valid edges (must transition successfully)
        and invalid transitions (must raise InvalidStateTransitionError or BusinessRuleViolationError).
        Verifies that invalid attempts leave the state in PostgreSQL unchanged (rollback).
        """
        cust_service = CustomerService()
        order_service = OrderService()

        cust = await cust_service.create_customer(
            first_name="DAG", last_name="Tester", email="dag.tester@example.com"
        )
        addr = await cust_service.add_customer_address(
            customer_id=cust.customer_id,
            type=AddressType.SHIPPING,
            street1="123 DAG Way",
            city="Chicago",
            state="IL",
            postal_code="60601",
        )

        # Valid forward DAG edges defined in OrderService
        valid_edges: dict[OrderStatus, set[OrderStatus]] = {
            OrderStatus.DRAFT: {OrderStatus.CREATED, OrderStatus.CANCELLED},
            OrderStatus.CREATED: {OrderStatus.STOCK_RESERVED, OrderStatus.CANCELLED},
            OrderStatus.STOCK_RESERVED: {
                OrderStatus.PAYMENT_PENDING,
                OrderStatus.PAID,
                OrderStatus.CANCELLED,
            },
            OrderStatus.PAYMENT_PENDING: {OrderStatus.PAID, OrderStatus.CANCELLED},
            OrderStatus.PAID: {
                OrderStatus.FULFILLMENT_QUEUED,
                OrderStatus.REFUNDED,
                OrderStatus.PARTIALLY_REFUNDED,
                OrderStatus.CANCELLED,
            },
            OrderStatus.FULFILLMENT_QUEUED: {OrderStatus.SHIPPED, OrderStatus.CANCELLED},
            OrderStatus.SHIPPED: {
                OrderStatus.DELIVERED,
                OrderStatus.REFUNDED,
                OrderStatus.PARTIALLY_REFUNDED,
            },
            OrderStatus.DELIVERED: {OrderStatus.REFUNDED, OrderStatus.PARTIALLY_REFUNDED},
            OrderStatus.PARTIALLY_REFUNDED: {OrderStatus.REFUNDED},
            OrderStatus.CANCELLED: set(),
            OrderStatus.REFUNDED: set(),
        }

        all_statuses = list(OrderStatus)

        # For every origin status, set the order status in DB, then attempt transitions to all target statuses
        for origin in all_statuses:
            # Create a test order
            order = await order_service.create_order(
                customer_id=cust.customer_id,
                shipping_address_id=addr.address_id,
                items=[{"product_id": seeded_catalog["product_id"], "quantity": 1}],
            )
            # Force order to origin status
            async with session_scope() as s:
                ord_db = await s.scalar(select(Order).where(Order.order_id == order.order_id))
                ord_db.status = origin

            for target in all_statuses:
                if target == origin:
                    # Self-transition is a no-op
                    res = await order_service.update_order_status(order.order_id, target)
                    assert res.status == origin
                    continue

                if target in valid_edges[origin]:
                    # Must succeed
                    res = await order_service.update_order_status(order.order_id, target)
                    assert res.status == target
                    # Reset back to origin for next test
                    async with session_scope() as s:
                        ord_db = await s.scalar(
                            select(Order).where(Order.order_id == order.order_id)
                        )
                        ord_db.status = origin
                else:
                    # Must be rejected with InvalidStateTransitionError
                    with pytest.raises(InvalidStateTransitionError):
                        await order_service.update_order_status(order.order_id, target)

                    # Verify status in database did not mutate
                    refreshed = await order_service.get_order(order.order_id)
                    assert refreshed.status == origin, (
                        f"Status unexpectedly mutated from {origin} to {refreshed.status} upon illegal transition to {target}"
                    )

    async def test_ticket_status_exhaustive_dag_matrix(self, clean_db):
        """
        Adversarial scenario:
        Exhaustive test across all 6 SupportTicket statuses.
        Asserts that illegal state jumps (e.g. CLOSED -> IN_PROGRESS, RESOLVED -> ASSIGNED) are rejected.
        """
        cust_service = CustomerService()
        support_service = SupportService()

        cust = await cust_service.create_customer(
            first_name="Ticket", last_name="DAG", email="ticket.dag@example.com"
        )
        ticket = await support_service.create_ticket(
            customer_id=cust.customer_id,
            subject="State machine test ticket",
            category=TicketCategory.ORDER_INQUIRY,
        )

        valid_ticket_edges: dict[TicketStatus, set[TicketStatus]] = {
            TicketStatus.OPEN: {
                TicketStatus.ASSIGNED,
                TicketStatus.IN_PROGRESS,
                TicketStatus.WAITING_ON_CUSTOMER,
                TicketStatus.RESOLVED,
                TicketStatus.CLOSED,
            },
            TicketStatus.ASSIGNED: {
                TicketStatus.IN_PROGRESS,
                TicketStatus.WAITING_ON_CUSTOMER,
                TicketStatus.RESOLVED,
                TicketStatus.CLOSED,
            },
            TicketStatus.IN_PROGRESS: {
                TicketStatus.WAITING_ON_CUSTOMER,
                TicketStatus.RESOLVED,
                TicketStatus.CLOSED,
            },
            TicketStatus.WAITING_ON_CUSTOMER: {
                TicketStatus.IN_PROGRESS,
                TicketStatus.RESOLVED,
                TicketStatus.CLOSED,
            },
            TicketStatus.RESOLVED: {TicketStatus.CLOSED, TicketStatus.OPEN},
            TicketStatus.CLOSED: {TicketStatus.OPEN},
        }

        all_statuses = list(TicketStatus)
        for origin in all_statuses:
            async with session_scope() as s:
                t_db = await s.scalar(
                    select(SupportTicket).where(SupportTicket.ticket_id == ticket.ticket_id)
                )
                t_db.status = origin

            for target in all_statuses:
                if target == origin:
                    res = await support_service.update_ticket_status(ticket.ticket_id, target)
                    assert res.status == origin
                    continue

                if target in valid_ticket_edges[origin]:
                    res = await support_service.update_ticket_status(ticket.ticket_id, target)
                    assert res.status == target
                    # Reset back
                    async with session_scope() as s:
                        t_db = await s.scalar(
                            select(SupportTicket).where(SupportTicket.ticket_id == ticket.ticket_id)
                        )
                        t_db.status = origin
                else:
                    with pytest.raises(InvalidStateTransitionError):
                        await support_service.update_ticket_status(ticket.ticket_id, target)

                    refreshed = await support_service.get_ticket(ticket.ticket_id)
                    assert refreshed.status == origin

    async def test_it_incident_sev1_postmortem_enforcement(self, clean_db, seeded_catalog):
        """
        Adversarial scenario:
        - Declare a SEV1 critical incident (Checkout API failure).
        - Service status degrades to OUTAGE.
        - Advance incident through ACKNOWLEDGED -> INVESTIGATING -> MITIGATED -> RESOLVED -> CLOSED.
        - Attempt to jump to POST_MORTEM_APPROVED WITHOUT root cause: MUST raise ValidationError.
        - Supplying valid root cause allows transition to POST_MORTEM_APPROVED.
        - After RESOLVED, service status MUST be restored to OPERATIONAL.
        """
        it_service = ITOpsService()
        svc_id = seeded_catalog["service_id"]

        inc = await it_service.declare_incident(
            service_id=svc_id,
            severity=IncidentSeverity.SEV1,
            summary="Database pool exhausted on checkout gateway",
        )
        assert inc.severity == IncidentSeverity.SEV1
        assert inc.status == IncidentStatus.TRIGGERED

        # Verify service degraded to OUTAGE
        svc = await it_service.get_service(svc_id)
        assert svc.current_status == ServiceStatus.OUTAGE

        # Assign commander auto-acknowledges
        await it_service.assign_incident(inc.incident_id, seeded_catalog["employee_id"])
        inc_check = await it_service.get_incident(inc.incident_id)
        assert inc_check.status == IncidentStatus.ACKNOWLEDGED

        # Advance through lifecycle
        await it_service.update_incident_status(inc.incident_id, IncidentStatus.INVESTIGATING)
        await it_service.update_incident_status(
            inc.incident_id, IncidentStatus.MITIGATED, mitigation_steps="Scaled pool size"
        )
        await it_service.update_incident_status(inc.incident_id, IncidentStatus.RESOLVED)

        # Service restored to OPERATIONAL
        svc_restored = await it_service.get_service(svc_id)
        assert svc_restored.current_status == ServiceStatus.OPERATIONAL

        # Attempt to approve post-mortem without root cause: MUST raise BusinessRuleViolationError
        with pytest.raises(BusinessRuleViolationError) as exc:
            await it_service.update_incident_status(
                inc.incident_id, IncidentStatus.POST_MORTEM_APPROVED, root_cause=None
            )
        assert "root cause" in str(exc.value).lower()

        # With root cause, succeeds
        approved = await it_service.update_incident_status(
            inc.incident_id,
            IncidentStatus.POST_MORTEM_APPROVED,
            root_cause="Connection pool max size was misconfigured at 5 instead of 100",
        )
        assert approved.status == IncidentStatus.POST_MORTEM_APPROVED
        assert approved.root_cause is not None

    async def test_customer_lifecycle_terminal_immutability(self, clean_db):
        """
        Adversarial scenario:
        - Customer transitions REGISTERED -> KYC_VERIFIED -> ACTIVE -> SUSPENDED -> CHURNED.
        - CHURNED is terminal: cannot transition back to ACTIVE or any other status.
        - Suspended customer cannot have orders created.
        """
        cust_service = CustomerService()
        order_service = OrderService()

        cust = await cust_service.create_customer(
            first_name="Term", last_name="Cust", email="term.cust@example.com"
        )
        addr = await cust_service.add_customer_address(
            customer_id=cust.customer_id,
            type=AddressType.SHIPPING,
            street1="Terminal St",
            city="Chicago",
            state="IL",
            postal_code="60601",
        )

        # Progress to SUSPENDED
        await cust_service.update_customer_status(cust.customer_id, CustomerStatus.KYC_VERIFIED)
        await cust_service.update_customer_status(cust.customer_id, CustomerStatus.ACTIVE)
        await cust_service.update_customer_status(cust.customer_id, CustomerStatus.SUSPENDED)

        # Attempt order while suspended: MUST fail
        with pytest.raises(ValidationError) as exc:
            await order_service.create_order(
                customer_id=cust.customer_id,
                shipping_address_id=addr.address_id,
                items=[{"product_id": 1, "quantity": 1}],
            )
        assert "SUSPENDED" in str(exc.value)

        # Progress to CHURNED
        await cust_service.update_customer_status(cust.customer_id, CustomerStatus.CHURNED)

        # CHURNED customer cannot be revived
        with pytest.raises(InvalidStateTransitionError):
            await cust_service.update_customer_status(cust.customer_id, CustomerStatus.ACTIVE)


# ------------------------------------------------------------------
# 4. Adversarial High-Concurrency Double-Entry General Ledger Stress
# ------------------------------------------------------------------


class TestAdversarialDoubleEntryLedgerStress:
    """Stress-tests mathematical conservation of debits and credits under high transaction volume."""

    async def test_concurrent_high_volume_balanced_ledger_postings(
        self, clean_db, db_inspector: DBInspector
    ):
        """
        Adversarial scenario:
        - 50 concurrent transactions posting diverse, multi-leg accounting entries:
          - Invoices (DR 1200-AR, CR 4010-SALES-REVENUE, CR 2020-TAX-PAYABLE)
          - Payments (DR 1010-CASH, CR 1200-AR)
          - Refunds (DR 5030-REFUNDS-ALLOWANCE, CR 1010-CASH)
          - Inventory COGS (DR 5010-COGS, CR 1400-INVENTORY)
        - Strict invariant: Raw SQL across all ledger entries in PostgreSQL satisfies:
          SUM(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE -amount END) == $0.00000000.
        """
        billing_service = BillingService()
        from enterprisesim.business.billing import STANDARD_CHART_OF_ACCOUNTS

        async with session_scope() as s:
            for acc_id, (acc_name, acc_type) in STANDARD_CHART_OF_ACCOUNTS.items():
                acc = await s.scalar(
                    select(LedgerAccount).where(LedgerAccount.account_id == acc_id)
                )
                if not acc:
                    s.add(
                        LedgerAccount(
                            account_id=acc_id,
                            account_name=acc_name,
                            account_type=acc_type,
                            balance=Decimal("0.00"),
                        )
                    )

        async def post_invoice_tx(i: int):
            tx_ref = f"TX-STRESS-INV-{i}-{uuid4().hex[:6]}"
            sub = Decimal(f"{100 + i}.50")
            tax = Decimal(f"{8 + i}.04")
            total = sub + tax
            entries = [
                ("1200-AR", LedgerEntryType.DEBIT, total, f"AR invoice stress {i}"),
                ("4010-SALES-REVENUE", LedgerEntryType.CREDIT, sub, f"Revenue stress {i}"),
                ("2020-TAX-PAYABLE", LedgerEntryType.CREDIT, tax, f"Tax stress {i}"),
            ]
            return await billing_service.post_ledger_transaction(tx_ref, entries)

        async def post_payment_tx(i: int):
            tx_ref = f"TX-STRESS-PAY-{i}-{uuid4().hex[:6]}"
            amt = Decimal(f"{50 + i}.25")
            entries = [
                ("1010-CASH", LedgerEntryType.DEBIT, amt, f"Cash receipt {i}"),
                ("1200-AR", LedgerEntryType.CREDIT, amt, f"AR settlement {i}"),
            ]
            return await billing_service.post_ledger_transaction(tx_ref, entries)

        async def post_refund_tx(i: int):
            tx_ref = f"TX-STRESS-REF-{i}-{uuid4().hex[:6]}"
            amt = Decimal(f"{20 + i}.10")
            entries = [
                ("5030-REFUNDS-ALLOWANCE", LedgerEntryType.DEBIT, amt, f"Refund allowance {i}"),
                ("1010-CASH", LedgerEntryType.CREDIT, amt, f"Cash disbursement {i}"),
            ]
            return await billing_service.post_ledger_transaction(tx_ref, entries)

        async def post_cogs_tx(i: int):
            tx_ref = f"TX-STRESS-COGS-{i}-{uuid4().hex[:6]}"
            amt = Decimal(f"{75 + i}.00")
            entries = [
                ("5010-COGS", LedgerEntryType.DEBIT, amt, f"Cost of goods sold {i}"),
                ("1400-INVENTORY", LedgerEntryType.CREDIT, amt, f"Inventory reduction {i}"),
            ]
            return await billing_service.post_ledger_transaction(tx_ref, entries)

        tasks = []
        for i in range(15):
            tasks.append(post_invoice_tx(i))
            tasks.append(post_payment_tx(i))
            tasks.append(post_refund_tx(i))
        for i in range(5):
            tasks.append(post_cogs_tx(i))

        assert len(tasks) == 50
        results = await asyncio.gather(*tasks, return_exceptions=True)

        errors = [r for r in results if isinstance(r, Exception)]
        assert len(errors) == 0, f"Errors during high-volume ledger posting: {errors}"

        # Raw PostgreSQL double-entry conservation verification
        total_imbalance = await db_inspector.fetch_val(
            """
            SELECT SUM(CASE WHEN entry_type = 'DEBIT' THEN amount ELSE -amount END)
            FROM ledger_entries;
            """
        )
        assert Decimal(str(total_imbalance)) == Decimal("0.00"), (
            f"Ledger imbalance detected: {total_imbalance}"
        )

        # Invariant check across all individual transaction references
        imbalanced_txs = await db_inspector.check_inv_fin_003_ledger_balance()
        assert len(imbalanced_txs) == 0, f"Found unbalanced transactions: {imbalanced_txs}"

    async def test_concurrent_rest_duplicate_payment_race(
        self, clean_db, rest_client: AsyncClient, db_inspector: DBInspector
    ):
        """
        Adversarial scenario:
        Send 10 concurrent HTTP POST requests to /api/v1/billing/payments with identical Idempotency-Key.
        Evaluates whether HTTP clients receive idempotent 200/201 responses or fail with 400 Bad Request.
        """
        billing_service = BillingService()
        cust_service = CustomerService()

        cust = await cust_service.create_customer(
            first_name="Rest", last_name="Payer", email="rest.payer@example.com"
        )
        invoice = await billing_service.create_invoice(
            customer_id=cust.customer_id,
            subtotal=Decimal("300.00"),
            tax_amount=Decimal("0.00"),
        )

        idemp_key = f"IDEMP-REST-{uuid4().hex[:8].upper()}"

        async def send_payment():
            return await rest_client.post(
                "/api/v1/billing/payments",
                json={
                    "invoice_id": invoice.invoice_id,
                    "amount": 300.00,
                    "payment_method": "CREDIT_CARD",
                },
                headers={"Idempotency-Key": idemp_key},
            )

        tasks = [send_payment() for _ in range(10)]
        responses = await asyncio.gather(*tasks)

        status_codes = [r.status_code for r in responses]
        assert len(status_codes) == 10
        non_2xx = [r for r in responses if r.status_code not in (200, 201)]
        assert len(non_2xx) == 0, f"Expected 0 non-2xx responses, got: {non_2xx}"

    async def test_unbalanced_ledger_rejection_and_rollback_atomicity(
        self, clean_db, db_inspector: DBInspector
    ):
        """
        Adversarial scenario:
        Attempt 5 different illegal transaction shapes:
        1. Debits exceed credits by 1 cent ($100.01 vs $100.00).
        2. Credits exceed debits by $500.00.
        3. Only Debits with no Credits.
        4. Negative ledger amount (-$10.00).
        5. Zero ledger amount ($0.00).
        Strict invariant: ALL 5 must be rejected before any row is committed to PostgreSQL.
        Zero orphaned records in ledger_entries table.
        """
        billing_service = BillingService()
        from enterprisesim.business.billing import STANDARD_CHART_OF_ACCOUNTS

        async with session_scope() as s:
            for acc_id, (acc_name, acc_type) in STANDARD_CHART_OF_ACCOUNTS.items():
                acc = await s.scalar(
                    select(LedgerAccount).where(LedgerAccount.account_id == acc_id)
                )
                if not acc:
                    s.add(
                        LedgerAccount(
                            account_id=acc_id,
                            account_name=acc_name,
                            account_type=acc_type,
                            balance=Decimal("0.00"),
                        )
                    )

        # 1. Debits > Credits by $0.01
        with pytest.raises(UnbalancedLedgerError):
            await billing_service.post_ledger_transaction(
                "TX-UNBALANCED-1",
                [
                    ("1010-CASH", LedgerEntryType.DEBIT, Decimal("100.01"), "Cash in"),
                    ("1200-AR", LedgerEntryType.CREDIT, Decimal("100.00"), "AR out"),
                ],
            )

        # 2. Credits > Debits
        with pytest.raises(UnbalancedLedgerError):
            await billing_service.post_ledger_transaction(
                "TX-UNBALANCED-2",
                [
                    ("1010-CASH", LedgerEntryType.DEBIT, Decimal("100.00"), "Cash in"),
                    ("1200-AR", LedgerEntryType.CREDIT, Decimal("600.00"), "AR out"),
                ],
            )

        # 3. Only debits
        with pytest.raises(UnbalancedLedgerError):
            await billing_service.post_ledger_transaction(
                "TX-UNBALANCED-3",
                [
                    ("1010-CASH", LedgerEntryType.DEBIT, Decimal("100.00"), "Cash in"),
                ],
            )

        # 4. Negative amount
        with pytest.raises(ValidationError):
            await billing_service.post_ledger_transaction(
                "TX-UNBALANCED-4",
                [
                    ("1010-CASH", LedgerEntryType.DEBIT, Decimal("-50.00"), "Negative cash"),
                    ("1200-AR", LedgerEntryType.CREDIT, Decimal("-50.00"), "Negative AR"),
                ],
            )

        # 5. Zero amount
        with pytest.raises(ValidationError):
            await billing_service.post_ledger_transaction(
                "TX-UNBALANCED-5",
                [
                    ("1010-CASH", LedgerEntryType.DEBIT, Decimal("0.00"), "Zero cash"),
                    ("1200-AR", LedgerEntryType.CREDIT, Decimal("0.00"), "Zero AR"),
                ],
            )

        # Verify zero rows in database
        entry_count = await db_inspector.fetch_val("SELECT COUNT(*) FROM ledger_entries")
        assert entry_count == 0, f"Expected 0 ledger entries after rejections, found {entry_count}"


# ------------------------------------------------------------------
# 5. Adversarial Dual Interface Concurrency & Interoperability
# ------------------------------------------------------------------


class TestAdversarialDualInterfaceConcurrency:
    """Stress-tests concurrent interleaved operations across FastAPI REST and FastMCP."""

    async def test_concurrent_interleaved_rest_and_mcp_customer_mutations(
        self, clean_db, rest_client: AsyncClient, mcp_client: Client, db_inspector: DBInspector
    ):
        """
        Adversarial scenario:
        Simultaneously dispatch 10 customer creation and modification requests interleaved between
        REST and FastMCP to verify connection pool integrity and absence of deadlocks.
        """

        async def create_via_rest(i: int):
            resp = await rest_client.post(
                "/api/v1/customers",
                json={
                    "first_name": f"RestUser{i}",
                    "last_name": "Test",
                    "email": f"restuser{i}@example.com",
                    "tier": "STANDARD",
                    "status": "REGISTERED",
                },
            )
            assert resp.status_code == 201
            return resp.json()["customer_id"]

        async def create_via_mcp(i: int):
            res = await mcp_client.call_tool(
                "create_customer",
                {
                    "first_name": f"McpUser{i}",
                    "last_name": "Test",
                    "email": f"mcpuser{i}@example.com",
                    "tier": "PLATINUM",
                    "status": "REGISTERED",
                },
            )
            return res.content[0].text

        tasks = []
        for i in range(5):
            tasks.append(create_via_rest(i))
            tasks.append(create_via_mcp(i))

        results = await asyncio.gather(*tasks, return_exceptions=True)
        errors = [r for r in results if isinstance(r, Exception)]
        assert len(errors) == 0, f"Errors in concurrent dual interface calls: {errors}"

        # Verify 10 customers created in DB
        cust_count = await db_inspector.fetch_val("SELECT COUNT(*) FROM customers")
        assert cust_count == 10
