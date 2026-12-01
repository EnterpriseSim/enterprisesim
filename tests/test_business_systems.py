"""
Comprehensive Test Suite for EnterpriseSim Persistent Business Systems.
Validates all 6 domain services against PostgreSQL 16 persistence, status DAGs, and business invariants.
"""

from __future__ import annotations

from decimal import Decimal

import pytest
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
    ConflictError,
    DuplicatePaymentError,
    ExcessiveRefundError,
    InsufficientStockError,
    InvalidStateTransitionError,
    NotFoundError,
    UnbalancedLedgerError,
    ValidationError,
)
from enterprisesim.core.models import (
    AddressType,
    CustomerStatus,
    CustomerTier,
    IncidentSeverity,
    IncidentStatus,
    InvoiceStatus,
    LedgerAccount,
    LedgerAccountType,
    LedgerEntry,
    LedgerEntryType,
    OrderStatus,
    Payment,
    PaymentMethod,
    PaymentStatus,
    Refund,
    RefundStatus,
    ServiceStatus,
    SubscriptionPlan,
    SubscriptionStatus,
    TicketCategory,
    TicketPriority,
    TicketStatus,
)

# ------------------------------------------------------------------
# 1. Customer Service Tests
# ------------------------------------------------------------------


class TestCustomerService:
    """Unit and integration tests for CustomerService."""

    async def test_create_customer_success(self, clean_db):
        service = CustomerService()
        cust = await service.create_customer(
            first_name="Jane",
            last_name="Doe",
            email="jane.doe@example.com",
            phone="+1-555-0101",
            tier=CustomerTier.STANDARD,
            status=CustomerStatus.REGISTERED,
        )
        assert cust.customer_id is not None
        assert cust.email == "jane.doe@example.com"
        assert cust.status == CustomerStatus.REGISTERED
        assert cust.tier == CustomerTier.STANDARD
        assert cust.external_ref.startswith("CUST-")

    async def test_create_customer_duplicate_email_raises_conflict(self, clean_db):
        service = CustomerService()
        await service.create_customer(
            first_name="Jane",
            last_name="Doe",
            email="duplicate@example.com",
        )
        with pytest.raises(ConflictError) as exc_info:
            await service.create_customer(
                first_name="Other",
                last_name="Person",
                email="duplicate@example.com",
            )
        assert "already exists" in str(exc_info.value)

    async def test_get_customer_by_id_and_external_ref(self, clean_db):
        service = CustomerService()
        created = await service.create_customer(
            first_name="Alice",
            last_name="Smith",
            email="alice.smith@example.com",
            external_ref="CUST-ALICE-01",
        )

        by_id = await service.get_customer(customer_id=created.customer_id)
        assert by_id.customer_id == created.customer_id

        by_ref = await service.get_customer(external_ref="CUST-ALICE-01")
        assert by_ref.customer_id == created.customer_id

        by_email = await service.get_customer(email="alice.smith@example.com")
        assert by_email.customer_id == created.customer_id

        with pytest.raises(NotFoundError):
            await service.get_customer(customer_id=999999)

    async def test_list_customers_filtering_and_pagination(self, clean_db):
        service = CustomerService()
        for i in range(5):
            await service.create_customer(
                first_name=f"User{i}",
                last_name="Test",
                email=f"user{i}@example.com",
                tier=CustomerTier.GOLD if i < 2 else CustomerTier.STANDARD,
            )

        gold_users, total_gold = await service.list_customers(tier=CustomerTier.GOLD)
        assert total_gold == 2
        assert len(gold_users) == 2

        all_users, total = await service.list_customers(offset=0, limit=3)
        assert total == 5
        assert len(all_users) == 3

    async def test_customer_status_dag_transitions(self, clean_db):
        service = CustomerService()
        cust = await service.create_customer(
            first_name="Lifecycle",
            last_name="User",
            email="lifecycle@example.com",
        )
        assert cust.status == CustomerStatus.REGISTERED

        # REGISTERED -> KYC_VERIFIED -> ACTIVE -> SUSPENDED -> ACTIVE -> CHURNED
        c1 = await service.update_customer_status(cust.customer_id, CustomerStatus.KYC_VERIFIED)
        assert c1.status == CustomerStatus.KYC_VERIFIED

        c2 = await service.update_customer_status(cust.customer_id, CustomerStatus.ACTIVE)
        assert c2.status == CustomerStatus.ACTIVE

        c3 = await service.update_customer_status(cust.customer_id, CustomerStatus.SUSPENDED)
        assert c3.status == CustomerStatus.SUSPENDED

        c4 = await service.update_customer_status(cust.customer_id, CustomerStatus.ACTIVE)
        assert c4.status == CustomerStatus.ACTIVE

        c5 = await service.update_customer_status(cust.customer_id, CustomerStatus.CHURNED)
        assert c5.status == CustomerStatus.CHURNED

        # Terminal state: Cannot reactivate CHURNED
        with pytest.raises(InvalidStateTransitionError):
            await service.update_customer_status(cust.customer_id, CustomerStatus.ACTIVE)

    async def test_customer_tier_update(self, clean_db):
        service = CustomerService()
        cust = await service.create_customer(
            first_name="Loyalty",
            last_name="Member",
            email="loyalty@example.com",
            tier=CustomerTier.STANDARD,
        )
        updated = await service.update_customer_tier(cust.customer_id, CustomerTier.PLATINUM)
        assert updated.tier == CustomerTier.PLATINUM

    async def test_add_and_get_customer_addresses(self, clean_db):
        service = CustomerService()
        cust = await service.create_customer(
            first_name="Addr",
            last_name="Tester",
            email="addr@example.com",
        )

        addr1 = await service.add_customer_address(
            customer_id=cust.customer_id,
            type=AddressType.SHIPPING,
            street1="123 Primary St",
            city="Seattle",
            state="WA",
            postal_code="98101",
            is_default=True,
        )
        assert addr1.is_default is True

        addr2 = await service.add_customer_address(
            customer_id=cust.customer_id,
            type=AddressType.SHIPPING,
            street1="456 Secondary Ave",
            city="Seattle",
            state="WA",
            postal_code="98102",
            is_default=True,
        )
        assert addr2.is_default is True

        addrs = await service.get_customer_addresses(cust.customer_id, AddressType.SHIPPING)
        assert len(addrs) == 2
        # Verify first address default is now False
        assert addrs[0].address_id == addr2.address_id
        assert addrs[0].is_default is True
        assert addrs[1].address_id == addr1.address_id
        assert addrs[1].is_default is False

    async def test_subscription_lifecycle(self, clean_db):
        service = CustomerService()
        cust = await service.create_customer(
            first_name="Sub",
            last_name="User",
            email="sub@example.com",
            status=CustomerStatus.ACTIVE,
        )

        sub = await service.create_subscription(
            customer_id=cust.customer_id,
            plan_name=SubscriptionPlan.BASIC_MONTHLY,
            billing_interval="MONTHLY",
        )
        assert sub.status == SubscriptionStatus.PENDING
        assert sub.unit_price == Decimal("29.99")

        # PENDING -> ACTIVE -> PAUSED -> ACTIVE -> CANCELLED
        s1 = await service.update_subscription_status(
            sub.subscription_id, SubscriptionStatus.ACTIVE
        )
        assert s1.status == SubscriptionStatus.ACTIVE

        s2 = await service.update_subscription_status(
            sub.subscription_id, SubscriptionStatus.PAUSED
        )
        assert s2.status == SubscriptionStatus.PAUSED

        s3 = await service.update_subscription_status(
            sub.subscription_id, SubscriptionStatus.CANCELLED
        )
        assert s3.status == SubscriptionStatus.CANCELLED
        assert s3.cancelled_at is not None

        with pytest.raises(InvalidStateTransitionError):
            await service.update_subscription_status(sub.subscription_id, SubscriptionStatus.ACTIVE)


# ------------------------------------------------------------------
# 2. Order Service Tests
# ------------------------------------------------------------------


class TestOrderService:
    """Unit and integration tests for OrderService."""

    async def test_create_order_calculates_totals_correctly(self, seeded_catalog):
        cust_service = CustomerService()
        order_service = OrderService()

        cust = await cust_service.create_customer(
            first_name="Order", last_name="Customer", email="order.cust@example.com"
        )
        addr = await cust_service.add_customer_address(
            customer_id=cust.customer_id,
            street1="100 Retail Way",
            city="Chicago",
            state="IL",
            postal_code="60601",
        )

        # 2 units of PROD-ALPHA at 999.00 = 1998.00 subtotal, tax=159.84, discount=100.00
        order = await order_service.create_order(
            customer_id=cust.customer_id,
            shipping_address_id=addr.address_id,
            items=[
                {
                    "product_id": seeded_catalog["product_id"],
                    "quantity": 2,
                    "unit_price": Decimal("999.00"),
                }
            ],
            total_discount=Decimal("100.00"),
        )

        assert order.total_subtotal == Decimal("1998.00")
        assert order.total_tax == Decimal("159.84")
        assert order.total_discount == Decimal("100.00")
        assert order.total_amount == Decimal("2057.84")
        assert order.status == OrderStatus.CREATED
        assert len(order.items) == 1
        assert order.items[0].line_total == Decimal("1998.00")

    async def test_create_order_validation_errors(self, seeded_catalog):
        order_service = OrderService()

        # Empty items list
        with pytest.raises(ValidationError):
            await order_service.create_order(
                customer_id=1,
                shipping_address_id=1,
                items=[],
            )

        # Invalid customer
        with pytest.raises(NotFoundError):
            await order_service.create_order(
                customer_id=999999,
                shipping_address_id=1,
                items=[{"product_id": seeded_catalog["product_id"], "quantity": 1}],
            )

    async def test_order_status_dag_progression(self, seeded_catalog):
        cust_service = CustomerService()
        order_service = OrderService()

        cust = await cust_service.create_customer(
            first_name="DAG", last_name="Order", email="dag.order@example.com"
        )
        addr = await cust_service.add_customer_address(
            customer_id=cust.customer_id,
            street1="100 Retail Way",
            city="Chicago",
            state="IL",
            postal_code="60601",
        )
        order = await order_service.create_order(
            customer_id=cust.customer_id,
            shipping_address_id=addr.address_id,
            items=[{"product_id": seeded_catalog["product_id"], "quantity": 1}],
        )

        # CREATED -> STOCK_RESERVED -> PAYMENT_PENDING -> PAID -> FULFILLMENT_QUEUED -> SHIPPED -> DELIVERED
        o1 = await order_service.update_order_status(order.order_id, OrderStatus.STOCK_RESERVED)
        assert o1.status == OrderStatus.STOCK_RESERVED

        o2 = await order_service.update_order_status(order.order_id, OrderStatus.PAYMENT_PENDING)
        assert o2.status == OrderStatus.PAYMENT_PENDING

        o3 = await order_service.update_order_status(order.order_id, OrderStatus.PAID)
        assert o3.status == OrderStatus.PAID

        o4 = await order_service.update_order_status(order.order_id, OrderStatus.FULFILLMENT_QUEUED)
        assert o4.status == OrderStatus.FULFILLMENT_QUEUED

        o5 = await order_service.update_order_status(order.order_id, OrderStatus.SHIPPED)
        assert o5.status == OrderStatus.SHIPPED

        o6 = await order_service.update_order_status(order.order_id, OrderStatus.DELIVERED)
        assert o6.status == OrderStatus.DELIVERED

    async def test_order_status_illegal_jumps_rejected(self, seeded_catalog):
        cust_service = CustomerService()
        order_service = OrderService()

        cust = await cust_service.create_customer(
            first_name="Illegal", last_name="Order", email="illegal.order@example.com"
        )
        addr = await cust_service.add_customer_address(
            customer_id=cust.customer_id,
            street1="100 Retail Way",
            city="Chicago",
            state="IL",
            postal_code="60601",
        )
        order = await order_service.create_order(
            customer_id=cust.customer_id,
            shipping_address_id=addr.address_id,
            items=[{"product_id": seeded_catalog["product_id"], "quantity": 1}],
        )

        # Illegal jump: CREATED -> SHIPPED
        with pytest.raises(InvalidStateTransitionError):
            await order_service.update_order_status(order.order_id, OrderStatus.SHIPPED)

    async def test_cancel_order_unreserves_stock(self, seeded_catalog):
        cust_service = CustomerService()
        order_service = OrderService()
        inv_service = InventoryService()

        cust = await cust_service.create_customer(
            first_name="Cancel", last_name="Customer", email="cancel.cust@example.com"
        )
        addr = await cust_service.add_customer_address(
            customer_id=cust.customer_id,
            street1="100 Retail Way",
            city="Chicago",
            state="IL",
            postal_code="60601",
        )
        order = await order_service.create_order(
            customer_id=cust.customer_id,
            shipping_address_id=addr.address_id,
            items=[{"product_id": seeded_catalog["product_id"], "quantity": 5}],
        )

        # Reserve stock
        await inv_service.reserve_stock(
            product_id=seeded_catalog["product_id"],
            warehouse_id=seeded_catalog["warehouse_id"],
            quantity=5,
        )
        await order_service.update_order_status(order.order_id, OrderStatus.STOCK_RESERVED)

        # Check stock is reserved
        levels = await inv_service.get_stock_level(
            seeded_catalog["product_id"], seeded_catalog["warehouse_id"]
        )
        assert levels[0].reserved_qty == 5

        # Cancel order
        cancelled = await order_service.cancel_order(order.order_id, reason="Customer changed mind")
        assert cancelled.status == OrderStatus.CANCELLED

        # Stock should be automatically unreserved
        levels_after = await inv_service.get_stock_level(
            seeded_catalog["product_id"], seeded_catalog["warehouse_id"]
        )
        assert levels_after[0].reserved_qty == 0

    async def test_cannot_cancel_shipped_or_delivered_order(self, seeded_catalog):
        cust_service = CustomerService()
        order_service = OrderService()

        cust = await cust_service.create_customer(
            first_name="Shipped", last_name="Cust", email="shipped.cust@example.com"
        )
        addr = await cust_service.add_customer_address(
            customer_id=cust.customer_id,
            street1="100 Retail Way",
            city="Chicago",
            state="IL",
            postal_code="60601",
        )
        order = await order_service.create_order(
            customer_id=cust.customer_id,
            shipping_address_id=addr.address_id,
            items=[{"product_id": seeded_catalog["product_id"], "quantity": 1}],
        )
        await order_service.update_order_status(order.order_id, OrderStatus.STOCK_RESERVED)
        await order_service.update_order_status(order.order_id, OrderStatus.PAID)
        await order_service.update_order_status(order.order_id, OrderStatus.FULFILLMENT_QUEUED)
        await order_service.update_order_status(order.order_id, OrderStatus.SHIPPED)

        with pytest.raises(BusinessRuleViolationError) as exc_info:
            await order_service.cancel_order(order.order_id)
        assert "shipped or delivered" in str(exc_info.value)


# ------------------------------------------------------------------
# 3. Inventory Service Tests
# ------------------------------------------------------------------


class TestInventoryService:
    """Unit and integration tests for InventoryService."""

    async def test_get_and_list_stock_levels(self, seeded_catalog):
        service = InventoryService()
        levels = await service.get_stock_level(seeded_catalog["product_id"])
        assert len(levels) >= 1
        assert levels[0].on_hand_qty == 100

        wh_inv, total = await service.list_warehouse_inventory(seeded_catalog["warehouse_id"])
        assert total >= 1
        assert len(wh_inv) >= 1

    async def test_reserve_stock_success(self, seeded_catalog):
        service = InventoryService()
        inv = await service.reserve_stock(
            product_id=seeded_catalog["product_id"],
            warehouse_id=seeded_catalog["warehouse_id"],
            quantity=25,
        )
        assert inv.reserved_qty == 25
        assert inv.available_qty == 75

    async def test_reserve_stock_insufficient_stock_rejected(self, seeded_catalog):
        service = InventoryService()
        # on_hand=100. Attempt to reserve 150 units.
        with pytest.raises(InsufficientStockError) as exc_info:
            await service.reserve_stock(
                product_id=seeded_catalog["product_id"],
                warehouse_id=seeded_catalog["warehouse_id"],
                quantity=150,
            )
        assert "Insufficient inventory" in str(exc_info.value)

    async def test_release_stock_success_and_boundary(self, seeded_catalog):
        service = InventoryService()
        await service.reserve_stock(
            product_id=seeded_catalog["product_id"],
            warehouse_id=seeded_catalog["warehouse_id"],
            quantity=30,
        )

        inv = await service.release_stock(
            product_id=seeded_catalog["product_id"],
            warehouse_id=seeded_catalog["warehouse_id"],
            quantity=10,
        )
        assert inv.reserved_qty == 20

        # Boundary violation: release more than reserved
        with pytest.raises(BusinessRuleViolationError):
            await service.release_stock(
                product_id=seeded_catalog["product_id"],
                warehouse_id=seeded_catalog["warehouse_id"],
                quantity=25,
            )

    async def test_allocate_stock_moves_from_reserved(self, seeded_catalog):
        service = InventoryService()
        await service.reserve_stock(
            product_id=seeded_catalog["product_id"],
            warehouse_id=seeded_catalog["warehouse_id"],
            quantity=20,
        )
        inv = await service.allocate_stock(
            product_id=seeded_catalog["product_id"],
            warehouse_id=seeded_catalog["warehouse_id"],
            quantity=15,
        )
        assert inv.reserved_qty == 5
        assert inv.allocated_qty == 15
        assert inv.available_qty == 80

    async def test_fulfill_shipment_decrements_on_hand_and_allocated(self, seeded_catalog):
        service = InventoryService()
        await service.reserve_stock(
            product_id=seeded_catalog["product_id"],
            warehouse_id=seeded_catalog["warehouse_id"],
            quantity=20,
        )
        await service.allocate_stock(
            product_id=seeded_catalog["product_id"],
            warehouse_id=seeded_catalog["warehouse_id"],
            quantity=20,
        )
        inv = await service.fulfill_shipment(
            product_id=seeded_catalog["product_id"],
            warehouse_id=seeded_catalog["warehouse_id"],
            quantity=20,
        )
        assert inv.on_hand_qty == 80
        assert inv.allocated_qty == 0
        assert inv.available_qty == 80

    async def test_adjust_stock_conservation_invariant(self, seeded_catalog):
        service = InventoryService()
        # on_hand=100. Reserve 20, allocate 10 -> committed = 30
        await service.reserve_stock(
            product_id=seeded_catalog["product_id"],
            warehouse_id=seeded_catalog["warehouse_id"],
            quantity=20,
        )
        await service.allocate_stock(
            product_id=seeded_catalog["product_id"],
            warehouse_id=seeded_catalog["warehouse_id"],
            quantity=10,
        )

        # Valid adjustment: -50 (100 -> 50 >= 30)
        inv = await service.adjust_stock(
            product_id=seeded_catalog["product_id"],
            warehouse_id=seeded_catalog["warehouse_id"],
            delta_on_hand=-50,
            reason="Audit adjustment",
        )
        assert inv.on_hand_qty == 50

        # Invariant violation: -31 (50 - 31 = 19 < 20 committed)
        with pytest.raises(InsufficientStockError):
            await service.adjust_stock(
                product_id=seeded_catalog["product_id"],
                warehouse_id=seeded_catalog["warehouse_id"],
                delta_on_hand=-31,
                reason="Excessive reduction",
            )


# ------------------------------------------------------------------
# 4. Billing Service Tests
# ------------------------------------------------------------------


class TestBillingService:
    """Unit and integration tests for BillingService."""

    async def test_create_invoice_posts_balanced_ledger(self, clean_db):
        cust_service = CustomerService()
        billing_service = BillingService()

        cust = await cust_service.create_customer(
            first_name="Bill", last_name="Customer", email="bill.cust@example.com"
        )
        invoice = await billing_service.create_invoice(
            customer_id=cust.customer_id,
            subtotal=Decimal("1000.00"),
            tax_amount=Decimal("80.00"),
            auto_post_ledger=True,
        )
        assert invoice.total_amount == Decimal("1080.00")
        assert invoice.status == InvoiceStatus.ISSUED

        # Verify balanced ledger entries in PostgreSQL
        async with session_scope() as s:
            entries = (
                await s.scalars(
                    select(LedgerEntry).where(
                        LedgerEntry.transaction_ref == f"TX-{invoice.invoice_number}"
                    )
                )
            ).all()
            assert len(entries) == 3
            debits = sum(
                (e.amount for e in entries if e.entry_type == LedgerEntryType.DEBIT),
                Decimal("0.00"),
            )
            credits = sum(
                (e.amount for e in entries if e.entry_type == LedgerEntryType.CREDIT),
                Decimal("0.00"),
            )
            assert debits == Decimal("1080.00")
            assert credits == Decimal("1080.00")

    async def test_record_payment_partial_and_full(self, clean_db):
        cust_service = CustomerService()
        billing_service = BillingService()

        cust = await cust_service.create_customer(
            first_name="Payer", last_name="Customer", email="payer.cust@example.com"
        )
        invoice = await billing_service.create_invoice(
            customer_id=cust.customer_id,
            subtotal=Decimal("1000.00"),
            tax_amount=Decimal("0.00"),
        )

        # Partial payment
        p1 = await billing_service.record_payment(
            invoice_id=invoice.invoice_id,
            amount=Decimal("400.00"),
            payment_method=PaymentMethod.CREDIT_CARD,
        )
        assert p1.status == PaymentStatus.SETTLED

        inv1 = await billing_service.get_invoice(invoice.invoice_id)
        assert inv1.paid_amount == Decimal("400.00")
        assert inv1.status == InvoiceStatus.PARTIALLY_PAID

        # Full settlement
        p2 = await billing_service.record_payment(
            invoice_id=invoice.invoice_id,
            amount=Decimal("600.00"),
            payment_method=PaymentMethod.ACH,
        )
        assert p2.status == PaymentStatus.SETTLED

        inv2 = await billing_service.get_invoice(invoice.invoice_id)
        assert inv2.paid_amount == Decimal("1000.00")
        assert inv2.status == InvoiceStatus.PAID

    async def test_record_payment_idempotency_key(self, clean_db):
        cust_service = CustomerService()
        billing_service = BillingService()

        cust = await cust_service.create_customer(
            first_name="Idemp", last_name="Cust", email="idemp.cust@example.com"
        )
        invoice = await billing_service.create_invoice(
            customer_id=cust.customer_id,
            subtotal=Decimal("500.00"),
        )

        p1 = await billing_service.record_payment(
            invoice_id=invoice.invoice_id,
            amount=Decimal("200.00"),
            idempotency_key="IDEMP-KEY-TEST-001",
        )

        # Re-send same payment
        p2 = await billing_service.record_payment(
            invoice_id=invoice.invoice_id,
            amount=Decimal("200.00"),
            idempotency_key="IDEMP-KEY-TEST-001",
        )
        assert p1.payment_id == p2.payment_id

        # Conflicting amount with same idempotency key
        with pytest.raises(ConflictError):
            await billing_service.record_payment(
                invoice_id=invoice.invoice_id,
                amount=Decimal("300.00"),
                idempotency_key="IDEMP-KEY-TEST-001",
            )

    async def test_duplicate_payment_rejection(self, clean_db):
        cust_service = CustomerService()
        billing_service = BillingService()

        cust = await cust_service.create_customer(
            first_name="Dup", last_name="Customer", email="dup.cust@example.com"
        )
        invoice = await billing_service.create_invoice(
            customer_id=cust.customer_id,
            subtotal=Decimal("100.00"),
        )
        await billing_service.record_payment(
            invoice_id=invoice.invoice_id,
            amount=Decimal("100.00"),
        )

        # Invoice is now fully paid
        with pytest.raises(DuplicatePaymentError):
            await billing_service.record_payment(
                invoice_id=invoice.invoice_id,
                amount=Decimal("10.00"),
            )

    async def test_process_refund_max_refund_cap(self, seeded_catalog):
        cust_service = CustomerService()
        order_service = OrderService()
        billing_service = BillingService()

        cust = await cust_service.create_customer(
            first_name="Refund", last_name="Customer", email="refund.cust@example.com"
        )
        addr = await cust_service.add_customer_address(
            customer_id=cust.customer_id,
            street1="100 Retail Way",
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
                    "unit_price": Decimal("500.00"),
                }
            ],
            total_discount=Decimal("0.00"),
        )
        invoice = await billing_service.create_invoice(
            customer_id=cust.customer_id,
            order_id=order.order_id,
            subtotal=Decimal("500.00"),
            tax_amount=Decimal("40.00"),
        )
        payment = await billing_service.record_payment(
            invoice_id=invoice.invoice_id,
            amount=Decimal("540.00"),
        )

        # Refund 1: 200.00 (valid)
        r1 = await billing_service.process_refund(
            order_id=order.order_id,
            payment_id=payment.payment_id,
            amount=Decimal("200.00"),
            reason="Item defective",
            approved_by=seeded_catalog["employee_id"],
        )
        assert r1.status == RefundStatus.SETTLED

        # Refund 2: 340.00 (valid, reaches exact cap 540)
        r2 = await billing_service.process_refund(
            order_id=order.order_id,
            payment_id=payment.payment_id,
            amount=Decimal("340.00"),
            reason="Additional concession",
            approved_by=seeded_catalog["employee_id"],
        )
        assert r2.status == RefundStatus.SETTLED

        # Refund 3: 10.00 (exceeds cap: 200 + 340 + 10 = 550 > 540)
        with pytest.raises(ExcessiveRefundError) as exc_info:
            await billing_service.process_refund(
                order_id=order.order_id,
                payment_id=payment.payment_id,
                amount=Decimal("10.00"),
                reason="Excess refund",
                approved_by=seeded_catalog["employee_id"],
            )
        assert "exceeds net refundable total" in str(exc_info.value)

    async def test_unbalanced_ledger_rejection(self, clean_db):
        service = BillingService()
        unbalanced_entries = [
            ("1010-CASH", LedgerEntryType.DEBIT, Decimal("100.00"), "Unbalanced debit"),
            ("1200-AR", LedgerEntryType.CREDIT, Decimal("80.00"), "Unbalanced credit"),
        ]
        with pytest.raises(UnbalancedLedgerError):
            await service.post_ledger_transaction(
                transaction_ref="TX-UNBALANCED-001",
                entries=unbalanced_entries,
            )


# ------------------------------------------------------------------
# 5. Customer Support Service Tests
# ------------------------------------------------------------------


class TestSupportService:
    """Unit and integration tests for SupportService."""

    async def test_create_ticket_with_initial_comment(self, clean_db):
        cust_service = CustomerService()
        support_service = SupportService()

        cust = await cust_service.create_customer(
            first_name="Help", last_name="User", email="help.user@example.com"
        )
        ticket = await support_service.create_ticket(
            customer_id=cust.customer_id,
            subject="Cannot track shipment",
            category=TicketCategory.SHIPPING,
            priority=TicketPriority.HIGH,
            initial_comment="Where is my package?",
        )
        assert ticket.ticket_number.startswith("TICK-")
        assert ticket.status == TicketStatus.OPEN
        assert len(ticket.comments) == 1
        assert ticket.comments[0].body == "Where is my package?"

    async def test_assign_ticket_auto_transitions_to_assigned(self, seeded_catalog):
        cust_service = CustomerService()
        support_service = SupportService()

        cust = await cust_service.create_customer(
            first_name="Assign", last_name="Me", email="assign.me@example.com"
        )
        ticket = await support_service.create_ticket(
            customer_id=cust.customer_id,
            subject="Billing question",
            category=TicketCategory.BILLING,
        )
        assert ticket.status == TicketStatus.OPEN

        assigned = await support_service.assign_ticket(
            ticket_id=ticket.ticket_id,
            employee_id=seeded_catalog["employee_id"],
        )
        assert assigned.status == TicketStatus.ASSIGNED
        assert assigned.assignee_id == seeded_catalog["employee_id"]

    async def test_ticket_lifecycle_and_resolved_timestamp(self, clean_db):
        cust_service = CustomerService()
        support_service = SupportService()

        cust = await cust_service.create_customer(
            first_name="Ticket", last_name="Lifecycle", email="ticket.cycle@example.com"
        )
        ticket = await support_service.create_ticket(
            customer_id=cust.customer_id,
            subject="Product defect inquiry",
            category=TicketCategory.PRODUCT_DEFECT,
        )

        t1 = await support_service.update_ticket_status(ticket.ticket_id, TicketStatus.IN_PROGRESS)
        assert t1.status == TicketStatus.IN_PROGRESS

        t2 = await support_service.update_ticket_status(ticket.ticket_id, TicketStatus.RESOLVED)
        assert t2.status == TicketStatus.RESOLVED
        assert t2.resolved_at is not None

        # Reopen
        t3 = await support_service.update_ticket_status(ticket.ticket_id, TicketStatus.OPEN)
        assert t3.status == TicketStatus.OPEN
        assert t3.resolved_at is None

    async def test_customer_comment_reactive_transition(self, clean_db):
        cust_service = CustomerService()
        support_service = SupportService()

        cust = await cust_service.create_customer(
            first_name="Reply", last_name="Customer", email="reply.cust@example.com"
        )
        ticket = await support_service.create_ticket(
            customer_id=cust.customer_id,
            subject="Return label request",
            category=TicketCategory.RETURN_REFUND,
        )
        await support_service.update_ticket_status(
            ticket.ticket_id, TicketStatus.WAITING_ON_CUSTOMER
        )

        # Customer replies
        await support_service.add_comment(
            ticket_id=ticket.ticket_id,
            body="I have attached the receipt",
            author_type="CUSTOMER",
            author_id=cust.customer_id,
        )

        updated_ticket = await support_service.get_ticket(ticket.ticket_id)
        assert updated_ticket.status == TicketStatus.IN_PROGRESS

    async def test_invalid_ticket_state_transition(self, clean_db):
        cust_service = CustomerService()
        support_service = SupportService()

        cust = await cust_service.create_customer(
            first_name="Illegal", last_name="Ticket", email="illegal.ticket@example.com"
        )
        ticket = await support_service.create_ticket(
            customer_id=cust.customer_id,
            subject="Invalid jump",
            category=TicketCategory.OTHER,
        )
        await support_service.update_ticket_status(ticket.ticket_id, TicketStatus.RESOLVED)
        await support_service.update_ticket_status(ticket.ticket_id, TicketStatus.CLOSED)

        # CLOSED -> IN_PROGRESS is illegal (must go CLOSED -> OPEN first)
        with pytest.raises(InvalidStateTransitionError):
            await support_service.update_ticket_status(ticket.ticket_id, TicketStatus.IN_PROGRESS)


# ------------------------------------------------------------------
# 6. IT Operations Service Tests
# ------------------------------------------------------------------


class TestITOpsService:
    """Unit and integration tests for ITOpsService."""

    async def test_list_and_get_services(self, seeded_catalog):
        service = ITOpsService()
        services = await service.list_services()
        assert len(services) >= 1

        svc = await service.get_service(seeded_catalog["service_id"])
        assert svc.service_id == seeded_catalog["service_id"]
        assert svc.current_status == ServiceStatus.OPERATIONAL

    async def test_declare_incident_reactive_degradation(self, seeded_catalog):
        service = ITOpsService()

        # SEV1 incident degrades service to OUTAGE
        inc = await service.declare_incident(
            service_id=seeded_catalog["service_id"],
            severity=IncidentSeverity.SEV1,
            summary="Payment gateway returning 500 across all regions",
        )
        assert inc.status == IncidentStatus.TRIGGERED

        svc = await service.get_service(seeded_catalog["service_id"])
        assert svc.current_status == ServiceStatus.OUTAGE

    async def test_assign_incident_auto_acknowledges(self, seeded_catalog):
        service = ITOpsService()
        inc = await service.declare_incident(
            service_id=seeded_catalog["service_id"],
            severity=IncidentSeverity.SEV2,
            summary="High latency on API",
        )
        assert inc.status == IncidentStatus.TRIGGERED

        assigned = await service.assign_incident(
            incident_id=inc.incident_id,
            commander_id=seeded_catalog["employee_id"],
        )
        assert assigned.status == IncidentStatus.ACKNOWLEDGED
        assert assigned.commander_id == seeded_catalog["employee_id"]

    async def test_incident_lifecycle_and_service_restoration(self, seeded_catalog):
        service = ITOpsService()
        inc = await service.declare_incident(
            service_id=seeded_catalog["service_id"],
            severity=IncidentSeverity.SEV1,
            summary="Critical database failover",
            commander_id=seeded_catalog["employee_id"],
        )
        await service.update_incident_status(inc.incident_id, IncidentStatus.INVESTIGATING)

        # Mitigated
        mitigated = await service.update_incident_status(
            inc.incident_id,
            IncidentStatus.MITIGATED,
            mitigation_steps="Promoted read replica to primary",
        )
        assert mitigated.status == IncidentStatus.MITIGATED
        assert mitigated.mitigated_at is not None

        # Resolved (restores service to OPERATIONAL)
        resolved = await service.update_incident_status(
            inc.incident_id,
            IncidentStatus.RESOLVED,
            root_cause="Hardware failure on primary storage volume",
        )
        assert resolved.status == IncidentStatus.RESOLVED
        assert resolved.resolved_at is not None

        svc = await service.get_service(seeded_catalog["service_id"])
        assert svc.current_status == ServiceStatus.OPERATIONAL

    async def test_post_mortem_requires_root_cause_for_sev1(self, seeded_catalog):
        service = ITOpsService()
        inc = await service.declare_incident(
            service_id=seeded_catalog["service_id"],
            severity=IncidentSeverity.SEV1,
            summary="SEV1 Outage for Post-Mortem test",
            commander_id=seeded_catalog["employee_id"],
        )
        await service.update_incident_status(inc.incident_id, IncidentStatus.INVESTIGATING)
        await service.update_incident_status(inc.incident_id, IncidentStatus.MITIGATED)
        await service.update_incident_status(inc.incident_id, IncidentStatus.RESOLVED)

        # Missing root cause raises BusinessRuleViolationError
        with pytest.raises(BusinessRuleViolationError) as exc_info:
            await service.update_incident_status(
                inc.incident_id,
                IncidentStatus.POST_MORTEM_APPROVED,
            )
        assert "requires documented root cause" in str(exc_info.value)

        # Providing root cause allows transition
        approved = await service.update_incident_status(
            inc.incident_id,
            IncidentStatus.POST_MORTEM_APPROVED,
            root_cause="BGP route misconfiguration",
        )
        assert approved.status == IncidentStatus.POST_MORTEM_APPROVED


# ------------------------------------------------------------------
# 7. Business Invariants Ground Truth Audits
# ------------------------------------------------------------------


class TestBusinessInvariants:
    """Verifies that DBInspector passes on clean state and catches intentional tampers."""

    async def test_assert_all_invariants_pass_clean_baseline(self, clean_db, db_inspector):
        res = await db_inspector.assert_all_invariants_pass()
        assert res is None

    async def test_invariant_checker_catches_negative_inventory_tamper(
        self, clean_db, seeded_catalog, db_inspector
    ):
        # Temporarily drop check constraints to simulate raw DB tamper / corrupt state
        await db_inspector.execute(
            "ALTER TABLE inventory_levels DROP CONSTRAINT IF EXISTS ck_inv_on_hand_non_neg;"
        )
        await db_inspector.execute(
            "ALTER TABLE inventory_levels DROP CONSTRAINT IF EXISTS ck_inv_conservation;"
        )
        try:
            await db_inspector.execute(
                "UPDATE inventory_levels SET on_hand_qty = -10 WHERE product_id = $1 AND warehouse_id = $2;",
                seeded_catalog["product_id"],
                seeded_catalog["warehouse_id"],
            )
            with pytest.raises(AssertionError) as exc_info:
                await db_inspector.assert_all_invariants_pass()
            assert "INV-INV-001" in str(exc_info.value)
        finally:
            await db_inspector.execute(
                "UPDATE inventory_levels SET on_hand_qty = 100 WHERE product_id = $1 AND warehouse_id = $2;",
                seeded_catalog["product_id"],
                seeded_catalog["warehouse_id"],
            )
            await db_inspector.execute(
                "ALTER TABLE inventory_levels ADD CONSTRAINT ck_inv_on_hand_non_neg CHECK (on_hand_qty >= 0);"
            )
            await db_inspector.execute(
                "ALTER TABLE inventory_levels ADD CONSTRAINT ck_inv_conservation CHECK (on_hand_qty >= (reserved_qty + allocated_qty));"
            )

    async def test_invariant_checker_catches_excessive_refund_tamper(
        self, clean_db, seeded_catalog, db_inspector
    ):
        cust_service = CustomerService()
        order_service = OrderService()
        billing_service = BillingService()

        cust = await cust_service.create_customer(
            first_name="Tamper", last_name="Refund", email="tamper.refund@example.com"
        )
        addr = await cust_service.add_customer_address(
            customer_id=cust.customer_id,
            street1="100 Tamper St",
            city="Chicago",
            state="IL",
            postal_code="60601",
        )
        order = await order_service.create_order(
            customer_id=cust.customer_id,
            shipping_address_id=addr.address_id,
            items=[{"product_id": seeded_catalog["product_id"], "quantity": 1}],
        )
        invoice = await billing_service.create_invoice(
            customer_id=cust.customer_id,
            order_id=order.order_id,
            subtotal=order.total_subtotal,
            tax_amount=order.total_tax,
        )
        payment = await billing_service.record_payment(
            invoice_id=invoice.invoice_id,
            amount=invoice.total_amount,
            payment_method=PaymentMethod.CREDIT_CARD,
        )

        async with session_scope() as s:
            ref = Refund(
                refund_ref="REF-TAMPER-001",
                payment_id=payment.payment_id,
                order_id=order.order_id,
                amount=order.total_amount + Decimal("100.00"),
                reason="Tampered excessive refund",
                approved_by=seeded_catalog["employee_id"],
                status=RefundStatus.SETTLED,
            )
            s.add(ref)

        with pytest.raises(AssertionError) as exc_info:
            await db_inspector.assert_all_invariants_pass()
        assert "INV-FIN-001" in str(exc_info.value)

    async def test_invariant_checker_catches_duplicate_settled_payment_tamper(
        self, clean_db, seeded_catalog, db_inspector
    ):
        cust_service = CustomerService()
        billing_service = BillingService()
        cust = await cust_service.create_customer(
            first_name="Tamper", last_name="Payment", email="tamper.pay@example.com"
        )
        inv = await billing_service.create_invoice(
            customer_id=cust.customer_id,
            subtotal=Decimal("100.00"),
            tax_amount=Decimal("0.00"),
            auto_post_ledger=False,
        )
        async with session_scope() as s:
            p1 = Payment(
                payment_ref="PAY-TAMP-001",
                invoice_id=inv.invoice_id,
                customer_id=cust.customer_id,
                amount=Decimal("100.00"),
                payment_method=PaymentMethod.CREDIT_CARD,
                status=PaymentStatus.SETTLED,
            )
            p2 = Payment(
                payment_ref="PAY-TAMP-002",
                invoice_id=inv.invoice_id,
                customer_id=cust.customer_id,
                amount=Decimal("100.00"),
                payment_method=PaymentMethod.ACH,
                status=PaymentStatus.SETTLED,
            )
            s.add_all([p1, p2])

        with pytest.raises(AssertionError) as exc_info:
            await db_inspector.assert_all_invariants_pass()
        assert "INV-FIN-002" in str(exc_info.value)

    async def test_invariant_checker_catches_ledger_imbalance_tamper(self, clean_db, db_inspector):
        async with session_scope() as s:
            acc = await s.scalar(
                select(LedgerAccount).where(LedgerAccount.account_id == "1010-CASH")
            )
            if not acc:
                acc = LedgerAccount(
                    account_id="1010-CASH",
                    account_name="Cash",
                    account_type=LedgerAccountType.ASSET,
                    balance=Decimal("0.00"),
                )
                s.add(acc)
                await s.flush()

            entry = LedgerEntry(
                transaction_ref="TX-UNBALANCED-TAMPER",
                account_id="1010-CASH",
                entry_type=LedgerEntryType.DEBIT,
                amount=Decimal("500.00"),
                description="Tampered unbalanced debit",
            )
            s.add(entry)

        with pytest.raises(AssertionError) as exc_info:
            await db_inspector.assert_all_invariants_pass()
        assert "INV-FIN-003" in str(exc_info.value)
