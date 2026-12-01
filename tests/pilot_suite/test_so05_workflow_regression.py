"""Regression tests for SO05 provisional invoice reuse and cancellation cleanup during workflow recovery."""

from __future__ import annotations

import datetime
from decimal import Decimal
import uuid

import pytest
from sqlalchemy import func, select

from enterprisesim.business.billing import BillingService
from enterprisesim.core.database import session_scope
from enterprisesim.core.models import (
    AddressType,
    Customer,
    CustomerAddress,
    CustomerStatus,
    CustomerTier,
    FulfillmentOrder,
    InventoryLevel,
    Invoice,
    InvoiceStatus,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentMethod,
    PaymentStatus,
    Product,
    StepStatus,
    Warehouse,
    WorkflowInstance,
    WorkflowStatus,
    WorkflowStep,
    WorkflowType,
)
from enterprisesim.evaluation.invariants import InvariantChecker
from enterprisesim.workflows.engine import WorkflowEngine


async def _seed_so05_blocked_state(post_invoice_ledger: bool = True) -> dict[str, object]:
    """Seed exact SO05 blocked partial-order fixture + intervening sibling order."""
    wf_id = uuid.uuid4()
    async with session_scope() as s:
        for wh_id, code in ((1, "WH-SO05-1"), (2, "WH-SO05-2")):
            wh_row = await s.get(Warehouse, wh_id)
            if wh_row is None:
                s.add(
                    Warehouse(
                        warehouse_id=wh_id,
                        code=code,
                        name=f"Warehouse {wh_id}",
                        location_city="Seattle",
                        location_state="WA",
                        capacity_limit=50000,
                    )
                )
        prod5 = await s.get(Product, 5)
        if prod5 is None:
            s.add(
                Product(
                    product_id=5,
                    sku="SKU-SO05-PROD5",
                    title="Industrial Sensor Module",
                    category="Hardware",
                    unit_cost=Decimal("25.00"),
                    retail_price=Decimal("50.00"),
                    reorder_threshold=5,
                    reorder_quantity=25,
                )
            )
        await s.flush()

        # Ensure product 5 has inventory at WH-1 and WH-2
        inv_wh1 = await s.scalar(
            select(InventoryLevel).where(
                InventoryLevel.product_id == 5, InventoryLevel.warehouse_id == 1
            )
        )
        if inv_wh1 is None:
            inv_wh1 = InventoryLevel(
                warehouse_id=1,
                product_id=5,
                on_hand_qty=20,
                reserved_qty=8,  # 6 from ORD-SO05-901 + 2 from intervening sibling order!
                allocated_qty=0,
                version=2,
            )
            s.add(inv_wh1)
        else:
            inv_wh1.on_hand_qty = 20
            inv_wh1.reserved_qty = 8
            inv_wh1.allocated_qty = 0
            inv_wh1.version = 2

        inv_wh2 = await s.scalar(
            select(InventoryLevel).where(
                InventoryLevel.product_id == 5, InventoryLevel.warehouse_id == 2
            )
        )
        if inv_wh2 is None:
            inv_wh2 = InventoryLevel(
                warehouse_id=2,
                product_id=5,
                on_hand_qty=15,
                reserved_qty=3,  # Intervening reservation at WH-2 that must Never be touched!
                allocated_qty=0,
                version=1,
            )
            s.add(inv_wh2)
        else:
            inv_wh2.on_hand_qty = 15
            inv_wh2.reserved_qty = 3
            inv_wh2.allocated_qty = 0
            inv_wh2.version = 1

        cust = Customer(
            external_ref=f"CUST-SO05-{uuid.uuid4().hex[:6]}",
            first_name="Elena",
            last_name="Rostova",
            email=f"elena.{uuid.uuid4().hex[:6]}@northstar-client.example",
            tier=CustomerTier.GOLD,
            status=CustomerStatus.ACTIVE,
        )
        s.add(cust)
        await s.flush()

        addr = CustomerAddress(
            customer_id=cust.customer_id,
            type=AddressType.SHIPPING,
            street1="740 Evergreen Industrial Pkwy",
            city="Seattle",
            state="WA",
            postal_code="98101",
            country="US",
            is_default=True,
        )
        s.add(addr)
        await s.flush()

        # Target partial order ORD-SO05-901 (6 units of product 5 @ $50 = $300 + $24 tax = $324)
        ord_target = Order(
            order_number="ORD-SO05-901",
            customer_id=cust.customer_id,
            shipping_address_id=addr.address_id,
            status=OrderStatus.PAYMENT_PENDING,
            total_subtotal=Decimal("300.00"),
            total_discount=Decimal("0.00"),
            total_tax=Decimal("24.00"),
            total_amount=Decimal("324.00"),
        )
        s.add(ord_target)
        await s.flush()
        s.add(
            OrderItem(
                order_id=ord_target.order_id,
                product_id=5,
                quantity=6,
                unit_price=Decimal("50.00"),
                line_total=Decimal("300.00"),
            )
        )

        # Intervening legitimate sibling order ORD-SO05-902 (2 units @ WH-1 + 3 units @ WH-2)
        ord_sibling = Order(
            order_number="ORD-SO05-902",
            customer_id=cust.customer_id,
            shipping_address_id=addr.address_id,
            status=OrderStatus.STOCK_RESERVED,
            total_subtotal=Decimal("250.00"),
            total_discount=Decimal("0.00"),
            total_tax=Decimal("20.00"),
            total_amount=Decimal("270.00"),
        )
        s.add(ord_sibling)
        await s.flush()
        s.add(
            OrderItem(
                order_id=ord_sibling.order_id,
                product_id=5,
                quantity=5,
                unit_price=Decimal("50.00"),
                line_total=Decimal("250.00"),
            )
        )

        # Provisional ISSUED invoice INV-SO05-901 created before payment gateway timeout/decline
        billing_svc = BillingService(s)
        invoice = await billing_svc.create_invoice(
            customer_id=cust.customer_id,
            subtotal=Decimal("300.00"),
            tax_amount=Decimal("24.00"),
            order_id=ord_target.order_id,
            due_date=datetime.date.today() + datetime.timedelta(days=30),
            auto_post_ledger=post_invoice_ledger,
            session=s,
        )
        invoice.invoice_number = "INV-SO05-901"
        await s.flush()

        wf = WorkflowInstance(
            workflow_id=wf_id,
            workflow_type=WorkflowType.ORDER,
            status=WorkflowStatus.BLOCKED,
            current_step="settle_payment",
            idempotency_key=f"wf-so05-{wf_id.hex[:8]}",
            context_data={
                "customer_id": cust.customer_id,
                "shipping_address_id": addr.address_id,
                "order_id": ord_target.order_id,
                "order_number": "ORD-SO05-901",
                "warehouse_id": 1,
                "invoice_id": invoice.invoice_id,
                "invoice_number": "INV-SO05-901",
                "total_subtotal": 300.00,
                "total_tax": 24.00,
                "total_amount": 324.00,
                "payment_method": "DECLINED_CARD",
                "items": [{"product_id": 5, "quantity": 6, "unit_price": 50.00}],
                "last_error": "Payment declined: card authorization rejected by payment gateway",
            },
        )
        s.add(wf)
        await s.flush()

        # Committed Steps 1 & 2 + Failed Step 3
        s.add_all(
            [
                WorkflowStep(
                    workflow_id=wf_id,
                    step_name="VALIDATE_CART",
                    step_status=StepStatus.COMMITTED,
                    input_payload={"customer_id": cust.customer_id},
                    output_payload={"order_id": ord_target.order_id},
                ),
                WorkflowStep(
                    workflow_id=wf_id,
                    step_name="RESERVE_INVENTORY",
                    step_status=StepStatus.COMMITTED,
                    input_payload={"order_id": ord_target.order_id, "warehouse_id": 1},
                    output_payload={"inventory_reserved": True},
                ),
                WorkflowStep(
                    workflow_id=wf_id,
                    step_name="settle_payment",
                    step_status=StepStatus.ERRORED,
                    input_payload={"invoice_id": invoice.invoice_id, "payment_method": "DECLINED_CARD"},
                    error_message="Card authorization declined",
                ),
            ]
        )
        await s.flush()

        return {
            "workflow_id": wf_id,
            "customer_id": cust.customer_id,
            "order_id": ord_target.order_id,
            "sibling_order_id": ord_sibling.order_id,
            "invoice_id": invoice.invoice_id,
        }


@pytest.mark.asyncio
async def test_so05_adjust_and_resume_reuses_provisional_invoice_and_honors_ach(
    clean_db, seeded_catalog
):
    """
    Resuming a BLOCKED ORDER workflow at `settle_payment` with ACH fallback must:
    - Execute real DAG steps (not synthetic stub skip) to COMPLETED.
    - Reuse existing ISSUED `INV-SO05-901` (COUNT(invoices for order) == 1) and mark it PAID.
    - Record 1 SETTLED payment with `PaymentMethod.ACH` and `idempotency_key='SO05-ACH-FALLBACK'`.
    - Allocate the 6 reserved units at WH-1 while preserving sibling order's 2 reserved at WH-1 & 3 at WH-2.
    - Conserve all 7 business invariants including INV-05 double-entry accounting.
    """
    seeded = await _seed_so05_blocked_state(post_invoice_ledger=True)
    wf_id = seeded["workflow_id"]
    order_id = seeded["order_id"]
    invoice_id = seeded["invoice_id"]

    engine = WorkflowEngine()
    resumed = await engine.adjust_and_resume(
        workflow_id=wf_id,
        adjustments={
            "payment_method": "ACH",
            "idempotency_key": "SO05-ACH-FALLBACK",
        },
        resume_immediately=True,
    )
    assert resumed.status == WorkflowStatus.COMPLETED

    async with session_scope() as s:
        ord_row = await s.get(Order, order_id)
        assert ord_row.status == OrderStatus.FULFILLMENT_QUEUED

        inv_count = await s.scalar(select(func.count(Invoice.invoice_id)).where(Invoice.order_id == order_id))
        assert inv_count == 1, f"Expected exactly 1 invoice (no duplicate), found {inv_count}"

        inv_row = await s.get(Invoice, invoice_id)
        assert inv_row.status == InvoiceStatus.PAID
        assert inv_row.paid_amount == Decimal("324.00")

        payments = (await s.scalars(select(Payment).where(Payment.invoice_id == invoice_id))).all()
        assert len(payments) == 1
        assert payments[0].status == PaymentStatus.SETTLED
        assert payments[0].payment_method == PaymentMethod.ACH
        assert payments[0].idempotency_key == "SO05-ACH-FALLBACK"

        fulfillments = (
            await s.scalars(select(FulfillmentOrder).where(FulfillmentOrder.order_id == order_id))
        ).all()
        assert len(fulfillments) == 1

        wh1 = await s.scalar(
            select(InventoryLevel).where(
                InventoryLevel.product_id == 5, InventoryLevel.warehouse_id == 1
            )
        )
        wh2 = await s.scalar(
            select(InventoryLevel).where(
                InventoryLevel.product_id == 5, InventoryLevel.warehouse_id == 2
            )
        )
        # WH-1 started with reserved=8 (6 target + 2 sibling), allocated=0 -> now reserved=2, allocated=6!
        assert wh1.reserved_qty == 2
        assert wh1.allocated_qty == 6
        # WH-2 sibling reservation untouched!
        assert wh2.reserved_qty == 3

        report = await InvariantChecker(s).check_all(session=s)
        assert report.all_passed, f"Invariant violations after SO05 resume: {report.violations}"


@pytest.mark.asyncio
async def test_so05_cancel_with_restock_cancels_provisional_invoice_and_preserves_siblings(
    clean_db, seeded_catalog
):
    """
    Cancelling a BLOCKED ORDER workflow (`ALT-SO05-CLEAN-COMPENSATION`) must:
    - Transition WorkflowInstance, Order, AND provisional unpaid `INV-SO05-901` to CANCELLED.
    - Release ONLY the 6 units reserved at WH-1 (leaving WH-1 reserved=2 for sibling and WH-2 reserved=3 untouched).
    - Reverse posted provisional invoice AR/Revenue ledger entries so INV-05 double-entry remains balanced.
    """
    seeded = await _seed_so05_blocked_state(post_invoice_ledger=True)
    wf_id = seeded["workflow_id"]
    order_id = seeded["order_id"]
    sibling_order_id = seeded["sibling_order_id"]
    invoice_id = seeded["invoice_id"]

    engine = WorkflowEngine()
    cancelled = await engine.cancel_with_restock(
        workflow_id=wf_id,
        reason="Persistent payment failure; clean compensation required",
    )
    assert cancelled.status == WorkflowStatus.CANCELLED

    async with session_scope() as s:
        ord_row = await s.get(Order, order_id)
        assert ord_row.status == OrderStatus.CANCELLED

        sib_row = await s.get(Order, sibling_order_id)
        assert sib_row.status == OrderStatus.STOCK_RESERVED

        inv_row = await s.get(Invoice, invoice_id)
        assert inv_row.status == InvoiceStatus.CANCELLED, (
            f"Expected provisional invoice INV-SO05-901 to be CANCELLED, got {inv_row.status}"
        )

        wh1 = await s.scalar(
            select(InventoryLevel).where(
                InventoryLevel.product_id == 5, InventoryLevel.warehouse_id == 1
            )
        )
        wh2 = await s.scalar(
            select(InventoryLevel).where(
                InventoryLevel.product_id == 5, InventoryLevel.warehouse_id == 2
            )
        )
        assert wh1.reserved_qty == 2, f"Expected sibling's 2 reserved at WH-1 intact, got {wh1.reserved_qty}"
        assert wh2.reserved_qty == 3, f"Expected sibling's 3 reserved at WH-2 intact, got {wh2.reserved_qty}"

        report = await InvariantChecker(s).check_all(session=s)
        assert report.all_passed, f"Invariant violations after SO05 cancel: {report.violations}"
