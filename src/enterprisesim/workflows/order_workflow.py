"""
Customer Order Multi-Step Workflow (5 Steps).

DAG Sequence:
1. validate_cart: validates customer, addresses, creates order in CREATED status.
2. reserve_inventory: locks and reserves warehouse inventory, advances order to STOCK_RESERVED.
3. process_payment: creates invoice, captures payment, advances order to PAID.
4. create_fulfillment: allocates stock, creates FulfillmentOrder, advances order to FULFILLMENT_QUEUED.
5. issue_invoice: finalizes invoice settlement and general ledger posting, marks workflow COMPLETED.
"""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from enterprisesim.business.billing import BillingService
from enterprisesim.business.customers import CustomerService
from enterprisesim.business.inventory import InventoryService
from enterprisesim.business.orders import OrderService
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ValidationError,
)
from enterprisesim.core.models import (
    AddressType,
    CustomerStatus,
    Invoice,
    InvoiceStatus,
    LedgerEntry,
    LedgerEntryType,
    OrderStatus,
    PaymentMethod,
    WorkflowType,
)
from enterprisesim.workflows.engine import (
    StepDefinition,
    WorkflowDefinition,
    workflow_engine,
)

logger = logging.getLogger("enterprisesim.workflows.order")


async def step_validate_cart(context: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """Step 1: Validate customer status, address, items, and persist order in CREATED status."""
    raw_cust_id = context.get("customer_id")
    if not raw_cust_id:
        raise ValidationError("customer_id is required")
    try:
        customer_id = int(raw_cust_id)
    except (ValueError, TypeError):
        customer_id = raw_cust_id

    cust_svc = CustomerService(session)
    customer = await cust_svc.get_customer(customer_id, session=session)
    if customer.status in (CustomerStatus.SUSPENDED, CustomerStatus.CHURNED):
        raise BusinessRuleViolationError(
            f"Customer {customer_id} is in status {customer.status.value} and cannot place orders"
        )

    # Address resolution
    shipping_address_id = context.get("shipping_address_id")
    shipping_addr_text = context.get("shipping_address")
    if not shipping_address_id:
        addresses = await cust_svc.get_customer_addresses(customer_id, session=session)
        if addresses:
            shipping_address_id = addresses[0].address_id
        else:
            # Create default shipping address for customer
            new_addr = await cust_svc.add_customer_address(
                customer_id=customer_id,
                street1=shipping_addr_text or "100 Market St",
                city="Austin",
                state="TX",
                postal_code="78701",
                type=AddressType.SHIPPING,
                session=session,
            )
            shipping_address_id = new_addr.address_id

    items = context.get("items") or []
    if not items:
        raise ValidationError("Order must contain at least one item")

    # Clean items format
    order_items_input: list[dict[str, Any]] = []
    for item in items:
        order_items_input.append(
            {
                "product_id": int(item["product_id"]),
                "quantity": int(item["quantity"]),
                "unit_price": Decimal(str(item.get("unit_price", "50.00"))),
            }
        )

    order_svc = OrderService(session)
    order = await order_svc.create_order(
        customer_id=customer_id,
        shipping_address_id=shipping_address_id,
        items=order_items_input,
        session=session,
    )

    return {
        "order_id": order.order_id,
        "order_number": order.order_number,
        "customer_id": customer_id,
        "shipping_address_id": shipping_address_id,
        "total_amount": float(order.total_amount),
        "total_subtotal": float(order.total_subtotal),
        "total_tax": float(order.total_tax),
        "order_status": order.status.value,
        "items": [
            {
                "product_id": item.product_id,
                "quantity": item.quantity,
                "unit_price": float(item.unit_price),
            }
            for item in order.items
        ],
    }


async def step_reserve_inventory(context: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """Step 2: Atomically lock and reserve warehouse inventory, advancing order to STOCK_RESERVED."""
    order_id = context.get("order_id")
    if not order_id:
        raise ValidationError("order_id missing from workflow context")

    warehouse_id = int(context.get("warehouse_id", 1))
    items = context.get("items", [])
    inv_svc = InventoryService(session)

    # Reserve each line item
    for item in items:
        p_id = int(item["product_id"])
        qty = int(item["quantity"])
        await inv_svc.reserve_stock(p_id, warehouse_id, qty, session=session)

    order_svc = OrderService(session)
    order = await order_svc.update_order_status(
        order_id, OrderStatus.STOCK_RESERVED, session=session
    )

    return {
        "order_status": order.status.value,
        "warehouse_id": warehouse_id,
        "inventory_reserved": True,
    }


async def step_process_payment(context: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """Step 3: Capture customer payment against provisional invoice, advancing order to PAID."""
    order_id = context.get("order_id")
    customer_id = context.get("customer_id")
    payment_method_raw = str(context.get("payment_method", "CREDIT_CARD")).strip().upper()

    # Failure Injection checkpoint for DECLINED_CARD
    if payment_method_raw == "DECLINED_CARD" or context.get("simulate_payment_decline"):
        raise BusinessRuleViolationError(
            "Payment declined: card authorization rejected by payment gateway"
        )

    try:
        resolved_method = PaymentMethod(payment_method_raw)
    except ValueError:
        resolved_method = PaymentMethod.CREDIT_CARD

    subtotal = Decimal(str(context.get("total_subtotal", context.get("total_amount", "100.00"))))
    tax_amount = Decimal(str(context.get("total_tax", "0.00")))
    total_amount = Decimal(str(context.get("total_amount", "100.00")))

    billing_svc = BillingService(session)
    existing_invoice_id = context.get("invoice_id")
    invoice: Invoice | None = None
    if existing_invoice_id is not None:
        invoice = await session.get(Invoice, int(existing_invoice_id))
        if invoice is not None and invoice.status == InvoiceStatus.CANCELLED:
            invoice = None

    if invoice is None:
        invoice = await billing_svc.create_invoice(
            customer_id=customer_id,
            subtotal=subtotal,
            tax_amount=tax_amount,
            order_id=order_id,
            auto_post_ledger=False,
            session=session,
        )

    effective_idemp = (
        str(context["idempotency_key"])
        if context.get("idempotency_key")
        else f"pay-ord-{order_id}-{invoice.invoice_id}"
    )

    payment = await billing_svc.record_payment(
        invoice_id=invoice.invoice_id,
        amount=total_amount,
        payment_method=resolved_method,
        idempotency_key=effective_idemp,
        auto_post_ledger=False,
        session=session,
    )

    order_svc = OrderService(session)
    order = await order_svc.update_order_status(order_id, OrderStatus.PAID, session=session)

    return {
        "invoice_id": invoice.invoice_id,
        "invoice_number": invoice.invoice_number,
        "payment_id": payment.payment_id,
        "payment_ref": payment.payment_ref,
        "payment_reference": payment.payment_ref,
        "payment_method": payment.payment_method.value,
        "order_status": order.status.value,
        "payment_settled": True,
    }


async def step_create_fulfillment(context: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """Step 4: Allocate reserved stock, create FulfillmentOrder, advancing order to FULFILLMENT_QUEUED."""
    order_id = context.get("order_id")
    warehouse_id = int(context.get("warehouse_id", 1))
    items = context.get("items", [])

    inv_svc = InventoryService(session)
    # Move from reserved to allocated
    for item in items:
        p_id = int(item["product_id"])
        qty = int(item["quantity"])
        await inv_svc.allocate_stock(p_id, warehouse_id, qty, session=session)

    carrier = context.get("carrier", "UPS")
    fulfillment = await inv_svc.create_fulfillment_order(
        order_id=order_id,
        warehouse_id=warehouse_id,
        carrier=carrier,
        session=session,
    )

    order_svc = OrderService(session)
    order = await order_svc.update_order_status(
        order_id, OrderStatus.FULFILLMENT_QUEUED, session=session
    )

    return {
        "fulfillment_id": fulfillment.fulfillment_id,
        "tracking_number": fulfillment.tracking_number,
        "carrier": fulfillment.carrier,
        "order_status": order.status.value,
        "fulfillment_queued": True,
    }


async def step_issue_invoice(context: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """Step 5: Post balanced double-entry accounting records, completing workflow."""
    invoice_id = context.get("invoice_id")
    total_amount = Decimal(str(context.get("total_amount", "100.00")))
    subtotal = Decimal(str(context.get("total_subtotal", total_amount)))
    tax_amount = Decimal(str(context.get("total_tax", "0.00")))

    billing_svc = BillingService(session)
    inv_obj = await session.get(Invoice, int(invoice_id)) if invoice_id is not None else None
    already_posted_ar = False
    if inv_obj is not None:
        existing_ar_tx = await session.scalar(
            select(LedgerEntry.entry_id).where(
                LedgerEntry.transaction_ref == f"TX-{inv_obj.invoice_number}"
            )
        )
        already_posted_ar = existing_ar_tx is not None

    if already_posted_ar:
        # Provisional invoice already posted 1200-AR debit / Revenue+Tax credit; settle AR -> Cash
        entries: list[tuple[str, LedgerEntryType | str, Decimal, str]] = [
            (
                "1010-CASH",
                LedgerEntryType.DEBIT,
                total_amount,
                f"Cash settlement for Invoice {inv_obj.invoice_number}",
            ),
            (
                "1200-AR",
                LedgerEntryType.CREDIT,
                total_amount,
                f"Accounts receivable cleared for Invoice {inv_obj.invoice_number}",
            ),
        ]
    else:
        # Post balanced ledger transaction for order revenue and cash settlement
        entries = [
            (
                "1010-CASH",
                LedgerEntryType.DEBIT,
                total_amount,
                f"Cash from Order {context.get('order_id')}",
            ),
            (
                "4010-SALES-REVENUE",
                LedgerEntryType.CREDIT,
                subtotal,
                f"Revenue from Order {context.get('order_id')}",
            ),
        ]
        if tax_amount > 0:
            entries.append(
                (
                    "2020-TAX-PAYABLE",
                    LedgerEntryType.CREDIT,
                    tax_amount,
                    f"Sales tax for Order {context.get('order_id')}",
                )
            )

    entries_created = await billing_svc.post_ledger_transaction(
        transaction_ref=f"TX-ORD-INV-{invoice_id}",
        entries=entries,
        session=session,
    )

    return {
        "ledger_transaction_id": entries_created[0].transaction_ref if entries_created else None,
        "invoice_status": "PAID",
        "workflow_status": "COMPLETED",
    }


# Register Workflow DAG
order_workflow_def = WorkflowDefinition(
    workflow_type=WorkflowType.ORDER,
    description="Customer Order Workflow (5 Steps: VALIDATE_CART -> RESERVE_INVENTORY -> PROCESS_PAYMENT -> CREATE_FULFILLMENT -> ISSUE_INVOICE)",
    steps=[
        StepDefinition(
            name="VALIDATE_CART",
            handler=step_validate_cart,
            aliases=["validate_cart", "VALIDATE_CUSTOMER", "INIT"],
            description="Validate customer, address, and create order in CREATED status",
        ),
        StepDefinition(
            name="RESERVE_INVENTORY",
            handler=step_reserve_inventory,
            aliases=["reserve_inventory", "RESERVE_STOCK", "RESERVE"],
            description="Reserve inventory stock in warehouse, advancing order to STOCK_RESERVED",
        ),
        StepDefinition(
            name="PROCESS_PAYMENT",
            handler=step_process_payment,
            aliases=[
                "process_payment",
                "settle_payment",
                "SETTLE_PAYMENT",
                "CAPTURE_PAYMENT",
                "PAYMENT",
            ],
            description="Create invoice and record payment, advancing order to PAID",
        ),
        StepDefinition(
            name="CREATE_FULFILLMENT",
            handler=step_create_fulfillment,
            aliases=["create_fulfillment", "FULFILL_ORDER", "FULFILLMENT"],
            description="Allocate stock and create fulfillment order in FULFILLMENT_QUEUED",
        ),
        StepDefinition(
            name="ISSUE_INVOICE",
            handler=step_issue_invoice,
            aliases=["issue_invoice", "FINALIZE_INVOICE", "SETTLE_LEDGER"],
            description="Post General Ledger records and confirm invoice paid",
        ),
    ],
)

workflow_engine.register_workflow(order_workflow_def)


def get_order_workflow_definition() -> WorkflowDefinition:
    return order_workflow_def
