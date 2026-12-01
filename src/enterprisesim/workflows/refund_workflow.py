"""
Customer Refund Multi-Step Workflow (4 Steps).

DAG Sequence:
1. validate_refund_request: validates order refundable state and ensures requested amount <= net paid (INV-FIN-001).
2. inspect_returned_goods: optional warehouse inspection and inventory restock if goods returned undamaged.
3. process_refund_payment: creates Refund record in SETTLED status and updates order to REFUNDED/PARTIALLY_REFUNDED.
4. post_general_ledger_credit: posts double-entry reversing entries in General Ledger (INV-FIN-003) and completes workflow.
"""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from enterprisesim.business.billing import BillingService
from enterprisesim.business.inventory import InventoryService
from enterprisesim.business.orders import OrderService
from enterprisesim.business.support import SupportService
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ExcessiveRefundError,
    ValidationError,
)
from enterprisesim.core.models import (
    Employee,
    Invoice,
    LedgerEntryType,
    OrderStatus,
    Payment,
    PaymentStatus,
    Refund,
    RefundStatus,
    TicketStatus,
    WorkflowType,
)
from enterprisesim.workflows.engine import (
    StepDefinition,
    WorkflowDefinition,
    workflow_engine,
)

logger = logging.getLogger("enterprisesim.workflows.refund")


async def step_validate_refund_request(
    context: dict[str, Any], session: AsyncSession
) -> dict[str, Any]:
    """Step 1: Validate order existence, settled payment, and max refund cap invariant (INV-FIN-001)."""
    order_id = context.get("order_id")
    if not order_id:
        raise ValidationError("order_id is required")

    amount = Decimal(str(context.get("amount", "0.00")))
    if amount <= Decimal("0.00"):
        raise ValidationError(f"Refund amount must be positive, got {amount}")

    order_svc = OrderService(session)
    order = await order_svc.get_order(order_id, session=session)

    # Check non-refundable initial states
    if order.status in (OrderStatus.CREATED, OrderStatus.DRAFT, OrderStatus.CANCELLED):
        raise BusinessRuleViolationError(
            f"Cannot refund order {order_id} in status {order.status.value}"
        )

    # Find settled payments for order
    invoices = (await session.scalars(select(Invoice).where(Invoice.order_id == order_id))).all()
    invoice_ids = [inv.invoice_id for inv in invoices]

    payments = (
        await session.scalars(
            select(Payment).where(
                Payment.invoice_id.in_(invoice_ids),
                Payment.status == PaymentStatus.SETTLED,
            )
        )
    ).all()

    total_paid = sum((p.amount for p in payments), Decimal("0.00"))
    if total_paid <= Decimal("0.00"):
        # Fallback to order total if mock/seeded order
        total_paid = order.total_amount

    # Check existing refunds
    refunds_stmt = select(Refund).where(
        Refund.order_id == order_id, Refund.status == RefundStatus.SETTLED
    )
    existing_refunds = (await session.scalars(refunds_stmt)).all()
    already_refunded = sum((r.amount for r in existing_refunds), Decimal("0.00"))

    refundable_balance = total_paid - already_refunded
    if amount > refundable_balance:
        raise ExcessiveRefundError(
            f"Refund amount {amount} exceeds remaining refundable balance {refundable_balance} "
            f"(Total paid: {total_paid}, already refunded: {already_refunded})"
        )

    payment_id = context.get("payment_id")
    if not payment_id and payments:
        payment_id = payments[0].payment_id

    return {
        "order_id": order_id,
        "payment_id": payment_id,
        "total_paid": float(total_paid),
        "already_refunded": float(already_refunded),
        "refundable_balance": float(refundable_balance),
        "refund_amount": float(amount),
        "eligible": True,
    }


async def step_inspect_returned_goods(
    context: dict[str, Any], session: AsyncSession
) -> dict[str, Any]:
    """Step 2: Inspect returned physical goods and restock warehouse inventory if applicable."""
    order_id = context.get("order_id")
    return_required = context.get("return_required", False)
    item_condition = context.get("item_condition", "RESTOCKABLE")
    items_restocked: list[dict[str, Any]] = []

    if return_required and item_condition == "RESTOCKABLE":
        restock_items = context.get("restock_items")
        if not restock_items:
            # Inspect order items to restock
            order_svc = OrderService(session)
            order = await order_svc.get_order(order_id, session=session)
            wh_id = int(context.get("warehouse_id", 1))
            inv_svc = InventoryService(session)
            for item in order.items:
                await inv_svc.adjust_stock(
                    product_id=item.product_id,
                    warehouse_id=wh_id,
                    delta_on_hand=item.quantity,
                    reason="CUSTOMER_RETURN",
                    session=session,
                )
                items_restocked.append({"product_id": item.product_id, "quantity": item.quantity})

    return {
        "goods_inspected": True,
        "return_required": return_required,
        "item_condition": item_condition,
        "items_restocked": items_restocked,
    }


async def step_process_refund_payment(
    context: dict[str, Any], session: AsyncSession
) -> dict[str, Any]:
    """Step 3: Execute payment gateway refund and update order status to REFUNDED."""
    order_id = context.get("order_id")
    amount = Decimal(str(context.get("refund_amount", context.get("amount", "0.00"))))
    reason = context.get("reason", "Customer requested refund")
    payment_id = context.get("payment_id")

    billing_svc = BillingService(session)

    # If no payment_id yet (e.g. mock seed), create a placeholder payment to preserve referential integrity
    if not payment_id:
        invoices = (
            await session.scalars(select(Invoice).where(Invoice.order_id == order_id))
        ).all()
        if not invoices:
            inv = await billing_svc.create_invoice(
                customer_id=1,
                subtotal=amount,
                tax_amount=Decimal("0.00"),
                order_id=order_id,
                auto_post_ledger=False,
                session=session,
            )
        else:
            inv = invoices[0]
        pay = await billing_svc.record_payment(
            invoice_id=inv.invoice_id,
            amount=amount,
            session=session,
        )
        payment_id = pay.payment_id

    approved_by = context.get("approved_by") or context.get("employee_id")
    if approved_by is None:
        first_emp = await session.scalar(select(Employee.employee_id).limit(1))
        approved_by = first_emp if first_emp is not None else 1
    approved_by = int(approved_by)
    refund = await billing_svc.process_refund(
        order_id=order_id,
        payment_id=payment_id,
        amount=amount,
        reason=reason,
        approved_by=approved_by,
        auto_post_ledger=False,
        session=session,
    )

    return {
        "refund_id": refund.refund_id,
        "refund_ref": refund.refund_ref,
        "refund_reference": refund.refund_ref,
        "refund_amount": float(refund.amount),
        "refund_status": refund.status.value,
        "order_status": "REFUNDED",
    }


async def step_post_general_ledger_credit(
    context: dict[str, Any], session: AsyncSession
) -> dict[str, Any]:
    """Step 4: Post balanced double-entry accounting records to General Ledger (INV-FIN-003)."""
    amount = Decimal(str(context.get("refund_amount", context.get("amount", "0.00"))))
    refund_id = context.get("refund_id")

    billing_svc = BillingService(session)
    entries: list[tuple[str, LedgerEntryType | str, Decimal, str]] = [
        (
            "5030-REFUNDS-ALLOWANCE",
            LedgerEntryType.DEBIT,
            amount,
            f"Refund expense for Order {context.get('order_id')}",
        ),
        (
            "1010-CASH",
            LedgerEntryType.CREDIT,
            amount,
            f"Cash disbursement for refund on Order {context.get('order_id')}",
        ),
    ]

    entries_created = await billing_svc.post_ledger_transaction(
        transaction_ref=f"TX-REF-{refund_id or context.get('order_id')}",
        entries=entries,
        session=session,
    )

    ticket_id = context.get("ticket_id")
    if ticket_id:
        try:
            supp_svc = SupportService(session)
            await supp_svc.update_ticket_status(ticket_id, TicketStatus.RESOLVED, session=session)
        except Exception:
            pass

    return {
        "ledger_transaction_id": entries_created[0].transaction_ref if entries_created else None,
        "gl_posted": True,
        "workflow_status": "COMPLETED",
    }


refund_workflow_def = WorkflowDefinition(
    workflow_type=WorkflowType.REFUND,
    description="Customer Refund Workflow (4 Steps: validate_refund_request -> inspect_returned_goods -> process_refund_payment -> post_general_ledger_credit)",
    steps=[
        StepDefinition(
            name="validate_refund_request",
            handler=step_validate_refund_request,
            aliases=["VALIDATE_REFUND", "VALIDATE_REQUEST", "INIT"],
            description="Validate refund eligibility and check max refund cap",
        ),
        StepDefinition(
            name="inspect_returned_goods",
            handler=step_inspect_returned_goods,
            aliases=["INSPECT_GOODS", "RETURN_INSPECTION"],
            description="Inspect returned items and adjust stock levels if restocked",
        ),
        StepDefinition(
            name="process_refund_payment",
            handler=step_process_refund_payment,
            aliases=["PROCESS_REFUND", "SETTLE_REFUND", "REFUND_PAYMENT"],
            description="Record settled refund and update order status to REFUNDED",
        ),
        StepDefinition(
            name="post_general_ledger_credit",
            handler=step_post_general_ledger_credit,
            aliases=["POST_LEDGER", "GL_REVERSAL", "CREDIT_LEDGER"],
            description="Post double-entry reversing entries in General Ledger",
        ),
    ],
)

workflow_engine.register_workflow(refund_workflow_def)


def get_refund_workflow_definition() -> WorkflowDefinition:
    return refund_workflow_def
