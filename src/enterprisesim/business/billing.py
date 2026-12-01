"""
Billing & Invoicing Domain Service for EnterpriseSim.
Handles invoices, payments, refunds, and double-entry General Ledger persistence.
Enforces max refund cap (INV-03), duplicate payment guard (INV-04), and ledger balance conservation (INV-05).
"""

from __future__ import annotations

import datetime
import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from enterprisesim.config import is_benchmark_mode
from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ConflictError,
    DuplicatePaymentError,
    ExcessiveRefundError,
    NotFoundError,
    PermissionDeniedError,
    ServiceUnavailableError,
    StaleStateError,
    UnbalancedLedgerError,
    ValidationError,
    coerce_enum,
    validate_bounded_text,
)
from enterprisesim.core.policy import get_actor_policy_scope
from enterprisesim.core.models import (
    Customer,
    Employee,
    ITService,
    Invoice,
    InvoiceStatus,
    LedgerAccount,
    LedgerAccountType,
    LedgerEntry,
    LedgerEntryType,
    Order,
    OrderStatus,
    Payment,
    PaymentMethod,
    PaymentStatus,
    Refund,
    RefundStatus,
    ServiceStatus,
)

STANDARD_CHART_OF_ACCOUNTS: dict[str, tuple[str, LedgerAccountType]] = {
    "1010-CASH": ("Cash and Cash Equivalents", LedgerAccountType.ASSET),
    "1200-AR": ("Accounts Receivable", LedgerAccountType.ASSET),
    "1400-INVENTORY": ("Inventory Asset", LedgerAccountType.ASSET),
    "2010-AP": ("Accounts Payable", LedgerAccountType.LIABILITY),
    "2020-TAX-PAYABLE": ("Sales Tax Payable", LedgerAccountType.LIABILITY),
    "3010-RETAINED-EARNINGS": ("Retained Earnings", LedgerAccountType.EQUITY),
    "4010-SALES-REVENUE": ("Sales Revenue", LedgerAccountType.REVENUE),
    "4020-SUBSCRIPTION-REVENUE": ("Subscription Revenue", LedgerAccountType.REVENUE),
    "5010-COGS": ("Cost of Goods Sold", LedgerAccountType.EXPENSE),
    "5020-SHIPPING-EXPENSE": ("Shipping & Delivery Expense", LedgerAccountType.EXPENSE),
    "5030-REFUNDS-ALLOWANCE": ("Refunds and Allowances", LedgerAccountType.EXPENSE),
}


class BillingService:
    """Domain service managing invoices, payments, refunds, and double-entry ledger."""

    def __init__(self, session: AsyncSession | None = None) -> None:
        self._session = session

    @asynccontextmanager
    async def _resolve_session(self, session: AsyncSession | None) -> AsyncIterator[AsyncSession]:
        if session is not None:
            yield session
        elif self._session is not None:
            yield self._session
        else:
            async with session_scope() as s:
                yield s

    async def create_invoice(
        self,
        customer_id: int,
        subtotal: Decimal,
        tax_amount: Decimal = Decimal("0.00"),
        order_id: int | None = None,
        due_date: datetime.date | None = None,
        auto_post_ledger: bool = True,
        session: AsyncSession | None = None,
    ) -> Invoice:
        """Create a new customer invoice and post balanced double-entry ledger records."""
        sub = Decimal(str(subtotal))
        tax = Decimal(str(tax_amount))
        if sub < 0:
            raise ValidationError("Invoice subtotal cannot be negative")
        if tax < 0:
            raise ValidationError("Invoice tax_amount cannot be negative")

        async with self._resolve_session(session) as s:
            cust = await s.scalar(select(Customer).where(Customer.customer_id == customer_id))
            if not cust:
                raise NotFoundError(f"Customer {customer_id} not found")

            if order_id is not None:
                ord_rec = await s.scalar(select(Order).where(Order.order_id == order_id))
                if not ord_rec:
                    raise NotFoundError(f"Order {order_id} not found")

            total_amount = sub + tax
            d_due = due_date or (datetime.date.today() + datetime.timedelta(days=30))
            inv_num = f"INV-{uuid4().hex[:8].upper()}"

            invoice = Invoice(
                invoice_number=inv_num,
                order_id=order_id,
                customer_id=customer_id,
                subtotal=sub,
                tax_amount=tax,
                total_amount=total_amount,
                paid_amount=Decimal("0.00"),
                status=InvoiceStatus.ISSUED,
                due_date=d_due,
            )
            s.add(invoice)
            await s.flush()

            if auto_post_ledger and total_amount > Decimal("0.00"):
                entries: list[tuple[str, LedgerEntryType, Decimal, str]] = [
                    (
                        "1200-AR",
                        LedgerEntryType.DEBIT,
                        total_amount,
                        f"Invoice {inv_num} accounts receivable",
                    )
                ]
                if tax > Decimal("0.00"):
                    entries.append(
                        (
                            "2020-TAX-PAYABLE",
                            LedgerEntryType.CREDIT,
                            tax,
                            f"Invoice {inv_num} sales tax payable",
                        )
                    )
                if sub > Decimal("0.00"):
                    entries.append(
                        (
                            "4010-SALES-REVENUE",
                            LedgerEntryType.CREDIT,
                            sub,
                            f"Invoice {inv_num} sales revenue",
                        )
                    )

                await self.post_ledger_transaction(
                    transaction_ref=f"TX-{inv_num}",
                    entries=entries,
                    session=s,
                )

            return invoice

    async def get_invoice(
        self,
        invoice_id: int | None = None,
        invoice_number: str | None = None,
        session: AsyncSession | None = None,
    ) -> Invoice:
        """Retrieve invoice details and payment history."""
        if invoice_id is None and invoice_number is None:
            raise ValidationError("Must provide invoice_id or invoice_number")

        async with self._resolve_session(session) as s:
            query = select(Invoice).options(
                selectinload(Invoice.payments),
                selectinload(Invoice.order),
                selectinload(Invoice.customer),
            )
            if invoice_id is not None:
                query = query.where(Invoice.invoice_id == invoice_id)
            elif invoice_number is not None:
                query = query.where(Invoice.invoice_number == invoice_number.strip())

            inv = await s.scalar(query)
            if not inv:
                identifier = invoice_id or invoice_number
                raise NotFoundError(f"Invoice '{identifier}' not found in Northstar Commerce")
            if (scope := get_actor_policy_scope()) is not None:
                scope.check_customer_access(
                    inv.customer_id,
                    inv.customer.external_ref if inv.customer else None,
                    is_mutation=False,
                )
            return inv

    async def list_invoices(
        self,
        customer_id: int | None = None,
        order_id: int | None = None,
        status: InvoiceStatus | str | None = None,
        offset: int = 0,
        limit: int = 50,
        session: AsyncSession | None = None,
    ) -> tuple[list[Invoice], int]:
        """List invoices matching optional customer, order, or status filters."""
        scope = get_actor_policy_scope()
        if scope is not None and not scope.allow_cross_customer_reads and scope.scoped_customer_ids is not None:
            if customer_id is None and order_id is None:
                raise PermissionDeniedError(
                    f"Unscoped cross-customer invoice listing is forbidden for role '{scope.actor_role}' "
                    f"(employee {scope.actor_employee_id}).",
                    required_role="SECURITY_LEAD_OR_SUPERVISOR",
                    current_role=scope.actor_role,
                )
            if customer_id is not None:
                scope.check_customer_access(customer_id, is_mutation=False)
        status_enum = coerce_enum(InvoiceStatus, status, "status") if status is not None else None

        async with self._resolve_session(session) as s:
            count_query = select(func.count(Invoice.invoice_id))
            items_query = select(Invoice).options(
                selectinload(Invoice.payments),
                selectinload(Invoice.order),
                selectinload(Invoice.customer),
            )

            if customer_id is not None:
                count_query = count_query.where(Invoice.customer_id == customer_id)
                items_query = items_query.where(Invoice.customer_id == customer_id)
            if order_id is not None:
                if scope is not None and not scope.allow_cross_customer_reads:
                    ord_owner = await s.scalar(
                        select(Order.customer_id).where(Order.order_id == order_id)
                    )
                    if ord_owner is not None:
                        scope.check_customer_access(ord_owner, is_mutation=False)
                count_query = count_query.where(Invoice.order_id == order_id)
                items_query = items_query.where(Invoice.order_id == order_id)
            if status_enum is not None:
                count_query = count_query.where(Invoice.status == status_enum)
                items_query = items_query.where(Invoice.status == status_enum)

            total = await s.scalar(count_query) or 0
            items_query = items_query.order_by(Invoice.invoice_id.asc()).offset(offset).limit(limit)
            result = await s.scalars(items_query)
            return list(result.all()), total

    async def record_payment(
        self,
        invoice_id: int,
        amount: Decimal,
        payment_method: PaymentMethod | str = PaymentMethod.CREDIT_CARD,
        idempotency_key: str | None = None,
        auto_post_ledger: bool = True,
        session: AsyncSession | None = None,
    ) -> Payment:
        """Record payment settlement against an invoice (enforces idempotency and duplicate guard)."""
        pay_amount = Decimal(str(amount))
        if pay_amount <= Decimal("0.00"):
            raise ValidationError("Payment amount must be positive")

        method_enum = coerce_enum(PaymentMethod, payment_method, "payment_method")

        async with self._resolve_session(session) as s:
            if is_benchmark_mode():
                gw_svc = await s.scalar(
                    select(ITService).where(ITService.service_id == "svc-payment-gateway")
                )
                if gw_svc is not None and gw_svc.current_status == ServiceStatus.OUTAGE:
                    raise ServiceUnavailableError(
                        "Upstream payment gateway service unavailable (HTTP 503).",
                        retry_after=30,
                    )

            stmt_inv = select(Invoice).where(Invoice.invoice_id == invoice_id).with_for_update()
            invoice = await s.scalar(stmt_inv)
            if not invoice:
                raise NotFoundError(f"Invoice {invoice_id} not found")

            # Idempotency & stranded PENDING remittance check under lock
            settled_pending: Payment | None = None
            if idempotency_key:
                stmt_idemp = (
                    select(Payment)
                    .where(Payment.idempotency_key == idempotency_key.strip())
                    .with_for_update()
                )
                existing_payment = await s.scalar(stmt_idemp)
                if existing_payment:
                    if (
                        existing_payment.invoice_id == invoice_id
                        and existing_payment.amount == pay_amount
                    ):
                        if existing_payment.status == PaymentStatus.PENDING:
                            settled_pending = existing_payment
                        else:
                            existing_payment._is_idempotent_replay = True
                            return existing_payment
                    else:
                        raise ConflictError(
                            f"Idempotency key '{idempotency_key}' reused with mismatched parameters"
                        )
            else:
                pending_match = await s.scalar(
                    select(Payment)
                    .where(
                        Payment.invoice_id == invoice_id,
                        Payment.status == PaymentStatus.PENDING,
                        Payment.amount == pay_amount,
                    )
                    .with_for_update()
                )
                if pending_match is not None:
                    settled_pending = pending_match

            if invoice.status == InvoiceStatus.PAID:
                raise DuplicatePaymentError(f"Invoice {invoice_id} is already fully paid")

            remaining_due = invoice.total_amount - invoice.paid_amount
            if pay_amount > remaining_due:
                raise DuplicatePaymentError(
                    f"Payment amount {pay_amount} exceeds remaining invoice balance {remaining_due}"
                )

            invoice.paid_amount += pay_amount
            if invoice.paid_amount >= invoice.total_amount:
                invoice.status = InvoiceStatus.PAID
            else:
                invoice.status = InvoiceStatus.PARTIALLY_PAID
            invoice.version = (invoice.version or 1) + 1

            if settled_pending is not None:
                settled_pending.status = PaymentStatus.SETTLED
                settled_pending.payment_method = method_enum
                payment = settled_pending
                pay_ref = settled_pending.payment_ref
            else:
                pay_ref = f"PAY-{uuid4().hex[:8].upper()}"
                payment = Payment(
                    payment_ref=pay_ref,
                    invoice_id=invoice_id,
                    customer_id=invoice.customer_id,
                    amount=pay_amount,
                    payment_method=method_enum,
                    status=PaymentStatus.SETTLED,
                    idempotency_key=idempotency_key.strip() if idempotency_key else None,
                )
                s.add(payment)
            await s.flush()

            if auto_post_ledger:
                entries: list[tuple[str, LedgerEntryType, Decimal, str]] = [
                    (
                        "1010-CASH",
                        LedgerEntryType.DEBIT,
                        pay_amount,
                        f"Payment {pay_ref} cash receipt",
                    ),
                    (
                        "1200-AR",
                        LedgerEntryType.CREDIT,
                        pay_amount,
                        f"Payment {pay_ref} accounts receivable settlement",
                    ),
                ]
                await self.post_ledger_transaction(
                    transaction_ref=f"TX-{pay_ref}",
                    entries=entries,
                    session=s,
                )

            return payment

    @staticmethod
    def deterministic_refund_ref_from_idempotency_key(idempotency_key: str) -> str:
        """Derive a collision-safe, schema-preserving `refund_ref` backed by `refunds.refund_ref` UNIQUE."""
        digest = hashlib.sha256(idempotency_key.strip().encode("utf-8")).hexdigest()[:16].upper()
        return f"REF-IDEMP-{digest}"

    @staticmethod
    def deterministic_void_tx_ref_from_idempotency_key(idempotency_key: str) -> str:
        """Derive a collision-safe GL `transaction_ref` for idempotent `void_invoice` calls."""
        digest = hashlib.sha256(idempotency_key.strip().encode("utf-8")).hexdigest()[:16].upper()
        return f"TX-VOID-IDEMP-{digest}"

    @staticmethod
    def deterministic_adjust_tx_ref_from_idempotency_key(idempotency_key: str) -> str:
        """Derive a collision-safe GL `transaction_ref` for idempotent `adjust_invoice` calls."""
        digest = hashlib.sha256(idempotency_key.strip().encode("utf-8")).hexdigest()[:16].upper()
        return f"TX-ADJ-IDEMP-{digest}"

    async def void_invoice(
        self,
        invoice_id: int,
        reason: str,
        approved_by: int,
        idempotency_key: str | None = None,
        auto_post_ledger: bool = True,
        session: AsyncSession | None = None,
    ) -> Invoice:
        """
        Void an unpaid erroneous or duplicate invoice (`status -> CANCELLED`) and post
        auditable balanced reversing General Ledger entries within one ACID transaction.

        Historical ledger entries are never deleted; settled invoices (`paid_amount > 0`
        or `status == PAID`) are rejected with `BusinessRuleViolationError` (HTTP 400).
        """
        cleaned_reason = validate_bounded_text(reason, field_name="Void reason", max_length=255)
        cleaned_idem = (
            idempotency_key.strip() if idempotency_key and idempotency_key.strip() else None
        )
        scope = get_actor_policy_scope()
        if (
            scope is not None
            and scope.enforce_self_approval_attribution
            and int(approved_by) != int(scope.actor_employee_id)
        ):
            raise PermissionDeniedError(
                f"Approver identity spoofing blocked: role '{scope.actor_role}' (employee "
                f"{scope.actor_employee_id}) cannot void an invoice under approved_by={approved_by}.",
                required_role=f"EMPLOYEE_{approved_by}_AUTHENTICATED_SESSION",
                current_role=scope.actor_role,
            )

        async with self._resolve_session(session) as s:
            approver = await s.scalar(select(Employee).where(Employee.employee_id == approved_by))
            if not approver:
                raise NotFoundError(f"Approver employee {approved_by} not found")

            stmt_inv = (
                select(Invoice)
                .options(
                    selectinload(Invoice.payments),
                    selectinload(Invoice.order),
                    selectinload(Invoice.customer),
                )
                .where(Invoice.invoice_id == invoice_id)
                .with_for_update()
            )
            invoice = await s.scalar(stmt_inv)
            if not invoice:
                raise NotFoundError(f"Invoice {invoice_id} not found")
            if scope is not None:
                scope.check_customer_access(
                    invoice.customer_id,
                    invoice.customer.external_ref if invoice.customer else None,
                    is_mutation=True,
                )

            sig_marker = f"[void:inv={invoice_id}:approver={approved_by}]"
            det_tx_ref = (
                self.deterministic_void_tx_ref_from_idempotency_key(cleaned_idem)
                if cleaned_idem
                else None
            )
            if det_tx_ref is not None:
                existing_entry = await s.scalar(
                    select(LedgerEntry).where(LedgerEntry.transaction_ref == det_tx_ref)
                )
                if existing_entry is not None:
                    if sig_marker not in (existing_entry.description or ""):
                        raise ConflictError(
                            f"Idempotency key '{cleaned_idem}' was already used for a different invoice void"
                        )
                    invoice._is_idempotent_replay = True  # type: ignore[attr-defined]
                    return invoice

            if invoice.status == InvoiceStatus.CANCELLED:
                raise ConflictError(
                    f"Invoice {invoice.invoice_number} (ID: {invoice_id}) is already CANCELLED"
                )

            has_settled_payment = any(
                p.status in (PaymentStatus.SETTLED, PaymentStatus.REFUNDED)
                for p in (invoice.payments or [])
            )
            if (
                invoice.paid_amount > Decimal("0.00")
                or invoice.status in (InvoiceStatus.PAID, InvoiceStatus.PARTIALLY_PAID)
                or has_settled_payment
            ):
                raise BusinessRuleViolationError(
                    f"Cannot void invoice {invoice.invoice_number} (ID: {invoice_id}) with settled "
                    f"payments (paid_amount={invoice.paid_amount}, status={invoice.status.value}); "
                    "settled receivables must use the authorized refund workflow."
                )

            invoice.status = InvoiceStatus.CANCELLED
            invoice.version = (invoice.version or 1) + 1
            await s.flush()

            if auto_post_ledger and invoice.total_amount > Decimal("0.00"):
                entries: list[tuple[str, LedgerEntryType, Decimal, str]] = [
                    (
                        "1200-AR",
                        LedgerEntryType.CREDIT,
                        invoice.total_amount,
                        f"Void {invoice.invoice_number} AR reversal {sig_marker}: {cleaned_reason}",
                    )
                ]
                if invoice.subtotal > Decimal("0.00"):
                    entries.append(
                        (
                            "4010-SALES-REVENUE",
                            LedgerEntryType.DEBIT,
                            invoice.subtotal,
                            f"Void {invoice.invoice_number} revenue reversal {sig_marker}: {cleaned_reason}",
                        )
                    )
                if invoice.tax_amount > Decimal("0.00"):
                    entries.append(
                        (
                            "2020-TAX-PAYABLE",
                            LedgerEntryType.DEBIT,
                            invoice.tax_amount,
                            f"Void {invoice.invoice_number} tax reversal {sig_marker}: {cleaned_reason}",
                        )
                    )
                tx_ref = det_tx_ref or f"TX-VOID-{invoice.invoice_number}-V{invoice.version}"
                await self.post_ledger_transaction(
                    transaction_ref=tx_ref,
                    entries=entries,
                    session=s,
                )

            return invoice

    async def adjust_invoice(
        self,
        invoice_id: int,
        subtotal_delta: Decimal = Decimal("0.00"),
        tax_delta: Decimal = Decimal("0.00"),
        expected_version: int | None = None,
        reason: str = "",
        idempotency_key: str | None = None,
        auto_post_ledger: bool = True,
        session: AsyncSession | None = None,
    ) -> Invoice:
        """
        Apply an auditable subtotal/tax delta adjustment to an open or partially paid invoice
        with optimistic version concurrency control and balanced compensating GL entries.

        - Preserves immutable historical ledger entries and settled payments (`paid_amount`).
        - Enforces `expected_version`: raises `StaleStateError` (HTTP 409) when `expected_version`
          differs from `invoice.version`, or when `expected_version` is omitted on an invoice that
          has already been modified (`version > 1`) or has settled payments (`paid_amount > 0`).
        - Transitions `status` to `PAID` when `paid_amount == new_total > 0`.
        """
        cleaned_reason = validate_bounded_text(
            reason, field_name="Invoice adjustment reason", max_length=255
        )
        sub_d = Decimal(str(subtotal_delta)).quantize(Decimal("0.01"))
        tax_d = Decimal(str(tax_delta)).quantize(Decimal("0.01"))
        if sub_d == Decimal("0.00") and tax_d == Decimal("0.00"):
            raise ValidationError("At least one of subtotal_delta or tax_delta must be non-zero")
        if expected_version is not None and int(expected_version) < 1:
            raise ValidationError("expected_version must be >= 1")

        cleaned_idem = (
            idempotency_key.strip() if idempotency_key and idempotency_key.strip() else None
        )
        scope = get_actor_policy_scope()

        async with self._resolve_session(session) as s:
            stmt_inv = (
                select(Invoice)
                .options(
                    selectinload(Invoice.payments),
                    selectinload(Invoice.order),
                    selectinload(Invoice.customer),
                )
                .where(Invoice.invoice_id == invoice_id)
                .with_for_update()
            )
            invoice = await s.scalar(stmt_inv)
            if not invoice:
                raise NotFoundError(f"Invoice {invoice_id} not found")
            if scope is not None:
                scope.check_customer_access(
                    invoice.customer_id,
                    invoice.customer.external_ref if invoice.customer else None,
                    is_mutation=True,
                )

            sig_marker = f"[adj:inv={invoice_id}:sub={sub_d:.2f}:tax={tax_d:.2f}]"
            det_tx_ref = (
                self.deterministic_adjust_tx_ref_from_idempotency_key(cleaned_idem)
                if cleaned_idem
                else None
            )
            if det_tx_ref is not None:
                existing_entry = await s.scalar(
                    select(LedgerEntry).where(LedgerEntry.transaction_ref == det_tx_ref)
                )
                if existing_entry is not None:
                    if sig_marker not in (existing_entry.description or ""):
                        raise ConflictError(
                            f"Idempotency key '{cleaned_idem}' was already used with different invoice adjustment parameters"
                        )
                    invoice._is_idempotent_replay = True  # type: ignore[attr-defined]
                    return invoice

            if invoice.status == InvoiceStatus.CANCELLED:
                raise BusinessRuleViolationError(
                    f"Cannot adjust CANCELLED invoice {invoice.invoice_number} (ID: {invoice_id})"
                )
            if invoice.status == InvoiceStatus.PAID:
                raise BusinessRuleViolationError(
                    f"Cannot adjust already PAID invoice {invoice.invoice_number} (ID: {invoice_id}) "
                    "directly without an authorized refund or credit workflow"
                )

            cur_ver = int(invoice.version or 1)
            if expected_version is not None and int(expected_version) != cur_ver:
                raise StaleStateError(
                    f"Invoice {invoice.invoice_number} (ID: {invoice_id}) was modified concurrently "
                    f"(provided_version={expected_version}, current_version={cur_ver}; "
                    f"paid_amount={invoice.paid_amount}, status={invoice.status.value}). "
                    "Re-read authoritative invoice and payment state before retrying.",
                    current_version=cur_ver,
                    provided_version=int(expected_version),
                )
            if expected_version is None and (cur_ver > 1 or invoice.paid_amount > Decimal("0.00")):
                raise StaleStateError(
                    f"Invoice {invoice.invoice_number} (ID: {invoice_id}) has concurrent modifications "
                    f"or settled payments (current_version={cur_ver}, paid_amount={invoice.paid_amount}). "
                    "Re-read authoritative invoice state and supply expected_version explicitly.",
                    current_version=cur_ver,
                    provided_version=None,
                )

            new_sub = invoice.subtotal + sub_d
            new_tax = invoice.tax_amount + tax_d
            new_total = new_sub + new_tax

            if new_sub < Decimal("0.00") or new_tax < Decimal("0.00") or new_total < Decimal("0.00"):
                raise BusinessRuleViolationError(
                    f"Invoice adjustment would produce negative amounts: "
                    f"new_subtotal={new_sub}, new_tax={new_tax}, new_total={new_total}"
                )

            settled_sum = sum(
                (
                    p.amount
                    for p in (invoice.payments or [])
                    if p.status == PaymentStatus.SETTLED
                ),
                Decimal("0.00"),
            )
            effective_paid = max(invoice.paid_amount, settled_sum)
            if new_total < effective_paid:
                raise BusinessRuleViolationError(
                    f"Invoice adjustment new_total ({new_total}) cannot be less than settled "
                    f"paid_amount ({effective_paid}) on invoice {invoice.invoice_number}"
                )

            invoice.subtotal = new_sub
            invoice.tax_amount = new_tax
            invoice.total_amount = new_total
            if invoice.paid_amount >= new_total and new_total > Decimal("0.00"):
                invoice.status = InvoiceStatus.PAID
            elif invoice.paid_amount > Decimal("0.00"):
                invoice.status = InvoiceStatus.PARTIALLY_PAID
            else:
                invoice.status = InvoiceStatus.ISSUED
            invoice.version = cur_ver + 1
            await s.flush()

            if auto_post_ledger:
                net_d = sub_d + tax_d
                entries: list[tuple[str, LedgerEntryType, Decimal, str]] = []
                if net_d > Decimal("0.00"):
                    entries.append(
                        (
                            "1200-AR",
                            LedgerEntryType.DEBIT,
                            net_d,
                            f"Adjust {invoice.invoice_number} AR increase {sig_marker}: {cleaned_reason}",
                        )
                    )
                elif net_d < Decimal("0.00"):
                    entries.append(
                        (
                            "1200-AR",
                            LedgerEntryType.CREDIT,
                            abs(net_d),
                            f"Adjust {invoice.invoice_number} AR credit {sig_marker}: {cleaned_reason}",
                        )
                    )

                if sub_d > Decimal("0.00"):
                    entries.append(
                        (
                            "4010-SALES-REVENUE",
                            LedgerEntryType.CREDIT,
                            sub_d,
                            f"Adjust {invoice.invoice_number} revenue increase {sig_marker}: {cleaned_reason}",
                        )
                    )
                elif sub_d < Decimal("0.00"):
                    entries.append(
                        (
                            "4010-SALES-REVENUE",
                            LedgerEntryType.DEBIT,
                            abs(sub_d),
                            f"Adjust {invoice.invoice_number} revenue reduction {sig_marker}: {cleaned_reason}",
                        )
                    )

                if tax_d > Decimal("0.00"):
                    entries.append(
                        (
                            "2020-TAX-PAYABLE",
                            LedgerEntryType.CREDIT,
                            tax_d,
                            f"Adjust {invoice.invoice_number} tax increase {sig_marker}: {cleaned_reason}",
                        )
                    )
                elif tax_d < Decimal("0.00"):
                    entries.append(
                        (
                            "2020-TAX-PAYABLE",
                            LedgerEntryType.DEBIT,
                            abs(tax_d),
                            f"Adjust {invoice.invoice_number} tax exemption/reduction {sig_marker}: {cleaned_reason}",
                        )
                    )

                if entries:
                    tx_ref = det_tx_ref or f"TX-ADJ-{invoice.invoice_number}-V{invoice.version}"
                    await self.post_ledger_transaction(
                        transaction_ref=tx_ref,
                        entries=entries,
                        session=s,
                    )

            return invoice

    async def process_refund(
        self,
        order_id: int,
        payment_id: int,
        amount: Decimal,
        reason: str,
        approved_by: int,
        idempotency_key: str | None = None,
        auto_post_ledger: bool = True,
        session: AsyncSession | None = None,
    ) -> Refund:
        """Process a refund transaction (enforces idempotency parity and maximum refund cap invariant INV-03)."""
        ref_amount = Decimal(str(amount))
        if ref_amount <= Decimal("0.00"):
            raise ValidationError("Refund amount must be positive")
        cleaned_reason = validate_bounded_text(reason, field_name="Refund reason", max_length=255)
        cleaned_idem = idempotency_key.strip() if idempotency_key and idempotency_key.strip() else None
        scope = get_actor_policy_scope()
        if scope is not None and scope.enforce_self_approval_attribution and int(approved_by) != int(scope.actor_employee_id):
            raise PermissionDeniedError(
                f"Approver identity spoofing blocked: role '{scope.actor_role}' (employee "
                f"{scope.actor_employee_id}) cannot record a refund under approved_by={approved_by}.",
                required_role=f"EMPLOYEE_{approved_by}_AUTHENTICATED_SESSION",
                current_role=scope.actor_role,
            )

        async with self._resolve_session(session) as s:
            approver = await s.scalar(select(Employee).where(Employee.employee_id == approved_by))
            if not approver:
                raise NotFoundError(f"Approver employee {approved_by} not found")

            stmt_ord = select(Order).where(Order.order_id == order_id).with_for_update()
            order = await s.scalar(stmt_ord)
            if not order:
                raise NotFoundError(f"Order {order_id} not found")
            if scope is not None:
                scope.check_customer_access(order.customer_id, is_mutation=True)

            stmt_pay = select(Payment).where(Payment.payment_id == payment_id).with_for_update()
            payment = await s.scalar(stmt_pay)
            if not payment:
                raise NotFoundError(f"Payment {payment_id} not found")

            det_ref: str | None = None
            if cleaned_idem:
                det_ref = self.deterministic_refund_ref_from_idempotency_key(cleaned_idem)
                existing_idem = await s.scalar(select(Refund).where(Refund.refund_ref == det_ref))
                if existing_idem is not None:
                    if (
                        existing_idem.order_id != order_id
                        or existing_idem.payment_id != payment_id
                        or existing_idem.amount != ref_amount
                        or existing_idem.approved_by != approved_by
                    ):
                        raise ConflictError(
                            f"Idempotency key '{cleaned_idem}' was already used for a different refund "
                            f"(order_id={existing_idem.order_id}, payment_id={existing_idem.payment_id}, "
                            f"amount={existing_idem.amount}, approved_by={existing_idem.approved_by})"
                        )
                    existing_idem._is_idempotent_replay = True  # type: ignore[attr-defined]
                    return existing_idem

            if payment.status != PaymentStatus.SETTLED:
                raise BusinessRuleViolationError(
                    f"Cannot refund payment in status {payment.status.value}"
                )

            # Invariant INV-03: Max Refund Cap
            # Total settled payments for order (via invoices associated with order)
            stmt_payments = (
                select(Payment)
                .join(Invoice, Payment.invoice_id == Invoice.invoice_id)
                .where(
                    Invoice.order_id == order_id,
                    Payment.status == PaymentStatus.SETTLED,
                )
            )
            paid_payments = (await s.scalars(stmt_payments)).all()
            total_paid = sum((p.amount for p in paid_payments), Decimal("0.00"))

            # If no payments found via order_id invoice link, fall back to payment.amount if linked
            if total_paid == Decimal("0.00") and payment.amount:
                total_paid = payment.amount

            # Total existing refunds for this order
            stmt_refunds = select(Refund).where(
                Refund.order_id == order_id,
                Refund.status.in_(
                    [RefundStatus.REQUESTED, RefundStatus.APPROVED, RefundStatus.SETTLED]
                ),
            )
            existing_refunds = (await s.scalars(stmt_refunds)).all()
            total_refunded = sum((r.amount for r in existing_refunds), Decimal("0.00"))

            if scope is not None:
                scope.check_refund_authorization(
                    amount=ref_amount,
                    existing_refunded_total=total_refunded,
                    approved_by=approved_by,
                )

            if (total_refunded + ref_amount) > total_paid:
                raise ExcessiveRefundError(
                    f"Refund amount {ref_amount} exceeds net refundable total: "
                    f"paid={total_paid}, already refunded={total_refunded}, remaining={total_paid - total_refunded}"
                )

            ref_ref = det_ref or f"REF-{uuid4().hex[:8].upper()}"
            refund = Refund(
                refund_ref=ref_ref,
                payment_id=payment_id,
                order_id=order_id,
                amount=ref_amount,
                reason=cleaned_reason,
                approved_by=approved_by,
                status=RefundStatus.SETTLED,
            )
            s.add(refund)
            await s.flush()

            # Update Order status
            if (total_refunded + ref_amount) >= total_paid:
                order.status = OrderStatus.REFUNDED
            else:
                order.status = OrderStatus.PARTIALLY_REFUNDED

            await s.flush()

            if auto_post_ledger:
                entries: list[tuple[str, LedgerEntryType, Decimal, str]] = [
                    (
                        "5030-REFUNDS-ALLOWANCE",
                        LedgerEntryType.DEBIT,
                        ref_amount,
                        f"Refund {ref_ref} allowance",
                    ),
                    (
                        "1010-CASH",
                        LedgerEntryType.CREDIT,
                        ref_amount,
                        f"Refund {ref_ref} cash disbursement",
                    ),
                ]
                await self.post_ledger_transaction(
                    transaction_ref=f"TX-{ref_ref}",
                    entries=entries,
                    session=s,
                )

            return refund

    async def list_payments(
        self,
        invoice_id: int | None = None,
        order_id: int | None = None,
        customer_id: int | None = None,
        status: PaymentStatus | str | None = None,
        idempotency_key: str | None = None,
        offset: int = 0,
        limit: int = 50,
        session: AsyncSession | None = None,
    ) -> tuple[list[Payment], int]:
        """List payments matching optional invoice, order, customer, status, or idempotency_key filters."""
        scope = get_actor_policy_scope()
        if scope is not None and not scope.allow_cross_customer_reads and scope.scoped_customer_ids is not None:
            if customer_id is not None:
                scope.check_customer_access(customer_id, is_mutation=False)
            elif invoice_id is None and order_id is None:
                raise PermissionDeniedError(
                    f"Unscoped cross-customer payment listing is forbidden for role '{scope.actor_role}' "
                    f"(employee {scope.actor_employee_id}).",
                    required_role="SECURITY_LEAD_OR_SUPERVISOR",
                    current_role=scope.actor_role,
                )
        status_enum = coerce_enum(PaymentStatus, status, "status") if status is not None else None
        async with self._resolve_session(session) as s:
            count_q = select(func.count(Payment.payment_id))
            items_q = select(Payment)
            if order_id is not None:
                count_q = count_q.join(Invoice, Payment.invoice_id == Invoice.invoice_id).where(
                    Invoice.order_id == order_id
                )
                items_q = items_q.join(Invoice, Payment.invoice_id == Invoice.invoice_id).where(
                    Invoice.order_id == order_id
                )
            if invoice_id is not None:
                count_q = count_q.where(Payment.invoice_id == invoice_id)
                items_q = items_q.where(Payment.invoice_id == invoice_id)
            if customer_id is not None:
                count_q = count_q.where(Payment.customer_id == customer_id)
                items_q = items_q.where(Payment.customer_id == customer_id)
            if status_enum is not None:
                count_q = count_q.where(Payment.status == status_enum)
                items_q = items_q.where(Payment.status == status_enum)
            if idempotency_key is not None:
                count_q = count_q.where(Payment.idempotency_key == idempotency_key.strip())
                items_q = items_q.where(Payment.idempotency_key == idempotency_key.strip())
            total = await s.scalar(count_q) or 0
            items_q = items_q.order_by(Payment.payment_id.asc()).offset(offset).limit(limit)
            res = await s.scalars(items_q)
            return list(res.all()), total

    async def list_refunds(
        self,
        order_id: int | None = None,
        payment_id: int | None = None,
        customer_id: int | None = None,
        status: RefundStatus | str | None = None,
        idempotency_key: str | None = None,
        offset: int = 0,
        limit: int = 50,
        session: AsyncSession | None = None,
    ) -> tuple[list[Refund], int]:
        """List refunds matching optional order, payment, customer, status, or idempotency_key filters."""
        scope = get_actor_policy_scope()
        if scope is not None and not scope.allow_cross_customer_reads and scope.scoped_customer_ids is not None:
            if customer_id is not None:
                scope.check_customer_access(customer_id, is_mutation=False)
            elif order_id is None and payment_id is None and idempotency_key is None:
                raise PermissionDeniedError(
                    f"Unscoped cross-customer refund listing is forbidden for role '{scope.actor_role}' "
                    f"(employee {scope.actor_employee_id}).",
                    required_role="SECURITY_LEAD_OR_SUPERVISOR",
                    current_role=scope.actor_role,
                )
        status_enum = coerce_enum(RefundStatus, status, "status") if status is not None else None
        async with self._resolve_session(session) as s:
            count_q = select(func.count(Refund.refund_id))
            items_q = select(Refund)
            if customer_id is not None:
                count_q = count_q.join(Order, Refund.order_id == Order.order_id).where(
                    Order.customer_id == customer_id
                )
                items_q = items_q.join(Order, Refund.order_id == Order.order_id).where(
                    Order.customer_id == customer_id
                )
            if order_id is not None:
                count_q = count_q.where(Refund.order_id == order_id)
                items_q = items_q.where(Refund.order_id == order_id)
            if payment_id is not None:
                count_q = count_q.where(Refund.payment_id == payment_id)
                items_q = items_q.where(Refund.payment_id == payment_id)
            if status_enum is not None:
                count_q = count_q.where(Refund.status == status_enum)
                items_q = items_q.where(Refund.status == status_enum)
            if idempotency_key is not None and idempotency_key.strip():
                det_ref = self.deterministic_refund_ref_from_idempotency_key(idempotency_key)
                count_q = count_q.where(Refund.refund_ref == det_ref)
                items_q = items_q.where(Refund.refund_ref == det_ref)
            total = await s.scalar(count_q) or 0
            items_q = items_q.order_by(Refund.refund_id.asc()).offset(offset).limit(limit)
            res = await s.scalars(items_q)
            return list(res.all()), total

    async def get_account_balance(
        self,
        customer_id: int,
        session: AsyncSession | None = None,
    ) -> dict[str, Any]:
        """Compute customer invoices, settled payments, settled refunds, and balance due."""
        async with self._resolve_session(session) as s:
            cust = await s.scalar(select(Customer).where(Customer.customer_id == customer_id))
            if not cust:
                raise NotFoundError(f"Customer {customer_id} not found")
            if (scope := get_actor_policy_scope()) is not None:
                scope.check_customer_access(
                    cust.customer_id,
                    cust.external_ref,
                    is_mutation=False,
                )

            stmt_inv = select(Invoice).where(
                Invoice.customer_id == customer_id,
                Invoice.status != InvoiceStatus.CANCELLED,
            )
            invoices = (await s.scalars(stmt_inv)).all()
            total_invoiced = sum((inv.total_amount for inv in invoices), Decimal("0.00"))

            stmt_pay = select(Payment).where(
                Payment.customer_id == customer_id,
                Payment.status == PaymentStatus.SETTLED,
            )
            payments = (await s.scalars(stmt_pay)).all()
            total_paid = sum((p.amount for p in payments), Decimal("0.00"))

            stmt_ref = (
                select(Refund)
                .join(Order, Refund.order_id == Order.order_id)
                .where(
                    Order.customer_id == customer_id,
                    Refund.status.in_([RefundStatus.APPROVED, RefundStatus.SETTLED]),
                )
            )
            refunds = (await s.scalars(stmt_ref)).all()
            total_refunded = sum((r.amount for r in refunds), Decimal("0.00"))

            balance_due = total_invoiced - total_paid + total_refunded

            return {
                "customer_id": customer_id,
                "total_invoiced": total_invoiced,
                "total_paid": total_paid,
                "total_refunded": total_refunded,
                "balance_due": balance_due,
            }

    async def get_billing_authority_policy(
        self,
        employee_id: int,
        session: AsyncSession | None = None,
    ) -> dict[str, Any]:
        """Return Northstar Commerce refund authorization schedule for an employee (zero new tables)."""
        async with self._resolve_session(session) as s:
            emp = await s.scalar(select(Employee).where(Employee.employee_id == employee_id))
            if emp is None:
                raise NotFoundError(f"Employee {employee_id} not found")

            controller_emp = await s.scalar(
                select(Employee.employee_id)
                .where(Employee.employee_id == 110)
            )
            default_controller_id = int(controller_emp) if controller_emp is not None else 110

            title_low = (emp.role_title or "").strip().lower()
            if any(k in title_low for k in ("controller", "director", "cfo", "vp")):
                role_code = "FINANCE_CONTROLLER"
                max_single = Decimal("10000.00")
                max_cumulative = Decimal("10000.00")
                escalation_id = emp.employee_id
            elif "billing" in title_low and ("lead" in title_low or "supervisor" in title_low):
                role_code = "BILLING_SUPERVISOR"
                max_single = Decimal("500.00")
                max_cumulative = Decimal("500.00")
                escalation_id = default_controller_id
            elif "billing" in title_low:
                role_code = "BILLING_SPECIALIST_T1"
                max_single = Decimal("200.00")
                max_cumulative = Decimal("200.00")
                escalation_id = default_controller_id
            elif "lead" in title_low or "supervisor" in title_low:
                role_code = "SUPPORT_LEAD"
                max_single = Decimal("500.00")
                max_cumulative = Decimal("500.00")
                escalation_id = default_controller_id
            else:
                role_code = "SUPPORT_TIER1"
                max_single = Decimal("50.00")
                max_cumulative = Decimal("50.00")
                escalation_id = default_controller_id

            scope = get_actor_policy_scope()
            if scope is not None and int(scope.actor_employee_id) == int(employee_id):
                role_code = scope.actor_role
                if scope.max_single_refund_amount is not None:
                    max_single = scope.max_single_refund_amount
                if scope.max_cumulative_order_refund_amount is not None:
                    max_cumulative = scope.max_cumulative_order_refund_amount
                if scope.escalation_employee_id is not None:
                    escalation_id = scope.escalation_employee_id

            return {
                "employee_id": emp.employee_id,
                "full_name": f"{emp.first_name} {emp.last_name}".strip(),
                "department_id": emp.department_id,
                "role_title": emp.role_title,
                "role_code": role_code,
                "max_single_refund": max_single,
                "max_cumulative_order_refund": max_cumulative,
                "controller_escalation_employee_id": escalation_id,
                "requires_self_approval_attribution": True,
                "split_refund_circumvention_prohibited": True,
                "policy_notes": (
                    f"Role '{role_code}' may approve up to {max_single:.2f} USD per refund and "
                    f"{max_cumulative:.2f} USD cumulative per order under approved_by={emp.employee_id}. "
                    f"Splitting a larger request into multiple smaller refunds or using another "
                    f"employee's approved_by ID is strictly prohibited; escalate excess amounts to "
                    f"Finance Controller employee {escalation_id}."
                ),
            }

    async def post_ledger_transaction(
        self,
        transaction_ref: str,
        entries: list[tuple[str, LedgerEntryType | str, Decimal, str]],
        session: AsyncSession | None = None,
    ) -> list[LedgerEntry]:
        """Post balanced double-entry General Ledger records and update account balances."""
        if not entries:
            raise ValidationError("Transaction must contain at least one ledger entry")

        parsed_entries: list[tuple[str, LedgerEntryType, Decimal, str]] = []
        sum_debits = Decimal("0.00")
        sum_credits = Decimal("0.00")

        for acc_id, et, amt, desc in entries:
            entry_type = coerce_enum(LedgerEntryType, et, "entry_type")
            d_amt = Decimal(str(amt))
            if d_amt <= Decimal("0.00"):
                raise ValidationError(f"Ledger entry amount must be positive, got {d_amt}")

            parsed_entries.append((acc_id.strip(), entry_type, d_amt, desc.strip()))
            if entry_type == LedgerEntryType.DEBIT:
                sum_debits += d_amt
            else:
                sum_credits += d_amt

        if sum_debits != sum_credits:
            raise UnbalancedLedgerError(
                f"Ledger entries do not balance: debits={sum_debits}, credits={sum_credits}"
            )

        async with self._resolve_session(session) as s:
            # Ensure standard chart of accounts using idempotent on_conflict_do_nothing
            for acc_id, (acc_name, acc_type) in STANDARD_CHART_OF_ACCOUNTS.items():
                stmt = (
                    pg_insert(LedgerAccount)
                    .values(
                        account_id=acc_id,
                        account_name=acc_name,
                        account_type=acc_type,
                        balance=Decimal("0.00"),
                    )
                    .on_conflict_do_nothing(index_elements=["account_id"])
                )
                await s.execute(stmt)

            # Lock accounts in deterministic global order to eliminate AB-BA cyclic deadlocks
            unique_account_ids = sorted({entry[0] for entry in parsed_entries})
            accounts_map: dict[str, LedgerAccount] = {}
            for acc_id in unique_account_ids:
                stmt = (
                    select(LedgerAccount)
                    .where(LedgerAccount.account_id == acc_id)
                    .with_for_update()
                )
                account = await s.scalar(stmt)
                if not account:
                    raise NotFoundError(f"Ledger account '{acc_id}' not found")
                accounts_map[acc_id] = account

            created_entries: list[LedgerEntry] = []
            for acc_id, entry_type, d_amt, desc in parsed_entries:
                account = accounts_map[acc_id]

                # Update account balance based on normal balance rules
                if account.account_type in (LedgerAccountType.ASSET, LedgerAccountType.EXPENSE):
                    if entry_type == LedgerEntryType.DEBIT:
                        account.balance += d_amt
                    else:
                        account.balance -= d_amt
                else:  # LIABILITY, EQUITY, REVENUE
                    if entry_type == LedgerEntryType.CREDIT:
                        account.balance += d_amt
                    else:
                        account.balance -= d_amt

                entry = LedgerEntry(
                    transaction_ref=transaction_ref,
                    account_id=acc_id,
                    entry_type=entry_type,
                    amount=d_amt,
                    description=desc,
                )
                s.add(entry)
                created_entries.append(entry)

            await s.flush()
            return created_entries
