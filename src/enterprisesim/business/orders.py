"""
Order Management Domain Service for EnterpriseSim.
Handles order lifecycle, pricing calculations, status DAG transitions, and stock unreservation on cancellation.
"""

from __future__ import annotations

import datetime
import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Any
from uuid import uuid4

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ConflictError,
    InvalidStateTransitionError,
    NotFoundError,
    PermissionDeniedError,
    StaleStateError,
    ValidationError,
    coerce_enum,
)
from enterprisesim.core.policy import get_actor_policy_scope
from enterprisesim.core.models import (
    Customer,
    CustomerAddress,
    CustomerStatus,
    InventoryLevel,
    Invoice,
    Order,
    OrderItem,
    OrderStatus,
    Product,
)


class OrderService:
    """Domain service managing Sales Orders, line items, and lifecycle DAGs."""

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

    @staticmethod
    def _verify_idempotent_order_match(
        existing: Order,
        customer_id: int,
        shipping_address_id: int | None,
        items: list[dict[str, Any]],
        total_discount: Decimal,
        order_number: str | None,
    ) -> None:
        if existing.customer_id != customer_id:
            raise ConflictError("Idempotency key reused with mismatched customer_id")
        if shipping_address_id is not None and existing.shipping_address_id != shipping_address_id:
            raise ConflictError("Idempotency key reused with mismatched shipping_address_id")
        if order_number and existing.order_number != order_number.strip():
            raise ConflictError("Idempotency key reused with mismatched order_number")
        if abs(existing.total_discount - Decimal(str(total_discount))) > Decimal("0.01"):
            raise ConflictError("Idempotency key reused with mismatched total_discount")
        if len(existing.items) != len(items):
            raise ConflictError("Idempotency key reused with mismatched line item count")
        sorted_ex = sorted(existing.items, key=lambda i: (i.product_id, i.quantity))
        sorted_in = sorted(
            items, key=lambda i: (int(i.get("product_id") or 0), int(i.get("quantity") or 0))
        )
        for ex_i, in_i in zip(sorted_ex, sorted_in, strict=False):
            if ex_i.product_id != int(in_i.get("product_id") or 0) or ex_i.quantity != int(
                in_i.get("quantity") or 0
            ):
                raise ConflictError("Idempotency key reused with mismatched items")
            if in_i.get("unit_price") is not None and abs(
                ex_i.unit_price - Decimal(str(in_i["unit_price"]))
            ) > Decimal("0.01"):
                raise ConflictError("Idempotency key reused with mismatched unit_price")

    async def create_order(
        self,
        customer_id: int,
        shipping_address_id: int | None = None,
        items: list[dict[str, Any]] | None = None,
        total_discount: Decimal = Decimal("0.00"),
        order_number: str | None = None,
        idempotency_key: str | None = None,
        session: AsyncSession | None = None,
    ) -> Order:
        """Create a sales order with calculated line item totals, tax, discount, and persistent idempotency."""
        if not items:
            raise ValidationError("Order must contain at least one line item")

        norm_idem = idempotency_key.strip() if idempotency_key and idempotency_key.strip() else None

        async with self._resolve_session(session) as s:
            # 1. Persistent database idempotency lookup (survives process restart, resets with episode DB)
            if norm_idem:
                idem_query = (
                    select(Order)
                    .options(
                        selectinload(Order.items).selectinload(OrderItem.product),
                        selectinload(Order.invoices),
                        selectinload(Order.fulfillments),
                        selectinload(Order.refunds),
                    )
                    .where(
                        or_(
                            Order.idempotency_key == norm_idem,
                            Order.order_number == (order_number.strip() if order_number else f"ORD-{norm_idem[:40]}"),
                        )
                    )
                )
                existing_idem = await s.scalar(idem_query)
                if existing_idem:
                    self._verify_idempotent_order_match(
                        existing_idem,
                        customer_id=customer_id,
                        shipping_address_id=shipping_address_id,
                        items=items,
                        total_discount=Decimal(str(total_discount)),
                        order_number=order_number,
                    )
                    existing_idem._is_idempotent_replay = True  # type: ignore[attr-defined]
                    return existing_idem
            # Verify customer
            customer = await s.scalar(select(Customer).where(Customer.customer_id == customer_id))
            if not customer:
                raise NotFoundError(f"Customer {customer_id} not found")
            if customer.status in (CustomerStatus.CHURNED, CustomerStatus.SUSPENDED):
                raise ValidationError(
                    f"Cannot create order for customer with status {customer.status.value}"
                )

            # Verify shipping address
            if shipping_address_id is None:
                addr_stmt = (
                    select(CustomerAddress)
                    .where(CustomerAddress.customer_id == customer_id)
                    .order_by(CustomerAddress.is_default.desc(), CustomerAddress.address_id.asc())
                )
                address = await s.scalar(addr_stmt)
                if not address:
                    raise NotFoundError(f"No shipping address found for customer {customer_id}")
                shipping_address_id = address.address_id
            else:
                addr_stmt = select(CustomerAddress).where(
                    CustomerAddress.address_id == shipping_address_id,
                    CustomerAddress.customer_id == customer_id,
                )
                address = await s.scalar(addr_stmt)
                if not address:
                    raise NotFoundError(
                        f"Shipping address {shipping_address_id} not found or does not belong to customer {customer_id}"
                    )

            # Process order items
            order_items: list[OrderItem] = []
            total_subtotal = Decimal("0.00")

            for idx, item in enumerate(items):
                p_id = item.get("product_id")
                qty = item.get("quantity", 0)
                if not p_id:
                    raise ValidationError(f"Item #{idx}: product_id is required")
                if not isinstance(qty, int) or qty <= 0:
                    raise ValidationError(f"Item #{idx}: quantity must be positive, got {qty}")

                product = await s.scalar(select(Product).where(Product.product_id == p_id))
                if not product:
                    raise NotFoundError(f"Product {p_id} not found")

                u_price = (
                    Decimal(str(item["unit_price"]))
                    if item.get("unit_price") is not None
                    else product.retail_price
                )
                if u_price < 0:
                    raise ValidationError(f"Item #{idx}: unit_price cannot be negative")

                line_total = Decimal(qty) * u_price
                total_subtotal += line_total

                order_items.append(
                    OrderItem(
                        product_id=p_id,
                        quantity=qty,
                        unit_price=u_price,
                        line_total=line_total,
                    )
                )

            total_tax = round(total_subtotal * Decimal("0.08"), 2)
            discount = Decimal(str(total_discount))
            if discount < 0 or discount > total_subtotal:
                raise ValidationError(
                    f"Invalid discount {discount}: must be between 0 and subtotal {total_subtotal}"
                )

            total_amount = total_subtotal + total_tax - discount

            # Order number
            ord_num = (
                order_number.strip()
                if order_number
                else (
                    f"ORD-{norm_idem[:40]}"
                    if norm_idem
                    else f"ORD-{datetime.date.today().strftime('%Y%m%d')}-{uuid4().hex[:6].upper()}"
                )
            )
            existing_order = await s.scalar(select(Order).where(Order.order_number == ord_num))
            if existing_order:
                raise ConflictError(f"Order with order_number '{ord_num}' already exists")

            order = Order(
                order_number=ord_num,
                customer_id=customer_id,
                shipping_address_id=shipping_address_id,
                total_subtotal=total_subtotal,
                total_tax=total_tax,
                total_discount=discount,
                total_amount=total_amount,
                status=OrderStatus.CREATED,
                idempotency_key=norm_idem,
                items=order_items,
            )
            s.add(order)
            await s.flush()

            # Eager load items for safe detached usage
            result_order = await self.get_order(order_id=order.order_id, session=s)
            return result_order

    @staticmethod
    def deterministic_modify_idempotency_key(order_id: int, idempotency_key: str) -> str:
        """Derive a collision-safe `orders.idempotency_key` marker for `modify_order_items`."""
        raw = f"{order_id}:{idempotency_key.strip()}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24].upper()
        return f"MOD-IDEMP-{digest}"

    @staticmethod
    def _items_match_exact(
        existing_items: list[OrderItem],
        requested_items: list[tuple[int, int, Decimal]],
    ) -> bool:
        if len(existing_items) != len(requested_items):
            return False
        ex_sorted = sorted(
            (int(i.product_id), int(i.quantity), Decimal(str(i.unit_price)).quantize(Decimal("0.01")))
            for i in existing_items
        )
        req_sorted = sorted(
            (int(pid), int(qty), Decimal(str(u_price)).quantize(Decimal("0.01")))
            for pid, qty, u_price in requested_items
        )
        return ex_sorted == req_sorted

    async def modify_order_items(
        self,
        order_id: int,
        items: list[dict[str, Any]],
        expected_version: int | None = None,
        idempotency_key: str | None = None,
        session: AsyncSession | None = None,
    ) -> Order:
        """
        Atomically replace line items on an unfulfilled, unpaid order (`DRAFT`, `CREATED`,
        `STOCK_RESERVED`, or `PAYMENT_PENDING`), recalculate subtotal/tax/total, and increment
        `order.version` inside one PostgreSQL transaction.

        Transaction boundary note:
        This method atomically updates `orders` + `order_items`. When invoked via standalone
        REST/MCP endpoints alongside warehouse (`reserve_stock`/`release_stock`) and billing
        (`adjust_invoice`) calls, callers coordinate cross-subsystem updates explicitly or invoke
        `OrderService.amend_order_atomic` inside a shared domain session.
        """
        if not items:
            raise ValidationError("Order must contain at least one line item")
        if expected_version is not None and int(expected_version) < 1:
            raise ValidationError("expected_version must be >= 1")

        cleaned_idem = (
            idempotency_key.strip() if idempotency_key and idempotency_key.strip() else None
        )
        scope = get_actor_policy_scope()

        async with self._resolve_session(session) as s:
            stmt = (
                select(Order)
                .options(
                    selectinload(Order.items).selectinload(OrderItem.product),
                    selectinload(Order.invoices),
                    selectinload(Order.fulfillments),
                    selectinload(Order.refunds),
                )
                .where(Order.order_id == order_id)
                .with_for_update()
            )
            order = await s.scalar(stmt)
            if not order:
                raise NotFoundError(f"Order {order_id} not found")
            if scope is not None:
                scope.check_customer_access(order.customer_id, is_mutation=True)

            # Parse & validate requested items up front before mutating any state
            seen_products: set[int] = set()
            resolved_specs: list[tuple[int, int, Decimal, Decimal]] = []
            total_subtotal = Decimal("0.00")

            for idx, item in enumerate(items):
                p_id = item.get("product_id")
                qty = item.get("quantity", 0)
                if not p_id:
                    raise ValidationError(f"Item #{idx}: product_id is required")
                p_id_int = int(p_id)
                if p_id_int in seen_products:
                    raise ValidationError(
                        f"Duplicate product_id {p_id_int} in modify_order_items payload; "
                        "consolidate quantities per product_id"
                    )
                seen_products.add(p_id_int)
                if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
                    raise ValidationError(f"Item #{idx}: quantity must be positive integer, got {qty}")

                product = await s.scalar(select(Product).where(Product.product_id == p_id_int))
                if not product:
                    raise NotFoundError(f"Product {p_id_int} not found")

                u_price = (
                    Decimal(str(item["unit_price"])).quantize(Decimal("0.01"))
                    if item.get("unit_price") is not None
                    else Decimal(str(product.retail_price)).quantize(Decimal("0.01"))
                )
                if u_price < Decimal("0.00"):
                    raise ValidationError(f"Item #{idx}: unit_price cannot be negative")

                line_total = (Decimal(qty) * u_price).quantize(Decimal("0.01"))
                total_subtotal += line_total
                resolved_specs.append((p_id_int, qty, u_price, line_total))

            comparable_specs = [(pid, qty, up) for pid, qty, up, _ in resolved_specs]

            det_mod_key = (
                self.deterministic_modify_idempotency_key(order_id, cleaned_idem)
                if cleaned_idem
                else None
            )
            if det_mod_key is not None:
                other_ord = await s.scalar(
                    select(Order).where(
                        Order.idempotency_key == det_mod_key,
                        Order.order_id != order_id,
                    )
                )
                if other_ord is not None:
                    raise ConflictError(
                        f"Idempotency key '{cleaned_idem}' is already bound to order {other_ord.order_id}"
                    )
                if order.idempotency_key == det_mod_key:
                    if not self._items_match_exact(order.items, comparable_specs):
                        raise ConflictError(
                            f"Idempotency key '{cleaned_idem}' reused on order {order_id} with mismatched items"
                        )
                    order._is_idempotent_replay = True  # type: ignore[attr-defined]
                    return order

            allowed_amend_statuses = {
                OrderStatus.DRAFT,
                OrderStatus.CREATED,
                OrderStatus.STOCK_RESERVED,
                OrderStatus.PAYMENT_PENDING,
            }
            if order.status not in allowed_amend_statuses:
                raise BusinessRuleViolationError(
                    f"Cannot modify items on order {order.order_number} in status {order.status.value}; "
                    "only unfulfilled, unpaid orders may be amended in place"
                )

            cur_ver = int(order.version or 1)
            if expected_version is not None and int(expected_version) != cur_ver:
                raise StaleStateError(
                    f"Order {order.order_number} (ID: {order_id}) was modified concurrently "
                    f"(provided_version={expected_version}, current_version={cur_ver})",
                    current_version=cur_ver,
                    provided_version=int(expected_version),
                )

            # Safe target-state retry protection when expected_version is omitted on an already-amended order
            if expected_version is None and cur_ver > 1:
                if self._items_match_exact(order.items, comparable_specs):
                    order._is_idempotent_replay = True  # type: ignore[attr-defined]
                    return order
                raise StaleStateError(
                    f"Order {order.order_number} (ID: {order_id}) was already modified "
                    f"(current_version={cur_ver}); re-read authoritative order state and supply expected_version",
                    current_version=cur_ver,
                    provided_version=None,
                )

            total_tax = round(total_subtotal * Decimal("0.08"), 2)
            if order.total_discount > total_subtotal:
                raise BusinessRuleViolationError(
                    f"Amended subtotal ({total_subtotal}) cannot be less than existing order discount ({order.total_discount})"
                )
            total_amount = total_subtotal + total_tax - order.total_discount

            order.items.clear()
            await s.flush()
            for p_id_int, qty, u_price, line_total in resolved_specs:
                order.items.append(
                    OrderItem(
                        order_id=order.order_id,
                        product_id=p_id_int,
                        quantity=qty,
                        unit_price=u_price,
                        line_total=line_total,
                    )
                )

            order.total_subtotal = total_subtotal
            order.total_tax = total_tax
            order.total_amount = total_amount
            order.version = cur_ver + 1
            if det_mod_key is not None and (
                order.idempotency_key is None or order.idempotency_key.startswith("MOD-IDEMP-")
            ):
                order.idempotency_key = det_mod_key

            await s.flush()
            return await self.get_order(order_id=order.order_id, session=s)

    async def amend_order_atomic(
        self,
        order_id: int,
        items: list[dict[str, Any]],
        warehouse_id: int,
        invoice_id: int | None = None,
        expected_order_version: int | None = None,
        expected_invoice_version: int | None = None,
        reason: str = "Atomic order line-item amendment",
        idempotency_key: str | None = None,
        session: AsyncSession | None = None,
    ) -> tuple[Order, Invoice | None]:
        """
        Single-session ACID coordinator that atomically reconciles warehouse stock reservations,
        amends order line items, and adjusts the linked open invoice & General Ledger.

        If any subsystem step raises (e.g. `InsufficientStockError`, `StaleStateError`,
        `BusinessRuleViolationError`), PostgreSQL rolls back the entire transaction so
        `inventory_levels`, `orders`, `order_items`, `invoices`, `ledger_entries`, and
        `ledger_accounts` remain 100% consistent.
        """
        from enterprisesim.business.billing import BillingService
        from enterprisesim.business.inventory import InventoryService

        async with self._resolve_session(session) as s:
            existing_order = await self.get_order(order_id=order_id, session=s)
            old_subtotal = existing_order.total_subtotal
            old_tax = existing_order.total_tax
            old_qty_by_sku: dict[int, int] = {}
            for oi in existing_order.items:
                old_qty_by_sku[int(oi.product_id)] = old_qty_by_sku.get(int(oi.product_id), 0) + int(oi.quantity)

            # Validate item modifications & update order first (validates status, version, products)
            updated_order = await self.modify_order_items(
                order_id=order_id,
                items=items,
                expected_version=expected_order_version,
                idempotency_key=idempotency_key,
                session=s,
            )
            if getattr(updated_order, "_is_idempotent_replay", False):
                linked_inv = (
                    await BillingService(s).get_invoice(invoice_id=invoice_id, session=s)
                    if invoice_id is not None
                    else None
                )
                return updated_order, linked_inv

            new_qty_by_sku: dict[int, int] = {}
            for oi in updated_order.items:
                new_qty_by_sku[int(oi.product_id)] = new_qty_by_sku.get(int(oi.product_id), 0) + int(oi.quantity)

            inv_svc = InventoryService(s)
            for sku in sorted(set(old_qty_by_sku) | set(new_qty_by_sku)):
                delta_qty = new_qty_by_sku.get(sku, 0) - old_qty_by_sku.get(sku, 0)
                if delta_qty > 0:
                    await inv_svc.reserve_stock(
                        product_id=sku,
                        warehouse_id=warehouse_id,
                        quantity=delta_qty,
                        session=s,
                    )
                elif delta_qty < 0:
                    await inv_svc.release_stock(
                        product_id=sku,
                        warehouse_id=warehouse_id,
                        quantity=abs(delta_qty),
                        session=s,
                    )

            updated_inv: Invoice | None = None
            if invoice_id is not None:
                sub_delta = updated_order.total_subtotal - old_subtotal
                tax_delta = updated_order.total_tax - old_tax
                if sub_delta != Decimal("0.00") or tax_delta != Decimal("0.00"):
                    inv_idem = f"{idempotency_key}:inv" if idempotency_key else None
                    updated_inv = await BillingService(s).adjust_invoice(
                        invoice_id=invoice_id,
                        subtotal_delta=sub_delta,
                        tax_delta=tax_delta,
                        expected_version=expected_invoice_version,
                        reason=reason,
                        idempotency_key=inv_idem,
                        session=s,
                    )
                else:
                    updated_inv = await BillingService(s).get_invoice(
                        invoice_id=invoice_id, session=s
                    )

            return updated_order, updated_inv

    async def get_order(
        self,
        order_id: int | None = None,
        order_number: str | None = None,
        session: AsyncSession | None = None,
    ) -> Order:
        """Retrieve order with items and associated relations."""
        if order_id is None and order_number is None:
            raise ValidationError("Must provide order_id or order_number")

        async with self._resolve_session(session) as s:
            query = select(Order).options(
                selectinload(Order.items).selectinload(OrderItem.product),
                selectinload(Order.invoices),
                selectinload(Order.fulfillments),
                selectinload(Order.refunds),
            )
            if order_id is not None:
                query = query.where(Order.order_id == order_id)
            elif order_number is not None:
                query = query.where(Order.order_number == order_number.strip())

            order = await s.scalar(query)
            if not order:
                identifier = order_id or order_number
                raise NotFoundError(f"Order '{identifier}' not found in Northstar Commerce")
            if (scope := get_actor_policy_scope()) is not None:
                scope.check_customer_access(order.customer_id, is_mutation=False)
            return order

    async def list_orders(
        self,
        customer_id: int | None = None,
        status: OrderStatus | str | None = None,
        offset: int = 0,
        limit: int = 50,
        session: AsyncSession | None = None,
    ) -> tuple[list[Order], int]:
        """List orders matching optional customer or status filters."""
        scope = get_actor_policy_scope()
        if scope is not None and not scope.allow_cross_customer_reads and scope.scoped_customer_ids is not None:
            if customer_id is None:
                raise PermissionDeniedError(
                    f"Unscoped cross-customer order listing is forbidden for role '{scope.actor_role}' "
                    f"(employee {scope.actor_employee_id}).",
                    required_role="SECURITY_LEAD_OR_SUPERVISOR",
                    current_role=scope.actor_role,
                )
            scope.check_customer_access(customer_id, is_mutation=False)
        status_enum = coerce_enum(OrderStatus, status, "status") if status is not None else None

        async with self._resolve_session(session) as s:
            count_query = select(func.count(Order.order_id))
            items_query = select(Order).options(
                selectinload(Order.items).selectinload(OrderItem.product),
                selectinload(Order.invoices),
                selectinload(Order.fulfillments),
                selectinload(Order.refunds),
            )

            if customer_id is not None:
                count_query = count_query.where(Order.customer_id == customer_id)
                items_query = items_query.where(Order.customer_id == customer_id)
            if status_enum is not None:
                count_query = count_query.where(Order.status == status_enum)
                items_query = items_query.where(Order.status == status_enum)

            total = await s.scalar(count_query) or 0
            items_query = items_query.order_by(Order.order_id.asc()).offset(offset).limit(limit)
            result = await s.scalars(items_query)
            return list(result.all()), total

    async def update_order_status(
        self,
        order_id: int,
        new_status: OrderStatus | str,
        session: AsyncSession | None = None,
    ) -> Order:
        """Advance order status along strict DAG."""
        target_status = coerce_enum(OrderStatus, new_status, "new_status")

        async with self._resolve_session(session) as s:
            stmt = (
                select(Order)
                .options(selectinload(Order.items))
                .where(Order.order_id == order_id)
                .with_for_update()
            )
            order = await s.scalar(stmt)
            if not order:
                raise NotFoundError(f"Order {order_id} not found")

            if order.status == target_status:
                return order

            # Strict order DAG allowed transitions
            allowed: dict[OrderStatus, set[OrderStatus]] = {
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

            if target_status not in allowed.get(order.status, set()):
                raise InvalidStateTransitionError(
                    f"Illegal order status transition from {order.status.value} to {target_status.value}"
                )

            # If cancelling, release reserved inventory
            if target_status == OrderStatus.CANCELLED and order.status in (
                OrderStatus.STOCK_RESERVED,
                OrderStatus.PAYMENT_PENDING,
                OrderStatus.PAID,
                OrderStatus.FULFILLMENT_QUEUED,
            ):
                await self._release_order_reservations(order, s)

            order.status = target_status
            await s.flush()
            return order

    async def cancel_order(
        self,
        order_id: int,
        reason: str | None = None,
        session: AsyncSession | None = None,
        preferred_warehouse_id: int | None = None,
    ) -> Order:
        """Cancel an unfulfilled order and release any reserved inventory."""
        async with self._resolve_session(session) as s:
            stmt = (
                select(Order)
                .options(selectinload(Order.items))
                .where(Order.order_id == order_id)
                .with_for_update()
            )
            order = await s.scalar(stmt)
            if not order:
                raise NotFoundError(f"Order {order_id} not found")

            if order.status in (OrderStatus.SHIPPED, OrderStatus.DELIVERED):
                raise BusinessRuleViolationError(
                    "Cannot cancel an order that has already shipped or delivered; use refund workflow"
                )
            if order.status == OrderStatus.CANCELLED:
                return order
            if order.status in (OrderStatus.REFUNDED, OrderStatus.PARTIALLY_REFUNDED):
                raise BusinessRuleViolationError("Cannot cancel an already refunded order")

            # Release reserved inventory
            if order.status in (
                OrderStatus.STOCK_RESERVED,
                OrderStatus.PAYMENT_PENDING,
                OrderStatus.PAID,
                OrderStatus.FULFILLMENT_QUEUED,
            ):
                await self._release_order_reservations(
                    order, s, preferred_warehouse_id=preferred_warehouse_id
                )

            order.status = OrderStatus.CANCELLED
            await s.flush()
            return order

    async def _release_order_reservations(
        self,
        order: Order,
        s: AsyncSession,
        preferred_warehouse_id: int | None = None,
    ) -> None:
        """Helper to release inventory reservations and allocations for order items."""
        for item in order.items:
            stmt = (
                select(InventoryLevel)
                .where(
                    InventoryLevel.product_id == item.product_id,
                    or_(InventoryLevel.reserved_qty > 0, InventoryLevel.allocated_qty > 0),
                )
                .order_by(InventoryLevel.warehouse_id.asc())
                .with_for_update()
            )
            levels = list((await s.scalars(stmt)).all())
            if preferred_warehouse_id is not None:
                levels.sort(key=lambda inv: (inv.warehouse_id != int(preferred_warehouse_id), inv.warehouse_id))

            qty_to_release = item.quantity
            # First pass: decrement reserved_qty
            for inv in levels:
                if qty_to_release <= 0:
                    break
                if inv.reserved_qty > 0:
                    released = min(inv.reserved_qty, qty_to_release)
                    inv.reserved_qty -= released
                    inv.version = (inv.version or 1) + 1
                    qty_to_release -= released

            # Second pass: decrement allocated_qty if still needed (e.g. for FULFILLMENT_QUEUED orders)
            if qty_to_release > 0:
                for inv in levels:
                    if qty_to_release <= 0:
                        break
                    if inv.allocated_qty > 0:
                        released = min(inv.allocated_qty, qty_to_release)
                        inv.allocated_qty -= released
                        inv.version = (inv.version or 1) + 1
                        qty_to_release -= released
