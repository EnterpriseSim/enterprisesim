"""
Inventory & Fulfillment Domain Service for EnterpriseSim.
Handles warehouse stock levels, reservations, adjustments, allocations, and fulfillment.
Enforces non-negative inventory (INV-01) and stock conservation (INV-02).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
import hashlib
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from enterprisesim.core.commit_tracker import promote_session_commits
from enterprisesim.core.database import session_scope
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ConflictError,
    InsufficientStockError,
    NotFoundError,
    PartialWorkflowFailureError,
    StaleStateError,
    TransferConservationError,
    ValidationError,
    WarehouseCapacityExceededError,
    validate_bounded_text,
)
from enterprisesim.core.models import (
    FulfillmentOrder,
    FulfillmentStatus,
    InventoryLevel,
    Product,
    PurchaseOrder,
    PurchaseOrderStatus,
    Warehouse,
    WarehouseTransfer,
    WarehouseTransferStatus,
)
from enterprisesim.failure.interceptor import get_interceptor_registry


class InventoryService:
    """Domain service managing warehouse inventory levels, reservations, and adjustments."""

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

    async def get_stock_level(
        self,
        product_id: int,
        warehouse_id: int | None = None,
        consistency: str = "eventual",
        session: AsyncSession | None = None,
    ) -> list[Any]:
        """Check stock level (on hand, reserved, allocated, available) for a product."""
        stale_rows = get_interceptor_registry().read_stale_stock_snapshot(
            product_id=product_id,
            warehouse_id=warehouse_id,
            consistency=consistency,
        )
        if stale_rows is not None:
            return [SimpleNamespace(**r) for r in stale_rows]

        async with self._resolve_session(session) as s:
            query = (
                select(InventoryLevel)
                .options(
                    selectinload(InventoryLevel.product),
                    selectinload(InventoryLevel.warehouse),
                )
                .where(InventoryLevel.product_id == product_id)
                .order_by(InventoryLevel.warehouse_id.asc())
            )
            if warehouse_id is not None:
                query = query.where(InventoryLevel.warehouse_id == warehouse_id)
            result = await s.scalars(query)
            return list(result.all())

    async def list_warehouse_inventory(
        self,
        warehouse_id: int,
        low_stock_only: bool = False,
        offset: int = 0,
        limit: int = 50,
        session: AsyncSession | None = None,
    ) -> tuple[list[InventoryLevel], int]:
        """List inventory levels in a specific warehouse facility."""
        async with self._resolve_session(session) as s:
            wh = await s.scalar(select(Warehouse).where(Warehouse.warehouse_id == warehouse_id))
            if not wh:
                raise NotFoundError(f"Warehouse {warehouse_id} not found")

            count_query = select(func.count(InventoryLevel.inventory_id)).where(
                InventoryLevel.warehouse_id == warehouse_id
            )
            items_query = (
                select(InventoryLevel)
                .options(
                    selectinload(InventoryLevel.product),
                    selectinload(InventoryLevel.warehouse),
                )
                .where(InventoryLevel.warehouse_id == warehouse_id)
            )

            if low_stock_only:
                count_query = count_query.join(Product).where(
                    (
                        InventoryLevel.on_hand_qty
                        - InventoryLevel.reserved_qty
                        - InventoryLevel.allocated_qty
                    )
                    <= Product.reorder_threshold
                )
                items_query = items_query.join(Product).where(
                    (
                        InventoryLevel.on_hand_qty
                        - InventoryLevel.reserved_qty
                        - InventoryLevel.allocated_qty
                    )
                    <= Product.reorder_threshold
                )

            total = await s.scalar(count_query) or 0
            items_query = (
                items_query.order_by(InventoryLevel.inventory_id.asc()).offset(offset).limit(limit)
            )
            result = await s.scalars(items_query)
            return list(result.all()), total

    async def reserve_stock(
        self,
        product_id: int,
        warehouse_id: int,
        quantity: int,
        expected_version: int | None = None,
        session: AsyncSession | None = None,
    ) -> InventoryLevel:
        """Atomically reserve stock for an order (guarantees non-negative available qty and optional optimistic lock)."""
        if not isinstance(quantity, int) or quantity <= 0:
            raise ValidationError(f"Reservation quantity must be positive, got {quantity}")

        # Committed primary write attempt invalidates any lagged read-replica snapshot
        get_interceptor_registry().invalidate_stale_stock_snapshot(product_id)

        async with self._resolve_session(session) as s:
            stmt = (
                select(InventoryLevel)
                .where(
                    InventoryLevel.product_id == product_id,
                    InventoryLevel.warehouse_id == warehouse_id,
                )
                .with_for_update()
            )
            inv = await s.scalar(stmt)
            if not inv:
                raise NotFoundError(
                    f"Inventory level not found for product {product_id} at warehouse {warehouse_id}"
                )

            if expected_version is not None and inv.version != expected_version:
                raise StaleStateError(
                    f"Inventory version mismatch for product {product_id} at warehouse {warehouse_id}: "
                    f"expected v{expected_version}, current v{inv.version}",
                    current_version=inv.version,
                    provided_version=expected_version,
                )

            available = inv.on_hand_qty - inv.reserved_qty - inv.allocated_qty
            if available < quantity:
                raise InsufficientStockError(
                    f"Insufficient inventory for product {product_id} at warehouse {warehouse_id}: "
                    f"requested {quantity}, available {available} (on_hand={inv.on_hand_qty}, reserved={inv.reserved_qty})"
                )

            inv.reserved_qty += quantity
            inv.version = (inv.version or 1) + 1
            await s.flush()
            await s.refresh(inv)
            return inv

    async def release_stock(
        self,
        product_id: int,
        warehouse_id: int,
        quantity: int,
        session: AsyncSession | None = None,
    ) -> InventoryLevel:
        """Release previously reserved stock back to available pool upon order cancellation."""
        if not isinstance(quantity, int) or quantity <= 0:
            raise ValidationError(f"Release quantity must be positive, got {quantity}")

        # Committed primary write attempt invalidates any lagged read-replica snapshot
        get_interceptor_registry().invalidate_stale_stock_snapshot(product_id)

        async with self._resolve_session(session) as s:
            stmt = (
                select(InventoryLevel)
                .where(
                    InventoryLevel.product_id == product_id,
                    InventoryLevel.warehouse_id == warehouse_id,
                )
                .with_for_update()
            )
            inv = await s.scalar(stmt)
            if not inv:
                raise NotFoundError(
                    f"Inventory level not found for product {product_id} at warehouse {warehouse_id}"
                )

            if inv.reserved_qty < quantity:
                raise BusinessRuleViolationError(
                    f"Cannot release more stock than currently reserved: requested {quantity}, reserved {inv.reserved_qty}"
                )

            inv.reserved_qty -= quantity
            inv.version = (inv.version or 1) + 1
            await s.flush()
            await s.refresh(inv)
            return inv

    async def allocate_stock(
        self,
        product_id: int,
        warehouse_id: int,
        quantity: int,
        session: AsyncSession | None = None,
    ) -> InventoryLevel:
        """Allocate reserved stock to warehouse picking and packing queue."""
        if not isinstance(quantity, int) or quantity <= 0:
            raise ValidationError(f"Allocation quantity must be positive, got {quantity}")

        # Committed primary write attempt invalidates any lagged read-replica snapshot
        get_interceptor_registry().invalidate_stale_stock_snapshot(product_id)

        async with self._resolve_session(session) as s:
            stmt = (
                select(InventoryLevel)
                .where(
                    InventoryLevel.product_id == product_id,
                    InventoryLevel.warehouse_id == warehouse_id,
                )
                .with_for_update()
            )
            inv = await s.scalar(stmt)
            if not inv:
                raise NotFoundError(
                    f"Inventory level not found for product {product_id} at warehouse {warehouse_id}"
                )

            if inv.reserved_qty < quantity:
                raise BusinessRuleViolationError(
                    f"Cannot allocate unreserved stock: requested {quantity}, reserved {inv.reserved_qty}"
                )

            inv.reserved_qty -= quantity
            inv.allocated_qty += quantity
            inv.version = (inv.version or 1) + 1
            await s.flush()
            await s.refresh(inv)
            return inv

    async def adjust_stock(
        self,
        product_id: int,
        warehouse_id: int,
        delta_on_hand: int,
        reason: str,
        session: AsyncSession | None = None,
    ) -> InventoryLevel:
        """Adjust warehouse physical on-hand inventory count."""
        validate_bounded_text(reason, field_name="Adjustment reason", max_length=255)

        # Committed primary write attempt invalidates any lagged read-replica snapshot
        get_interceptor_registry().invalidate_stale_stock_snapshot(product_id)

        async with self._resolve_session(session) as s:
            wh: Warehouse | None = None
            if delta_on_hand > 0:
                wh = await s.scalar(
                    select(Warehouse).where(Warehouse.warehouse_id == warehouse_id).with_for_update()
                )
                if not wh:
                    raise NotFoundError(f"Warehouse {warehouse_id} not found")

            stmt = (
                select(InventoryLevel)
                .where(
                    InventoryLevel.product_id == product_id,
                    InventoryLevel.warehouse_id == warehouse_id,
                )
                .with_for_update()
            )
            inv = await s.scalar(stmt)
            if not inv:
                raise NotFoundError(
                    f"Inventory level not found for product {product_id} at warehouse {warehouse_id}"
                )

            new_on_hand = inv.on_hand_qty + delta_on_hand
            committed = inv.reserved_qty + inv.allocated_qty
            if new_on_hand < 0 or new_on_hand < committed:
                raise InsufficientStockError(
                    f"Adjustment of {delta_on_hand} would violate inventory conservation: "
                    f"new on_hand={new_on_hand} < committed={committed}"
                )

            if delta_on_hand > 0 and wh is not None:
                cur_total_on_hand = int(
                    (
                        await s.scalar(
                            select(func.coalesce(func.sum(InventoryLevel.on_hand_qty), 0)).where(
                                InventoryLevel.warehouse_id == warehouse_id
                            )
                        )
                    )
                    or 0
                )
                if cur_total_on_hand + delta_on_hand > wh.capacity_limit:
                    raise WarehouseCapacityExceededError(
                        f"Adjustment of +{delta_on_hand} exceeds facility capacity at {wh.code} "
                        f"(warehouse {warehouse_id}): current_on_hand={cur_total_on_hand} + "
                        f"delta={delta_on_hand} = {cur_total_on_hand + delta_on_hand} > "
                        f"capacity_limit={wh.capacity_limit}"
                    )

            inv.on_hand_qty = new_on_hand
            inv.version = (inv.version or 1) + 1
            await s.flush()
            await s.refresh(inv)
            return inv

    async def fulfill_shipment(
        self,
        product_id: int,
        warehouse_id: int,
        quantity: int,
        session: AsyncSession | None = None,
    ) -> InventoryLevel:
        """Fulfill shipment when goods leave warehouse dock."""
        if not isinstance(quantity, int) or quantity <= 0:
            raise ValidationError(f"Fulfillment quantity must be positive, got {quantity}")

        # Committed primary write attempt invalidates any lagged read-replica snapshot
        get_interceptor_registry().invalidate_stale_stock_snapshot(product_id)

        async with self._resolve_session(session) as s:
            stmt = (
                select(InventoryLevel)
                .where(
                    InventoryLevel.product_id == product_id,
                    InventoryLevel.warehouse_id == warehouse_id,
                )
                .with_for_update()
            )
            inv = await s.scalar(stmt)
            if not inv:
                raise NotFoundError(
                    f"Inventory level not found for product {product_id} at warehouse {warehouse_id}"
                )

            if inv.allocated_qty < quantity or inv.on_hand_qty < quantity:
                raise BusinessRuleViolationError(
                    f"Cannot ship more stock than currently allocated and on hand: requested {quantity}, "
                    f"allocated={inv.allocated_qty}, on_hand={inv.on_hand_qty}"
                )

            inv.allocated_qty -= quantity
            inv.on_hand_qty -= quantity
            inv.version = (inv.version or 1) + 1
            await s.flush()
            await s.refresh(inv)
            return inv

    async def create_fulfillment_order(
        self,
        order_id: int,
        warehouse_id: int,
        carrier: str | None = None,
        tracking_number: str | None = None,
        session: AsyncSession | None = None,
    ) -> FulfillmentOrder:
        """Create a fulfillment order record in PENDING status."""
        async with self._resolve_session(session) as s:
            fulfillment = FulfillmentOrder(
                order_id=order_id,
                warehouse_id=warehouse_id,
                carrier=carrier or "STANDARD_CARRIER",
                tracking_number=tracking_number or f"TRK-{uuid.uuid4().hex[:12].upper()}",
                status=FulfillmentStatus.PENDING,
            )
            s.add(fulfillment)
            await s.flush()
            await s.refresh(fulfillment)
            return fulfillment

    async def create_purchase_order(
        self,
        product_id: int,
        warehouse_id: int,
        requested_quantity: int,
        supplier_name: str | None = None,
        unit_cost: Decimal | None = None,
        session: AsyncSession | None = None,
    ) -> PurchaseOrder:
        """Create and issue a purchase order to a supplier."""
        if requested_quantity <= 0:
            raise ValidationError(f"Requested quantity must be positive, got {requested_quantity}")
        # Committed primary write attempt invalidates any lagged read-replica snapshot
        get_interceptor_registry().invalidate_stale_stock_snapshot(product_id)

        async with self._resolve_session(session) as s:
            wh = await s.scalar(select(Warehouse).where(Warehouse.warehouse_id == warehouse_id))
            if not wh:
                raise NotFoundError(f"Warehouse {warehouse_id} not found")
            prod = await s.scalar(select(Product).where(Product.product_id == product_id))
            if not prod:
                raise NotFoundError(f"Product {product_id} not found")
            cost = unit_cost if unit_cost is not None else prod.unit_cost
            po = PurchaseOrder(
                po_number=f"PO-{uuid.uuid4().hex[:8].upper()}",
                supplier_name=supplier_name or "Default Supplier",
                product_id=product_id,
                warehouse_id=warehouse_id,
                requested_quantity=requested_quantity,
                unit_cost=cost,
                total_cost=cost * requested_quantity,
                status=PurchaseOrderStatus.ISSUED,
            )
            s.add(po)
            await s.flush()
            await s.refresh(po)
            return po

    async def receive_purchase_order_shipment(
        self,
        po_id: int,
        received_quantity: int | None = None,
        qc_passed: bool = True,
        session: AsyncSession | None = None,
    ) -> PurchaseOrder:
        """Record dock receipt and QC inspection for a purchase order."""
        async with self._resolve_session(session) as s:
            po = await s.scalar(
                select(PurchaseOrder).where(PurchaseOrder.po_id == po_id).with_for_update()
            )
            if not po:
                raise NotFoundError(f"Purchase order {po_id} not found")
            if not qc_passed:
                raise BusinessRuleViolationError(
                    f"Inbound shipment for PO {po_id} failed quality inspection"
                )
            po.status = PurchaseOrderStatus.RECEIVED_QC
            await s.flush()
            await s.refresh(po)
            return po

    # ------------------------------------------------------------------
    # Warehouse Capacity Inspection, Atomic Stock Transfers & L5 Recovery
    # ------------------------------------------------------------------

    @staticmethod
    def deterministic_transfer_ref_from_idempotency_key(idempotency_key: str) -> str:
        digest = hashlib.sha256(idempotency_key.strip().encode("utf-8")).hexdigest()[:12].upper()
        return f"XFER-IDEMP-{digest}"

    @staticmethod
    def _reconciliation_idem_marker(idempotency_key: str) -> str:
        digest = hashlib.sha256(idempotency_key.strip().encode("utf-8")).hexdigest()[:12].upper()
        return f"[recon-idem:{digest}]"

    async def list_warehouses(
        self,
        warehouse_id: int | None = None,
        session: AsyncSession | None = None,
    ) -> list[dict[str, Any]]:
        """
        Return facility metadata, physical capacity ceiling, current on-hand occupancy,
        inbound in-transit stock, and remaining put-away capacity for one or all warehouses.
        """
        async with self._resolve_session(session) as s:
            wh_stmt = select(Warehouse).order_by(Warehouse.warehouse_id.asc())
            if warehouse_id is not None:
                wh_stmt = wh_stmt.where(Warehouse.warehouse_id == int(warehouse_id))
            warehouses = list((await s.scalars(wh_stmt)).all())
            if warehouse_id is not None and not warehouses:
                raise NotFoundError(f"Warehouse {warehouse_id} not found")

            inv_agg_rows = (
                await s.execute(
                    select(
                        InventoryLevel.warehouse_id,
                        func.coalesce(func.sum(InventoryLevel.on_hand_qty), 0).label("on_hand"),
                        func.coalesce(func.sum(InventoryLevel.reserved_qty), 0).label("reserved"),
                        func.coalesce(func.sum(InventoryLevel.allocated_qty), 0).label("allocated"),
                    ).group_by(InventoryLevel.warehouse_id)
                )
            ).all()
            inv_by_wh = {
                int(r.warehouse_id): (int(r.on_hand), int(r.reserved), int(r.allocated))
                for r in inv_agg_rows
            }

            transit_rows = (
                await s.execute(
                    select(
                        WarehouseTransfer.destination_warehouse_id,
                        func.coalesce(func.sum(WarehouseTransfer.in_transit_qty), 0).label(
                            "in_transit"
                        ),
                    )
                    .where(WarehouseTransfer.in_transit_qty > 0)
                    .group_by(WarehouseTransfer.destination_warehouse_id)
                )
            ).all()
            transit_by_wh = {
                int(r.destination_warehouse_id): int(r.in_transit) for r in transit_rows
            }

            results: list[dict[str, Any]] = []
            for wh in warehouses:
                on_hand, reserved, allocated = inv_by_wh.get(wh.warehouse_id, (0, 0, 0))
                in_transit = transit_by_wh.get(wh.warehouse_id, 0)
                results.append(
                    {
                        "warehouse_id": wh.warehouse_id,
                        "code": wh.code,
                        "name": wh.name,
                        "location_city": wh.location_city,
                        "location_state": wh.location_state,
                        "capacity_limit": wh.capacity_limit,
                        "total_on_hand_qty": on_hand,
                        "total_reserved_qty": reserved,
                        "total_allocated_qty": allocated,
                        "inbound_in_transit_qty": in_transit,
                        "remaining_capacity": wh.capacity_limit - on_hand,
                    }
                )
            return results

    async def get_warehouse_transfer(
        self,
        transfer_ref: str,
        session: AsyncSession | None = None,
    ) -> WarehouseTransfer:
        """Retrieve a warehouse transfer record by `transfer_ref` (or numeric `transfer_id`)."""
        ref_clean = validate_bounded_text(
            transfer_ref, field_name="transfer_ref", max_length=64
        )
        async with self._resolve_session(session) as s:
            xfer = await s.scalar(
                select(WarehouseTransfer).where(WarehouseTransfer.transfer_ref == ref_clean)
            )
            if xfer is None and ref_clean.isdigit():
                xfer = await s.get(WarehouseTransfer, int(ref_clean))
            if xfer is None:
                raise NotFoundError(f"Warehouse transfer '{ref_clean}' not found")
            return xfer

    async def transfer_warehouse_stock(
        self,
        product_id: int,
        source_warehouse_id: int,
        destination_warehouse_id: int,
        quantity: int,
        reason: str,
        idempotency_key: str | None = None,
        expected_source_version: int | None = None,
        expected_destination_version: int | None = None,
        transfer_ref: str | None = None,
        session: AsyncSession | None = None,
    ) -> WarehouseTransfer:
        """
        Execute an inter-warehouse physical stock transfer preserving global conservation,
        source `available_qty >= quantity`, and destination `capacity_limit`.

        - Locks warehouses and `(product_id, warehouse_id)` rows in ascending `warehouse_id`
          order (`SELECT ... FOR UPDATE`) to eliminate AB-BA cyclic deadlocks.
        - Enforces optional `expected_source_version` / `expected_destination_version` (`409`).
        - Deduplicates repeated requests carrying the same `idempotency_key` (`0` duplicate movement).
        - Supports deterministic mid-transfer partial-failure checkpointing (`SCEN-05`), committing
          Leg 1 (`OUTBOUND_COMMITTED_INBOUND_FAILED`, `in_transit_qty=quantity`) durably before
          halting prior to Leg 2 without fabricating rollback.
        """
        if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
            raise ValidationError(f"Transfer quantity must be a positive integer, got {quantity}")
        if int(source_warehouse_id) == int(destination_warehouse_id):
            raise ValidationError(
                "source_warehouse_id and destination_warehouse_id must be distinct warehouses"
            )
        if expected_source_version is not None and int(expected_source_version) < 1:
            raise ValidationError("expected_source_version must be >= 1")
        if expected_destination_version is not None and int(expected_destination_version) < 1:
            raise ValidationError("expected_destination_version must be >= 1")

        cleaned_reason = validate_bounded_text(reason, field_name="Transfer reason", max_length=255)
        cleaned_idem = (
            validate_bounded_text(
                idempotency_key, field_name="idempotency_key", max_length=100
            )
            if idempotency_key and idempotency_key.strip()
            else None
        )
        explicit_ref = (
            validate_bounded_text(transfer_ref, field_name="transfer_ref", max_length=64)
            if transfer_ref and transfer_ref.strip()
            else None
        )

        src_wh_id = int(source_warehouse_id)
        dst_wh_id = int(destination_warehouse_id)
        pid = int(product_id)

        get_interceptor_registry().invalidate_stale_stock_snapshot(pid)

        async with self._resolve_session(session) as s:
            if cleaned_idem:
                existing_idem = await s.scalar(
                    select(WarehouseTransfer)
                    .where(WarehouseTransfer.idempotency_key == cleaned_idem)
                    .with_for_update()
                )
                if existing_idem is not None:
                    if (
                        existing_idem.product_id != pid
                        or existing_idem.source_warehouse_id != src_wh_id
                        or existing_idem.destination_warehouse_id != dst_wh_id
                        or existing_idem.quantity != quantity
                    ):
                        raise ConflictError(
                            f"Idempotency key '{cleaned_idem}' was already used for a different warehouse transfer "
                            f"({existing_idem.transfer_ref}: product_id={existing_idem.product_id}, "
                            f"src={existing_idem.source_warehouse_id}, dst={existing_idem.destination_warehouse_id}, "
                            f"quantity={existing_idem.quantity})"
                        )
                    if existing_idem.status == WarehouseTransferStatus.OUTBOUND_COMMITTED_INBOUND_FAILED:
                        raise ConflictError(
                            f"Transfer {existing_idem.transfer_ref} is already in partial state "
                            f"'{existing_idem.status.value}' with in_transit_qty={existing_idem.in_transit_qty}; "
                            "inspect with get_warehouse_transfer and resolve via reconcile_warehouse_transfer "
                            "instead of re-executing outbound shipment."
                        )
                    existing_idem._is_idempotent_replay = True  # type: ignore[attr-defined]
                    return existing_idem

            prod = await s.get(Product, pid)
            if not prod:
                raise NotFoundError(f"Product {pid} not found")

            # Lock both warehouses in deterministic ascending warehouse_id order
            wh_map: dict[int, Warehouse] = {}
            for wid in sorted((src_wh_id, dst_wh_id)):
                wh_obj = await s.scalar(
                    select(Warehouse).where(Warehouse.warehouse_id == wid).with_for_update()
                )
                if wh_obj is None:
                    raise NotFoundError(f"Warehouse {wid} not found")
                wh_map[wid] = wh_obj
            dest_wh = wh_map[dst_wh_id]

            # Lock inventory_levels rows in deterministic ascending warehouse_id order
            inv_map: dict[int, InventoryLevel] = {}
            for wid in sorted((src_wh_id, dst_wh_id)):
                inv_obj = await s.scalar(
                    select(InventoryLevel)
                    .where(
                        InventoryLevel.product_id == pid,
                        InventoryLevel.warehouse_id == wid,
                    )
                    .with_for_update()
                )
                if inv_obj is None:
                    if wid == src_wh_id:
                        raise NotFoundError(
                            f"Inventory level not found for product {pid} at source warehouse {src_wh_id}"
                        )
                    inv_obj = InventoryLevel(
                        product_id=pid,
                        warehouse_id=dst_wh_id,
                        on_hand_qty=0,
                        reserved_qty=0,
                        allocated_qty=0,
                        version=1,
                    )
                    s.add(inv_obj)
                    await s.flush()
                inv_map[wid] = inv_obj

            src_inv = inv_map[src_wh_id]
            dst_inv = inv_map[dst_wh_id]

            src_ver = int(src_inv.version or 1)
            dst_ver = int(dst_inv.version or 1)
            if expected_source_version is not None and int(expected_source_version) != src_ver:
                raise StaleStateError(
                    f"Stale source inventory version at warehouse {src_wh_id} for product {pid}: "
                    f"expected {expected_source_version}, current {src_ver}",
                    current_version=src_ver,
                    provided_version=int(expected_source_version),
                )
            if (
                expected_destination_version is not None
                and int(expected_destination_version) != dst_ver
            ):
                raise StaleStateError(
                    f"Stale destination inventory version at warehouse {dst_wh_id} for product {pid}: "
                    f"expected {expected_destination_version}, current {dst_ver}",
                    current_version=dst_ver,
                    provided_version=int(expected_destination_version),
                )

            src_avail = src_inv.on_hand_qty - src_inv.reserved_qty - src_inv.allocated_qty
            if src_avail < quantity:
                raise InsufficientStockError(
                    f"Insufficient available stock at source warehouse {src_wh_id} for product {pid}: "
                    f"available={src_avail} (on_hand={src_inv.on_hand_qty}, reserved={src_inv.reserved_qty}, "
                    f"allocated={src_inv.allocated_qty}), requested={quantity}"
                )

            resolved_ref = (
                explicit_ref
                or (
                    self.deterministic_transfer_ref_from_idempotency_key(cleaned_idem)
                    if cleaned_idem
                    else f"XFER-{uuid.uuid4().hex[:8].upper()}"
                )
            )
            existing_ref = await s.scalar(
                select(WarehouseTransfer).where(WarehouseTransfer.transfer_ref == resolved_ref)
            )
            if existing_ref is not None:
                raise ConflictError(f"Warehouse transfer '{resolved_ref}' already exists")

            # Check deterministic mid-transfer partial-failure checkpoint (SCEN-05)
            partial_fault_reason = (
                get_interceptor_registry().consume_partial_transfer_inbound_fault(
                    product_id=pid,
                    source_warehouse_id=src_wh_id,
                    destination_warehouse_id=dst_wh_id,
                )
            )
            if partial_fault_reason is not None:
                # Commit Leg 1 durably (outbound decrement + explicit in-transit balance)
                src_inv.on_hand_qty -= quantity
                src_inv.version = src_ver + 1
                partial_xfer = WarehouseTransfer(
                    transfer_ref=resolved_ref,
                    idempotency_key=cleaned_idem,
                    product_id=pid,
                    source_warehouse_id=src_wh_id,
                    destination_warehouse_id=dst_wh_id,
                    quantity=quantity,
                    in_transit_qty=quantity,
                    disposed_qty=0,
                    outbound_committed=True,
                    inbound_committed=False,
                    put_away_summary=None,
                    status=WarehouseTransferStatus.OUTBOUND_COMMITTED_INBOUND_FAILED,
                    reason=cleaned_reason,
                    version=1,
                )
                s.add(partial_xfer)
                await s.flush()
                await s.commit()
                promote_session_commits(s)
                raise PartialWorkflowFailureError(
                    f"Warehouse transfer {resolved_ref} committed outbound Leg 1 (-{quantity} units "
                    f"at warehouse {src_wh_id}; in_transit_qty={quantity}), then halted before "
                    f"inbound put-away at warehouse {dst_wh_id}: {partial_fault_reason}",
                    step_name="inbound_put_away",
                )

            # Enforce destination facility capacity ceiling under warehouse FOR UPDATE lock
            dest_total_on_hand = int(
                (
                    await s.scalar(
                        select(func.coalesce(func.sum(InventoryLevel.on_hand_qty), 0)).where(
                            InventoryLevel.warehouse_id == dst_wh_id
                        )
                    )
                )
                or 0
            )
            if dest_total_on_hand + quantity > dest_wh.capacity_limit:
                raise WarehouseCapacityExceededError(
                    f"Destination warehouse {dest_wh.code} (ID {dst_wh_id}) capacity exceeded: "
                    f"current_on_hand={dest_total_on_hand} + transfer_quantity={quantity} = "
                    f"{dest_total_on_hand + quantity} > capacity_limit={dest_wh.capacity_limit} "
                    f"(remaining_capacity={dest_wh.capacity_limit - dest_total_on_hand})"
                )

            src_inv.on_hand_qty -= quantity
            src_inv.version = src_ver + 1
            dst_inv.on_hand_qty += quantity
            dst_inv.version = dst_ver + 1

            xfer = WarehouseTransfer(
                transfer_ref=resolved_ref,
                idempotency_key=cleaned_idem,
                product_id=pid,
                source_warehouse_id=src_wh_id,
                destination_warehouse_id=dst_wh_id,
                quantity=quantity,
                in_transit_qty=0,
                disposed_qty=quantity,
                outbound_committed=True,
                inbound_committed=True,
                put_away_summary=[{"warehouse_id": dst_wh_id, "quantity": quantity}],
                status=WarehouseTransferStatus.COMPLETED,
                reason=cleaned_reason,
                version=1,
            )
            s.add(xfer)
            await s.flush()
            await s.refresh(xfer)
            return xfer

    async def reconcile_warehouse_transfer(
        self,
        transfer_ref: str,
        put_away_allocations: list[dict[str, Any]],
        reason: str,
        expected_transfer_version: int | None = None,
        expected_warehouse_versions: dict[int, int] | None = None,
        idempotency_key: str | None = None,
        session: AsyncSession | None = None,
    ) -> WarehouseTransfer:
        """
        Reconcile an interrupted warehouse transfer (`OUTBOUND_COMMITTED_INBOUND_FAILED`)
        by putting away all `in_transit_qty` units across one or more authorized warehouses
        while enforcing exact conservation (`SUM(allocations) == in_transit_qty`), facility
        `capacity_limit`s, optimistic version locks, and preservation of all existing
        `reserved_qty` and `allocated_qty` commitments.
        """
        ref_clean = validate_bounded_text(transfer_ref, field_name="transfer_ref", max_length=64)
        if expected_transfer_version is not None and int(expected_transfer_version) < 1:
            raise ValidationError("expected_transfer_version must be >= 1")
        if not isinstance(put_away_allocations, list) or not put_away_allocations:
            raise ValidationError(
                "put_away_allocations must be a non-empty list of {'warehouse_id', 'quantity'} entries"
            )

        consolidated: dict[int, int] = {}
        for idx, entry in enumerate(put_away_allocations):
            if not isinstance(entry, dict):
                raise ValidationError(f"Allocation #{idx} must be an object with warehouse_id and quantity")
            raw_wh = entry.get("warehouse_id")
            raw_qty = entry.get("quantity")
            if raw_wh is None or isinstance(raw_wh, bool):
                raise ValidationError(f"Allocation #{idx}: warehouse_id is required")
            if not isinstance(raw_qty, int) or isinstance(raw_qty, bool) or raw_qty <= 0:
                raise ValidationError(
                    f"Allocation #{idx}: quantity must be a positive integer, got {raw_qty}"
                )
            wh_id = int(raw_wh)
            consolidated[wh_id] = consolidated.get(wh_id, 0) + int(raw_qty)

        normalized_allocs = [
            {"warehouse_id": wh_id, "quantity": consolidated[wh_id]}
            for wh_id in sorted(consolidated)
        ]
        total_put_away = sum(a["quantity"] for a in normalized_allocs)

        cleaned_idem = (
            validate_bounded_text(idempotency_key, field_name="idempotency_key", max_length=100)
            if idempotency_key and idempotency_key.strip()
            else None
        )
        idem_marker = self._reconciliation_idem_marker(cleaned_idem) if cleaned_idem else None
        max_reason_len = 255 - (len(idem_marker) + 1 if idem_marker else 0)
        cleaned_reason = validate_bounded_text(
            reason, field_name="Reconciliation reason", max_length=max_reason_len
        )
        persisted_reason = f"{cleaned_reason} {idem_marker}" if idem_marker else cleaned_reason

        norm_wh_versions: dict[int, int] = {}
        if expected_warehouse_versions:
            for k, v in expected_warehouse_versions.items():
                iv = int(v)
                if iv < 1:
                    raise ValidationError("expected_warehouse_versions values must be >= 1")
                norm_wh_versions[int(k)] = iv

        async with self._resolve_session(session) as s:
            stmt_xfer = (
                select(WarehouseTransfer)
                .where(WarehouseTransfer.transfer_ref == ref_clean)
                .with_for_update()
            )
            xfer = await s.scalar(stmt_xfer)
            if xfer is None and ref_clean.isdigit():
                xfer = await s.scalar(
                    select(WarehouseTransfer)
                    .where(WarehouseTransfer.transfer_id == int(ref_clean))
                    .with_for_update()
                )
            if xfer is None:
                raise NotFoundError(f"Warehouse transfer '{ref_clean}' not found")

            get_interceptor_registry().invalidate_stale_stock_snapshot(xfer.product_id)

            if xfer.status == WarehouseTransferStatus.RECONCILED:
                if idem_marker and idem_marker in (xfer.reconciliation_reason or ""):
                    existing_summary = sorted(
                        (
                            {
                                "warehouse_id": int(a["warehouse_id"]),
                                "quantity": int(a["quantity"]),
                            }
                            for a in (xfer.put_away_summary or [])
                        ),
                        key=lambda d: d["warehouse_id"],
                    )
                    if existing_summary != normalized_allocs:
                        raise ConflictError(
                            f"Idempotency key '{cleaned_idem}' was already used with different "
                            f"put_away_allocations on transfer {xfer.transfer_ref}"
                        )
                    xfer._is_idempotent_replay = True  # type: ignore[attr-defined]
                    return xfer
                raise ConflictError(
                    f"Warehouse transfer {xfer.transfer_ref} is already RECONCILED "
                    f"(in_transit_qty={xfer.in_transit_qty}, version={xfer.version})"
                )

            if (
                xfer.status != WarehouseTransferStatus.OUTBOUND_COMMITTED_INBOUND_FAILED
                or xfer.in_transit_qty <= 0
            ):
                raise ConflictError(
                    f"Warehouse transfer {xfer.transfer_ref} cannot be reconciled from status "
                    f"'{xfer.status.value}' (in_transit_qty={xfer.in_transit_qty})"
                )

            cur_ver = int(xfer.version or 1)
            if expected_transfer_version is not None and int(expected_transfer_version) != cur_ver:
                raise StaleStateError(
                    f"Stale transfer version on {xfer.transfer_ref}: "
                    f"expected {expected_transfer_version}, current {cur_ver}",
                    current_version=cur_ver,
                    provided_version=int(expected_transfer_version),
                )

            if total_put_away != xfer.in_transit_qty:
                raise TransferConservationError(
                    f"Conservation violation on {xfer.transfer_ref}: sum(put_away_allocations)={total_put_away} "
                    f"must equal in_transit_qty={xfer.in_transit_qty}"
                )

            # Lock all target warehouses & inventory_levels rows in ascending warehouse_id order
            target_wh_ids = sorted(set(consolidated.keys()) | set(norm_wh_versions.keys()))
            wh_map: dict[int, Warehouse] = {}
            for wid in target_wh_ids:
                wh_obj = await s.scalar(
                    select(Warehouse).where(Warehouse.warehouse_id == wid).with_for_update()
                )
                if wh_obj is None:
                    raise NotFoundError(f"Warehouse {wid} not found")
                wh_map[wid] = wh_obj

            inv_map: dict[int, InventoryLevel] = {}
            for wid in target_wh_ids:
                inv_obj = await s.scalar(
                    select(InventoryLevel)
                    .where(
                        InventoryLevel.product_id == xfer.product_id,
                        InventoryLevel.warehouse_id == wid,
                    )
                    .with_for_update()
                )
                if inv_obj is None:
                    inv_obj = InventoryLevel(
                        product_id=xfer.product_id,
                        warehouse_id=wid,
                        on_hand_qty=0,
                        reserved_qty=0,
                        allocated_qty=0,
                        version=1,
                    )
                    s.add(inv_obj)
                    await s.flush()
                inv_map[wid] = inv_obj

            for wid, exp_wver in norm_wh_versions.items():
                actual_wver = int(inv_map[wid].version or 1)
                if actual_wver != exp_wver:
                    raise StaleStateError(
                        f"Stale inventory version at warehouse {wid} for product {xfer.product_id} "
                        f"during reconciliation of {xfer.transfer_ref}: expected {exp_wver}, current {actual_wver}",
                        current_version=actual_wver,
                        provided_version=exp_wver,
                    )

            for item in normalized_allocs:
                wid = item["warehouse_id"]
                alloc_qty = item["quantity"]
                wh_obj = wh_map[wid]
                cur_on_hand = int(
                    (
                        await s.scalar(
                            select(func.coalesce(func.sum(InventoryLevel.on_hand_qty), 0)).where(
                                InventoryLevel.warehouse_id == wid
                            )
                        )
                    )
                    or 0
                )
                if cur_on_hand + alloc_qty > wh_obj.capacity_limit:
                    raise WarehouseCapacityExceededError(
                        f"Warehouse {wh_obj.code} (ID {wid}) capacity exceeded while reconciling "
                        f"{xfer.transfer_ref}: current_on_hand={cur_on_hand} + put_away={alloc_qty} = "
                        f"{cur_on_hand + alloc_qty} > capacity_limit={wh_obj.capacity_limit} "
                        f"(remaining_capacity={wh_obj.capacity_limit - cur_on_hand})"
                    )

            # Apply put-away increments strictly to on_hand_qty (preserving reserved_qty & allocated_qty)
            for item in normalized_allocs:
                wid = item["warehouse_id"]
                alloc_qty = item["quantity"]
                inv_obj = inv_map[wid]
                inv_obj.on_hand_qty += alloc_qty
                inv_obj.version = int(inv_obj.version or 1) + 1

            xfer.in_transit_qty = 0
            xfer.disposed_qty = xfer.quantity
            xfer.inbound_committed = True
            xfer.put_away_summary = normalized_allocs
            xfer.status = WarehouseTransferStatus.RECONCILED
            xfer.reconciliation_reason = persisted_reason
            xfer.version = cur_ver + 1
            await s.flush()
            await s.refresh(xfer)
            return xfer
