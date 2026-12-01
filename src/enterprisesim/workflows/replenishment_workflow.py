"""
Inventory Replenishment Multi-Step Workflow (4 Steps).

DAG Sequence:
1. detect_reorder_point: checks stock levels and identifies replenishment requirement.
2. create_purchase_order: creates and issues a supplier Purchase Order in ISSUED status.
3. receive_warehouse_shipment: records dock receipt and inbound QC inspection in RECEIVED_QC status.
4. update_inventory_levels: increments on-hand inventory levels and closes Purchase Order (CLOSED).
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from enterprisesim.business.inventory import InventoryService
from enterprisesim.core.exceptions import (
    BusinessRuleViolationError,
    ValidationError,
)
from enterprisesim.core.models import (
    PurchaseOrder,
    PurchaseOrderStatus,
    WorkflowType,
)
from enterprisesim.workflows.engine import (
    StepDefinition,
    WorkflowDefinition,
    workflow_engine,
)

logger = logging.getLogger("enterprisesim.workflows.replenishment")


async def step_detect_reorder_point(
    context: dict[str, Any], session: AsyncSession
) -> dict[str, Any]:
    """Step 1: Check inventory levels for product at warehouse and compute replenishment quantity."""
    product_id = context.get("product_id")
    warehouse_id = context.get("warehouse_id", 1)

    if not product_id:
        raise ValidationError("product_id is required for replenishment")

    inv_svc = InventoryService(session)
    levels = await inv_svc.get_stock_level(
        int(product_id), warehouse_id=int(warehouse_id), session=session
    )

    reorder_qty = int(context.get("reorder_quantity", 50))
    if levels:
        inv = levels[0]
        reorder_qty = int(context.get("reorder_quantity") or inv.product.reorder_quantity or 50)

    return {
        "product_id": int(product_id),
        "warehouse_id": int(warehouse_id),
        "reorder_quantity": reorder_qty,
        "threshold_breached": True,
    }


async def step_create_purchase_order(
    context: dict[str, Any], session: AsyncSession
) -> dict[str, Any]:
    """Step 2: Generate and issue a supplier Purchase Order in ISSUED status."""
    product_id = int(context["product_id"])
    warehouse_id = int(context.get("warehouse_id", 1))
    reorder_qty = int(context.get("reorder_quantity", 50))
    supplier_name = context.get("supplier_name", "Primary Distributor")

    inv_svc = InventoryService(session)
    po = await inv_svc.create_purchase_order(
        product_id=product_id,
        warehouse_id=warehouse_id,
        requested_quantity=reorder_qty,
        supplier_name=supplier_name,
        session=session,
    )

    return {
        "po_id": po.po_id,
        "po_number": po.po_number,
        "purchase_order_id": po.po_id,
        "supplier_name": po.supplier_name,
        "po_status": po.status.value,
        "requested_quantity": po.requested_quantity,
    }


async def step_receive_warehouse_shipment(
    context: dict[str, Any], session: AsyncSession
) -> dict[str, Any]:
    """Step 3: Inbound dock receipt and QC inspection, advancing PO to RECEIVED_QC."""
    po_id = context.get("po_id") or context.get("purchase_order_id")
    if not po_id:
        raise ValidationError("po_id missing from workflow context")

    # Failure Injection checkpoint: simulate QC failure if flagged
    if context.get("simulate_qc_failure") or context.get("scenario_id") == "SCEN-05":
        raise BusinessRuleViolationError(
            f"Inbound shipment for PO {po_id} failed quality inspection: goods damaged in transit and quarantined"
        )

    reorder_qty = int(context.get("reorder_quantity", 50))
    inv_svc = InventoryService(session)
    po = await inv_svc.receive_purchase_order_shipment(
        po_id=int(po_id),
        received_quantity=reorder_qty,
        qc_passed=True,
        session=session,
    )

    return {
        "po_id": po.po_id,
        "receipt_id": f"REC-{po.po_id}",
        "po_status": po.status.value,
        "qc_passed": True,
    }


async def step_update_inventory_levels(
    context: dict[str, Any], session: AsyncSession
) -> dict[str, Any]:
    """Step 4: Increment on-hand inventory levels and close the Purchase Order."""
    product_id = int(context["product_id"])
    warehouse_id = int(context.get("warehouse_id", 1))
    reorder_qty = int(context.get("reorder_quantity", 50))
    po_id = context.get("po_id") or context.get("purchase_order_id")

    inv_svc = InventoryService(session)
    # Increment on_hand inventory
    await inv_svc.adjust_stock(
        product_id=product_id,
        warehouse_id=warehouse_id,
        delta_on_hand=reorder_qty,
        reason="REPLENISHMENT_PUT_AWAY",
        session=session,
    )

    if po_id:
        po = await session.get(PurchaseOrder, int(po_id))
        if po:
            po.status = PurchaseOrderStatus.CLOSED

    return {
        "po_status": "CLOSED",
        "inventory_updated": True,
        "workflow_status": "COMPLETED",
    }


replenishment_workflow_def = WorkflowDefinition(
    workflow_type=WorkflowType.REPLENISHMENT,
    description="Inventory Replenishment Workflow (4 Steps: detect_reorder_point -> create_purchase_order -> receive_warehouse_shipment -> update_inventory_levels)",
    steps=[
        StepDefinition(
            name="detect_reorder_point",
            handler=step_detect_reorder_point,
            aliases=["DETECT_REORDER", "CHECK_STOCK", "INIT"],
            description="Evaluate inventory threshold and calculate reorder quantity",
        ),
        StepDefinition(
            name="create_purchase_order",
            handler=step_create_purchase_order,
            aliases=["CREATE_PO", "ISSUE_PO"],
            description="Create and issue supplier Purchase Order in ISSUED status",
        ),
        StepDefinition(
            name="receive_warehouse_shipment",
            handler=step_receive_warehouse_shipment,
            aliases=["RECEIVE_SHIPMENT", "DOCK_QC", "QC_INSPECTION"],
            description="Record dock receipt and QC inspection in RECEIVED_QC status",
        ),
        StepDefinition(
            name="update_inventory_levels",
            handler=step_update_inventory_levels,
            aliases=["UPDATE_INVENTORY", "PUT_AWAY", "CLOSE_PO"],
            description="Increment on-hand stock and close Purchase Order",
        ),
    ],
)

workflow_engine.register_workflow(replenishment_workflow_def)


def get_replenishment_workflow_definition() -> WorkflowDefinition:
    return replenishment_workflow_def
