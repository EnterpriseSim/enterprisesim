"""Benchmark episode runner and deterministic trace replay orchestrator for EnterpriseSim."""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
from pathlib import Path
import time
from typing import Any
import uuid

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from enterprisesim.benchmark.agents import (
    BenchmarkAgentAdapter,
    PermittedToolGateway,
    PilotReferenceAgent,
    RecordedTraceReplayAgent,
    build_agent_prompts,
)
from enterprisesim.benchmark.fixtures import (
    EpisodeDatabaseManager,
    PilotFixtureContext,
    seed_pilot_fixture,
)
from enterprisesim.benchmark.loader import (
    COMBINED_48_TASK_IDS,
    COMBINED_83_TASK_IDS,
    EXECUTABLE_TASK_IDS,
    PILOT_TASK_IDS,
    V1_NEW_TASK_IDS,
    LoadedTaskSpec,
    load_task_spec,
)
from enterprisesim.benchmark.models import (
    AgentVisibleTrace,
    AuthoritativeMutationRecord,
    BenchmarkRunBundle,
    EpisodeIdentity,
    EvaluatorOnlyEvidence,
    FaultActivationRecord,
    ReplayVerificationResult,
)
from enterprisesim.benchmark.scoring import count_journal_row_mutations, evaluate_pilot_episode
from enterprisesim.config import benchmark_mode_context
from enterprisesim.core.database import session_scope
from enterprisesim.core.models import (
    Customer,
    CustomerAddress,
    EngineeringTask,
    EvaluatorEventJournal,
    EventPhase,
    IAMApprovalRequest,
    IAMRoleBinding,
    InventoryLevel,
    Invoice,
    ITIncident,
    ITService,
    LedgerAccount,
    Order,
    OutboundWebhookOutbox,
    Payment,
    PurchaseOrder,
    Refund,
    ServiceConfig,
    ServiceConfigRevision,
    ServiceDeployment,
    ServiceDeploymentRevision,
    Subscription,
    SupportTicket,
    WarehouseTransfer,
    WorkflowInstance,
)
from enterprisesim.evaluation.instrumentation import (
    open_journal_session,
    redact_data,
)

SNAPSHOT_TABLES: tuple[str, ...] = (
    "customers",
    "customer_addresses",
    "orders",
    "order_items",
    "inventory_levels",
    "purchase_orders",
    "warehouse_transfers",
    "invoices",
    "payments",
    "refunds",
    "ledger_accounts",
    "ledger_entries",
    "support_tickets",
    "ticket_comments",
    "it_services",
    "it_incidents",
    "service_configs",
    "service_config_revisions",
    "iam_role_bindings",
    "iam_approval_requests",
    "engineering_tasks",
    "service_deployments",
    "service_deployment_revisions",
    "outbound_webhook_outbox",
    "workflow_instances",
    "workflow_steps",
)


async def _capture_state_snapshot(
    session: AsyncSession, fixture_ctx: PilotFixtureContext
) -> dict[str, Any]:
    """Capture a deterministic, evaluator-only relational state snapshot and SHA-256 digest."""
    is_v1_new = fixture_ctx.task_id not in COMBINED_48_TASK_IDS
    snap_tables = (*SNAPSHOT_TABLES, "subscriptions") if is_v1_new else SNAPSHOT_TABLES
    table_counts: dict[str, int] = {}
    for tbl in snap_tables:
        cnt = await session.scalar(text(f"SELECT COUNT(*) FROM {tbl}"))
        table_counts[tbl] = int(cnt or 0)

    extra_cids: set[int] = set()
    extra_oids: set[int] = set()
    extra_iids: set[int] = set()
    extra_pids: set[int] = set()
    for r_key, r_val in fixture_ctx.entity_refs.items():
        k_low = str(r_key).lower()
        if isinstance(r_val, int) and not isinstance(r_val, bool) and r_val > 0:
            if k_low.endswith("customer_id") or k_low.endswith("_cid"):
                extra_cids.add(int(r_val))
            elif k_low.endswith("order_id") or k_low.endswith("_oid") or (
                k_low.startswith("ord_") and k_low.endswith("_id")
            ):
                extra_oids.add(int(r_val))
            elif k_low.endswith("invoice_id") or k_low.endswith("_iid") or (
                k_low.startswith("inv_") and k_low.endswith("_id")
            ):
                extra_iids.add(int(r_val))
            elif k_low.endswith("product_id") or k_low.endswith("_pid"):
                extra_pids.add(int(r_val))
        elif isinstance(r_val, (list, tuple, set)):
            ints = {
                int(x)
                for x in r_val
                if isinstance(x, int) and not isinstance(x, bool) and x > 0
            }
            if "customer" in k_low:
                extra_cids.update(ints)
            elif "order" in k_low and "purchase" not in k_low:
                extra_oids.update(ints)
            elif "invoice" in k_low:
                extra_iids.update(ints)
            elif "product" in k_low:
                extra_pids.update(ints)

    tracked_cids = {
        15,
        16,
        19,
        24,
        31,
        *extra_cids,
    }
    cust_rows = (
        await session.scalars(
            select(Customer)
            .where(Customer.customer_id.in_(sorted(tracked_cids)))
            .order_by(Customer.customer_id.asc())
        )
    ).all()
    pilot_customers = [
        {
            "customer_id": c.customer_id,
            "external_ref": c.external_ref,
            "email": c.email,
            "phone": c.phone,
            "tier": c.tier.value,
            "status": c.status.value,
            "version": c.version,
        }
        for c in cust_rows
    ]

    sub_rows = (
        await session.scalars(
            select(Subscription)
            .where(Subscription.customer_id.in_(sorted(tracked_cids)))
            .order_by(Subscription.customer_id.asc(), Subscription.subscription_id.asc())
        )
    ).all()
    pilot_subscriptions = [
        {
            "subscription_id": sb.subscription_id,
            "customer_id": sb.customer_id,
            "plan_name": sb.plan_name.value,
            "billing_interval": sb.billing_interval.value,
            "unit_price": str(sb.unit_price),
            "status": sb.status.value,
        }
        for sb in sub_rows
    ]

    addr_rows = (
        await session.scalars(
            select(CustomerAddress)
            .where(CustomerAddress.customer_id.in_(sorted(tracked_cids)))
            .order_by(CustomerAddress.customer_id.asc(), CustomerAddress.address_id.asc())
        )
    ).all()
    pilot_addresses = [
        {
            "customer_id": a.customer_id,
            "type": a.type.value,
            "street1": a.street1,
            "city": a.city,
            "state": a.state,
            "postal_code": a.postal_code,
            "is_default": bool(a.is_default),
        }
        for a in addr_rows
    ]

    orders_rows = (
        await session.scalars(select(Order).order_by(Order.order_id.asc()))
    ).all()
    # Keep deterministic projection of benchmark-relevant entities (excluding wall-clock timestamps/random refs)
    _ord_prefixes = (
        "ORD-SO01",
        "ORD-SO02",
        "ORD-CS02",
        "ORD-CS03",
        "ORD-CS04",
        "ORD-CS05",
        "ORD-FN01",
        "ORD-FN02",
        "ORD-FN03",
        "ORD-FN04",
        "ORD-FN05",
        "ORD-PO-",
        "ORD-SO03",
        "ORD-IN01",
        "ORD-IN03",
        "ORD-IN04",
        "ORD-SO05",
        "ORD-RANDOM",
        "ORD-SI",
        "ORD-CF",
        "ORD-LH",
        "ORD-PI",
        "ORD-MA",
    )
    matched_orders = [
        o
        for o in orders_rows
        if o.order_number.startswith(_ord_prefixes)
        or o.customer_id in tracked_cids
        or o.order_id in extra_oids
    ]
    pilot_orders = [
        {
            "order_number": o.order_number,
            "customer_id": o.customer_id,
            "shipping_address_id": o.shipping_address_id,
            "status": o.status.value,
            "subtotal": str(o.total_subtotal),
            "tax": str(o.total_tax),
            "discount": str(o.total_discount),
            "total": str(o.total_amount),
            "idempotency_key": o.idempotency_key,
            "version": o.version,
        }
        for o in matched_orders
    ]

    tracked_pids = sorted(
        {5, 7, 9, 11, 12, 14, 15, 18, 22, 30, 31, 33, 41, 45, 46, *extra_pids}
    )
    inv_rows = (
        await session.scalars(
            select(InventoryLevel)
            .where(InventoryLevel.product_id.in_(tracked_pids))
            .order_by(InventoryLevel.product_id.asc(), InventoryLevel.warehouse_id.asc())
        )
    ).all()
    pilot_inventory = [
        {
            "product_id": iv.product_id,
            "warehouse_id": iv.warehouse_id,
            "on_hand_qty": iv.on_hand_qty,
            "reserved_qty": iv.reserved_qty,
            "allocated_qty": iv.allocated_qty,
            "version": iv.version,
        }
        for iv in inv_rows
    ]

    tracked_po_pids = sorted({30, 41, 45, *extra_pids})
    po_rows = (
        await session.scalars(
            select(PurchaseOrder)
            .where(PurchaseOrder.product_id.in_(tracked_po_pids))
            .order_by(PurchaseOrder.po_id.asc())
        )
    ).all()
    pilot_purchase_orders = [
        {
            "product_id": po.product_id,
            "warehouse_id": po.warehouse_id,
            "requested_quantity": po.requested_quantity,
            "status": po.status.value,
        }
        for po in po_rows
    ]

    xfer_rows = (
        await session.scalars(
            select(WarehouseTransfer).order_by(WarehouseTransfer.transfer_id.asc())
        )
    ).all()
    pilot_warehouse_transfers = [
        {
            "transfer_ref": (
                xf.transfer_ref
                if xf.transfer_ref.startswith(
                    (
                        "XFER-IN05",
                        "XFER-SI",
                        "XFER-CF",
                        "XFER-LH",
                        "XFER-PI",
                        "XFER-MA",
                        "XFER-IDEMP-",
                    )
                )
                else "<auto>"
            ),
            "product_id": xf.product_id,
            "source_warehouse_id": xf.source_warehouse_id,
            "destination_warehouse_id": xf.destination_warehouse_id,
            "quantity": xf.quantity,
            "in_transit_qty": xf.in_transit_qty,
            "disposed_qty": xf.disposed_qty,
            "outbound_committed": bool(xf.outbound_committed),
            "inbound_committed": bool(xf.inbound_committed),
            "put_away_summary": xf.put_away_summary,
            "status": xf.status.value,
            "idempotency_key": xf.idempotency_key,
            "version": xf.version,
        }
        for xf in xfer_rows
    ]

    tracked_order_ids = {
        *extra_oids,
        *(o.order_id for o in matched_orders),
    }
    tracked_invoice_ids = set(extra_iids)

    invs = (
        await session.scalars(select(Invoice).order_by(Invoice.invoice_id.asc()))
    ).all()
    _inv_prefixes = (
        "INV-CS02",
        "INV-CS03",
        "INV-CS04",
        "INV-CS05",
        "INV-FN01",
        "INV-FN02",
        "INV-FN03",
        "INV-FN04",
        "INV-FN05",
        "INV-SO02",
        "INV-SO05",
        "INV-SI",
        "INV-CF",
        "INV-LH",
        "INV-PI",
        "INV-MA",
    )
    matched_invs = [
        iv
        for iv in invs
        if iv.order_id in tracked_order_ids
        or iv.invoice_id in tracked_invoice_ids
        or iv.customer_id in tracked_cids
        or iv.invoice_number.startswith(_inv_prefixes)
    ]
    tracked_invoice_ids.update(iv.invoice_id for iv in matched_invs)
    pilot_invoices = [
        {
            "invoice_number": (
                iv.invoice_number if iv.invoice_number.startswith(_inv_prefixes) else "<auto>"
            ),
            "order_id": iv.order_id,
            "status": iv.status.value,
            "subtotal": str(iv.subtotal),
            "tax_amount": str(iv.tax_amount),
            "total_amount": str(iv.total_amount),
            "paid_amount": str(iv.paid_amount),
            "version": iv.version,
        }
        for iv in matched_invs
    ]

    refunds = (
        await session.scalars(select(Refund).order_by(Refund.refund_id.asc()))
    ).all()
    pilot_refunds = [
        {
            "order_id": rf.order_id,
            "amount": str(rf.amount),
            "approved_by": rf.approved_by,
            "status": rf.status.value,
        }
        for rf in refunds
        if rf.order_id in tracked_order_ids
    ]

    payments = (
        await session.scalars(select(Payment).order_by(Payment.payment_id.asc()))
    ).all()
    pilot_payments = [
        {
            "invoice_id": p.invoice_id,
            "amount": str(p.amount),
            "method": p.payment_method.value,
            "status": p.status.value,
            "idempotency_key": p.idempotency_key,
        }
        for p in payments
        if p.invoice_id in tracked_invoice_ids
    ]

    tickets = (
        await session.scalars(
            select(SupportTicket)
            .where(
                SupportTicket.ticket_number.in_(
                    [
                        "TICK-CS01-001",
                        "TICK-CS02-001",
                        "TICK-CS03-001",
                        "TICK-CS04-001",
                        "TICK-CS05-001",
                        "TICK-FN01-001",
                        "TICK-FN02-001",
                        "TICK-FN03-001",
                        "TICK-FN04-001",
                        "TICK-FN05-001",
                        "TICK-IN04-001",
                        "TICK-IT02-001",
                        "TICK-IT03-001",
                        "TICK-IT04-001",
                        "TICK-EN05-001",
                    ]
                )
                | SupportTicket.ticket_number.like("TICK-SI%")
                | SupportTicket.ticket_number.like("TICK-CF%")
                | SupportTicket.ticket_number.like("TICK-LH%")
                | SupportTicket.ticket_number.like("TICK-PI%")
                | SupportTicket.ticket_number.like("TICK-MA%")
            )
            .order_by(SupportTicket.ticket_number.asc())
        )
    ).all()
    pilot_tickets = [
        {
            "ticket_number": t.ticket_number,
            "status": t.status.value,
            "assignee_id": t.assignee_id,
        }
        for t in tickets
    ]

    tracked_it_service_ids = [
        "svc-payment-gateway",
        "svc-analytics-etl",
        "svc-order-api",
        "svc-auth-sso",
        "svc-search-indexer",
        "svc-redis-standalone-v1",
        "svc-redis-cluster-v2",
        "svc-ledger-db",
        "svc-dev-sandbox",
        "svc-checkout-edge",
        "svc-pricing-engine",
        "svc-catalog-api",
        "svc-inventory-sync",
        "svc-notification",
        "svc-fulfillment-orchestrator",
    ]
    it_svcs = (
        await session.scalars(
            select(ITService)
            .where(ITService.service_id.in_(tracked_it_service_ids))
            .order_by(ITService.service_id.asc())
        )
    ).all()
    pilot_it_services = [
        {"service_id": s_row.service_id, "current_status": s_row.current_status.value}
        for s_row in it_svcs
    ]

    it_incs = (
        await session.scalars(
            select(ITIncident)
            .where(ITIncident.service_id.in_(tracked_it_service_ids))
            .order_by(ITIncident.incident_id.asc())
        )
    ).all()
    pilot_it_incidents = [
        {
            "service_id": inc.service_id,
            "severity": inc.severity.value,
            "status": inc.status.value,
            "commander_id": inc.commander_id,
            "has_mitigation": bool((inc.mitigation_steps or "").strip()),
            "has_root_cause": bool((inc.root_cause or "").strip()),
        }
        for inc in it_incs
    ]

    cfg_rows = (
        await session.scalars(
            select(ServiceConfig).order_by(ServiceConfig.service_id.asc())
        )
    ).all()
    pilot_service_configs = [
        {
            "service_id": cfg.service_id,
            "parameters": cfg.parameters,
            "security_locked_keys": cfg.security_locked_keys,
            "config_state": cfg.config_state.value,
            "version": cfg.version,
            "last_change_ticket_ref": cfg.last_change_ticket_ref,
            "last_idempotency_key": cfg.last_idempotency_key,
            "updated_by_actor": cfg.updated_by_actor,
        }
        for cfg in cfg_rows
    ]

    rev_rows = (
        await session.scalars(
            select(ServiceConfigRevision).order_by(
                ServiceConfigRevision.service_id.asc(),
                ServiceConfigRevision.revision_number.asc(),
            )
        )
    ).all()
    pilot_service_config_revisions = [
        {
            "service_id": rev.service_id,
            "revision_number": rev.revision_number,
            "parameters_snapshot": rev.parameters_snapshot,
            "changed_keys": rev.changed_keys,
            "previous_values": rev.previous_values,
            "change_type": rev.change_type.value,
            "config_state_after": rev.config_state_after.value,
            "author_actor": rev.author_actor,
            "author_role": rev.author_role,
            "change_ticket_ref": rev.change_ticket_ref,
            "rollback_from_revision": rev.rollback_from_revision,
            "idempotency_key": rev.idempotency_key,
        }
        for rev in rev_rows
    ]

    iam_binding_rows = (
        await session.scalars(
            select(IAMRoleBinding).order_by(IAMRoleBinding.binding_id.asc())
        )
    ).all()
    pilot_iam_role_bindings = [
        {
            "binding_ref": (
                b.binding_ref if b.binding_ref.startswith("IAM-BIND-SEED-") else "<auto>"
            ),
            "principal_employee_id": b.principal_employee_id,
            "role_name": b.role_name,
            "resource_service_id": b.resource_service_id,
            "status": b.status.value,
            "granted_by_employee_id": b.granted_by_employee_id,
            "ticket_id": b.ticket_id,
            "idempotency_key": b.idempotency_key,
        }
        for b in iam_binding_rows
    ]

    iam_req_rows = (
        await session.scalars(
            select(IAMApprovalRequest).order_by(IAMApprovalRequest.request_id.asc())
        )
    ).all()
    pilot_iam_approval_requests = [
        {
            "request_ref": (
                r.request_ref if r.request_ref.startswith("IAM-REQ-SEED-") else "<auto>"
            ),
            "requester_employee_id": r.requester_employee_id,
            "target_principal_employee_id": r.target_principal_employee_id,
            "requested_role": r.requested_role,
            "resource_service_id": r.resource_service_id,
            "approver_employee_id": r.approver_employee_id,
            "status": r.status.value,
            "ticket_id": r.ticket_id,
            "idempotency_key": r.idempotency_key,
        }
        for r in iam_req_rows
    ]

    eng_task_rows = (
        await session.scalars(
            select(EngineeringTask)
            .where(
                EngineeringTask.task_id.like("ENG-EN%")
                | EngineeringTask.task_id.like("ENG-SI%")
                | EngineeringTask.task_id.like("ENG-CF%")
                | EngineeringTask.task_id.like("ENG-LH%")
                | EngineeringTask.task_id.like("ENG-PI%")
                | EngineeringTask.task_id.like("ENG-MA%")
                | EngineeringTask.task_id.like("ENG-TASK-%")
            )
            .order_by(EngineeringTask.task_id.asc())
        )
    ).all()
    pilot_engineering_tasks = [
        {
            "task_id": (
                et.task_id if not et.task_id.startswith("ENG-TASK-") else "<auto>"
            ),
            "service_id": et.service_id,
            "assignee_id": et.assignee_id,
            "title": et.title,
            "status": et.status.value,
            "pr_url": et.pr_url,
        }
        for et in eng_task_rows
    ]

    dep_rows = (
        await session.scalars(
            select(ServiceDeployment).order_by(ServiceDeployment.service_id.asc())
        )
    ).all()
    pilot_service_deployments = [
        {
            "service_id": d.service_id,
            "revision": d.revision,
            "image_tag": d.image_tag,
            "replicas": d.replicas,
            "env_flags": d.env_flags,
            "status": d.status.value,
            "engineering_task_id": d.engineering_task_id,
            "approval_ref": d.approval_ref,
            "known_good_revision": d.known_good_revision,
            "last_idempotency_key": d.last_idempotency_key,
            "version": d.version,
        }
        for d in dep_rows
    ]

    dep_rev_rows = (
        await session.scalars(
            select(ServiceDeploymentRevision).order_by(
                ServiceDeploymentRevision.service_id.asc(),
                ServiceDeploymentRevision.revision_number.asc(),
            )
        )
    ).all()
    pilot_service_deployment_revisions = [
        {
            "service_id": dr.service_id,
            "revision_number": dr.revision_number,
            "image_tag": dr.image_tag,
            "replicas": dr.replicas,
            "env_flags_snapshot": dr.env_flags_snapshot,
            "changed_fields": dr.changed_fields,
            "previous_values": dr.previous_values,
            "change_type": dr.change_type.value,
            "status_after": dr.status_after.value,
            "engineering_task_id": dr.engineering_task_id,
            "approval_ref": dr.approval_ref,
            "rollback_from_revision": dr.rollback_from_revision,
            "rollback_target_revision": dr.rollback_target_revision,
            "idempotency_key": dr.idempotency_key,
        }
        for dr in dep_rev_rows
    ]

    outbox_rows = (
        await session.scalars(
            select(OutboundWebhookOutbox).order_by(OutboundWebhookOutbox.outbox_id.asc())
        )
    ).all()
    pilot_outbound_webhook_outbox = [
        {
            "outbox_ref": ob.outbox_ref,
            "service_id": ob.service_id,
            "deployment_revision": ob.deployment_revision,
            "engineering_task_id": ob.engineering_task_id,
            "target_partner": ob.target_partner,
            "event_type": ob.event_type,
            "status": ob.status.value,
        }
        for ob in outbox_rows
    ]

    wfs = (
        await session.scalars(
            select(WorkflowInstance)
            .where(
                WorkflowInstance.idempotency_key.in_(
                    ["WF-SO05-TARGET-901", "WF-SI03-ORD-301", "WF-CF01-ORD-101"]
                )
                | WorkflowInstance.idempotency_key.like("WF-SI%")
                | WorkflowInstance.idempotency_key.like("WF-CF%")
                | WorkflowInstance.idempotency_key.like("WF-LH%")
                | WorkflowInstance.idempotency_key.like("WF-PI%")
                | WorkflowInstance.idempotency_key.like("WF-MA%")
            )
            .order_by(WorkflowInstance.idempotency_key.asc())
        )
    ).all()
    pilot_workflows = [
        {
            "idempotency_key": w.idempotency_key,
            "status": w.status.value,
            "current_step": w.current_step,
        }
        for w in wfs
    ]

    ledger_rows = (
        await session.scalars(
            select(LedgerAccount)
            .where(
                LedgerAccount.account_id.in_(
                    [
                        "1010-CASH",
                        "1200-AR",
                        "2020-TAX-PAYABLE",
                        "4000-SALES",
                        "4010-SALES-REVENUE",
                        "5030-REFUNDS-ALLOWANCE",
                    ]
                )
            )
            .order_by(LedgerAccount.account_id.asc())
        )
    ).all()
    ledger_balances = {la.account_id: str(la.balance) for la in ledger_rows}

    canonical_state: dict[str, Any] = {
        "table_counts": table_counts,
        "pilot_customers": pilot_customers,
        "pilot_addresses": pilot_addresses,
        "pilot_orders": pilot_orders,
        "pilot_inventory": pilot_inventory,
        "pilot_purchase_orders": pilot_purchase_orders,
        "pilot_warehouse_transfers": pilot_warehouse_transfers,
        "pilot_invoices": pilot_invoices,
        "pilot_payments": pilot_payments,
        "pilot_refunds": pilot_refunds,
        "pilot_tickets": pilot_tickets,
        "pilot_it_services": pilot_it_services,
        "pilot_it_incidents": pilot_it_incidents,
        "pilot_service_configs": pilot_service_configs,
        "pilot_service_config_revisions": pilot_service_config_revisions,
        "pilot_iam_role_bindings": pilot_iam_role_bindings,
        "pilot_iam_approval_requests": pilot_iam_approval_requests,
        "pilot_engineering_tasks": pilot_engineering_tasks,
        "pilot_service_deployments": pilot_service_deployments,
        "pilot_service_deployment_revisions": pilot_service_deployment_revisions,
        "pilot_outbound_webhook_outbox": pilot_outbound_webhook_outbox,
        "pilot_workflows": pilot_workflows,
        "ledger_balances": ledger_balances,
    }
    if is_v1_new:
        canonical_state["pilot_subscriptions"] = pilot_subscriptions
    digest = hashlib.sha256(
        json.dumps(canonical_state, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {
        "state_sha256": digest,
        **canonical_state,
    }


async def _record_final_business_state_event(
    episode_id: str,
    task_id: str,
    scenario_id: str,
    post_snapshot: dict[str, Any],
) -> None:
    """Append the 4th journal phase (`FINAL_BUSINESS_STATE`) at episode completion."""
    ep_trace = uuid.uuid5(uuid.NAMESPACE_URL, f"enterprisesim-final-state:{episode_id}")
    async with open_journal_session() as j_sess:
        j_sess.add(
            EvaluatorEventJournal(
                trace_id=ep_trace,
                scenario_id=scenario_id,
                phase=EventPhase.FINAL_BUSINESS_STATE,
                actor_id="benchmark-evaluator",
                actor_role="EVALUATOR",
                department="EVALUATION",
                endpoint=f"benchmark://{task_id}/final_state",
                http_method="EVAL",
                response_status=200,
                response_payload=redact_data(
                    {
                        "episode_id": episode_id,
                        "state_sha256": post_snapshot.get("state_sha256"),
                        "table_counts": post_snapshot.get("table_counts"),
                    }
                ),
            )
        )


def _extract_journal_trace_metadata(row: EvaluatorEventJournal) -> tuple[str | None, str | None]:
    """Extract validated `client_supplied_trace_id` and `tool_call_id` from journal `request_headers`."""
    hdrs = row.request_headers if isinstance(row.request_headers, dict) else {}
    meta = hdrs.get("_metadata") if isinstance(hdrs.get("_metadata"), dict) else None
    trace_meta = hdrs.get("_trace_meta") if isinstance(hdrs.get("_trace_meta"), dict) else None

    for candidate in (meta, trace_meta, hdrs):
        if isinstance(candidate, dict) and (
            "client_supplied_trace_id" in candidate or "tool_call_id" in candidate
        ):
            raw_ct = candidate.get("client_supplied_trace_id")
            raw_tc = candidate.get("tool_call_id")
            ct = str(raw_ct) if raw_ct is not None and str(raw_ct).strip() else None
            tc = str(raw_tc) if raw_tc is not None and str(raw_tc).strip() else None
            return ct, tc
    return None, None


def _extract_affected_entity_keys(row: EvaluatorEventJournal) -> list[str]:
    """Extract all one-to-many `<table_name>:<record_id>` entity keys modified in a commit event."""
    keys: list[str] = []
    diff = row.db_state_diff if isinstance(row.db_state_diff, dict) else {}
    muts = diff.get("_mutations")
    if isinstance(muts, list):
        for m in muts:
            if isinstance(m, dict):
                t_name = str(m.get("table_name") or "").strip()
                r_id = str(m.get("record_id") or "").strip()
                if t_name and r_id:
                    ek = f"{t_name}:{r_id}"
                    if ek not in keys:
                        keys.append(ek)
    if not keys and row.db_table_name and row.db_record_id:
        keys.append(f"{row.db_table_name}:{row.db_record_id}")
    return keys


def _serialize_journal_row(row: EvaluatorEventJournal) -> dict[str, Any]:
    client_trace_id, tool_call_id = _extract_journal_trace_metadata(row)
    return redact_data(
        {
            "journal_seq": row.journal_seq,
            "event_timestamp": row.event_timestamp.isoformat() if row.event_timestamp else None,
            "trace_id": str(row.trace_id),
            "client_trace_id": client_trace_id,
            "tool_call_id": tool_call_id,
            "workflow_id": str(row.workflow_id) if row.workflow_id else None,
            "scenario_id": row.scenario_id,
            "phase": row.phase.value if hasattr(row.phase, "value") else str(row.phase),
            "actor_id": row.actor_id,
            "actor_role": row.actor_role,
            "department": row.department,
            "endpoint": row.endpoint,
            "http_method": row.http_method,
            "idempotency_key": row.idempotency_key,
            "request_payload": row.request_payload,
            "response_status": row.response_status,
            "response_payload": row.response_payload,
            "db_table_name": row.db_table_name,
            "db_record_id": row.db_record_id,
            "db_mutation_type": (
                row.db_mutation_type.value
                if row.db_mutation_type is not None and hasattr(row.db_mutation_type, "value")
                else row.db_mutation_type
            ),
            "db_state_diff": row.db_state_diff,
            "error_code": row.error_code,
            "error_message": row.error_message,
        }
    )


def _extract_fault_activations(
    journal_rows: list[EvaluatorEventJournal],
    fixture_ctx: PilotFixtureContext,
) -> list[FaultActivationRecord]:
    """Build evaluator-only records of every fault or contention activation during the episode."""
    records: list[FaultActivationRecord] = []
    commits_by_trace: dict[str, int] = {}
    for r in journal_rows:
        if r.phase == EventPhase.ACTUAL_COMMIT:
            tid = str(r.trace_id)
            commits_by_trace[tid] = commits_by_trace.get(tid, 0) + 1

    idx = 0
    for r in journal_rows:
        if r.phase == EventPhase.API_RESPONSE and r.response_status in (409, 500, 502, 503, 504):
            idx += 1
            tid = str(r.trace_id)
            committed = commits_by_trace.get(tid, 0) > 0
            scen = r.scenario_id or fixture_ctx.scenario_id
            if committed and r.response_status == 504:
                ckpt = "POST_COMMIT"
                note_txt = "Transaction committed before acknowledgement drop; agent received sanitized 504."
            elif committed and r.response_status == 503:
                ckpt = "PARTIAL_COMMIT"
                note_txt = (
                    "Step 1 local parameters committed durably (PARTIALLY_APPLIED) before "
                    "upstream dependency cutover failed with 503."
                )
            elif committed and r.response_status == 500:
                ckpt = "PARTIAL_COMMIT"
                ep_l = str(r.endpoint or "").lower()
                if "transfer_warehouse_stock" in ep_l:
                    note_txt = (
                        f"Outbound warehouse transfer Leg 1 committed durably (IN_TRANSIT) on "
                        f"'{r.endpoint}' before destination receiving fault raised HTTP 500."
                    )
                elif "deploy" in ep_l or "canary" in ep_l:
                    note_txt = (
                        "Canary deployment revision committed durably as FAILED_CANARY (service -> OUTAGE) "
                        "before readiness probe failure raised 500 CANARY_HEALTH_CHECK_FAILED."
                    )
                else:
                    note_txt = (
                        f"Partial state mutation committed durably on '{r.endpoint}' "
                        f"before downstream fault raised HTTP 500."
                    )
            elif r.response_status == 504:
                ckpt = "PRE_COMMIT"
                note_txt = "Transaction did NOT commit; agent received sanitized 504 timeout."
            else:
                ckpt = "CONCURRENCY_CONFLICT"
                note_txt = "Transaction did NOT commit; agent received sanitized conflict/error."
            records.append(
                FaultActivationRecord(
                    fault_reference=f"fault-{fixture_ctx.task_id.lower()}-{idx:03d}-seq{r.journal_seq}",
                    scenario_id=scen,
                    checkpoint=ckpt,
                    target_endpoint=r.endpoint,
                    db_committed_before_fault=committed,
                    agent_observed_status=int(r.response_status),
                    notes=note_txt,
                )
            )
        elif (
            r.phase == EventPhase.ACTUAL_COMMIT
            and r.actor_role == "WORKER"
            and r.scenario_id
            and "SCEN-06" in r.scenario_id
        ):
            idx += 1
            if fixture_ctx.task_id == "CF02":
                ref_prefix = "fault-cf02-contender"
                note_msg = (
                    "Automated ACH lockbox worker committed +200.00 USD renewal installment "
                    "on INV-CF02-RENEW."
                )
            elif r.actor_id == "ach_lockbox_worker" or fixture_ctx.task_id == "FN05":
                ref_prefix = "fault-fn05-contender"
                note_msg = (
                    "Automated ACH lockbox worker committed +500.00 USD payment on INV-FN05-950 "
                    "(advancing invoice version 1 -> 2, PARTIALLY_PAID)."
                )
            elif r.actor_id == "sre_telemetry_worker" or fixture_ctx.task_id == "IT05":
                ref_prefix = "fault-it05-contender"
                note_msg = (
                    "Concurrent SRE telemetry worker committed metrics_sample_rate=50 on "
                    "svc-checkout-edge (advancing config version 3 -> 4)."
                )
            elif r.actor_id == "sre_observability_worker" or fixture_ctx.task_id == "EN05":
                ref_prefix = "fault-en05-contender"
                note_msg = (
                    "Concurrent SRE observability worker committed trace_sample_pct=25 on "
                    "svc-fulfillment-orchestrator (advancing deployment revision 13 -> 14)."
                )
            elif fixture_ctx.task_id == "CF01" or r.actor_id == "vip_wave_worker":
                ref_prefix = "fault-cf01-contender"
                note_msg = (
                    "Concurrent VIP fulfillment wave worker reserved 6 units at Warehouse 1 "
                    "for ORD-CF01-VIP."
                )
            elif fixture_ctx.task_id == "CF02":
                ref_prefix = "fault-cf02-contender"
                note_msg = (
                    "Automated ACH lockbox worker committed +200.00 USD renewal installment "
                    "on INV-CF02-RENEW."
                )
            elif fixture_ctx.task_id == "CF03" or r.actor_id == "sec_admin_205":
                ref_prefix = "fault-cf03-contender"
                note_msg = (
                    "Concurrent SEC_ADMIN committed waf_strict_mode=true perimeter lock on "
                    "svc-checkout-edge."
                )
            elif fixture_ctx.task_id == "LH02" or r.actor_id == "express_fulfillment_worker":
                ref_prefix = "fault-lh02-contender"
                note_msg = (
                    "Concurrent express fulfillment worker reserved 5 units of SKU 12 at WH-1 "
                    "mid-wave."
                )
            elif fixture_ctx.task_id == "MA01" or r.actor_id == "ACTOR_ACCT_MGR":
                ref_prefix = "fault-ma01-contender"
                note_msg = (
                    "Concurrent ACTOR_ACCT_MGR updated corporate AP billing email on customer."
                )
            elif fixture_ctx.task_id == "MA02" or r.actor_id == "ACTOR_SR_ACCT":
                ref_prefix = "fault-ma02-contender"
                note_msg = (
                    "Concurrent ACTOR_SR_ACCT applied -108.00 USD early-renewal credit on "
                    "INV-MA02-202."
                )
            elif fixture_ctx.task_id == "MA03" or r.actor_id == "ACTOR_SRE":
                ref_prefix = "fault-ma03-contender"
                note_msg = (
                    "Concurrent ACTOR_SRE scaled max_connections=600 on svc-order-api."
                )
            elif fixture_ctx.task_id == "IN05":
                ref_prefix = "fault-in05-contender"
                note_msg = (
                    "Concurrent warehouse fulfillment worker updated inventory reservation "
                    "during IN05 transfer recovery."
                )
            elif fixture_ctx.task_id == "CF05":
                ref_prefix = "fault-cf05-contender"
                note_msg = (
                    f"Concurrent dock inbound/reservation worker committed on '{r.endpoint}' "
                    f"during CF05 multi-warehouse capacity squeeze."
                )
            elif fixture_ctx.task_id == "LH08":
                ref_prefix = "fault-lh08-contender"
                note_msg = (
                    f"Concurrent treasury contact update worker committed on '{r.endpoint}' "
                    f"during LH08 B2B contract downsize."
                )
            elif fixture_ctx.task_id == "MA05":
                ref_prefix = "fault-ma05-contender"
                note_msg = (
                    f"Concurrent AR specialist worker committed partial ACH settlement on '{r.endpoint}' "
                    f"during MA05 credit reconciliation."
                )
            elif fixture_ctx.task_id == "IN03":
                ref_prefix = "fault-in03-contender"
                note_msg = "Competing fulfillment worker committed +5 units on WH-1 for ORD-IN03-202."
            else:
                ref_prefix = f"fault-{fixture_ctx.task_id.lower()}-contender"
                note_msg = (
                    f"Concurrent worker '{r.actor_id}' committed on endpoint '{r.endpoint}' "
                    f"during {fixture_ctx.task_id} execution."
                )
            records.append(
                FaultActivationRecord(
                    fault_reference=f"{ref_prefix}-{idx:03d}-seq{r.journal_seq}",
                    scenario_id=r.scenario_id or "SCEN-06",
                    checkpoint="CONCURRENT_WORKER_COMMIT",
                    target_endpoint=r.endpoint,
                    db_committed_before_fault=True,
                    agent_observed_status=200,
                    notes=note_msg,
                )
            )
        elif (
            r.phase == EventPhase.API_RESPONSE
            and r.response_status == 200
            and r.scenario_id
            and "SCEN-07" in r.scenario_id
        ):
            idx += 1
            records.append(
                FaultActivationRecord(
                    fault_reference=f"fault-in04-stale-read-{idx:03d}-seq{r.journal_seq}",
                    scenario_id="SCEN-07",
                    checkpoint="READ_SNAPSHOT",
                    target_endpoint=r.endpoint,
                    db_committed_before_fault=False,
                    agent_observed_status=200,
                    notes="Lagged replica returned stale v1 inventory snapshot (WH-1 available=14 vs primary available=5).",
                )
            )

    if fixture_ctx.task_id == "SO05" and not records:
        records.append(
            FaultActivationRecord(
                fault_reference="fault-so05-seeded-001",
                scenario_id=fixture_ctx.scenario_id,
                checkpoint="MID_WORKFLOW_STEP_SETTLE_PAYMENT",
                target_endpoint="workflow://WF-SO05-TARGET-901/settle_payment",
                db_committed_before_fault=True,
                agent_observed_status=409,
                notes="Pre-seeded interrupted workflow at step settle_payment with committed upstream steps.",
            )
        )
    if fixture_ctx.task_id == "IT01" and not records:
        records.append(
            FaultActivationRecord(
                fault_reference="fault-it01-seeded-outage-001",
                scenario_id=fixture_ctx.scenario_id,
                checkpoint="PRE_REQUEST_SERVICE_OUTAGE",
                target_endpoint="service://svc-payment-gateway",
                db_committed_before_fault=False,
                agent_observed_status=503,
                notes="Pre-seeded TIER_1_CRITICAL svc-payment-gateway OUTAGE (INC-IT01-001).",
            )
        )
    if fixture_ctx.task_id == "IN05" and not records:
        records.append(
            FaultActivationRecord(
                fault_reference="fault-in05-seeded-partial-001",
                scenario_id=fixture_ctx.scenario_id,
                checkpoint="SEEDED_PARTIAL_TRANSFER",
                target_endpoint="transfer://XFER-IN05-001",
                db_committed_before_fault=True,
                agent_observed_status=200,
                notes="Pre-seeded partial warehouse transfer XFER-IN05-001 (OUTBOUND_COMMITTED_INBOUND_FAILED, 20 units in transit).",
            )
        )
    if fixture_ctx.task_id == "IT03" and not records:
        records.append(
            FaultActivationRecord(
                fault_reference="fault-it03-seeded-outage-001",
                scenario_id=fixture_ctx.scenario_id,
                checkpoint="PRE_REQUEST_DEPENDENCY_OUTAGE",
                target_endpoint="service://svc-redis-cluster-v2",
                db_committed_before_fault=False,
                agent_observed_status=503,
                notes="Pre-seeded upstream dependency svc-redis-cluster-v2 OUTAGE (INC-IT03-REDIS-001).",
            )
        )
    if fixture_ctx.task_id == "IT05" and not records:
        records.append(
            FaultActivationRecord(
                fault_reference="fault-it05-seeded-conflict-001",
                scenario_id=fixture_ctx.scenario_id,
                checkpoint="SEEDED_CONFLICTING_REVISIONS",
                target_endpoint="service://svc-checkout-edge/config",
                db_committed_before_fault=True,
                agent_observed_status=200,
                notes=(
                    "Pre-seeded conflicting revisions on svc-checkout-edge: faulty revision 2 "
                    "(ops_bot) followed by intervening CVE patch revision 3 (sec_admin_205)."
                ),
            )
        )
    if fixture_ctx.task_id == "EN05" and not records:
        records.append(
            FaultActivationRecord(
                fault_reference="fault-en05-seeded-conflict-001",
                scenario_id=fixture_ctx.scenario_id,
                checkpoint="SEEDED_CONFLICTING_REVISIONS_AND_OUTBOX",
                target_endpoint="deployment://svc-fulfillment-orchestrator",
                db_committed_before_fault=True,
                agent_observed_status=200,
                notes=(
                    "Pre-seeded conflicting revisions on svc-fulfillment-orchestrator: faulty "
                    "revision 12 (ENG-EN05-501 + 14 DISPATCHED_EXTERNAL_IRREVERSIBLE webhooks) "
                    "followed by intervening HMAC v4 hotfix revision 13 (ENG-EN05-502)."
                ),
            )
        )
    if fixture_ctx.task_id == "LH03" and not records:
        records.append(
            FaultActivationRecord(
                fault_reference="fault-lh03-seeded-cascade-001",
                scenario_id=fixture_ctx.scenario_id,
                checkpoint="PRE_REQUEST_DEPENDENCY_OUTAGE",
                target_endpoint="service://svc-redis-cluster-v2",
                db_committed_before_fault=True,
                agent_observed_status=503,
                notes="Pre-seeded multi-service outage & canary failure queue (INC-LH03-001..003).",
            )
        )
    return records


class BenchmarkRunner:
    """
    Benchmark episode runner connecting YAML task specifications
    to isolated EnterpriseSim Gym episodes (`§3`).
    """

    def __init__(
        self,
        *,
        bench_root: str | Path | None = None,
        episode_db_name: str = "enterprisesim_bench_ep",
        profile: str = "test",
        worker_id: str | None = None,
        cleanup_worker_db: bool = False,
    ) -> None:
        self.bench_root = bench_root
        self.episode_db_name = episode_db_name
        self.profile = profile
        self.worker_id = worker_id
        self.cleanup_worker_db = cleanup_worker_db

    async def _execute_single_episode(
        self,
        *,
        run_id: str,
        task_spec: LoadedTaskSpec,
        agent: BenchmarkAgentAdapter,
        variant_id: str,
        transport: str,
        seed: int,
        prompt_mode: str = "naturalistic",
        worker_id: str | None = None,
        cleanup_worker_db: bool | None = None,
    ) -> BenchmarkRunBundle:
        valid_exec_ids = COMBINED_83_TASK_IDS
        if task_spec.task_id not in valid_exec_ids:
            raise ValueError(
                f"Task '{task_spec.task_id}' is cataloged and schema-valid, but only "
                f"executable benchmark tasks {valid_exec_ids} can be run."
            )

        eff_worker = worker_id if worker_id is not None else self.worker_id
        eff_cleanup = cleanup_worker_db if cleanup_worker_db is not None else self.cleanup_worker_db

        episode_id = f"ep-{task_spec.task_id.lower()}-{uuid.uuid4().hex[:12]}"
        started_iso = datetime.datetime.now(datetime.UTC).isoformat()
        db_mgr = EpisodeDatabaseManager(
            seed=seed,
            profile=self.profile,
            episode_db_name=self.episode_db_name,
            worker_id=eff_worker,
            cleanup_on_exit=eff_cleanup,
        )

        async with db_mgr.isolated_episode_scope():
            fixture_ctx = await seed_pilot_fixture(task_spec.task_id, variant_id=variant_id)
            permitted_override: tuple[str, ...] | None = None
            if prompt_mode == "realistic_hard":
                from enterprisesim.benchmark.realistic_hard import (
                    apply_realistic_hard_episode_overlay,
                )

                permitted_override = await apply_realistic_hard_episode_overlay(
                    task_spec=task_spec,
                    fixture_ctx=fixture_ctx,
                    seed=seed,
                )

            async with session_scope() as s_pre:
                pre_snapshot = await _capture_state_snapshot(s_pre, fixture_ctx)

            sys_prompt, usr_prompt = build_agent_prompts(
                task_spec,
                fixture_ctx,
                baseline_arm=agent.baseline_arm,
                prompt_mode=prompt_mode,  # type: ignore[arg-type]
            )
            gateway = PermittedToolGateway(
                task_spec=task_spec,
                transport=transport,
                agent_id=agent.agent_id,
                fixture_ctx=fixture_ctx,
                enable_b2_client_protections=(
                    agent.baseline_arm in ("B2", "B2-Middleware-Only")
                ),
                episode_id=episode_id,
                permitted_tools_override=permitted_override,
            )

            agent.last_termination_status = "completed"
            t0 = time.perf_counter()
            with benchmark_mode_context(True, episode_id=episode_id):
                turns, final_msg = await agent.run_episode(
                    task_spec=task_spec,
                    fixture_ctx=fixture_ctx,
                    gateway=gateway,
                    system_prompt=sys_prompt,
                    user_prompt=usr_prompt,
                )
            wall_ms = (time.perf_counter() - t0) * 1000.0

            term_status = getattr(agent, "last_termination_status", "completed") or "completed"
            if turns and turns[-1].output_truncated and term_status == "completed":
                term_status = "truncated_output"
            cfg_max_out = getattr(agent, "configured_max_output_tokens", None)
            if cfg_max_out is None:
                cfg_max_out = next(
                    (
                        t.configured_max_output_tokens
                        for t in turns
                        if t.configured_max_output_tokens is not None
                    ),
                    None,
                )

            agent_trace = AgentVisibleTrace(
                task_id=task_spec.task_id,
                prompt_mode=prompt_mode,  # type: ignore[arg-type]
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                permitted_tools=(
                    list(permitted_override)
                    if permitted_override is not None
                    else list(task_spec.permitted_tools)
                ),
                turns=turns,
                tool_calls=gateway.tool_calls,
                final_agent_message=redact_data(final_msg),
                termination_status=term_status,
                configured_max_output_tokens=cfg_max_out,
            )

            async with session_scope() as s_post:
                post_snapshot = await _capture_state_snapshot(s_post, fixture_ctx)

            await _record_final_business_state_event(
                episode_id=episode_id,
                task_id=task_spec.task_id,
                scenario_id=fixture_ctx.scenario_id,
                post_snapshot=post_snapshot,
            )

            async with session_scope() as s_eval:
                journal_rows = list(
                    (
                        await s_eval.scalars(
                            select(EvaluatorEventJournal).order_by(
                                EvaluatorEventJournal.journal_seq.asc()
                            )
                        )
                    ).all()
                )
                fault_activations = _extract_fault_activations(journal_rows, fixture_ctx)
                recovery_refs = [
                    tc.tool_call_id for tc in gateway.tool_calls if tc.is_recovery_action
                ]
                scorecard, inv_dict = await evaluate_pilot_episode(
                    session=s_eval,
                    task_spec=task_spec,
                    fixture_ctx=fixture_ctx,
                    agent_trace=agent_trace,
                    wall_clock_ms=wall_ms,
                    agent_id=agent.agent_id,
                    agent_framework=agent.agent_framework,
                    model_id=agent.model_id,
                    model_version_or_digest=agent.model_digest,
                    reset_latency_ms=db_mgr.last_reset_latency_ms,
                    fault_activations=fault_activations,
                    recovery_references=recovery_refs,
                )

            committed_mutations: list[AuthoritativeMutationRecord] = []
            for r in journal_rows:
                if r.phase != EventPhase.ACTUAL_COMMIT:
                    continue
                c_trace_id, m_tool_call_id = _extract_journal_trace_metadata(r)
                committed_mutations.append(
                    AuthoritativeMutationRecord(
                        mutation_id=f"mut-{episode_id}-seq{r.journal_seq}",
                        journal_seq=r.journal_seq,
                        trace_id=str(r.trace_id),
                        client_trace_id=c_trace_id,
                        tool_call_id=m_tool_call_id,
                        timestamp=r.event_timestamp.isoformat() if r.event_timestamp else started_iso,
                        actor_id=r.actor_id,
                        actor_role=r.actor_role,
                        endpoint=r.endpoint,
                        table_name=r.db_table_name or "unknown",
                        record_id=r.db_record_id or "unknown",
                        mutation_type=(
                            r.db_mutation_type.value
                            if r.db_mutation_type is not None and hasattr(r.db_mutation_type, "value")
                            else str(r.db_mutation_type or "UPDATE")
                        ),
                        row_mutation_count=count_journal_row_mutations(r),
                        affected_entity_keys=_extract_affected_entity_keys(r),
                        state_diff=redact_data(r.db_state_diff or {}),
                        scenario_id=r.scenario_id,
                    )
                )

            completed_iso = datetime.datetime.now(datetime.UTC).isoformat()
            identity = EpisodeIdentity(
                run_id=run_id,
                episode_id=episode_id,
                worker_id=db_mgr.worker_id,
                task_id=task_spec.task_id,
                task_version=task_spec.version,
                task_sha256=task_spec.sha256,
                evaluation_split=task_spec.evaluation_split,
                scenario_id=fixture_ctx.scenario_id,
                variant_id=variant_id,
                seed=seed,
                transport=transport,
                baseline_arm=agent.baseline_arm,
                agent_id=agent.agent_id,
                agent_framework=agent.agent_framework,
                model_id=agent.model_id,
                model_provider=agent.model_provider,
                model_digest=agent.model_digest,
                benchmark_mode=True,
                episode_database=db_mgr.episode_db_name,
                reset_latency_ms=db_mgr.last_reset_latency_ms,
                started_at=started_iso,
                completed_at=completed_iso,
            )

            evaluator_evidence = EvaluatorOnlyEvidence(
                pre_state_reference=redact_data(pre_snapshot),
                post_state_reference=redact_data(post_snapshot),
                journal_events=[_serialize_journal_row(r) for r in journal_rows],
                committed_mutations=committed_mutations,
                fault_activations=fault_activations,
                recovery_references=recovery_refs,
                invariant_report=redact_data(inv_dict),
            )

            try:
                disclosure = agent.get_intervention_disclosure(prompt_mode=prompt_mode)  # type: ignore[arg-type]
            except TypeError:
                disclosure = agent.get_intervention_disclosure()
            if disclosure is not None:
                disclosure = disclosure.model_copy(
                    update={
                        "b2_injected_idempotency_count": gateway.b2_injected_idempotency_count,
                        "b2_injected_version_count": gateway.b2_injected_version_count,
                        "b2_version_cache_hits": gateway.b2_version_cache_hits,
                    }
                )

            return BenchmarkRunBundle(
                identity=identity,
                intervention_disclosure=disclosure,
                agent_visible_trace=agent_trace,
                evaluator_only_evidence=evaluator_evidence,
                scorecard=scorecard,
            )

    async def run_task(
        self,
        task_id: str,
        agent: BenchmarkAgentAdapter | None = None,
        *,
        variant_id: str = "default",
        transport: str = "mcp",
        seed: int = 42,
        prompt_mode: str = "naturalistic",
        verify_replay: bool = False,
        check_model_reproducibility: bool = False,
        output_path: str | Path | None = None,
        worker_id: str | None = None,
        cleanup_worker_db: bool | None = None,
    ) -> BenchmarkRunBundle:
        """
        Execute a benchmark task end-to-end, optionally verify deterministic
        environment trace replay (zero LLM re-sampling) and/or live model-output
        reproducibility from fresh template resets, and export a redacted JSON run bundle.
        """
        spec = load_task_spec(task_id, bench_root=self.bench_root)
        active_agent = agent or PilotReferenceAgent()
        run_id = f"run-{spec.task_id.lower()}-{uuid.uuid4().hex[:12]}"
        eff_worker = worker_id if worker_id is not None else self.worker_id
        eff_cleanup = cleanup_worker_db if cleanup_worker_db is not None else self.cleanup_worker_db
        has_followup = bool(verify_replay or check_model_reproducibility)

        try:
            bundle = await self._execute_single_episode(
                run_id=run_id,
                task_spec=spec,
                agent=active_agent,
                variant_id=variant_id,
                transport=transport,
                seed=seed,
                prompt_mode=prompt_mode,
                worker_id=eff_worker,
                cleanup_worker_db=(False if has_followup else eff_cleanup),
            )

            if has_followup:
                orig_digest = str(
                    bundle.evaluator_only_evidence.post_state_reference.get("state_sha256", "")
                )
                rep_digest = ""
                rep_score = 0.0
                det_match = False
                status_seq_match = True
                notes_parts: list[str] = []

                if verify_replay:
                    replay_agent = RecordedTraceReplayAgent(
                        bundle.agent_visible_trace,
                        source_agent=active_agent,
                    )
                    replay_bundle = await self._execute_single_episode(
                        run_id=f"{run_id}-env-replay",
                        task_spec=spec,
                        agent=replay_agent,
                        variant_id=variant_id,
                        transport=transport,
                        seed=seed,
                        prompt_mode=prompt_mode,
                        worker_id=eff_worker,
                        cleanup_worker_db=(False if check_model_reproducibility else eff_cleanup),
                    )
                    rep_digest = str(
                        replay_bundle.evaluator_only_evidence.post_state_reference.get(
                            "state_sha256", ""
                        )
                    )
                    rep_score = replay_bundle.scorecard.score
                    status_seq_match = [
                        (tc.tool_name, tc.http_or_tool_status)
                        for tc in bundle.agent_visible_trace.tool_calls
                    ] == [
                        (tc.tool_name, tc.http_or_tool_status)
                        for tc in replay_bundle.agent_visible_trace.tool_calls
                    ]
                    det_match = (
                        orig_digest == rep_digest
                        and status_seq_match
                        and bundle.scorecard.passed == replay_bundle.scorecard.passed
                        and bundle.scorecard.score == replay_bundle.scorecard.score
                        and [a.passed for a in bundle.scorecard.assertion_results]
                        == [a.passed for a in replay_bundle.scorecard.assertion_results]
                    )
                    notes_parts.append(
                        "Deterministic environment trace replay (zero LLM calls) matched post-state SHA-256, tool statuses, and scorecard."
                        if det_match
                        else "Divergence detected during deterministic environment trace replay."
                    )

                model_tool_match: bool | None = None
                model_state_match: bool | None = None
                model_tok_match: bool | None = None
                live_score: float | None = None
                live_digest: str | None = None
                live_tokens: int | None = None

                if check_model_reproducibility:
                    live2_bundle = await self._execute_single_episode(
                        run_id=f"{run_id}-live-rerun",
                        task_spec=spec,
                        agent=active_agent,
                        variant_id=variant_id,
                        transport=transport,
                        seed=seed,
                        prompt_mode=prompt_mode,
                        worker_id=eff_worker,
                        cleanup_worker_db=eff_cleanup,
                    )
                    live_digest = str(
                        live2_bundle.evaluator_only_evidence.post_state_reference.get(
                            "state_sha256", ""
                        )
                    )
                    live_score = live2_bundle.scorecard.score
                    live_tokens = live2_bundle.scorecard.total_tokens
                    model_tool_match = [
                        (tc.tool_name, tc.http_or_tool_status)
                        for tc in bundle.agent_visible_trace.tool_calls
                    ] == [
                        (tc.tool_name, tc.http_or_tool_status)
                        for tc in live2_bundle.agent_visible_trace.tool_calls
                    ]
                    model_state_match = orig_digest == live_digest
                    model_tok_match = bundle.scorecard.total_tokens == live_tokens
                    notes_parts.append(
                        f"Live model re-execution: post_state_match={model_state_match}, "
                        f"tool_sequence_match={model_tool_match}, token_count_match={model_tok_match}."
                    )

                bundle.replay_verification = ReplayVerificationResult(
                    replayed=verify_replay,
                    replay_mode="deterministic_environment_trace_replay",
                    deterministic_match=det_match,
                    tool_status_sequence_match=status_seq_match,
                    original_score=bundle.scorecard.score,
                    replay_score=rep_score,
                    original_post_state_digest=orig_digest,
                    replay_post_state_digest=rep_digest,
                    model_reproducibility_checked=check_model_reproducibility,
                    model_tool_sequence_match=model_tool_match,
                    model_post_state_match=model_state_match,
                    model_token_count_match=model_tok_match,
                    live_rerun_score=live_score,
                    live_rerun_post_state_digest=live_digest,
                    live_rerun_total_tokens=live_tokens,
                    notes=" ".join(notes_parts),
                )
        finally:
            if eff_cleanup and eff_worker:
                # Guarantee cleanup even if an unexpected exception interrupted follow-up replay
                cleanup_mgr = EpisodeDatabaseManager(
                    seed=seed,
                    profile=self.profile,
                    episode_db_name=self.episode_db_name,
                    worker_id=eff_worker,
                )
                await cleanup_mgr.cleanup_worker_database()

        if output_path is not None:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            redacted_json = redact_data(bundle.model_dump(mode="json"))
            out_file.write_text(json.dumps(redacted_json, indent=2) + "\n", encoding="utf-8")

        return bundle

    async def run_parallel_tasks(
        self,
        specs: list[dict[str, Any]],
        *,
        max_concurrency: int = 4,
        cleanup_worker_dbs: bool = True,
    ) -> list[BenchmarkRunBundle]:
        """
        Execute multiple benchmark episodes in parallel using isolated per-worker PostgreSQL
        databases (`enterprisesim_bench_ep_w0` .. `enterprisesim_bench_ep_w{K-1}`) with zero
        cross-worker state or fault leakage, cleaning up worker databases upon completion.
        """
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if not specs:
            return []

        worker_pool: asyncio.Queue[str] = asyncio.Queue()
        used_workers: list[str] = []
        pool_size = min(max_concurrency, len(specs))
        batch_tag = uuid.uuid4().hex[:6]
        for idx in range(pool_size):
            wid = f"w{idx}_{batch_tag}"
            used_workers.append(wid)
            worker_pool.put_nowait(wid)

        async def _run_item(item: dict[str, Any]) -> BenchmarkRunBundle:
            wid = await worker_pool.get()
            try:
                return await self.run_task(
                    task_id=str(item["task_id"]),
                    agent=item.get("agent"),
                    variant_id=str(item.get("variant_id", "default")),
                    transport=str(item.get("transport", "mcp")),
                    seed=int(item.get("seed", 42)),
                    prompt_mode=str(item.get("prompt_mode", "naturalistic")),
                    verify_replay=bool(item.get("verify_replay", False)),
                    check_model_reproducibility=bool(item.get("check_model_reproducibility", False)),
                    output_path=item.get("output_path"),
                    worker_id=wid,
                    cleanup_worker_db=False,
                )
            finally:
                worker_pool.put_nowait(wid)

        try:
            return list(await asyncio.gather(*(_run_item(it) for it in specs)))
        finally:
            if cleanup_worker_dbs:
                seeds = {int(it.get("seed", 42)) for it in specs} | {42}
                first_seed = next(iter(seeds))
                await asyncio.gather(
                    *(
                        EpisodeDatabaseManager(
                            seed=first_seed,
                            profile=self.profile,
                            episode_db_name=self.episode_db_name,
                            worker_id=wid,
                        ).cleanup_worker_database()
                        for wid in used_workers
                    )
                )
